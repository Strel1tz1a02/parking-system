# lpr_model.py
# 功能对齐 cam_final.py：车牌粗定位 + 字符分割 + 单字符识别 + 整串投票去抖
import json
from collections import deque, Counter

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms


# ========= TinyCNN（和训练一致）=========
class TinyCNN(nn.Module):
    def __init__(self, n=16):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(),
        )
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(256, n)

    def forward(self, x):
        x = self.features(x)
        x = self.gap(x).flatten(1)
        return self.fc(x)


# ========= 与训练一致：灰度输入 -> ToTensor + Normalize =========
char_tfm = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5]),
])


# =========================
# 1) 模型加载
# =========================
def load_model(model_path: str, idx2label_path: str):
    """
    返回：model, idx2label(dict[int,str]), device
    """
    with open(idx2label_path, "r", encoding="utf-8") as f:
        idx2label = {int(k): v for k, v in json.load(f).items()}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TinyCNN(n=len(idx2label)).to(device)

    # 建议 weights_only=True（如果你的 output.pth 是 state_dict）
    sd = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(sd)
    model.eval()
    return model, idx2label, device


# =========================
# 2) 传统方法粗定位车牌 ROI
# =========================
def find_plate_roi(frame_bgr):
    """
    传统方法粗定位车牌：找长条矩形区域
    返回 (x,y,w,h) 或 None
    """
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 80, 200)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 5))
    morph = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=1)

    cnts, _ = cv2.findContours(morph, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best = None
    best_score = -1
    H, W = gray.shape[:2]

    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        area = w * h
        if area < 0.002 * W * H:
            continue

        ar = w / (h + 1e-6)
        if ar < 2.5 or ar > 10.0:
            continue

        fill = cv2.contourArea(c) / (area + 1e-6)
        if fill < 0.25:
            continue

        score = area * fill
        if score > best_score:
            best_score = score
            best = (x, y, w, h)

    return best


# =========================
# 3) 字符分割 + 最后一位合并
# =========================
def merge_last_if_split(boxes, gap_thr=6, width_thr=18):
    """最后一位被切成两块时尝试合并；boxes 已按 x 排序"""
    if len(boxes) < 2:
        return boxes
    x1, y1, w1, h1 = boxes[-2]
    x2, y2, w2, h2 = boxes[-1]
    gap = x2 - (x1 + w1)

    if gap <= gap_thr and (w1 <= width_thr or w2 <= width_thr) and abs(h1 - h2) <= 0.15 * max(h1, h2):
        nx = x1
        ny = min(y1, y2)
        nw = (x2 + w2) - x1
        nh = max(y1 + h1, y2 + h2) - ny
        return boxes[:-2] + [(nx, ny, nw, nh)]
    return boxes


def segment_characters(plate_bgr):
    """
    输入：plate_bgr
    输出：chars(灰度小图 list), th(二值图), boxes(字符框，plate 内坐标)
    """
    gray = cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)

    th = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31, 10
    )

    H, W = th.shape[:2]

    border = max(2, int(0.03 * H))
    th[:border, :] = 0
    th[-border:, :] = 0
    th[:, :border] = 0
    th[:, -border:] = 0

    th = cv2.morphologyEx(
        th, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
        iterations=1
    )
    th = cv2.morphologyEx(
        th, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)),
        iterations=1
    )

    cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes = []
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        area = w * h

        if area < 0.0015 * W * H:
            continue
        if h < 0.45 * H or h > 0.98 * H:
            continue

        ar = w / (h + 1e-6)
        if ar < 0.05 or ar > 1.2:
            continue

        boxes.append((x, y, w, h))

    boxes.sort(key=lambda b: b[0])

    pad_x = max(2, int(0.08 * H))
    pad_y = max(1, int(0.08 * H))

    expanded = []
    for (x, y, w, h) in boxes:
        x0 = max(0, x - pad_x)
        y0 = max(0, y - pad_y)
        x1 = min(W, x + w + pad_x)
        y1 = min(H, y + h + pad_y)
        expanded.append((x0, y0, x1 - x0, y1 - y0))

    boxes = expanded
    boxes = merge_last_if_split(boxes, gap_thr=8, width_thr=22)
    boxes.sort(key=lambda b: b[0])

    chars = [gray[y:y + h, x:x + w] for (x, y, w, h) in boxes]
    return chars, th, boxes


# =========================
# 4) 单字符识别（归一化到 96x96 白底黑字）
# =========================
def predict_one_char(model, idx2label, device, ch_gray):
    """
    单字符 -> 96x96 白底黑字 -> TinyCNN
    """
    g = cv2.GaussianBlur(ch_gray, (3, 3), 0)
    _, th1 = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, th2 = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # 选“白字黑底”（前景更少的那个）
    th = th1 if cv2.countNonZero(th1) < cv2.countNonZero(th2) else th2

    ys, xs = np.where(th > 0)
    if len(xs) < 20 or len(ys) < 20:
        return "?"

    x0, x1 = xs.min(), xs.max()
    y0, y1 = ys.min(), ys.max()
    th = th[y0:y1 + 1, x0:x1 + 1]

    h, w = th.shape
    scale = 80.0 / max(h, w)
    nh, nw = max(1, int(h * scale)), max(1, int(w * scale))
    th = cv2.resize(th, (nw, nh), interpolation=cv2.INTER_AREA)

    canvas = np.zeros((96, 96), dtype=np.uint8)
    yy = (96 - nh) // 2
    xx = (96 - nw) // 2
    canvas[yy:yy + nh, xx:xx + nw] = th
    canvas = 255 - canvas  # 变成白底黑字

    x = char_tfm(canvas).unsqueeze(0).to(device)
    with torch.no_grad():
        out = model(x)
        pred = int(out.argmax(1).item())
    return idx2label[pred]


# =========================
# 5) 整串识别（返回：text, th, char_boxes）
# =========================
def recognize_plate_string(model, idx2label, device, plate_bgr):
    """
    返回：pred_str, th(二值), boxes(字符框，plate内坐标)
    """
    chars, th, boxes = segment_characters(plate_bgr)
    if len(chars) == 0:
        return "", th, boxes

    pred_str = ""
    for ch in chars:
        pred_str += predict_one_char(model, idx2label, device, ch)
    return pred_str, th, boxes


# =========================
# 6) 提供一个“整帧识别”接口（给 app.py 用）
#    含：车牌框 EMA 平滑、整串投票去抖、字符框返回
# =========================
class PlateRecognizer:
    """
    用法：
      pr = PlateRecognizer(model, idx2label, device)
      res = pr.process_frame(frame_bgr)
      res: dict {text, text_raw, plate_box, plate_box_smooth, plate_crop_box, char_boxes, th}
    """
    def __init__(self, model, idx2label, device,
                 ema_alpha=0.7, hist_len=10,
                 valid_lens=(6, 7),
                 crop_pad_ratio=0.10):
        self.model = model
        self.idx2label = idx2label
        self.device = device

        self.ema_alpha = float(ema_alpha)
        self.hist = deque(maxlen=int(hist_len))
        self.valid_lens = set(valid_lens)
        self.crop_pad_ratio = float(crop_pad_ratio)

        self._smooth_box = None  # [x,y,w,h] on original frame

    def reset(self):
        self.hist.clear()
        self._smooth_box = None

    def _ema_box(self, box):
        x, y, w, h = box
        a = self.ema_alpha
        if self._smooth_box is None:
            self._smooth_box = [x, y, w, h]
        else:
            self._smooth_box[0] = int(a * self._smooth_box[0] + (1 - a) * x)
            self._smooth_box[1] = int(a * self._smooth_box[1] + (1 - a) * y)
            self._smooth_box[2] = int(a * self._smooth_box[2] + (1 - a) * w)
            self._smooth_box[3] = int(a * self._smooth_box[3] + (1 - a) * h)
        return tuple(self._smooth_box)

    def _vote(self, text_raw):
        if text_raw and (len(text_raw) in self.valid_lens):
            self.hist.append(text_raw)
            return Counter(self.hist).most_common(1)[0][0]
        return text_raw

    def process_frame(self, frame_bgr):
        """
        输入：frame_bgr
        输出：dict
        """
        box = find_plate_roi(frame_bgr)

        text_raw = ""
        text = ""
        th = None
        char_boxes = []
        plate_crop_box = None  # (x0,y0,x1,y1) on original frame
        box_smooth = None

        if box is not None:
            box_smooth = self._ema_box(box)
            x, y, w, h = box_smooth

            pad = int(self.crop_pad_ratio * h)
            x0 = max(0, x - pad)
            y0 = max(0, y - pad)
            x1 = min(frame_bgr.shape[1], x + w + pad)
            y1 = min(frame_bgr.shape[0], y + h + pad)
            plate_crop_box = (x0, y0, x1, y1)

            plate = frame_bgr[y0:y1, x0:x1]
            text_raw, th, char_boxes = recognize_plate_string(
                self.model, self.idx2label, self.device, plate
            )

        text = self._vote(text_raw)

        return {
            "text": text,
            "text_raw": text_raw,
            "plate_box": box,                 # (x,y,w,h) 原始
            "plate_box_smooth": box_smooth,   # EMA后
            "plate_crop_box": plate_crop_box, # (x0,y0,x1,y1) 画框用
            "char_boxes": char_boxes,         # plate内部坐标
            "th": th,
        }
