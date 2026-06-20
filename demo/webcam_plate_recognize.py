import cv2
import json
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms
from collections import deque, Counter
import os, time

# ========= 你的模型（和训练脚本一致）=========
class TinyCNN(nn.Module):
    def __init__(self, n=16):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1,32,3,padding=1),  nn.BatchNorm2d(32),  nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32,64,3,padding=1), nn.BatchNorm2d(64),  nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64,128,3,padding=1),nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(128,256,3,padding=1),nn.BatchNorm2d(256),nn.ReLU(),
        )
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc  = nn.Linear(256, n)

    def forward(self,x):
        x = self.features(x)
        x = self.gap(x).flatten(1)
        return self.fc(x)

# ========= 配置 =========
MODEL_PATH = r"E:\大学\3_1\机器学习\output.pth"
IDX2LABEL_PATH = r"E:\大学\3_1\机器学习\idx2label.json"
CAM_ID = 0  # 默认摄像头
SAVE_CHARS_DIR = "debug_chars"
os.makedirs(SAVE_CHARS_DIR, exist_ok=True)
DEBUG_VIEW = True   # 是否实时显示拼接后的字符输入
DEBUG_SAVE = True   # 是否保存每个字符输入图片
DEBUG_DIR  = "debug_inputs"
os.makedirs(DEBUG_DIR, exist_ok=True)

# 预处理：保持与你训练时一致（你训练里是灰度+Normalize；这里用OpenCV先灰度，然后ToTensor+Normalize）
char_tfm = transforms.Compose([
    transforms.ToTensor(),                 # HWC[0..255] -> CHW[0..1]
    transforms.Normalize([0.5],[0.5]),
])

def load_model():
    with open(IDX2LABEL_PATH, "r", encoding="utf-8") as f:
        idx2label = {int(k): v for k, v in json.load(f).items()}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TinyCNN(n=len(idx2label)).to(device)
    sd = torch.load(MODEL_PATH, map_location=device)
    model.load_state_dict(sd)
    model.eval()
    return model, idx2label, device

def find_plate_roi(frame_bgr):
    """
    传统方法粗定位车牌：找“长条矩形”区域
    返回: (x,y,w,h) 或 None
    """
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5,5), 0)
    edges = cv2.Canny(blur, 80, 200)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 5))
    morph = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=1)

    cnts, _ = cv2.findContours(morph, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best = None
    best_score = -1
    H, W = gray.shape[:2]

    for c in cnts:
        x,y,w,h = cv2.boundingRect(c)
        area = w*h
        if area < 0.002 * W * H:
            continue

        ar = w / (h + 1e-6)  # aspect ratio
        # 车牌一般比较“长”：你这类牌面大概 3~8 都可能
        if ar < 2.5 or ar > 10.0:
            continue

        # 轮廓面积占外接矩形面积比例（矩形度）
        fill = cv2.contourArea(c) / (area + 1e-6)
        if fill < 0.25:
            continue

        score = area * fill  # 简单打分
        if score > best_score:
            best_score = score
            best = (x,y,w,h)

    return best

def merge_last_if_split(boxes, gap_thr=6, width_thr=18):
    # boxes: [(x,y,w,h)] 已按x排序
    if len(boxes) < 2:
        return boxes
    x1,y1,w1,h1 = boxes[-2]
    x2,y2,w2,h2 = boxes[-1]
    gap = x2 - (x1 + w1)
    # 条件：间隔很小 + 两个都偏窄 + 高度差不大
    if gap <= gap_thr and (w1 <= width_thr or w2 <= width_thr) and abs(h1 - h2) <= 0.15 * max(h1, h2):
        nx = x1
        ny = min(y1, y2)
        nw = (x2 + w2) - x1
        nh = max(y1 + h1, y2 + h2) - ny
        return boxes[:-2] + [(nx, ny, nw, nh)]
    return boxes

def segment_characters(plate_bgr):
    gray = cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3,3), 0)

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
        cv2.getStructuringElement(cv2.MORPH_RECT, (3,3)),
        iterations=1
    )

    th = cv2.morphologyEx(
        th, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (2,2)),
        iterations=1
    )

    cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes = []
    for c in cnts:
        x,y,w,h = cv2.boundingRect(c)
        area = w*h

        # 面积阈值放宽一点，避免漏掉细的“1”
        if area < 0.0015 * W * H:
            continue

        # 字符高度范围：太矮的不是字符
        if h < 0.45 * H or h > 0.98 * H:
            continue

        # 宽高比：1 很细，所以 ar 下限要低
        ar = w / (h + 1e-6)
        if ar < 0.05 or ar > 1.2:
            continue

        boxes.append((x,y,w,h))

    # 按 x 排序
    boxes.sort(key=lambda b: b[0])

    pad_x = max(2, int(0.08 * H))
    pad_y = max(1, int(0.08 * H))

    expanded = []
    for (x,y,w,h) in boxes:
        x0 = max(0, x - pad_x)
        y0 = max(0, y - pad_y)
        x1 = min(W, x + w + pad_x)
        y1 = min(H, y + h + pad_y)
        expanded.append((x0, y0, x1-x0, y1-y0))

    boxes = expanded
    boxes = merge_last_if_split(boxes, gap_thr=8, width_thr=22)
    boxes.sort(key=lambda b: b[0])
    chars = [gray[y:y+h, x:x+w] for (x,y,w,h) in boxes]
    return chars, th, boxes

def predict_one_char(model, idx2label, device, ch_gray, pos=0, tag=None):
    global _debug_canvases

    # 先二值化（让字符和背景彻底分开）
    g = cv2.GaussianBlur(ch_gray, (3,3), 0)
    _, th1 = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, th2 = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # 自动选方向：目标是【白字黑底】
    th = th1 if cv2.countNonZero(th1) < cv2.countNonZero(th2) else th2

    # 裁掉多余背景，只保留字符
    ys, xs = np.where(th > 0)
    if len(xs) < 20 or len(ys) < 20:
        return "?"

    x0, x1 = xs.min(), xs.max()
    y0, y1 = ys.min(), ys.max()
    th = th[y0:y1+1, x0:x1+1]

    # 等比例缩放 + padding 到 96×96，字符居中
    h, w = th.shape
    scale = 80.0 / max(h, w)
    nh, nw = int(h * scale), int(w * scale)
    th = cv2.resize(th, (nw, nh), interpolation=cv2.INTER_AREA)

    canvas = np.zeros((96, 96), dtype=np.uint8)
    y = (96 - nh) // 2
    x = (96 - nw) // 2
    canvas[y:y+nh, x:x+nw] = th
    canvas = 255 - canvas

    # ====== NEW: 记录/保存每个位置的 canvas ======
    if DEBUG_SAVE and tag is not None:
        cv2.imwrite(os.path.join(DEBUG_DIR, f"{tag}_pos{pos}.png"), canvas)

    # 送进模型
    x = char_tfm(canvas).unsqueeze(0).to(device)
    with torch.no_grad():
        out = model(x)
        pred = int(out.argmax(1).item())

    return idx2label[pred]

def recognize_plate_string(model, idx2label, device, plate_bgr):
    chars, th, boxes = segment_characters(plate_bgr)
    if len(chars) == 0:
        return "", [], th, boxes

    tag = str(int(time.time() * 1000))  # 每帧一个tag，保存时用
    pred_str = ""
    for i, ch in enumerate(chars):
        pred_str += predict_one_char(model, idx2label, device, ch, pos=i, tag=tag)

    return pred_str, chars, th, boxes

def main():
    model, idx2label, device = load_model()

    cap = cv2.VideoCapture(CAM_ID)
    if not cap.isOpened():
        print("摄像头打开失败")
        return

    print("按 q 退出")

    # ====== 用于稳定的状态 ======
    alpha = 0.7               # 车牌框平滑系数(0~1)，越大越稳
    smooth_box = None         # [x,y,w,h]
    hist = deque(maxlen=10)   # 最近10帧投票

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        box = find_plate_roi(frame)

        text = ""
        th = None
        char_boxes = []

        if box is not None:
            x, y, w, h = box

            # ====== 1) 车牌框平滑（减少ROI抖动）======
            if smooth_box is None:
                smooth_box = [x, y, w, h]
            else:
                smooth_box[0] = int(alpha * smooth_box[0] + (1 - alpha) * x)
                smooth_box[1] = int(alpha * smooth_box[1] + (1 - alpha) * y)
                smooth_box[2] = int(alpha * smooth_box[2] + (1 - alpha) * w)
                smooth_box[3] = int(alpha * smooth_box[3] + (1 - alpha) * h)

            x, y, w, h = smooth_box

            # ====== 2) 裁剪车牌时留边（避免切掉字符）======
            pad = int(0.10 * h)
            x0 = max(0, x - pad); y0 = max(0, y - pad)
            x1 = min(frame.shape[1], x + w + pad); y1 = min(frame.shape[0], y + h + pad)
            plate = frame[y0:y1, x0:x1]

            # ====== 3) 识别 ======
            text, chars, th, char_boxes = recognize_plate_string(model, idx2label, device, plate)
           
            # ====== 4) 画车牌框 ======
            cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 255, 0), 2)

            # ====== 5) 画字符框（注意加上裁剪偏移）======
            for (cx, cy, cw, ch) in char_boxes:
                cv2.rectangle(frame, (x0 + cx, y0 + cy), (x0 + cx + cw, y0 + cy + ch), (255, 0, 0), 1)

        # ====== 6) 输出稳定：投票去抖 ======
        # 你是7位车牌的话就用 len(text)==7 做过滤
        if text and len(text) in (6,7):
            hist.append(text)
            text_stable = Counter(hist).most_common(1)[0][0]
        else:
            text_stable = text

        # ====== 7) 显示文字（永远不画到屏幕外）======
        if text_stable:
            ty = 30  # 固定画在顶部更稳，也可以 max(30, y0-10)
            cv2.putText(frame, text_stable, (30, ty),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

        cv2.imshow("plate_recognition", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
