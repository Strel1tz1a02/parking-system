import os, random, glob
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

OUT_DIR = "synth_pil_16"
FONT_DIR = r"E:\大学\3_1\机器学习\fonts"          # 你也可以不建fonts，直接用系统字体
IMG_SIZE = 96
N_PER_CLASS = 3000
CHARS = list("0123456789ABCDEF")

random.seed(42)

def list_fonts():
    # 优先用你项目的 fonts/，没有就用系统字体目录
    fonts = glob.glob(os.path.join(FONT_DIR, "*.ttf")) + glob.glob(os.path.join(FONT_DIR, "*.otf"))
    if not fonts:
        fonts = glob.glob(r"C:\Windows\Fonts\*.ttf") + glob.glob(r"C:\Windows\Fonts\*.otf")
    if not fonts:
        raise RuntimeError("找不到字体文件：请放一些 .ttf 到 fonts/ 或确认 C:\\Windows\\Fonts 存在")
    return fonts

def render_char_pil(ch, font_path):
    # 白底画布
    img = Image.new("L", (IMG_SIZE * 2, IMG_SIZE * 2), 255)
    draw = ImageDraw.Draw(img)

    # 字号/粗细：PIL 没 thickness，靠字号+后处理模拟
    font_size = random.randint(64, 86)
    font = ImageFont.truetype(font_path, font_size)

    # 先画到大画布中心附近
    x = IMG_SIZE + random.randint(-18, 18)
    y = IMG_SIZE + random.randint(-18, 18)
    draw.text((x, y), ch, font=font, fill=0, anchor="mm")  # anchor="mm" 让它居中

    # 转 numpy
    big = np.array(img, dtype=np.uint8)

    # 轻微旋转
    if random.random() < 0.7:
        ang = random.uniform(-8, 8)
        M = cv2.getRotationMatrix2D((IMG_SIZE, IMG_SIZE), ang, random.uniform(0.92, 1.08))
        big = cv2.warpAffine(big, M, (IMG_SIZE * 2, IMG_SIZE * 2), borderValue=255)

    # 轻微透视
    if random.random() < 0.5:
        h, w = big.shape
        d = random.uniform(0.0, 0.10) * IMG_SIZE
        src = np.float32([[IMG_SIZE*0.7, IMG_SIZE*0.7],
                          [IMG_SIZE*1.3, IMG_SIZE*0.7],
                          [IMG_SIZE*0.7, IMG_SIZE*1.3],
                          [IMG_SIZE*1.3, IMG_SIZE*1.3]])
        dst = np.float32([[IMG_SIZE*0.7 + random.uniform(-d, d), IMG_SIZE*0.7 + random.uniform(-d, d)],
                          [IMG_SIZE*1.3 + random.uniform(-d, d), IMG_SIZE*0.7 + random.uniform(-d, d)],
                          [IMG_SIZE*0.7 + random.uniform(-d, d), IMG_SIZE*1.3 + random.uniform(-d, d)],
                          [IMG_SIZE*1.3 + random.uniform(-d, d), IMG_SIZE*1.3 + random.uniform(-d, d)]])
        P = cv2.getPerspectiveTransform(src, dst)
        big = cv2.warpPerspective(big, P, (w, h), borderValue=255)

    # 模糊/亮度对比
    if random.random() < 0.4:
        big = cv2.GaussianBlur(big, (3, 3), random.uniform(0.1, 1.2))
    if random.random() < 0.6:
        alpha = random.uniform(0.9, 1.3)
        beta = random.uniform(-10, 10)
        big = cv2.convertScaleAbs(big, alpha=alpha, beta=beta)

    # 用 Otsu 找 bbox（只用于裁剪）
    g = cv2.GaussianBlur(big, (3, 3), 0)
    _, th = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ys, xs = np.where(th > 0)
    if len(xs) < 10 or len(ys) < 10:
        return np.full((IMG_SIZE, IMG_SIZE), 255, np.uint8)

    x0, x1 = xs.min(), xs.max()
    y0, y1 = ys.min(), ys.max()

    pad = random.randint(2, 6)  # 保衬线/细横画
    x0 = max(0, x0 - pad); x1 = min(th.shape[1]-1, x1 + pad)
    y0 = max(0, y0 - pad); y1 = min(th.shape[0]-1, y1 + pad)

    crop = big[y0:y1+1, x0:x1+1]

    # 缩放到 80 内 + 居中到 96×96 白底
    H, W = crop.shape
    scale = 80.0 / max(H, W)
    nh, nw = max(1, int(H*scale)), max(1, int(W*scale))
    crop = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)

    out = np.full((IMG_SIZE, IMG_SIZE), 255, np.uint8)
    yy = (IMG_SIZE - nh)//2 + random.randint(-2, 2)
    xx = (IMG_SIZE - nw)//2 + random.randint(-2, 2)
    yy = max(0, min(IMG_SIZE-nh, yy))
    xx = max(0, min(IMG_SIZE-nw, xx))
    out[yy:yy+nh, xx:xx+nw] = crop
    return out

def main():
    fonts = list_fonts()
    os.makedirs(OUT_DIR, exist_ok=True)
    for ch in CHARS:
        os.makedirs(os.path.join(OUT_DIR, ch), exist_ok=True)

    for ch in CHARS:
        n = N_PER_CLASS
        if ch in ["E", "B", "D", "A", "1"]:
            n = int(N_PER_CLASS * 1.5)

        for i in range(n):
            fp = random.choice(fonts)
            img = render_char_pil(ch, fp)
            cv2.imwrite(os.path.join(OUT_DIR, ch, f"{ch}_{i:05d}.png"), img)

        print(f"[OK] {ch}: {n}")

    print("Done:", OUT_DIR)

if __name__ == "__main__":
    main()
