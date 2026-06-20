# -*- coding: utf-8 -*-
# train_af_letters_min_clean.py
import os, json, random
import torch, torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset

# ======= 设置参数 =========
DATA_DIR = r"E:\大学\3_1\机器学习\synth_pil_16"  # A-F 六个子文件夹，各放60张
EPOCHS   = 20
BATCH    = 64
LR       = 1e-3
SEED     = 42
OUT_PATH = "output.pth"
TRAIN_RATIO = 0.8  # 训练集比例，其余为测试集
WEIGHT_DECAY = 1e-4

# ========= 模型 =========
class TinyCNN(nn.Module):
    def __init__(self, n=16):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1,32,3,padding=1),  nn.BatchNorm2d(32),  nn.ReLU(), nn.MaxPool2d(2),  # 96→48
            nn.Conv2d(32,64,3,padding=1), nn.BatchNorm2d(64),  nn.ReLU(), nn.MaxPool2d(2),  # 48→24
            nn.Conv2d(64,128,3,padding=1),nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),  # 24→12
            nn.Conv2d(128,256,3,padding=1),nn.BatchNorm2d(256),nn.ReLU(),
        )
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc  = nn.Linear(256, n)
    def forward(self,x):
        x = self.features(x)
        x = self.gap(x).flatten(1)
        return self.fc(x)

def split_by_class_indices(dataset, train_ratio=0.8, seed=42):#返回两个含随机排列的索引列表，索引dataset中样本
    random.seed(seed)
    per_class = {}
    for i, (_, c) in enumerate(dataset.samples):
        per_class.setdefault(c, []).append(i) #  按类别索引存储 , setdefault方法用于确保字典中存在键c，如果不存在则创建一个空列表作为值         然后将当前索引i追加到该类别对应的列表中
    train_idx, test_idx = [], []
    for _, idxs in per_class.items():
        random.shuffle(idxs)              
        k = int(len(idxs) * train_ratio) #  计算训练集的样本数量, 总量 * 比例
        train_idx += idxs[:k]
        test_idx  += idxs[k:]
    return train_idx, test_idx

def main():
    tfm_train = transforms.Compose([
    transforms.Grayscale(1),
    transforms.Resize((96, 96)),
    transforms.RandomRotation(5),
    transforms.RandomAffine(degrees=0, translate=(0.04,0.04), scale=(0.92,1.08), shear=3),
    transforms.RandomPerspective(distortion_scale=0.15, p=0.4),
    transforms.ColorJitter(brightness=0.3, contrast=0.3),
    transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.2)),
    transforms.ToTensor(),
    transforms.Normalize([0.5],[0.5]),
    ])

    tfm_test = transforms.Compose([
        transforms.Grayscale(1),
        transforms.Resize((96, 96)),
        transforms.ToTensor(),
        transforms.Normalize([0.5],[0.5]),
    ])

    # ===== 单一数据集：synth_plate_16 (0-9 + A-F) =====
    # 用无 transform 的数据集做切分索引（只读路径与标签）
    ds_for_split = datasets.ImageFolder(DATA_DIR)
    train_idx, test_idx = split_by_class_indices(ds_for_split, TRAIN_RATIO, seed=SEED)

    # 带各自 transform 的数据集
    ds_train_all = datasets.ImageFolder(DATA_DIR, transform=tfm_train)
    ds_test_all  = datasets.ImageFolder(DATA_DIR, transform=tfm_test)
    train_ds, test_ds = Subset(ds_train_all, train_idx), Subset(ds_test_all, test_idx)

    train_dl = DataLoader(train_ds, batch_size=BATCH, shuffle=True)
    test_dl  = DataLoader(test_ds,  batch_size=BATCH)

    # 类别映射保存
    idx2label = {v: k for k, v in ds_train_all.class_to_idx.items()}
    with open('idx2label.json', 'w', encoding='utf-8') as f:
        json.dump(idx2label, f, ensure_ascii=False, indent=2)
    print("类别映射：", idx2label)
    print(f"训练/测试样本数：{len(train_ds)}/{len(test_ds)}")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("device =", device)
    model = TinyCNN(n=len(idx2label)).to(device)

    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    cel = nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

    # 训练
    for ep in range(1, EPOCHS + 1):
        model.train()
        correct = total = 0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            out = model(x)
            loss = cel(out, y)
            loss.backward()
            opt.step()

            pred = out.argmax(1)
            correct += (pred == y).sum().item()
            total += y.size(0)

        train_acc = correct / total * 100
        print(f'Epoch {ep:02d} Train Acc: {train_acc:.2f}%')
        scheduler.step()

    # 测试
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in test_dl:
            x, y = x.to(device), y.to(device)
            out = model(x)
            pred = out.argmax(1)
            correct += (pred == y).sum().item()
            total += y.size(0)

    acc = correct / total
    print(f'FINAL Test Acc: {acc * 100:.2f}% (N={total})')

    torch.save(model.state_dict(), OUT_PATH)
    print('模型已保存到', OUT_PATH)

if __name__ == '__main__':
    main()
