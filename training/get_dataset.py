# (2)利用自制的数据制作数据集dataset，并能用 DataLoader批量取数据。
from pathlib import Path
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

DATASET_DIR = Path(r"E:\大学\大三上\机器学习\实验\ex2\A-F")
label_map = {'A':0,'B':1,'C':2,'D':3,'E':4,'F':5}
# 自定义 Dataset
class Letters_Dataset(Dataset):
    def __init__(self, root: Path, transform=None):
        self.root = Path(root)
        self.paths = []
        for letter in label_map.keys():
            folder= self.root / letter
            if folder.exists():
                for img_path in folder.iterdir():
                    self.paths.append(img_path)
        if len(self.paths) == 0:
            raise RuntimeError(f"未在 {self.root} 找到任何图片")
        self.paths.sort()
        if transform is None:
            self.transform = transforms.ToTensor()
        else:
            self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img_path = self.paths[idx]
        letter = img_path.parent.name.upper()
        label = label_map.get(letter)# 获取标签（数字）
        img = Image.open(img_path).convert("L")
        tensor = self.transform(img)
        return tensor, label

# 实例化数据集
ds = Letters_Dataset(DATASET_DIR)

# dataloader
dataloader=DataLoader(ds,batch_size=3,shuffle=True,num_workers=0,drop_last=False)
for batch_datas, batch_labels in dataloader:
    print(batch_datas.size())
    print(batch_labels)
    break# 仅显示一batch的数据

