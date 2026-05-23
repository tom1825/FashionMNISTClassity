import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms
import torchvision.transforms.functional as TF
import numpy as np
import random

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)

# 1. 空间特征变换
class SpatialFeatureTransform:
    def __call__(self, tensor):
        img = tensor.squeeze(0)  # (28, 28)

        # 2x2 平均池化块特征
        patches_2x2 = img.unfold(0, 2, 2).unfold(1, 2, 2)
        patch_mean_2  = patches_2x2.contiguous().view(14, 14, -1).mean(-1).flatten()
        patch_std   = patches_2x2.contiguous().view(14, 14, -1).std(-1).flatten()

        # 4x4 平均池化块特征
        patches_4x4   = img.unfold(0, 4, 4).unfold(1, 4, 4)
        patch_mean_4  = patches_4x4.contiguous().view(7, 7, -1).mean(-1).flatten()
        patch_max_4   = patches_4x4.contiguous().view(7, 7, -1).amax(-1).flatten()

        # 7x7 平均池化块特征
        patches_7x7  = img.unfold(0, 7, 7).unfold(1, 7, 7)
        patch_mean_7 = patches_7x7.contiguous().view(4, 4, -1).mean(-1).flatten()

        # 行列均值最大值
        row_mean = img.mean(dim=1)
        col_mean = img.mean(dim=0)
        row_max  = img.amax(dim=1)
        col_max  = img.amax(dim=0)
        # 上下左右四个半区的均值，捕捉全局不对称性
        top    = img[:14, :].mean()
        bottom = img[14:, :].mean()
        left   = img[:, :14].mean()
        right  = img[:, 14:].mean()
        quadrant = torch.stack([top, bottom, left, right])
        # 中心区域vs边缘区域均值，
        center = img[7:21, 7:21].mean()
        border = (img.sum() - img[7:21, 7:21].sum()) / (784 - 196)
        center_border = torch.stack([center, border])
        # 对角线特征
        diag_main = torch.tensor([img[i, i]    for i in range(28)]).mean()
        diag_anti = torch.tensor([img[i, 27-i] for i in range(28)]).mean()
        diag = torch.stack([diag_main, diag_anti])

        extra = torch.cat([
            patch_mean_2, patch_mean_4, patch_mean_7,
            row_mean, col_mean, row_max, col_max,
            patch_std, patch_max_4,
            quadrant, center_border, diag
        ])
        return torch.cat([tensor.flatten(), extra])


# 2. 数据增强 
def augment_image(img):
    if random.random() > 0.4:
        img = TF.hflip(img)     #水平翻转
    if random.random() > 0.4:
        angle     = random.uniform(-12, 12) #旋转角度
        translate = [random.uniform(-2, 2), random.uniform(-2, 2)]  #平移幅度
        img = TF.affine(img, angle=angle, translate=translate, scale=1.0, shear=0)
    return img

def cache_dataset(dataset, device, aug_times=1):        #缓存
    sft = SpatialFeatureTransform()
    all_images, all_labels = [], []
    loader = DataLoader(dataset, batch_size=1024, shuffle=False, num_workers=0)

    for images, labels in loader:
        # 原始数据
        feats = torch.stack([sft(img) for img in images])
        all_images.append(feats)
        all_labels.append(labels)

        # 增强副本
        for _ in range(aug_times - 1):
            aug_imgs = torch.stack([augment_image(img) for img in images])
            feats_aug = torch.stack([sft(img) for img in aug_imgs])
            all_images.append(feats_aug)
            all_labels.append(labels)

    images_all = torch.cat(all_images).to(device)
    labels_all = torch.cat(all_labels).to(device)
    print(f"  缓存完成：{images_all.shape[0]} 条样本，特征维度 {images_all.shape[1]}")
    return TensorDataset(images_all, labels_all)



#标准化
base_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.2860,), (0.3530,)),
])
train_dataset = datasets.FashionMNIST(root="./data", train=True,  download=True, transform=base_transform)
test_dataset  = datasets.FashionMNIST(root="./data", train=False, download=True, transform=base_transform)

print("缓存训练集（含增强）...")
train_cached = cache_dataset(train_dataset, device, aug_times=5)
print("缓存测试集...")
test_cached  = cache_dataset(test_dataset,  device, aug_times=1)

# 确认输入维度
INPUT_DIM = train_cached[0][0].shape[0]
print(f"输入维度: {INPUT_DIM}")

train_loader = DataLoader(train_cached, batch_size=256, shuffle=True,  num_workers=0)
test_loader  = DataLoader(test_cached,  batch_size=256, shuffle=False, num_workers=0)


# 3. 残差全连接模型
class ResidualBlock(nn.Module):
    def __init__(self, dim, dropout):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
        )
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(x + self.block(x))


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(INPUT_DIM, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),

            ResidualBlock(1024, dropout=0.3),
            ResidualBlock(1024, dropout=0.3),
            ResidualBlock(1024, dropout=0.3),

            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.1),

            nn.Linear(256, 10)
        )

    def forward(self, x):
        return self.net(x)


model     = MLP().to(device)
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)        #损失函数
optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)        #优化器


# 4. 训练
epochs    = 50
#学习率调整器
scheduler = optim.lr_scheduler.OneCycleLR(
    optimizer,
    max_lr=0.002,
    steps_per_epoch=len(train_loader),
    epochs=epochs,
    pct_start=0.1,          # 前10%做上升
    div_factor=10,          # 初始lr = max_lr / 10=0.0001
    final_div_factor=100,   # 最终lr = max_lr / 100
)

best_acc = 0.0

for epoch in range(epochs):
    model.train()
    train_loss = 0.0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss    = criterion(outputs, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()        # OneCycleLR 每个 batch 更新一次
        train_loss += loss.item()

    # 评估
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            predicted = torch.argmax(model(images), dim=1)
            total   += labels.size(0)
            correct += (predicted == labels).sum().item()

    acc      = correct / total * 100
    best_acc = max(best_acc, acc)
    current_lr = optimizer.param_groups[0]["lr"]
    print(f"Epoch {epoch+1:>3}/{epochs}  Loss={train_loss:.4f}  "
          f"Acc={acc:.2f}%  Best={best_acc:.2f}%  LR={current_lr:.6f}")


print(f"\n最终最佳准确率: {best_acc:.2f}%")






































"""
# 5. 混淆矩阵
from sklearn.metrics import confusion_matrix

model.eval()
all_predicted, all_labels = [], []

with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        predicted = torch.argmax(model(images), dim=1)
        all_predicted.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

class_names = ['T恤', '裤子', '套衫', '连衣裙', '外套', '凉鞋', '衬衫', '运动鞋', '包', '靴子']
cm = confusion_matrix(all_labels, all_predicted)

print("\n混淆矩阵：")
print(f"{'':6}", end="")
for name in class_names:
    print(f"{name:6}", end="")
print()
for i, row in enumerate(cm):
    print(f"{class_names[i]:6}", end="")
    for val in row:
        print(f"{val:6}", end="")
    print()
"""