# FashionMNISTClassity
## 一、项目简介
这是一个基于Pytorch的服装分类模型，使用全连接神经网络，对Fashion-MNIST进行分类。
## 二、数据集
* FashionMNIST
* 结构:
  ·60000张带标签的训练集，10000张带标签的测试集。
  ·共10个类别(0-9)，每类1000张测试样本。
* 图片格式:28*28的灰度图。
## 三、目标
对数据集进行分类，在测试集上准确率达到92%以上。
## 四、处理流程
### 1.数据加载与增强:
* 对原始数据进行归一化(/255)
* `augment_image()`进行离线数据增强，随机水平翻转、旋转、平移。
* 手动进行空间特征变换：2*2、4*4、7*7平均池化特征，行列均值和最大值，对角线均值，四象限均值，中心和边缘均值。
* 拼接后一起`ToTensor`并缓存进GPU。
### 2.模型:
整体结构:
```python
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
```
残差模块ResidualBlock()结构：
```python
nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
```
### 3.训练策略
* AdamW优化器+OneCycleLR，采用先升后降的动态学习率。
* 交叉熵损失(label_smoothing=0.1)
## 五、评估指标
* 每轮的损失loss
* 整体准确率acc
## 六、结果
模型在45epoch左右收敛，准确率稳定在92%以上。
```
Epoch  45/50  Loss=592.0649  Acc=92.20%  Best=92.23%  LR=0.000062
Epoch  46/50  Loss=591.7520  Acc=92.16%  Best=92.23%  LR=0.000041
Epoch  47/50  Loss=591.5360  Acc=92.34%  Best=92.34%  LR=0.000024
Epoch  48/50  Loss=591.3984  Acc=92.21%  Best=92.34%  LR=0.000012
Epoch  49/50  Loss=591.3588  Acc=92.28%  Best=92.34%  LR=0.000004
Epoch  50/50  Loss=591.3420  Acc=92.30%  Best=92.34%  LR=0.000002

最终最佳准确率: 92.34%
```
## 七、核心结论
* 1.手工空间特征变换弥补了MLP没有卷积、无法感知局部特征的缺陷，从而大幅提高准确率。
* 2.离线数据增强把训练数据量从60000提高到300000，模型学习到更多翻转、旋转后的样本，泛化能力明显提升。
* 3.瓶颈:T恤/套衫/外套/衬衫特征极其相似，重复概率大，模型很难区分。
