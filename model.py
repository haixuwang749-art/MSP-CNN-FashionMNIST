import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiScaleCNN(nn.Module):
    """
    原创多尺度CNN，用于Fashion-MNIST时尚物品分类
    创新点：并行3×3、5×5卷积分支，融合不同感受野特征，区别于基础单卷积CNN
    """
    def __init__(self, num_classes=10):
        super(MultiScaleCNN, self).__init__()
        # 分支1：小感受野 3*3卷积
        self.branch1 = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        # 分支2：大感受野 5*5卷积
        self.branch2 = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=16, kernel_size=5, padding=2),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )

        # 融合后的第二层卷积
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Dropout(0.25)
        )

        # 全连接分类头
        self.fc = nn.Sequential(
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        b1 = self.branch1(x)
        b2 = self.branch2(x)
        # 在通道维度拼接两个分支特征
        fusion = torch.cat([b1, b2], dim=1)
        out = self.conv2(fusion)
        out = out.view(out.size(0), -1)
        out = self.fc(out)
        return out


if __name__ == "__main__":
    # 简单测试模型能不能跑通
    model = MultiScaleCNN()
    test_input = torch.randn(2, 1, 28, 28)
    res = model(test_input)
    print("模型输出shape：", res.shape)