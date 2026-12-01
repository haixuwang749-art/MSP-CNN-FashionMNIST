import torch
import torchvision
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from model import MultiScaleCNN

# 设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 和训练时保持一模一样的预处理
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

# 加载测试集
test_dataset = datasets.FashionMNIST(
    root="./data",
    train=False,
    download=False,
    transform=transform
)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

class_names = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
]

# 加载模型 + 权重
model = MultiScaleCNN().to(device)
model.load_state_dict(torch.load("model_weight.pth", map_location=device))
model.eval()

confusion_matrix = np.zeros((10, 10), dtype=int)

with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        preds = torch.argmax(outputs, dim=1)
        for t, p in zip(labels.view(-1), preds.view(-1)):
            confusion_matrix[t.item(), p.item()] += 1

# 打印混淆矩阵
print("混淆矩阵：")
print(confusion_matrix)

# 计算每一类精确率、召回率、F1
precision = np.zeros(10)
recall = np.zeros(10)
f1 = np.zeros(10)
for i in range(10):
    tp = confusion_matrix[i, i]
    fp = np.sum(confusion_matrix[:, i]) - tp
    fn = np.sum(confusion_matrix[i, :]) - tp
    precision[i] = tp/(tp+fp) if (tp+fp)!=0 else 0
    recall[i] = tp/(tp+fn) if (tp+fn)!=0 else 0
    f1[i] = 2*precision[i]*recall[i]/(precision[i]+recall[i]) if (precision[i]+recall[i])!=0 else 0

print("\n类别\tPrecision\tRecall\t\tF1")
for i in range(10):
    print(f"{class_names[i]:12s}\t{precision[i]:.4f}\t\t{recall[i]:.4f}\t\t{f1[i]:.4f}")

# 画归一化混淆矩阵热力图
cm_norm = confusion_matrix.astype('float') / confusion_matrix.sum(axis=1, keepdims=True)
plt.figure(figsize=(9,7))
sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues",
            xticklabels=class_names, yticklabels=class_names)
plt.xlabel("预测标签")
plt.ylabel("真实标签")
plt.title("MultiScaleCNN 在Fashion-MNIST测试集上的混淆矩阵")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=300)
plt.show()