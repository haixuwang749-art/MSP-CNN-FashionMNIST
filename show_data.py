import torchvision
from torchvision import datasets
import matplotlib.pyplot as plt

# 加载数据集，直接读取本地已经下载好的数据
dataset = datasets.FashionMNIST(
    root="./data",
    train=False,
    download=False,
    transform=None
)

# 类别名称
class_names = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
]

# 展示前10张图片
plt.figure(figsize=(10, 5))
for i in range(10):
    img, label = dataset[i]
    plt.subplot(2, 5, i+1)
    plt.imshow(img, cmap="gray")
    plt.title(class_names[label])
    plt.axis("off")

plt.tight_layout()
plt.show()