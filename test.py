import torch
from torchvision import datasets, transforms
from model import MultiScaleCNN
from utils import class_names

def single_test():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    test_set = datasets.FashionMNIST(root="./data", train=False, download=True, transform=transform)
    model = MultiScaleCNN().to(device)
    model.load_state_dict(torch.load("model_weight.pth", map_location=device))
    model.eval()

    # 取第0张图片做测试
    img, label = test_set[0]
    with torch.no_grad():
        out = model(img.unsqueeze(0).to(device))
        _, pred_idx = torch.max(out, 1)
    print(f"真实标签：{class_names[label]}")
    print(f"模型预测：{class_names[pred_idx.item()]}")

if __name__ == "__main__":
    single_test()