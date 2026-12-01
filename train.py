import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from model import MultiScaleCNN
from utils import get_dataloader, plot_loss_acc

def main():
    # 设备，没有GPU就自动用CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("使用设备：", device)

    train_loader, test_loader = get_dataloader(batch_size=64)
    model = MultiScaleCNN(num_classes=10).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    epoch_num = 8

    train_loss_record = []
    test_acc_record = []

    for epoch in range(epoch_num):
        # 训练阶段
        model.train()
        running_loss = 0.0
        for images, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epoch_num} Train"):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)

        epoch_loss = running_loss / len(train_loader.dataset)
        train_loss_record.append(epoch_loss)

        # 测试阶段
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in tqdm(test_loader, desc=f"Epoch {epoch+1}/{epoch_num} Test"):
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, pred = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (pred == labels).sum().item()
        acc = correct / total
        test_acc_record.append(acc)
        print(f"Epoch[{epoch+1}] loss:{epoch_loss:.4f}, test_acc:{acc:.4f}")

    # 画损失&精度图
    plot_loss_acc(train_loss_record, test_acc_record)
    # 保存训练好的模型权重
    torch.save(model.state_dict(), "model_weight.pth")
    print("训练结束！图片已保存 result_plot.png，权重 model_weight.pth")

if __name__ == "__main__":
    main()