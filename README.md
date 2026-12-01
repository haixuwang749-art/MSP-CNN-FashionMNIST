# MSP-CNN 多尺度并行卷积神经网络（Fashion-MNIST服饰图像分类）
深圳大学研究生深度学习课程期末项目

## 项目介绍
针对Fashion-MNIST服饰图像类间差异细微、类内变化大的问题，设计多尺度并行卷积神经网络MSP-CNN。网络采用3×3、5×5双分支并行卷积提取不同感受野特征，引入BatchNorm、两级Dropout抑制过拟合，基于PyTorch实现图像分类任务。

## 运行环境
Python >= 3.9
PyTorch
torchvision
numpy
matplotlib

安装依赖命令：
```bash
pip install torch torchvision numpy matplotlib

├── train.py        # 训练、测试主代码
├── model.py        # MSP-CNN网络结构定义
├── utils.py        # 绘图、指标计算（混淆矩阵、F1等）
├── evaluate.py     # 模型评估代码
├── show_data.py    # 数据集可视化
├── test.py         # 单独测试脚本
├── README.md       # 项目说明文档

git clone https://github.com/haixuwang749-art/MSP-CNN-FashionMNIST.git
cd MSP-CNN-FashionMNIST
python train.py