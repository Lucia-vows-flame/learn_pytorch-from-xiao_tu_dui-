import torch.nn as nn
import torch.nn.functional as F

class Model(nn.Module):  # 定义一个名为Model的类，继承自nn.Module，这是PyTorch中所有神经网络模块的基类
        def __init__(self):
                super().__init__()  # 调用父类的构造函数，确保父类的初始化逻辑也被执行

        def forward(self, x):  # 定义前向传播函数，x是输入数据
                y = x + 1
                return y

# 创建神经网络
model = Model()
x = torch.tensor(1.0)  # 创建一个张量
y = model(x)  # 使用模型进行前向传播
print(y)  # 输出结果