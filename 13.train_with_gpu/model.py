import torchvision
from torch.utils.data import DataLoader
import torch.nn as nn
import torch

# 准备数据集
train_data = torchvision.datasets.CIFAR10(root="../dataset5", train=True, transform=torchvision.transforms.ToTensor(), download=True)
test_data = torchvision.datasets.CIFAR10(root="../dataset5", train=False, transform=torchvision.transforms.ToTensor(), download=True)

# 获取数据集的长度
train_data_size = len(train_data)
test_data_size = len(test_data)
print("训练数据集的长度：{}".format(train_data_size))
print("测试数据集的长度：{}".format(test_data_size))

# 利用 DataLoader 加载数据集
train_loader = DataLoader(dataset=train_data, batch_size=64)
test_loader = DataLoader(dataset=test_data, batch_size=64)

# 搭建神经网络
class cnn(nn.Module):
        def __init__(self):
                super(cnn, self).__init__()
                self.model = nn.Sequential(
                        nn.Conv2d(3, 32, 5, 1, 2),
                        nn.MaxPool2d(2),
                        nn.Conv2d(32, 32, 5, 1, 2),
                        nn.MaxPool2d(2),
                        nn.Conv2d(32, 64, 5, 1, 2),
                        nn.MaxPool2d(2),
                        nn.Flatten(),
                        nn.Linear(64*4*4, 64),
                        nn.Linear(64, 10)
                )

        def forward(self, x):
                x = self.model(x)
                return x
        
# 测试网络正确性
if __name__ == '__main__':
        model = cnn()
        input = torch.randn((64, 3, 32, 32))
        output = model(input)
        print(output.shape)