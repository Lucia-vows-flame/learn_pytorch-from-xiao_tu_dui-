import torch
import torch.nn as nn
import torchvision
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torch.nn import Conv2d, MaxPool2d, Linear, Flatten

dataset = torchvision.datasets.CIFAR10(root="../dataset4", train=False, transform=torchvision.transforms.ToTensor(), download=True)

dataloader = DataLoader(dataset, batch_size=64)

class cnn(nn.Module):
        def __init__(self):
                super(cnn, self).__init__()
                # 不使用 Sequential
                # self.conv1 = nn.Conv2d(in_channels=3, out_channels=32, kernel_size=5, padding=2)
                # self.maxpool1 = nn.MaxPool2d(kernel_size=2)
                # self.conv2 = nn.Conv2d(in_channels=32, out_channels=32, kernel_size=5, padding=2)
                # self.maxpool2 = nn.MaxPool2d(kernel_size=2)
                # self.conv3 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=5, padding=2)
                # self.maxpool3 = nn.MaxPool2d(kernel_size=2)
                # self.flatten = nn.Flatten()
                # self.linear1 = nn.Linear(64*4*4, 64)
                # self.linear2 = nn.Linear(64, 10)
                # 使用 Sequential
                self.cnn = nn.Sequential(Conv2d(in_channels=3, out_channels=32, kernel_size=5, padding=2),
                                        MaxPool2d(kernel_size=2),
                                        Conv2d(in_channels=32, out_channels=32, kernel_size=5, padding=2),
                                        MaxPool2d(kernel_size=2),
                                        Conv2d(in_channels=32, out_channels=64, kernel_size=5, padding=2),
                                        MaxPool2d(kernel_size=2),
                                        Flatten(),
                                        Linear(64*4*4, 64),
                                        Linear(64, 10))

        def forward(self, x):
                # 不使用 Sequential
                # x = self.conv1(x)
                # x = self.maxpool1(x)
                # x = self.conv2(x)
                # x = self.maxpool2(x)
                # x = self.conv3(x)
                # x = self.maxpool3(x)
                # x = self.flatten(x)
                # x = self.linear1(x)
                # x = self.linear2(x)
                # 使用 Sequential
                x = self.cnn(x)
                return x
        
cnn = cnn()
print(cnn)
input = torch.ones((64, 3, 32, 32))
output = cnn(input)
print(output.shape)

# tensorboard --logdir=logs
writer = SummaryWriter("logs")
writer.add_graph(cnn, input) # 绘制计算图
writer.close()