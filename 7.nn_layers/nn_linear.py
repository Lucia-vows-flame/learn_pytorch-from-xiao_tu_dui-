import torchvision
import torch
from torch.utils.data import DataLoader
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter

dataset = torchvision.datasets.CIFAR10(root="../dataset3", train=False, transform=torchvision.transforms.ToTensor(), download=True)

dataloader = DataLoader(dataset, batch_size=64)

class Linear(nn.Module):
        def __init__(self):
                super(Linear, self).__init__()
                self.linear = nn.Linear(196608, 10)

        def forward(self, input):
                output = self.linear(input)
                return output

linear = Linear()

for data in dataloader:
        imgs, targets = data
        print(imgs.shape)
        output = torch.flatten(imgs) # 将 imgs 展平为一维向量, 这样才能使用全连接层
        print(output.shape)
        output = linear(output)
        print(output.shape)