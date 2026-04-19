import torch
from torch import nn
from torch.nn import MaxPool2d
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader
import torchvision

dataset = torchvision.datasets.CIFAR10(root="../dataset2", train=False, transform=torchvision.transforms.ToTensor(), download=True)

dataloader = DataLoader(dataset, batch_size=64)

class MaxPool(nn.Module):
        def __init__(self):
                super(MaxPool, self).__init__()
                self.maxpool1 = MaxPool2d(kernel_size=3, ceil_mode=True)
        def forward(self, input):
                output = self.maxpool1(input)
                return output

maxpool = MaxPool()

writer = SummaryWriter("logs")
step = 0

for data in dataloader:
        imgs, targets = data
        writer.add_images("input", imgs, step)
        output = maxpool(imgs)
        writer.add_images("output", output, step)
        step += 1

writer.close()