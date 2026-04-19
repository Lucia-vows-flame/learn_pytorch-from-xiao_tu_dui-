import torch
from torch import nn
import torchvision
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

dataset = torchvision.datasets.CIFAR10(root="../dataset1", train=False, transform=torchvision.transforms.ToTensor(), download=True)

dataloader = DataLoader(dataset, batch_size=64)

class ConvLayer(nn.Module):
        def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
                super(ConvLayer, self).__init__()
                self.conv = nn.Conv2d(in_channels=3, out_channels=6, kernel_size=3, stride=1, padding=0)

        def forward(self, x):
                x = self.conv(x)
                return x
        
conv = ConvLayer()
print(conv)

writer = SummaryWriter("logs")
step = 0
for data in dataloader:
        imgs, targets = data
        output = conv(imgs)
        print(imgs.shape)
        print(output.shape)
        # torch.Size([64, 3, 32, 32])
        writer.add_images("input", imgs, step)
        # torch.Size([64, 6, 30, 30]) -> [xxx, 3, 30, 30]
        output = torch.reshape(output, (-1, 3, 30, 30)) # tensorboard 的 add_images 要求输入的 channels 为 3, 因此这里需要进行 reshape, -1 代表不知道第一个值是多少, 由 reshape 函数自动计算
        writer.add_images("output", output, step)
        step += 1