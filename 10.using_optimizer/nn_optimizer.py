import torch
import torch.nn as nn
import torchvision
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torch.nn import Conv2d, MaxPool2d, Linear, Flatten

dataset = torchvision.datasets.CIFAR10(root="../dataset4", train=False, transform=torchvision.transforms.ToTensor(), download=True)

dataloader = DataLoader(dataset, batch_size=1)

class cnn(nn.Module):
        def __init__(self):
                super(cnn, self).__init__()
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
                x = self.cnn(x)
                return x

loss = nn.CrossEntropyLoss()
cnn = cnn()
# Initialize the optimizer
optimizer = torch.optim.SGD(cnn.parameters(), lr=0.01)
for epoch in range(20): # 20 轮训练
        running_loss = 0.0 # 每一轮训练前把损失清零
        for data in dataloader:
                imgs, targets = data
                outputs = cnn(imgs)
                result_loss = loss(outputs, targets)
                # Zero the gradients before the backward pass, 将上一次的梯度清零, pytorch会自动累加梯度, 所以要清零
                optimizer.zero_grad()
                # Backpropagation
                result_loss.backward()
                # Update the weights
                optimizer.step()
                running_loss = running_loss + result_loss
        print("epoch: ", epoch, " loss: ", running_loss)