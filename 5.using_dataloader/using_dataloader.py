import torchvision
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

# 测试集
test_data = torchvision.datasets.CIFAR10(root='../dataset', train=False, download=True, transform=torchvision.transforms.ToTensor())

test_loader = DataLoader(dataset=test_data, batch_size=64, shuffle=True, num_workers=0, drop_last=False)

# 测试数据集第一张图片查看
img, target = test_data[0]
print(img.shape)
print(target)

writer = SummaryWriter('dataloader')
# batch_size=64，一次取64张图片, 注意，不一定是顺序抽取
for epoch in range(10): # 10 轮训练
        step = 0
        for data in test_loader:
                imgs, targets = data
                # print(imgs.shape)
                # print(targets)
                writer.add_images('test_data', imgs, step)
                step += 1

writer.close()