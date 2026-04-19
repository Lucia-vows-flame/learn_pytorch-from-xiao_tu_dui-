import torchvision
from torch.utils.tensorboard import SummaryWriter

# 导入并查看数据集
# train_set = torchvision.datasets.CIFAR10(root="../dataset", train=True, download=True) #download=True: 直接从网络上下载数据集
# test_set = torchvision.datasets.CIFAR10(root="../dataset", train=False, download=True)

# # 查看数据集
# print(train_set[0])
# print(train_set.classes) # classes: 数据集的类别

# img, target = train_set[0] # target: 数据集标签的下标，数据的标签存储在 classes 中
# print(img)
# print(target)
# print(train_set.classes[target])
# img.show()

# 使用 transforms 将数据集中的数据转化为 tensor
dataset_transform = torchvision.transforms.Compose([torchvision.transforms.ToTensor()])
train_set = torchvision.datasets.CIFAR10(root="../dataset", train=True, download=True, transform=dataset_transform)
test_set = torchvision.datasets.CIFAR10(root="../dataset", train=False, download=True, transform=dataset_transform)
print(test_set[0])
writer = SummaryWriter("p10")
for i in range(10):
        img, target = test_set[i]
        writer.add_image("test_set", img, i)

writer.close()