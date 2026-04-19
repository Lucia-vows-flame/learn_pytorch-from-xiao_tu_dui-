import torchvision
from model import *
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

train_data = torchvision.datasets.CIFAR10(root="../dataset5", train=True, transform=torchvision.transforms.ToTensor(), download=True)
test_data = torchvision.datasets.CIFAR10(root="../dataset5", train=False, transform=torchvision.transforms.ToTensor(), download=True)

# length
train_data_size = len(train_data)
test_data_size = len(test_data)
print("训练数据集的长度：{}".format(train_data_size))
print("测试数据集的长度：{}".format(test_data_size))

# 加载数据集
train_loader = DataLoader(train_data, batch_size=64)
test_loader = DataLoader(test_data, batch_size=64)

# 搭建神经网络
model = cnn()
if torch.cuda.is_available(): # 判断是否有 GPU 可用
        model = model.cuda() # 将模型放到 GPU 上

# 损失函数
loss = nn.CrossEntropyLoss()
if torch.cuda.is_available(): # 判断是否有 GPU 可用
        loss = loss.cuda() # 将损失函数放到 GPU 上

# 优化器
learning_rate = 0.01
optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)

# 设置训练网络的超参数
num_epochs = 10 # 训练轮数
total_train_step = 0 # 训练次数
total_test_step = 0 # 测试次数

# tensorboard可视化
writer = SummaryWriter("../logs_train")

# 训练网络
for epoch in range(num_epochs):
        print("--------第 {} 轮训练开始--------".format(epoch + 1))

        # 训练开始
        model.train() # 设置模型为训练模式, 这样可以启用 Dropout 和 BatchNorm 等, 如果网络中没有这些层, 可以调用 model.train(), 更详细的说明参考官方文档
        for data in train_loader:
                imgs, targets = data
                if torch.cuda.is_available(): # 判断是否有 GPU 可用
                        imgs = imgs.cuda() # 将数据放到 GPU 上
                        targets = targets.cuda() # 将标签放到 GPU 上
                outputs = model(imgs) # 前向传播
                loss_value = loss(outputs, targets) # 计算损失值
        
                optimizer.zero_grad() # 梯度清零
                loss_value.backward() # 反向传播
                optimizer.step() # 更新参数
        
                total_train_step += 1
                if total_train_step % 100 == 0: # 每100次训练打印一次
                        print("训练次数: {}, loss: {}".format(total_train_step, loss_value.item())) # item可加可不加, 使用 item() 可以将tensor转化为数字, 方便打印
                        writer.add_scalar("train_loss", loss_value.item(), total_train_step)

        # 测试开始
        model.eval() # 设置模型为评估模式, 这样可以禁用 Dropout 和 BatchNorm, 与 model.train() 同理, 更详细的说明参考官方文档
        total_test_loss = 0
        total_accuracy = 0 # 计算正确率仅针对于分类问题
        with torch.no_grad(): # 不计算梯度, 因为测试时不需要更新参数, 也就不需要计算梯度, 这样做可以节省内存
                for data in test_loader:
                        imgs, targets = data
                        if torch.cuda.is_available(): # 判断是否有 GPU 可用
                                imgs = imgs.cuda() # 将数据放到 GPU 上
                                targets = targets.cuda() # 将标签放到 GPU 上
                        outputs = model(imgs) # 前向传播
                        loss_value = loss(outputs, targets) # 计算损失值
                        total_test_loss += loss_value.item()
                        # 计算准确率
                        accuracy = (outputs.argmax(1) == targets).sum() # argmax(1)表示按行取最大值, 这里的1表示列, 0表示行
                        total_accuracy += accuracy.item()
        print("整体测试集上的 loss: {}".format(total_test_loss)) # item可加可不加, 使用 item() 可以将tensor转化为数字, 方便打印
        print("整体测试集上的 accuracy: {}".format(total_accuracy / test_data_size))
        writer.add_scalar("test_loss", total_test_loss, total_test_step)
        writer.add_scalar("test_accuracy", total_accuracy / test_data_size, total_test_step)
        total_test_step += 1

        # 保存每一轮训练的模型
        torch.save(model, "../model/epoch_{}_gpu1.pth".format(epoch + 1)) # 保存模型
        print("模型已保存")

writer.close() # 关闭writer