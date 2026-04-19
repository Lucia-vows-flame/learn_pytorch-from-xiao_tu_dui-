from PIL import Image
import torchvision
from model import *

# 导入测试输入
img_path = "../imgs/dog.png"
img = Image.open(img_path)
print(img)

transform = torchvision.transforms.Compose([
        torchvision.transforms.Resize((32, 32)),
        torchvision.transforms.ToTensor(),
        ])

img = transform(img)
print(img.shape)

# 加载模型
mdoel = torch.load("../model/epoch_30_gpu2.pth", map_location=torch.device("cpu")) # 加载模型, map_location 用于指定加载到哪个设备上, 这里指定为 CPU, 在 GPU 上训练的模型必须使用 map_location 才能加载到 CPU 上
print(model)

# 进行验证
img = torch.reshape(img, (1, 3, 32, 32)) # 将图片的形状调整为 (1, 3, 32, 32)
model.eval() # 设置模型为评估模式
with torch.no_grad(): # 不计算梯度, 节省内存
        output = model(img)
print(output)
print(output.argmax(1)) # argmax() 返回最大值的索引, 这里返回的是预测的类别