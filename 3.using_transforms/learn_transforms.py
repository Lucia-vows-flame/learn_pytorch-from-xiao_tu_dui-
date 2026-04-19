from torchvision import transforms
from PIL import Image
from torch.utils.tensorboard import SummaryWriter

# 通过 transforms.ToSensor() 学习 transforms 在 python 中的用法

# 绝对路径 C:\DL\learn_torch\dataset\train\ants_image\0013035.jpg
# 相对路径 dataset/train/ants_image/0013035.jpg
img_path = "dataset/train/ants_image/0013035.jpg"
img = Image.open(img_path)
print(img)

# transforms在python中的用法
tensor_transform = transforms.ToTensor() # 创建 ToTensor 对象
tensor_img = tensor_transform(img) # 将 img 转换为 tensor
print(tensor_img)

# tensorboard 显示图片
writer = SummaryWriter("logs")
writer.add_image("Ants Image", tensor_img)
writer.close()