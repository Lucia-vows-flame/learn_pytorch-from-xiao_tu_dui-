# 学习使用常用的 transforms 类
from PIL import Image
from torchvision import transforms
from torch.utils.tensorboard import SummaryWriter

# tensorboard 配置
writer = SummaryWriter("logs")

# 读取图像
img = Image.open("dataset/train/ants_image/0013035.jpg")
print(img)

# 转换为 tensor
trans_totensor = transforms.ToTensor()
img_tensor = trans_totensor(img)
writer.add_image("ants_tensor", img_tensor)

# Normalize 标准化，计算公式参考源码
trans_norm = transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
img_norm = trans_norm(img_tensor)
# 对比 Normalize 之前和之后的像素值
print(img_tensor[0][0][0])
print(img_norm[0][0][0])
# 显示 Normalize 之后的图像
writer.add_image("ants_norm", img_norm)

# Resize
print(img.size)
trans_resize = transforms.Resize((512, 512))
img_resize = trans_resize(img)
print(img_resize.size)
img_resize_tensor = trans_totensor(img_resize)
print(img_resize_tensor.shape)
writer.add_image("ants_resize", img_resize_tensor, 0)

# Compose
trans_resize_2 = transforms.Resize(512)
trans_compose = transforms.Compose([trans_resize_2, trans_totensor])
img_resize_2 = trans_compose(img)
writer.add_image("ants_resize_2", img_resize_2, 0)

# RandomCrop
trans_randomcrop = transforms.RandomCrop(512)
trans_compose_2 = transforms.Compose([trans_randomcrop, trans_totensor])
# 随机裁剪 10 次
for i in range(10):
        img_crop = trans_compose_2(img)
        writer.add_image("ants_randomcrop_{}".format(i), img_crop, i)

writer.close()