# 方法一：使用数据集文件名作为标签

from torch.utils.data import Dataset
from PIL import Image
import os

class MyData(Dataset):
        def __init__(self, root_dir, label_dir):  # 定义类的初始化方法，接受两个参数：root_dir和label_dir
                self.root_dir = root_dir  # 将传入的root_dir参数赋值给实例变量self.root_dir, root_dir是数据集的根目录
                self.label_dir = label_dir  # 将传入的label_dir参数赋值给实例变量self.label_dir, label_dir是数据集的标签目录, label_dir中存储的就是数据
                self.path = os.path.join(self.root_dir, self.label_dir)  # 使用os.path.join将root_dir和label_dir合并成完整路径，赋值给实例变量self.path
                self.img_path = os.listdir(self.path)  # 使用os.listdir获取self.path目录下的所有文件和目录名，赋值给实例变量self.img_path
        def __get_item__(self, index):
                img_name = self.img_path[index]  # 根据传入的索引值index，从self.img_path中获取对应的文件名，赋值给变量img_name
                img_item_path = os.path.join(self.path, img_name)
                img = Image.open(img_item_path)  # 使用PIL库的Image.open方法打开img_item_path对应的图片文件，赋值给变量img
                label = self.label_dir  # 文件名就是标签 label
                return img, label  # 返回img和label
        
        def __len__(self):  # 定义一个特殊方法 __len__，用于返回对象的长度
                return len(self.img_path)  # 返回 img_path 属性的长度，即对象包含的图像路径数量
        
root_dir = "dataset/train"
ants_label_dir = "ants"
bees_label_dir = "bees"
ants_dataset = MyData(root_dir, ants_label_dir)
bees_dataset = MyData(root_dir, bees_label_dir)

# 数据集拼接
train_dataset = ants_dataset + bees_dataset