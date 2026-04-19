from torch.utils.tensorboard import SummaryWriter
from PIL import Image
import numpy as np

writer = SummaryWriter("logs")

# writer.add_imgage() 显示图像
# writer.add_scalar() 显示标量

# 显示标量
# y = 2x
for i in range(100):
        writer.add_scalar('y=2x', i, i)

# 显示图像
# 注意, writer.add_image() 只能显示 torch.Tensor, numpy.ndarray, string, blobname 类型的数据
img_path = "dataset/train/ants_image"
img = Image.open(img_path)
img_array = np.array(img)
print(type(img_array))
writer.add_image("ants", img_array, 1, dataformats='HWC') # dataformats='HWC', add_image() 默认是 'CHW' 格式, 而 numpy.ndarray 是 'HWC' 格式, 所以需要指定 dataformats 为 'HWC'

writer.close()