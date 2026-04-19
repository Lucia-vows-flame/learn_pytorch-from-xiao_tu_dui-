# $\rm{}nn.Module$ 和 $\rm{}nn.functional$ 的使用

## $\rm{}nn.Module$ 的作用

$\rm{}nn.Module$ 是 PyTorch 中所有神经网络模块的基类，它提供了许多有用的方法和属性，使得我们能够方便地构建和训练神经网络。

## $\rm{}nn.Module$ 的基本使用

参考官方文档。

![alt text](image.png)

$\rm{}nn.Module$ 在官方文档的 $\rm{}torch.nn$ 中。

如上图所示，最重要的是 $\rm{}Containers$，$\rm{}Containers$ 是容器，用于将多个模块组合在一起，形成一个更大的模块。

$\rm{}Containers$ 中有 $6$ 个模块，如下图所示：

![alt text](image-1.png)

其中最重要的是 $\rm{}Module$ 模块，$\rm{}Module$ 为所有的神经网络模块提供了基础的类，是所有神经网络的基类（骨架）。

点击进入 $\rm{}Module$ 模块，可以看到 $\rm{}Module$ 模块的使用方法，如下图所示：

![alt text](image-2.png)

我们自己定义的神经网络模块，都需要继承 $\rm{}nn.Module$ 模块（也就是说 $\rm{}nn.Module$ 是我们自己定义的神经网络的父类），然后实现 $\rm{}forward$ 方法，$\rm{}forward$ 方法用于定义神经网络的前向传播过程。

更详细的使用方法，请参考官方文档。

## $\rm{}nn.functional$ 的作用

$\rm{}nn.functional$ 是 PyTorch 中提供的一组函数，用于实现神经网络的各种操作，如卷积、激活函数、池化等。

## $\rm{}nn.functional$ 的基本使用

参考官方文档。

$\rm{}nn.functional$ 在官方文档的 $\rm{}torch.nn.functional$ 中。
