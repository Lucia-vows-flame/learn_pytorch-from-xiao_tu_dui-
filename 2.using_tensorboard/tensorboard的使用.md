# $\rm{}tensorboard$ 的使用

## $\rm{}tensorboard$ 的作用

$\rm{}tensorboard$ 是一个可视化工具，可以用来可视化训练过程中的各种数据，包括损失函数、准确率、学习率等。$\rm{}tensorboard$ 可以将训练过程中的数据保存到文件中，然后在浏览器中打开这些文件，查看训练过程中的各种数据。

## $\rm{}tensorboard$ 的安装

$\rm{}tensorboard$ 是 TensorFlow 的一个组件，因此需要先安装 TensorFlow。可以使用以下命令安装 TensorFlow：

```bash
pip install tensorboard
```

## $\rm{}tensorboard$ 的基本使用

$\rm{}tensorboard$ 中最常用的是 `SummaryWriter` 类。

### $\rm{}SummaryWriter$ 的基本使用

`SummaryWriter` 是 TensorFlow 中用于记录训练过程中的各种数据的一个类。使用 `SummaryWriter` 可以将训练过程中的各种数据保存到文件中，然后在浏览器中打开这些文件，查看训练过程中的各种数据。

`SummaryWriter` 基本使用查看源码学习。
