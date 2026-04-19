# $\rm{}data_loader$ 的使用

## $\rm{}data_loader$ 的作用

$\rm{}data_loader$ 是 PyTorch 中用于加载数据的一个类，它可以将数据集分成多个小批次，并在训练过程中自动迭代这些小批次的数据，从而实现批量训练。

## $\rm{}data_loader$ 的使用方法

$\rm{}data_loader$ 的使用方法参考官方文档。

## $\rm{}data_loader$ 的常见参数

$\rm{}data_loader$ 的常见参数包括：

- $\rm{}dataset$：数据集对象，用于指定要加载的数据集。
- $\rm{}batch_size$：每个小批次的数据量。
- $\rm{}shuffle$：是否在每个 $\rm{}epoch$ 开始时打乱数据集。
- $\rm{}num_workers$：用于加载数据的子进程数量。
  - $\rm{}num_workers$ 在 $\rm{}Windows$ 上不能大于 $0$，否则会报错。
- $\rm{}drop_last$：是否将最后一个不完整的小批次丢弃。
  - 在分批次训练时，不一定会整除，所以最后一个批次的数据量可能会小于 $\rm{}batch_size$，如果 $\rm{}drop_last$ 为 $\rm{}True$，则丢弃最后一个不完整的小批次，否则将最后一个不完整的小批次保留下来。
