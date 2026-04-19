# `transforms` 的使用

## 查看 `transforms` 的源码

$step1:$

![alt text](image.png)

$step2:$

![alt text](image-1.png)

接着通过大纲查看源码的结构：

![alt text](image-2.png)

## `__call__`方法

## `transforms` 的使用及常用的类

`transforms` 的使用：

![alt text](image-3.png)

`transforms` 是一个工具箱，其中有很多类（工具），用来处理输入的数据。

在具体使用某个类时，需要先导入该类，然后实例化该类，也就是创建这个类的一个对象，最后调用这个对象的方法。

常见的 `transforms` 类：

1. `Compose` 类：将多个 `transforms` 类组合起来使用，即对输入的数据进行一系列的处理。
   1. 注意在组合时，上一个的输出数据类型必须和下一个的输入数据类型匹配。
2. `ToTensor` 类：将输入的数据转换为 `tensor` 类型。
3. `Normalize` 类：对输入的数据进行归一化处理。
4. `Resize` 类：对输入的数据进行缩放处理。
5. `RandomCrop` 类：对输入的数据进行随机裁剪处理。

## 总结

- 关注输入和输出类型
- 多看官方文档
- 关注方法需要什么参数
- 不知道返回值的时候使用
  - `print()`
  - `print(type())`
  - `debug`
  - 上网查
