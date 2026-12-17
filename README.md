# RNN 学习笔记：用姓氏预测语言类别

跟随 Patrick Loeber 的 [PyTorch RNN Tutorial - Name Classification Using A Recurrent Neural Net](https://www.youtube.com/watch?v=WEV61GmmPrk) 编写的学习仓库。使用 PyTorch 手写一个简单的字符级循环网络：逐个读取姓氏中的字符，通过隐藏状态传递历史信息，最后预测姓氏所属的语言类别。

本仓库保留学习时的代码结构；中文图解根据随附的 [RNN.pdf](RNN.pdf) 和实际实现整理。

## 快速复习

![RNN 中文工作流程总览](docs/images/rnn-overview.svg)

**阅读顺序：** [中文流程图与原理详解](docs/rnn-workflow.md) → [模型与训练代码](rnn.py) → [数据处理代码](utils.py) → [原始课件](RNN.pdf)。

一次训练可以概括为：**抽取一个姓氏 → 字符编码 → 隐藏状态清零 → 逐字符递推 → 用最后一步输出计算损失 → 反向传播 → 更新共享参数**。

## 目录

```text
.
├── rnn.py                    # 模型、训练、损失曲线、交互预测
├── utils.py                  # 字符表、数据加载、One-hot 编码、随机采样
├── requirements.txt          # 运行依赖
├── RNN.pdf                   # 原始英文课件（7 页）
├── data/names/*.txt           # 18 种语言的姓氏数据
└── docs/
    ├── rnn-workflow.md        # 中文图解与代码对照
    └── images/rnn-overview.svg
```

## 安装与运行

建议使用 Python 3.10 或更新版本。在仓库根目录执行，代码通过相对路径读取 `data/names/*.txt`：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python utils.py
python rnn.py
```

Windows 激活虚拟环境的命令为 `.venv\Scripts\activate`。`python utils.py` 可以检查字符表、类别和张量形状。

`python rnn.py` 的执行顺序：

1. 在 CPU 上随机初始化模型，训练 **100,000 次**；每次只抽取一个姓氏，不是遍历完整数据集的一个 epoch。
2. 每 5,000 次打印训练状态；每 1,000 次记录平均损失。
3. 弹出损失曲线窗口；**关闭窗口后**进入终端交互预测。
4. 输入 `Albert`、`Schmidt` 等姓氏，输入 `quit` 退出。每次启动都会重新训练，目前没有模型保存或加载功能。

如果只想先检查流程，可以临时把 `rnn.py` 中的 `n_iters` 改为较小值；少于 1,000 次时，按当前记录逻辑损失曲线没有采样点。更短的训练也不代表模型已经学会分类。

训练日志字段为：`迭代次数 进度 损失 姓氏 / 预测类别 是否正确`。结果受随机初始化和随机采样影响，不保证示例姓氏的预测类别。

## 当前模型

| 项目 | 设置 |
| --- | --- |
| 输入 | 英文大小写字母与空格、`.`、`,`、`;`、`'`，共 57 个字符 |
| 编码 | One-hot；整个姓氏形状为 `[长度, 1, 57]` |
| 隐藏状态 | `[1, 128]`，每个新姓氏从全零开始 |
| 单步输入拼接 | `[1, 57] + [1, 128] → [1, 185]` |
| 输出 | `[1, 18]`，18 个语言类别的对数概率 |
| 损失与优化器 | `NLLLoss`；SGD，学习率 `0.005` |
| 任务类型 | 多对一：字符序列 → 一个语言类别 |

这是教程中的简化实现：`i2h` 和 `i2o` 都直接读取拼接后的输入；隐藏状态分支没有 `tanh`，输出分支使用 `LogSoftmax`。它与常见的 `nn.RNN` 单元并不完全相同，详见[单步计算图](docs/rnn-workflow.md#3-单步内部结构对应-pdf-第-7-页)。

## 使用时要记住

- 预测的是数据集中的语言标签，不能据此判断一个人的国籍或身份。
- 训练数据通过 `unicode_to_ascii()` 去除音调并过滤不支持的字符；交互预测目前只调整首字母大小写，**没有调用该清洗函数**。请使用支持的 ASCII 字符；不支持的字符会因索引为 `-1` 被错误编码到最后一位。
- 目前没有训练/验证/测试集划分，也没有准确率评估。训练损失下降不能代替泛化效果评估。
- `rnn.py` 顶层会直接开始训练，导入它也会触发训练、绘图和交互；它目前作为学习脚本使用。
- 单向递推在当前时刻只能读取过去和当前输入；长序列还可能遇到梯度消失或爆炸。PDF 中的优缺点另有[中文整理](docs/rnn-workflow.md#6-pdf-知识速查)。

## 数据与参考来源

- 学习视频：[Patrick Loeber / Python Engineer](https://www.youtube.com/watch?v=WEV61GmmPrk)。
- 原始课件：[RNN.pdf](RNN.pdf)，页内署名为 Python Engineer；中文图解为复习用重新整理。
- 数据来源：[PyTorch 教程数据压缩包](https://download.pytorch.org/tutorial/data.zip)。本项目使用其中的 `data/names/`；压缩包附带的 `eng-fra.txt` 与当前任务无关，未纳入 Git。
- 延伸阅读：[PyTorch 字符级 RNN 姓氏分类教程](https://docs.pytorch.org/tutorials/intermediate/char_rnn_classification_tutorial.html)。官方教程可能随版本更新，本文以本仓库代码为准。

原始视频、课件与数据的权利归各自作者或权利人所有；本仓库记录个人学习过程，未对这些第三方材料重新授予许可。
