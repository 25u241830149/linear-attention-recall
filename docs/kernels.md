# 核函数消融实验

在只见过 8 对键值的训练条件下，把测试规模增至 64 对，ReLU² 线性注意力的平均准确率达到 **99.483%**，比 ELU+1 高 **25.983 个百分点**。三次训练中，Softmax 在这套测试集上均未出错。两个线性模型的参数量、状态大小和递推公式相同，差别来自特征映射及其对训练过程的影响。

[实验代码](../kernel_study.py) · [逐次评测数据](../results/kernels.csv) · [单元测试](../test_kernel_study.py)

## 比较方法

用 [基线训练器](../train.py) 分别从头训练三个模型。Softmax 是标准缩放点积注意力对照组。两个线性模型共用 [linear_scan](../attention.py)，通过 `functools.partial` 替换查询和键的特征映射。

| CSV 标识 | 注意力 | 比较目的 |
| --- | --- | --- |
| `softmax` | 因果 Softmax | 测量保留完整历史时的检索表现 |
| `elu` | φ(x) = ELU(x) + 1 | 复现[原论文](https://proceedings.mlr.press/v119/katharopoulos20a.html)式 (7) |
| `relu2` | φ(x) = max(x, 0)² + 0.0001 | 考察压低负投影、放大较大正投影的效果 |

ReLU² 的常数项让非正投影也有正的特征值。它不会消除负半轴的零梯度，因此另测全负输入下的输出与梯度是否有限。两种线性方法沿用相同的归一化分母下限 10⁻⁶。

- **训练**　每种方法使用 7、42、2026 三个种子。每次运行前重置参数初始化种子和独立的 CPU 采样器，保证同一种子下的训练批次一一对应。模型宽度 128、4 头、148,384 个参数。每批 64 条序列，每条 8 对键值，AdamW 训练 500 步，学习率 0.003，权重衰减 0.01，梯度范数上限 1.0。
- **评测**　取最后一步参数。对每个 N 用种子 10000 + N 生成 16 批共 1,024 条序列，每条有 N 次查询。各方法和训练种子共享同一测试集。准确率等于命中数除以查询数。
- **统计**　对三个训练种子的准确率等权取平均，用样本标准差衡量训练波动，方差分母为 3 − 1。测试集固定，标准差不涵盖重新采样测试集带来的波动。

## 长度外推

表中报告准确率均值 ± 样本标准差，数值均以百分数表示。输入长度为 3N。每个方法在每个长度上的三条原始记录均保留在 CSV 中。

| 键值对 N | 每个种子的查询数 | Softmax | ELU+1 | ReLU² |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 4,096 | 100.000 ± 0.000 | 100.000 ± 0.000 | 100.000 ± 0.000 |
| 8 | 8,192 | 100.000 ± 0.000 | 99.992 ± 0.014 | 100.000 ± 0.000 |
| 16 | 16,384 | 100.000 ± 0.000 | 99.774 ± 0.022 | 100.000 ± 0.000 |
| 32 | 32,768 | 100.000 ± 0.000 | 95.732 ± 0.384 | 99.979 ± 0.008 |
| 64 | 65,536 | 100.000 ± 0.000 | 73.500 ± 1.628 | 99.483 ± 0.100 |

在训练长度附近，三种方法都接近满分。N 从 32 翻倍至 64 时，ELU+1 的平均准确率下降约 22.23 个百分点，ReLU² 下降约 0.50 个百分点。这说明只看训练长度上的分数很难发现两种特征映射的差别。

## 错误集中在哪里

脚本重载每次训练的临时权重，回放 N=64 的测试集，并核对总错答数。每条序列的键各不相同，多个键可以对应相同的值。按正确值在这条序列的记录区中出现一次或多次分组，下面列出三个种子合计的**错答数 / 查询数**。同一批查询被三个模型种子各答一次。

| 方法 | 正确值仅出现一次 | 正确值出现至少两次 |
| --- | ---: | ---: |
| Softmax | 0 / 26,586（0%） | 0 / 170,022（0%） |
| ELU+1 | 14,134 / 26,586（53.16%） | 37,968 / 170,022（22.33%） |
| ReLU² | 181 / 26,586（0.68%） | 835 / 170,022（0.49%） |

两个具体错例都来自种子 42，序列和查询下标从 0 开始。值采用 0 至 31 的分类编号。

- ELU+1 在序列 0 的查询 3 遇到键 53。正确值 16 出现 2 次，模型选了出现 4 次的值 11。
- ReLU² 在序列 2 的查询 31 遇到键 60。正确值 13 出现 3 次，模型选了出现 5 次的值 7。

一种可能的解释是，错误键也会对线性注意力的加权和作出贡献。若它们指向同一个值，这些贡献可能叠加。分组结果与这种解释相符，但重复值也会提高误检后碰巧答对的概率。当前实验没有单独控制值频率，无法确定因果关系。记录数、查询数还会随 N 一起增加，结果仅适用于该合成任务。

## 复现与验收

在仓库根目录执行。复现实验环境为 Windows、Python 3.11.9、PyTorch 2.11.0+cu128、RTX 4060 Laptop GPU，使用 FP32。没有新增依赖。

```bash
python -m pip install -r requirements.txt
python -m unittest test_kernel_study -v
python kernel_study.py
python check.py
```

默认优先用 CUDA，也可加 `--device cpu`。脚本输出每次训练的损失、各长度的命中数、最长序列的分组错答数与首个错例，以及最终汇总。默认写入 `runs/kernels.csv`，临时权重自动清理。用 `--output results/kernels.csv` 可重新生成归档数据。两次本机完整运行的 CSV 完全一致，种子 42 与[基线](../results/baseline.csv)重合的 8 条记录逐条一致。其他硬件或库版本可能产生浮点差异。

本次模块测试输出如下，省略计时。

```text
test_all_negative_projections (test_kernel_study.KernelTests.test_all_negative_projections) ... ok
test_feature_floor_and_values (test_kernel_study.KernelTests.test_feature_floor_and_values) ... ok
test_paired_initialization_and_training_step (test_kernel_study.KernelTests.test_paired_initialization_and_training_step) ... ok
test_published_measurements (test_kernel_study.KernelTests.test_published_measurements) ... ok
test_relu2_reference_gradients_and_streaming (test_kernel_study.KernelTests.test_relu2_reference_gradients_and_streaming) ... ok
test_sample_standard_deviation (test_kernel_study.KernelTests.test_sample_standard_deviation) ... ok

Ran 6 tests
OK
```
