# 因果线性注意力能记住多少键值对？

| 成员 | 负责模块 | 任务 | 开发分支 |
| --- | --- | --- | --- |
| 黄骢驰 | 分块线性注意力、前向与梯度验证 | [#1](https://github.com/25u241830149/linear-attention-recall/issues/1) | `feat/chunked` |
| 吴宸暄 | 干扰记录生成、固定查询数评估 | [#2](https://github.com/25u241830149/linear-attention-recall/issues/2) | `feat/recall-data` |
| 朱奕臻 | 增量解码、缓存与延迟评测 | [#3](https://github.com/25u241830149/linear-attention-recall/issues/3) | `feat/decode-bench` |
| 管泽昊 | 核函数消融、多种子实验、最终集成 | [#4](https://github.com/25u241830149/linear-attention-recall/issues/4) | `feat/kernel-study` |

**项目进度**　已提供合成数据、训练评估、单步递推、一致性测试和[三种注意力的多种子对照实验](docs/kernels.md)。各模块的分工和验收步骤见[协作指南](CONTRIBUTING.md)。

## 问题与初步结论

给模型一张临时的键值表，打乱顺序逐个提问。如果不再保存每个历史 token 的键和值，模型还能查对多少次？

我们复现 Katharopoulos 等人的因果线性注意力，将历史压缩为固定大小的矩阵和向量。在 8 对键值上训练，扩大到 32 对时，ELU+1 线性注意力答对 **31,224 / 32,768** 次，标准注意力答对 **32,768 / 32,768** 次。这是一次合成任务实验，尚不能推断自然语言建模性能。

## 快速运行

需要 Python 3.11 和 PyTorch。支持 CPU，无需下载数据集或模型。下面的命令在仓库根目录执行。

```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# macOS / Linux 改用 source .venv/bin/activate
python -m pip install -r requirements.txt
python check.py
```

若本机已安装兼容的 PyTorch，可直接执行 `python check.py`。它会运行全部单元测试和两步 CPU 训练，并核对输出表，不覆盖已有实验。GitHub Actions 工作流为手动触发。完整复现使用以下命令，默认有 CUDA 时使用 CUDA，亦可加 `--device cpu`。

```bash
python train.py --steps 500 --seeds 42 --save --output runs/baseline.csv
```

输出 CSV 包含每种方法的命中数、查询总数和准确率。`--save` 额外保存 `runs/softmax-42.pt` 和 `runs/elu-42.pt`。可用 `--methods elu` 单跑线性模型，或用 `--seeds 7 42 2026` 进行多次试验。权重和本机输出已由 Git 忽略。

## 任务设计

[数据生成器](data.py) 从 64 个键中无放回抽取 N 个，为每个键独立分配 32 类值之一。记录区按键、值交替排列，后面再以随机顺序列出 N 个查询键。键和值使用互不相交的编号范围。

```text
记录区                 查询区         监督标签（不拼入输入）
K7 V3  K2 V9  K5 V1  | K5 K7 K2   →  1 3 9
```

[模型](model.py) 用当前位置的向量生成 Q、V，用前一个位置的向量生成 K，首位 K 补零。这样在 V3 位置就能把 K7 与 V3 关联起来。两种模型共享这一归纳偏置。所有位置都参与因果注意力，只有末尾的查询位置计算交叉熵。模型包含 128 维嵌入、4 个头、一次注意力、残差、前馈层和分类头，共 148,384 个参数。

## 从注意力矩阵到递推状态

标准方法对缩放后的 QKᵀ 做因果掩码和 softmax。线性方法改用非负特征映射 $\phi(x)=\mathrm{ELU}(x)+1$，以特征内积作相似度。以下写法对应原论文式 (7) 和 (9)–(12)，两种注意力使用不同的相似度函数。

$$
S_t = S_{t-1}+\phi(k_t)v_t^\top,\qquad
z_t = z_{t-1}+\phi(k_t)
$$

$$
y_t=\frac{\phi(q_t)^\top S_t}{\max(\phi(q_t)^\top z_t,10^{-6})}
$$

初值为零。将分子中的求和移到查询向量右侧，便可复用历史的外积和。分母是所有可见位置的相似度之和，设置下限防止除零。[实现](attention.py) 提供三条可相互校验的计算路径。

| 函数 | 用途 | 存储特点 |
| --- | --- | --- |
| `linear_reference` | 显式构造下三角权重，作为小样本真值 | 每头产生 T×T 矩阵 |
| `linear_scan` | 对外积做前缀求和，支持自动求导 | 训练时保留各时刻状态，长序列开销较大 |
| `linear_step` | 一次接收一个 token，返回输出与新状态 | 每头只需 D×Dv + D 个状态元素 |

固定头宽时，递推遍历 T 个位置的计算量随 T 线性增长。以单条序列、4 头、D=Dv=32、FP32 为例，线性注意力持久状态为 16.5 KiB，标准 KV 缓存为 T KiB。这里仅计算注意力状态，不包括模型参数、输入移位所需的上一位置表示或临时张量。实际延迟需单独测量。

## 基线实验

环境为 Windows、Python 3.11.9、PyTorch 2.11.0+cu128、RTX 4060 Laptop GPU。两次训练均使用种子 42、相同初始化和训练样本，每批 64 条序列，训练 500 步，AdamW 学习率 0.003、权重衰减 0.01、梯度范数上限 1.0。每个长度用独立于训练的固定种子生成 1,024 条测试序列。表中百分比按查询计，随机猜测的期望准确率是 3.125%。

| 键值对 N | 输入长度 3N | 查询总数 | Softmax | 线性 ELU+1 | 线性模型错答数 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 12 | 4,096 | 100.00% | 100.00% | 0 |
| 8 | 24 | 8,192 | 100.00% | 99.98% | 2 |
| 16 | 48 | 16,384 | 100.00% | 99.76% | 40 |
| 32 | 96 | 32,768 | 100.00% | 95.29% | 1,544 |

[原始 CSV](results/baseline.csv) · [训练与评估脚本](train.py) · [单元测试](test_baseline.py)

随着 N 增大，记录和查询同时变多，仅凭上表无法区分两者的影响。一种可能是多个键在特征空间相近，累加后使目标值受其他记录干扰。可以固定查询数并改变干扰记录数来检验这一解释。基线只复现注意力组件，未复跑论文的大型数据集或沿用论文的加速比。

## 核函数消融

用 `python kernel_study.py` 可重跑三个种子、五种测试长度的对照实验。在 64 对键值上，Softmax、ELU+1 和 ReLU² 的平均准确率分别为 100.000%、73.500% 和 99.483%。[实验报告](docs/kernels.md)列出各长度的样本标准差和长序列错例，[原始 CSV](results/kernels.csv)保留全部 45 条评测记录。

## 参考资料与许可

- Katharopoulos et al., [Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention](https://proceedings.mlr.press/v119/katharopoulos20a.html), ICML 2020。特征映射、因果归一化及递推公式。
- Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762), NeurIPS 2017。缩放点积注意力基线。
- Arora et al., [Zoology: Measuring and Improving Recall in Efficient Language Models](https://arxiv.org/abs/2312.04927)。任务受多查询关联检索启发，采用自行设计的简化数据分布。
- 代码按论文公式编写，未使用第三方预训练权重或外部语料。运行依赖 [PyTorch](https://github.com/pytorch/pytorch)（[BSD 风格许可证及第三方声明](https://github.com/pytorch/pytorch/blob/v2.11.0/LICENSE)）。持续集成使用 [actions/checkout](https://github.com/actions/checkout/blob/v4/LICENSE) 和 [actions/setup-python](https://github.com/actions/setup-python/blob/v5/LICENSE)（MIT）。
