# 单步解码的延迟与缓存

在本次 CPU 单线程测试中，**缓存更小并不保证解码更快**。前缀有 1,024 个 token 时，写入当前 token 后，线性注意力只保留 16.5 KiB，Softmax 保留 1,025 KiB，但 Softmax 的单步中位耗时仍稍低。前缀增至 4,096 和 16,384 时，线性递推的中位耗时和 P95 都更低。按中位数计算，这两点的加速比分别为 **3.28 倍**和 **16.10 倍**。本次没有测量 1,024 与 4,096 之间的长度，无法确定具体转折点。

![单步解码中位耗时、P95 和写入后的持久缓存随前缀长度的变化](../results/decode.svg)

## CPU 实测

前缀长度 L 只计历史，当前查询可见 L+1 个位置。表中缓存按写入后的状态统计，延迟单位为 µs。图中横、纵轴均采用对数刻度。[CSV](../results/decode.csv) 另列写入前的有效字节数和运行配置。

| 前缀 L | Softmax 中位数 | Softmax P95 | ELU+1 中位数 | ELU+1 P95 | KV（KiB） | S、z（KiB） |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 22.33 | 45.59 | 47.74 | 95.05 | 17 | 16.5 |
| 64 | 19.54 | 98.98 | 42.99 | 105.86 | 65 | 16.5 |
| 256 | 24.52 | 37.21 | 43.34 | 108.08 | 257 | 16.5 |
| 1,024 | 38.60 | 82.05 | 41.05 | 86.46 | 1,025 | 16.5 |
| 4,096 | 146.49 | 313.80 | 44.67 | 108.70 | 4,097 | 16.5 |
| 16,384 | 843.76 | 1,314.75 | 52.39 | 100.72 | 16,385 | 16.5 |

Softmax 每步都要读取可见的 K、V。线性递推只更新固定大小的 S、z，但需要执行特征映射、外积、累加和归一化等操作。短前缀下，这些操作和调用开销可能抵消少读历史的收益。该实验只比较这两条注意力路径，未测整网生成速度或检索准确率。

### 字节数如何核对

[脚本](../bench_decode.py) 对每种方法需要保留的张量逐个计算 `numel() × element_size()` 并求和。B=1、H=4、D=Dv=32，FP32 每个元素 4 字节。

- **Softmax** 每个位置保留 K 和 V，共 4 × (32 + 32) × 4 = 1,024 字节。前缀视图的有效数据为 L KiB（`prefix_bytes`），预分配的完整 KV 包含一个待写入的位置，共 L+1 KiB（`cache_bytes`）。写入时无需扩容。
- **ELU+1** 每头保留 S 和 z，共 4 × (32 × 32 + 32) × 4 = 16,896 字节，即 16.5 KiB，更新前后相同。

因此只看历史时，L=16 的 KV 更小，其余五档的 S、z 更小。计入当前 token 后，六档都是 S、z 更小。这里统计每种方法在步间保留的注意力状态。基准进程同时持有两套输入和状态，计算时还会产生临时张量，特别是递推时新旧状态可同时存在。表中数值不能代表进程或显存峰值。

## 复现与计时

在仓库根目录使用 Python 3.11 和项目已有的 PyTorch 依赖。绘图只用 Python 标准库。提交数据来自 Windows 11、Intel Core Ultra 9 185H、Python 3.11.16、PyTorch 2.16.0+cpu，PyTorch 算子内线程数为 1。

```bash
python -m unittest test_bench_decode -v
python bench_decode.py --device cpu
python check.py
```

第二条命令生成 `results/decode.csv` 和 `results/decode.svg`。在 CUDA 环境可另跑 `python bench_decode.py --device cuda --output runs/cuda.csv`，图保存为 `runs/cuda.svg`。延迟受设备负载、线程调度和 PyTorch 后端影响。

1. 使用种子 42 和 FP32 标准正态随机数。每个长度下两种方法共用历史 K、V 和当前 Q、K、V。在计时前预分配 KV，用历史的 `φ(K)ᵀV` 和 `sum(φ(K))` 构造 S、z，φ 为 ELU+1。无需训练或权重。
2. 在 `torch.inference_mode()` 下，Softmax 把新 K、V 写入末槽，调用 `scaled_dot_product_attention`。有效视图恰好截至当前位置，因此设 `is_causal=False`，避免 1 行、L+1 列的左上角因果掩码仅放行首列。线性方法调用 [linear_step](../attention.py)，计入本步状态更新和输出计算。每次重复均从同一前缀开始，Softmax 重写末槽，递推复用原始 S、z。
3. 每种方法预热 50 次，再测 60 组，每组连续调用 20 次，逐组交换两种方法的先后顺序。用 `perf_counter_ns` 测墙钟时间，CUDA 在每组开始计时前、结束读表前同步。计时包含 Python 调用和算子执行，排除随机数生成、前缀构造、统计和文件写入。
4. 每组耗时除以 20 得到组内平均单步耗时。中位数和 P95 均针对这 60 个组均值，P95 取升序第 57 个值。它反映组间波动，不能直接当作单次请求的 P95。

## 正确性与验收

[专项测试](../test_bench_decode.py) 对照各自完整前向的最后一位。Softmax 逐步写入预分配的 KV，并以等权值 1、3、8 验证两条历史和当前位置共同给出 4。线性递推对照显式下三角 `linear_reference`，同时检查更新后的状态。测试覆盖空前缀、不同的 D 和 Dv，以及 FP32、FP64 的缓存字节数。两种方法的相似度函数不同，分别检查各自的结果。

```text
test_cache_bytes_count_actual_tensors (test_bench_decode.DecodeTests.test_cache_bytes_count_actual_tensors) ... ok
test_linear_matches_full_last_position (test_bench_decode.DecodeTests.test_linear_matches_full_last_position) ... ok
test_single_query_sees_all_history_and_itself (test_bench_decode.DecodeTests.test_single_query_sees_all_history_and_itself) ... ok
test_softmax_matches_full_last_position (test_bench_decode.DecodeTests.test_softmax_matches_full_last_position) ... ok

----------------------------------------------------------------------
Ran 4 tests in 8.700s

OK
```

`python check.py` 也已通过，9 项单元测试、两种模型各两步 CPU 训练和基线 CSV 校验均成功。
