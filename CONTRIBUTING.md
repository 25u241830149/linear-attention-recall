# 并行开发与验收

四条分支共享一份可运行基线。先用本人 GitHub 账号提交自己负责的模块，测试通过后向本仓库的 `main` 发 Pull Request。没有写入权限的同学可直接 Fork，选择复制所有分支或从自己的 main 创建同名分支。

## 先选自己的任务

| 负责人 | 首个可交付成果 | 独立输入 | 复核人 |
| --- | --- | --- | --- |
| [黄骢驰 #1](https://github.com/25u241830149/linear-attention-recall/issues/1) | 小张量前向与梯度对照 | 随机 Q、K、V | 吴宸暄 |
| [吴宸暄 #2](https://github.com/25u241830149/linear-attention-recall/issues/2) | 可手算标签的含干扰样本 | data.py 和固定种子 | 朱奕臻 |
| [朱奕臻 #3](https://github.com/25u241830149/linear-attention-recall/issues/3) | 单步解码与缓存字节表 | 随机前缀和单步查询 | 管泽昊 |
| [管泽昊 #4](https://github.com/25u241830149/linear-attention-recall/issues/4) | 三种核的单批次损失与梯度 | train.run 与现有采样器 | 黄骢驰 |

以黄骢驰为例，有写入权限时按下列命令开始。其他人用 README 列出的对应分支。

```bash
git clone https://github.com/25u241830149/linear-attention-recall.git
cd linear-attention-recall
git switch feat/chunked
python -m pip install -r requirements.txt
python -m unittest discover -v
python train.py --smoke --device cpu
```

使用 Fork 时将 clone 地址换成本人的仓库地址。若仅复制了 main，用 `git switch -c feat/chunked` 新建本地分支。完成首个可运行版本后，只提交自己的文件。

```bash
git add chunked.py test_chunked.py docs/chunked.md
git commit -m "实现分块因果注意力并验证前向和梯度"
git push -u origin feat/chunked
```

在 GitHub 上建立面向原仓库 main 的 PR，正文写 `Closes #1`（换成自己的编号）和复现命令。用草稿 PR 尽早暴露接口问题。请勿上传学号截图、模型权重或本机路径。

## 公共接口

- `attention(q, k, v) -> y` 接受 [B,H,T,D] 的 q、k 和 [B,H,T,Dv] 的 v，输出 [B,H,T,Dv]。时间维为 2，允许看当前位置。输出沿用输入的设备与浮点类型。
- `linear_step(q, k, v, state=None) -> (y, (S, z))` 去掉时间维。新样本清空 state，旧样本传上一步返回值。
- `sample(batch, pairs, generator, device) -> (tokens, target)` 接收 CPU Generator。输出设备上的 long 张量 [B,T] 和 [B,N]，最后 N 个输入是查询，分类标签取值 0 至 31。
- `train.run(name, attention, seed=42, device="cpu", ...)` 返回字典列表。自定义核通过参数注入，不改全局 METHODS。`train.evaluate(model, pairs, device, sampler=...)` 返回正确数和查询总数。
- 独立模块和测试都放根目录，测试名以 `test_` 开头。实验表单独写入 results，方法和结论分别写入 docs。额外图表依赖在对应模块内按需导入，并记录安装方式。

## 文件边界与合并节奏

- **#1 黄骢驰**　chunked.py、test_chunked.py、docs/chunked.md
- **#2 吴宸暄**　recall_data.py、test_recall_data.py、results/distractors.csv、docs/distractors.md
- **#3 朱奕臻**　bench_decode.py、test_bench_decode.py、results/decode.csv、results/decode.svg、docs/decode.md
- **#4 管泽昊**　kernel_study.py、test_kernel_study.py、results/kernels.csv、docs/kernels.md。最后统一更新 README.md

共同基线文件保持兼容，公共改动另开 PR。四项的首轮实现、测试和实验可以任意顺序合并。复核人从 PR 分支运行测试，检查结果能否由命令重建。管泽昊在最后一轮统一归并文档和公共入口。

| 建议时间（北京时间） | 交付 |
| --- | --- |
| 12 月 30 日至 1 月 2 日 | 分支启动，提交最小样例与草稿 PR |
| 1 月 4 日前 | 各自补齐实验、测试和说明 |
| 1 月 5 日至 6 日 | 交叉复核，合并通过测试的 PR |
| 1 月 7 日 | 全新克隆 main，核对组员信息、引用、环境与结果，准备提交链接 |
| 2027 年 1 月 8 日 23:59 | 课程截止时间，须在此前向 Moodle 提交公开仓库链接 |

最终验收时从未登录环境确认仓库可读，按 README 重跑，检查所有相对链接和结果表。以 GitHub 主分支为准。
