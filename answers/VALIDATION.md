# 参考答案验证记录

日期：2026-12-02。本记录描述 Agent 对参考答案的检查，不更新学习者 [PROGRESS](../PROGRESS.md)，不代表学习任务已完成。

## 环境

| 项目 | 实际检测 |
| --- | --- |
| CPU/SoC | Apple M2 Pro |
| GPU | Apple M2 Pro，19 cores，Metal 支持可用 |
| 平台 | macOS 26.5.1，arm64 |
| Python | 系统现有 Python 3.12 |
| PyTorch | 2.3.0，MPS built=True、available=True |
| Swift | xcrun 检测 Apple Swift 5.10 |
| 基础数值 | FP32；有限差分额外使用 CPU FP64 |
| 依赖操作 | 没有安装或升级依赖 |

## 实际执行与结果

| 命令/范围 | 结果 | 证据边界 |
| --- | --- | --- |
| `python3 answers/run_all.py --device cpu` | 9 个入口全部 PASS | 小规模数值、手动梯度与状态检查；a09 为成本公式检查，不是性能测量 |
| `python3 answers/run_all.py --device mps` | 9 个入口全部 PASS | 神经/张量路径使用 MPS；a04 明确仍在 CPU；独立 CPU oracle/有限差分不冒充 GPU 计算 |
| Metal verifier（现位于 `09-profiling-and-optimization/metal/verify.swift`） | 37 个数值场景 PASS，覆盖 K01–K14 | 真实 Metal dispatch，包含 kernel 编译、host 提交、GPU 执行、同步后 CPU 结果核对 |
| Python AST / Markdown 链接检查 | 通过 | CUDA Python driver 只解析语法，未导入或运行；本地文件/锚点检查不等于验证所有外链永久有效 |
| CUDA 编译、启动、数值与性能 | **未执行、未验证** | 学习者明确要求 CUDA 不用跑 |
| 性能 benchmark / profiling | **未测** | 没有吞吐量、延迟、带宽、峰值内存或优化胜负结论 |

## 主要数值覆盖

- 01：切片/转置地址与存储关系，显式复制，股票轴标准化的独立小循环核对。
- 02：resident 与设备往返的输出一致；不将同步计时函数的定义当作已经测量。
- 03：SGD/momentum、Adam 连续四次更新与框架对照；不同 microbatch 的 MSE 梯度；显式训练后 loss 下降；重算层的输出和梯度。
- 04：手工可核对树桩、恒定特征、正则化叶值、exact/histogram、boosting loss 改善与森林有限输出。森林检查只覆盖基本运行，不证明统计表现。
- 05：Linear/MLP、softmax、LayerNorm、负 IC 的手动梯度与 autograd；softmax CPU FP64 有限差分；极端有限 logits 与全屏蔽行。
- 06：RNN/LSTM/GRU 的手动 step backward + BPTT，对输入、初态、共享参数核对梯度；股票 batching 一致性。
- 07：稠密邻接 oracle 与聚合手动梯度；CSR、GCN、GraphSAGE；GAT 稀疏/稠密输出和梯度、重复边及孤立点；单层采样约束。
- 08：attention 手动梯度、online 分块前向、causal 与全屏蔽行；有效 mask 与框架 SDPA 对照；多头基础块梯度有限且无 causal 未来依赖。
- Metal：长度 1/257/1031，19×35 转置，19×17 乘 17×23 GEMM，部分归约与行归约，稳定 softmax、LayerNorm、空 bin、重复索引、空邻居、分段归一化、LSTM 门，N/D 为 17/7 与 3/64 的 causal/非 causal 在线 attention。

## 实际遇到的 MPS 兼容性问题

初次 MPS 整套检查在 a03 的 microbatch 切片矩阵乘触发 PyTorch 2.3/MPSGraph 原生 assertion，进程中止。参考实现后来对该路径的切片显式 clone，避免旧后端对 offset view 的处理问题；随后单模块及整套 MPS 检查均通过。

这项处理增加分配/复制，仅用于本机旧后端的可运行正确性路径。没有 profiling 确认其性能影响，不把它当作普遍优化建议。该问题未通过升级依赖或静默切换 CPU 解决。

## 仍未覆盖

检查使用少量可解释输入，不是完整属性测试、任意形状安全验证或生产级模型复现。没有验证训练级多进程预取、完整多层采样训练、生产 FlashAttention backward、GPU optimizer 的 Adam 扩展、各种混合精度及所有边界。没有进行模型预测质量或真实市场数据实验。CUDA 源码即使与 Metal 结构相近，仍需未来在 NVIDIA 环境单独编译和验证。

## 课堂 Notebook 整理后的验证

按学习者要求整理为 9 个课程文件夹，逐课提供一份答案 Notebook 与一份无答案练习 Notebook。两边共 50 个相同题号、题面、输入约定与追问；第 09 课包括 K01–K14。原 `.py` 代码归入对应课程，Metal/CUDA 源码归入第 09 课。

使用 nbclient 为每份答案本启动独立 Python kernel，从头执行所有 Python 代码格，9/9 通过，输出已保存：

| 课程 | 执行代码格数 | 结果 |
| --- | --- | --- |
| 01 | 7 | PASS |
| 02 | 7 | PASS |
| 03 | 8 | PASS |
| 04 | 8 | PASS |
| 05 | 11 | PASS |
| 06 | 6 | PASS |
| 07 | 9 | PASS |
| 08 | 9 | PASS |
| 09 | 21 | PASS |

基础环境选择本机可用 MPS；树和采样题明确使用 CPU。答案本的核心 Python 定义直接在代码格中展示，同课按顺序复用；没有依赖其他课已运行的 kernel 状态。第 09 课通过 Swift verifier 的 `--only Kxx` 逐题 dispatch Metal，各题都保存了自己的核对输出；CUDA 代码仅在 Markdown 中展示，未编译、未启动、未验证。

练习本不执行：所有代码格为空、execution_count 为 null、无保存输出或隐藏实现。两边题面一致性、Notebook 格式、本地链接和原有学习者文件完整性另做结构检查。Notebook 中的内存快照和纸面成本计算不构成性能 benchmark；没有新增任何吞吐量或优化胜负结论。
