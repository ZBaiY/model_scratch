# 学习路线

本文件是路线与模块依赖的唯一权威来源；实际完成情况见 [PROGRESS.md](PROGRESS.md)。下列顺序是建议，不是已完成状态。

## 路线与依赖

| 模块 | 前置模块 | 学习重点 |
| --- | --- | --- |
| [01 Tensor and Memory](modules/01-tensor-and-memory/README.md) | 无；已有数学与 Python 基础 | 数据组织与内存语义 |
| [02 CPU and GPU Execution](modules/02-cpu-and-gpu-execution/README.md) | 01 | 硬件执行、传输和并行 |
| [03 Training Mechanics](modules/03-training-mechanics/README.md) | 01、02；可与 05 交替 | 梯度、训练生命周期和资源 |
| [04 Tree Models](modules/04-tree-models/README.md) | 01、02 | 树学习的不规则计算 |
| [05 Neural Network Fundamentals](modules/05-neural-network-fundamentals/README.md) | 01、02；训练实验需 03 | 稠密计算与手动反向传播 |
| [06 Sequential Models](modules/06-sequential-models/README.md) | 03、05 | 时间依赖与状态管理 |
| [07 Graph Neural Networks](modules/07-graph-neural-networks/README.md) | 03、05；组合时间编码器时需 06 | 稀疏聚合、采样与目标约束 |
| [08 Transformer](modules/08-transformer/README.md) | 03、05；06 有助于比较 | Attention 的计算与内存组织 |
| [09 Profiling and Optimization](modules/09-profiling-and-optimization/README.md) | 01、02；综合优化需 03、05 和被优化模型模块 | 测量、瓶颈证据与优化验证 |

建议从 01 到 02 建立基础，再将 03 与 05 配合学习；04 可作为独立分支。随后学习 06、07、08，并在 09 汇总跨架构优化经验。基础计时与性能记录贯穿各模块，不必等到 09 才测量。

自定义 GPU kernel（Apple Metal、NVIDIA CUDA，或后续选择的 Triton）的学习安排在能够解释张量布局、同步、访存和 profiling 证据之后。Apple Silicon 可先用 PyTorch MPS 进行真实 GPU 张量与训练实验，再用 Metal 学习手写 kernel；NVIDIA 环境对应 CUDA。现阶段无需为了入门额外安装工具链；CPU、MPS/Metal、CUDA 的实验与纸面成本分析分别记录，证据不可混用。具体 kernel 选题见 [Module 09](modules/09-profiling-and-optimization/README.md#gpu-kernel-建议清单)。

## 各模块通用验收

每个模块都需要六类证据：独立解释、核心实现、计算与内存估算、运行前预测、验证实验、优化及局限的解释。执行过程遵循 [AGENTS.md](AGENTS.md)；通过证据链接更新进度，不以阅读量或模型数量替代验收。

## 建议的第一个任务

从 01 的二维“股票 × 因子”数据组织开始：先选择一个可手工核对的小规模，标明每个维度的语义、shape 与 dtype，估算元素数和存储字节数，并提出转置后布局与复制行为的预测。随后再由学习者决定实现与验证方式。

本条只定义任务入口，不包含答案；初始化期间不执行任务。
