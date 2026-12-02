# Module 05 — Neural Network Fundamentals

## 学习目标

连接 linear layer、MLP、activation、normalization、loss、manual backward、GEMM、batched matrix multiplication 与参数和中间张量成本。

## 前置知识

已有线性代数与微积分基础；训练和模块依赖见 [ROADMAP.md](../../ROADMAP.md)。

## 核心问题

- 每个矩阵维度的业务含义是什么？前向与反向分别需要哪些张量？
- 参数规模、激活规模与计算量如何随 batch、输入宽度和隐藏宽度变化？
- normalization 与横截面 loss 在哪些维度耦合样本？

## 手搓任务

由学习者独立实现最小 linear 与 MLP、所选 activation/normalization/loss 及手动反向传播；核对梯度，再以框架自动微分作 reference。用股票因子到横截面预测作为场景。

## 性能预测任务

估算主要 GEMM 的 FLOPs、参数与中间张量字节数、反向成本；预测 batch 和宽度变化，比较独立与 batched matrix multiplication 的计算组织。

## 建议实验

- 用可手工核对规模验证输出、梯度和归一化维度。
- 固定模型改变 batch，比较局部计算和训练吞吐量。
- 分别改变输入宽度、隐藏宽度和中间张量组织。

## 完成标准

能独立解释与实现核心层及反向传播，核对数值与梯度，估算参数和激活成本；能先预测再实验，解释一种矩阵计算优化及其适用形状或目标约束。

## 建议手搓清单与框架边界

基础阶段允许使用矩阵乘、索引、归约与逐元素算术；层的组合和指定的 backward 必须自行实现。nn.Linear、nn.Sequential、归一化模块与自动微分只作对应结果的 reference。底层 GEMM 的手写 Metal/CUDA 是后续独立任务，不能把调用矩阵乘记作手写 GEMM。

| 建议任务 | 独立完成的部分 | 核对与实验重点 |
| --- | --- | --- |
| Linear 前向与手动反向 | 输入、权重、bias 的维度和梯度组织 | 核对输入与全部参数梯度，包括 bias 的广播与归约 |
| 两层 MLP 与 activation | 自行组合层、保存反向所需数据并传播梯度 | 从 ReLU 开始，再选一种平滑激活；检查分支、缓存与数值边界 |
| Loss | 先独立实现 MSE，再选择一种分类或横截面目标 | 明确 sum/mean、mask、归一化和梯度尺度；横截面 IC 不以逐样本 loss 替代 |
| 稳定 softmax 与归一化 | 自行表达运算和梯度，至少完成 LayerNorm | 检查归一化轴、极端输入、epsilon 和累计精度；BatchNorm 可作状态与 batch 耦合扩展 |
| 数值梯度检查 | 自行选择可核对输入、扰动与误差指标 | 避开不可导点；将有限差分、手动梯度与 autograd 分别对照 |
| Batched 矩阵计算实验 | 自行组织相同数学计算的 batch/head 维度 | 估算前向与反向的 FLOPs、临时结果和复制；再测量 |

GPU kernel 重点候选见 [Module 09 的 K05–K07](../09-profiling-and-optimization/README.md#gpu-kernel-建议清单)：教学 GEMM、row-wise softmax、LayerNorm。Apple GPU 使用 Metal，NVIDIA GPU 使用 CUDA。先完成正确前向，之后选择 softmax 或 LayerNorm 之一扩展 backward；不要求一开始复刻成熟矩阵库或矩阵硬件内核。

## 教程与阅读指南

1. **[Backpropagation — Stanford CS231n](https://cs231n.github.io/optimization-2/)**：重点读 Patterns in backward flow 与 Gradients for vectorized operations，将数学导数连接到张量维度与计算图。先读说明，手动反向任务完成前暂不照抄示例实现。
2. **[Neural Networks: Learning — Stanford CS231n](https://cs231n.github.io/neural-networks-3/)**：重点读 Gradient checks、Sanity checks 和 Parameter updates，用于设计独立验证与排查梯度尺度；超参数搜索暂时略过。
3. **[Matrix Multiplication Background User's Guide — NVIDIA](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html)**：重点看矩阵维度、计算与访存成本、形状对性能的影响。文中的 GPU 性能案例仅作背景，不能代替自己的测量。
4. **[Layer Normalization — 原始论文](https://arxiv.org/abs/1607.06450)**：核对归一化定义与维度，结合本模块自行推导梯度；先不追求高性能 kernel。

## 课堂作业 Notebook

[打开本课练习本](exercises.ipynb)。一个 Notebook 包含本课的多道任务；每题保留推导、预测、实现、核对与追问的空白作答位置，不含答案。

- 05.01：Linear 的三个梯度分别是什么 shape？
- 05.02：MLP 反向需要哪些中间量？
- 05.03：Softmax 如何避免极端输入下失效？
- 05.04：LayerNorm 的归一化轴与梯度怎样对应？
- 05.05：MSE 与横截面 IC 的梯度依赖有什么不同？
