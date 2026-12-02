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
