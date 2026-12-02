# Module 08 — Transformer

## 学习目标

理解 attention、multi-head attention、positional encoding、masking、feed-forward network、residual connection、normalization、attention complexity、intermediate tensor materialization、FlashAttention 的计算组织原理及 memory-efficient attention。

## 前置知识

理解基础网络、训练图与内存成本；依赖见 [ROADMAP.md](../../ROADMAP.md)。学习计算组织原理不要求先写自定义 kernel。

## 核心问题

- 时间或股票作为 token 时，注意力矩阵的维度与含义是什么？
- 各头与 batch 如何组织，哪些中间张量主导存储？
- mask、位置表示和归一化如何约束数据可用性与梯度？
- 减少中间数据落地如何影响读写、重计算及数值误差？

## 手搓任务

由学习者独立构造最小 attention、多头组织与 Transformer 基础块，核对 mask、输出和梯度，再分析内存高效 attention 的组织原理。不得直接调用高级模型接口作为完成证据。

## 性能预测任务

估算 token 数、head 数和特征宽度对应的 FLOPs、中间存储与反向成本，预测长度变化及不同 attention 组织的时间和显存表现。

## 建议实验

- 分别改变序列长度、batch 和 head 组织。
- 区分注意力、FFN 与完整训练成本。
- 对比成熟 reference 的内存高效方案时检查数值、mask 和计时边界，分析 FlashAttention 适用条件。

## 完成标准

能独立解释并实现核心 attention 与基础块，验证输出和梯度，估算主要中间张量；能先预测再验证，解释一种内存高效组织及硬件、形状和数值限制。
