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

## 建议手搓清单与框架边界

允许使用基础矩阵乘、索引、逐元素运算与归约；attention、head 组织、mask 和基础块由学习者独立表达。nn.MultiheadAttention、nn.Transformer、框架 SDPA 与 FlashAttention 实现只作 reference。调用 SDPA 不能记为手写 attention 或 FlashAttention。

| 建议任务 | 独立完成的部分 | 核对与实验重点 |
| --- | --- | --- |
| 单头 scaled dot-product attention | 自行组织投影后的输入、分数、归一化与输出 | 在小规模上手工核对；区分时间 token 与股票 token 的语义 |
| Mask 与稳定性 | 自行组织 causal、padding 和有效样本规则 | 覆盖极端分数和全屏蔽行的行为约定；检查未来信息与梯度 |
| 多头与位置表示 | 自行组织 batch/head/token/feature 轴和一种位置表示 | 核对 reshape/transpose、存储复制和 head 合并 |
| Transformer 基础块 | 自行组合 attention、FFN、residual 与 normalization | 明确所选结构约定；以已手搓的基础层为部件，不使用完整 Transformer 封装 |
| Attention 梯度 | 独立推导并实现最小单头 attention 的手动 backward | 对照有限差分和 autograd；包含 mask 与各输入梯度，多头通过组合验证 |
| 内存高效前向（进阶） | 在基础张量层面独立尝试分块与跨块归一化的计算组织 | 与完整分数矩阵版本核对输出，记录落地张量、读写量和重算 |

后续 GPU kernel 综合选题见 [Module 09 的 K14](../09-profiling-and-optimization/README.md#gpu-kernel-建议清单)：先有教学 attention，再尝试保留精确数学定义的 tiled attention 前向。Apple GPU 使用 Metal，NVIDIA GPU 使用 CUDA。完整 FlashAttention backward、dropout、矩阵硬件与多架构调优属于挑战任务，不作为起步要求。没有自定义 kernel 时也可先研究 IO 成本，但基础张量分块的速度不能直接代表融合 kernel 的性能。

## 教程与阅读指南

1. **[Attention Is All You Need — 原始论文](https://arxiv.org/abs/1706.03762)**：重点读 Attention、Multi-Head Attention、位置编码和基础块结构。先标注每个轴、mask 和计算边界，再独立实现；完整翻译训练不在最小任务范围内。
2. **[FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness — 原始论文](https://arxiv.org/abs/2205.14135)**：在普通 attention 完成后阅读内存层次、IO 成本与重算思想。先看动机和成本分析，自己尝试组织后再对照算法细节，避免把论文伪代码直接作为手搓起点。
3. **[Scaled Dot Product Attention — PyTorch 教程](https://docs.pytorch.org/tutorials/intermediate/scaled_dot_product_attention_tutorial.html)**：只在自己的 attention 正确后作成熟实现对照，关注后端、输入限制、mask 与测量条件；不以 API 调用替代核心任务。

## 课堂作业 Notebook

[打开本课练习本](exercises.ipynb)。一个 Notebook 包含本课的多道任务；每题保留推导、预测、实现、核对与追问的空白作答位置，不含答案。

- 08.01：Attention 的前向与手动反向怎样连接？
- 08.02：Mask 与位置表示分别约束了什么？
- 08.03：多个 head 与 Transformer 基础块如何组织？
- 08.04：能不保存完整概率矩阵计算 attention 吗？
