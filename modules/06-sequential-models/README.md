# Module 06 — Sequential Models

## 学习目标

理解 RNN、LSTM、GRU、BPTT、sequential dependency、temporal batching、hidden state management 与 recurrent computation 的并行化限制。

## 前置知识

能解释基础网络与训练图；依赖见 [ROADMAP.md](../../ROADMAP.md)。

## 核心问题

- 时间、股票与特征轴如何组织？哪些维度可并行？
- hidden state 的复用、重置和梯度边界如何影响语义？
- 滑动历史窗口之间有哪些重复编码，复用又受哪些条件限制？

## 手搓任务

由学习者独立实现可核对的 recurrent 单元与序列展开，再分别考察 LSTM、GRU 的状态与 BPTT。明确状态生命周期及时间信息边界。

## 性能预测任务

预测历史长度、股票 batch、隐藏宽度对计算、激活内存与关键路径的影响，评估多日路径重复编码的成本。

## 建议实验

- 单独改变时间长度或股票 batch，分析吞吐量变化。
- 比较不同时间数据组织，核对状态和梯度。
- 研究状态复用或截断的成本，并单独检查目标与梯度语义变化。

## 完成标准

能独立解释并实现核心单元、状态和 BPTT，验证数值与梯度；能估算序列成本、预测串行限制并设计实验，解释一种时序优化及语义或复用边界。
