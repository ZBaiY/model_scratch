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

## 建议手搓清单与框架边界

允许使用基础矩阵乘和逐元素操作；recurrent 单元、时间展开、状态管理及指定的反向传播由学习者完成。nn.RNN、nn.LSTM、nn.GRU 和成熟后端只作 reference，不作为核心实现。

| 建议任务 | 独立完成的部分 | 核对与实验重点 |
| --- | --- | --- |
| 单步 vanilla RNN | 输入、上一状态、下一状态和输出的组织 | 小规模核对 shape、初态、输出与状态语义 |
| 序列展开与手动 BPTT | 在短序列上独立表达时间展开与梯度传播 | 核对输入、初始状态和共享参数的梯度，再用 autograd 对照 |
| LSTM 与 GRU | 分别实现单步与序列前向，检查各类状态 | 核对门的约定和参数映射；两者均检查梯度，至少选择一种完成手动单步 backward 并接入时间展开 |
| Temporal batching | 自行组织日期、股票、路径、mask 和状态重置 | 覆盖变长或缺失路径；避免将不同股票状态混用 |
| 截断与滑动窗口实验 | 自行控制状态保留、梯度边界与窗口取数 | 区分完整与截断 BPTT；核对状态复用、参数变化和时间可用性条件 |
| 重复编码账本 | 统计相邻窗口、重复股票路径的编码次数 | 比较局部 cell 时间与完整序列吞吐量，不预设复用保持模型语义 |

GPU kernel 后续选题见 [Module 09 的 K13](../09-profiling-and-optimization/README.md#gpu-kernel-建议清单)：单步 recurrent cell 的门与逐元素融合。Apple GPU 使用 Metal，NVIDIA GPU 使用 CUDA。先把 GEMM 与逐元素成本分开测量；不要求实现完整成熟 RNN 后端，也不把时间依赖假定为可直接并行。

## 教程与阅读指南

1. **[Recurrent Neural Networks — Dive into Deep Learning](https://d2l.ai/chapter_recurrent-neural-networks/rnn.html)**：先读 hidden state、参数共享和序列计算图，重点标注时间与 batch 的不同角色；已有数学背景可快速略读动机。
2. **[Backpropagation Through Time — Dive into Deep Learning](https://d2l.ai/chapter_recurrent-neural-networks/bptt.html)**：阅读时间展开、梯度依赖与截断相关讨论，供独立推导与检查使用。
3. **[Gated Recurrent Networks — Dive into Deep Learning](https://d2l.ai/chapter_recurrent-modern/lstm.html)**：阅读 LSTM/GRU 的门、状态和依赖图；书中实现代码留到自己完成对应单元后再对照。
4. **[Matrix Multiplication Background User's Guide — NVIDIA](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html)**：结合 recurrent 层的矩阵形状阅读，思考 batch、隐藏宽度与时间依赖各自限制什么资源；工具链与优化不作为本模块起点。

## 课堂作业 Notebook

[打开本课练习本](exercises.ipynb)。一个 Notebook 包含本课的多道任务；每题保留推导、预测、实现、核对与追问的空白作答位置，不含答案。

- 06.01：RNN 的共享权重梯度来自哪些时刻？
- 06.02：LSTM 的 cell gradient 有几条来源？
- 06.03：GRU 的 reset-before 与 reset-after 能直接交换参数吗？
- 06.04：状态保留、重置与截断 BPTT 有何区别？
