# Module 01 — Tensor and Memory

## 学习目标

连接 tensor shape、stride、layout 与实际存储；理解 contiguous/non-contiguous、view/copy、reshape/transpose、broadcasting、indexing/gather/scatter、分配与生命周期、数据类型与精度、向量化及其代价。

## 前置知识

已有数组、线性代数和 Python 基础；模块依赖见 [ROADMAP.md](../../ROADMAP.md)。

## 核心问题

- 维度语义与物理布局有什么关系？相同 shape 能否对应不同访问代价？
- 哪些变换共享存储，哪些产生复制或新分配？临时结果何时释放？
- 广播与向量化如何改变中间数据、读写量和峰值内存？dtype 如何影响精度？

## 手搓任务

由学习者独立探索“股票 × 因子”和“日期 × 股票 × 因子”的最小数据操作，验证布局变换、索引、聚合与存储关系。使用底层张量操作，不以高级模型接口替代。先完成可手工核对的小规模，再扩大尺寸。

## 性能预测任务

运行前估算元素数、字节数、主要读写量及临时张量；预测转置、改变 dtype 和扩大规模对时间与峰值内存的影响。

## 建议实验

- 在相同逻辑数据下比较不同布局的遍历与聚合。
- 比较索引方式和向量化方式对复制、分配和内存峰值的影响。
- 单独改变股票数、因子数或 dtype，核对预测。

## 完成标准

能独立解释并实现核心操作，核对数值与存储关系，估算成本，先预测再测量；能用证据解释至少一种布局或向量化优化及其局限。记录证据后再更新进度。

## 建议手搓清单与框架边界

本模块重点是独立组织数据操作和验证存储语义。可以使用 NumPy/PyTorch 的基础数组、索引和算术；不要求重写数组库或内存分配器。仅运行现成示例不作为实现证据。

| 建议任务 | 独立完成的部分 | 核对与实验重点 |
| --- | --- | --- |
| shape、stride 与 offset 的纸面地址核对 | 为二维与三维小张量标注逻辑索引和存储位置 | 包含切片、转置、非连续布局；注明 stride 的计量单位 |
| 布局与复制观察 | 自行组织切片、转置、reshape、显式复制的对照 | 共享存储、修改传播与复制成本，不能只比较 shape |
| 横截面因子统计与标准化 | 自行组合基础操作，明确日期、股票、因子轴 | 核对聚合维度、广播、缺失值约定及最大中间张量 |
| 索引和消息收集的微型实验 | 自行组织普通切片、索引数组、重复索引的数据选择 | 输出顺序、复制、重复元素和后续写入语义 |
| 循环与向量化对照 | 在可手工核对的小规模上独立表达相同运算 | 扩大规模前预测临时分配、读写量和峰值内存 |

先完成 CPU/基础张量版本。自定义 GPU kernel 的 copy、transpose、reduction 候选见 [Module 09 kernel 清单](../09-profiling-and-optimization/README.md#gpu-kernel-建议清单)，Apple GPU 可用 Metal、NVIDIA GPU 可用 CUDA；进入条件与安排遵循 [ROADMAP.md](../../ROADMAP.md)。

## 教程与阅读指南

建议按以下顺序阅读，先看前两份即可开始探索。资料中的通用示例可用于理解概念；查看输出前先自行预测，不把参考示例作为本模块任务的完成证据。

1. **[PyTorch Internals — Edward Z. Yang](https://blog.ezyang.com/2019/05/pytorch-internals/)**：推荐开篇。前半部分用图连接逻辑 shape 与物理存储，介绍 stride、offset、view 和 storage。读到开始介绍算子 dispatch 的地方即可，框架源码和 autograd 暂时跳过。文章发表于 2019 年，适合建立直觉；具体 API 行为以当前官方文档为准。
2. **[Tensor Views — PyTorch 官方文档](https://docs.pytorch.org/docs/stable/tensor_view.html)**：对应共享存储、连续性、转置，以及 view、reshape 和索引的行为。篇幅短，适合作为上一篇的配套阅读和后续查阅入口。
3. **[Copies and Views — NumPy 官方教程](https://numpy.org/doc/stable/user/basics.copies.html)**：从熟悉的 NumPy 出发，梳理数据缓冲区与元数据、切片与高级索引、reshape 与复制。
4. **[Broadcasting — NumPy 官方教程](https://numpy.org/doc/stable/user/basics.broadcasting.html)**：通过配图理解广播规则，并阅读广播何时导致内存使用低效的讨论，对应 broadcasting、向量化及其代价。
5. **[Efficient PyTorch: Tensor Memory Format Matters — PyTorch 官方博客](https://pytorch.org/blog/tensor-memory-format-matters/)**：放到后面读。重点看前半部分的行列存储、遍历顺序和 CPU cache 实验；后半部分的视觉模型与 XNNPACK 暂时略过。关注作者如何用测量解释布局的性能影响，不将文中的加速比例推广到自己的环境。

## 课堂作业 Notebook

[打开本课练习本](exercises.ipynb)。一个 Notebook 包含本课的多道任务；每题保留推导、预测、实现、核对与追问的空白作答位置，不含答案。

- 01.01：逻辑索引如何对应存储地址？
- 01.02：哪些操作共享存储，哪些会复制？
- 01.03：怎样沿股票轴标准化因子？
- 01.04：向量化省去了什么，又可能增加什么？
