# Module 07 — Graph Neural Networks

## 学习目标

覆盖 graph representation、adjacency matrix、edge list、sparse representation、message passing、GCN、GraphSAGE、GAT、gather/scatter、neighbor aggregation、full-batch 与 sampling-based training、neighbor explosion、redundant computation、graph batching、sparse computation，以及 sampling 对目标与表现的影响。

## 前置知识

理解基础网络、梯度、布局与访存；组合时间编码器的前置要求见 [ROADMAP.md](../../ROADMAP.md)。

## 核心问题

- 节点、边、特征与邻居索引如何组织，怎样核对聚合语义？
- 稀疏访问、重复节点和多层邻居展开分别产生什么成本？
- 图采样怎样影响归一化、横截面 loss、训练分布和模型表现？
- Temporal Encoder 与图聚合之间是否存在冗余计算？

## 手搓任务

由学习者在有限邻居的小图上独立实现消息聚合，逐步核对 GCN、GraphSAGE、GAT 的核心计算；再研究完整图、采样与图 batching 的组织。框架只作 reference。

## 性能预测任务

估算节点、边、特征及中间消息的存储与读写量；预测层数、邻居数、重复采样和 batch 对端到端训练的影响，注明训练目标可比性。

## 建议实验

- 在相同图上比较稠密与稀疏表示及聚合成本。
- 单独改变邻居数、层数或特征宽度，测量内存与时间。
- 比较 full-batch 与采样时同时检查目标、表现和重复编码成本，避免仅以单步速度判断效率。

## 完成标准

能独立解释并实现核心消息传递及代表性模型运算，验证聚合与梯度；能估算稀疏与采样成本、预测并验证性能，解释一种优化及其对目标和模型表现的限制。

## 建议手搓清单与框架边界

可以使用基础张量操作、索引、矩阵乘和基础 scatter 作为模型层面的工具；图结构组织、消息定义、归一化与采样逻辑由学习者独立完成。PyG/DGL 的卷积层、聚合器和采样器只作 reference。调用 scatter 不代表已实现其底层并行 kernel，后续需另做专项任务。

| 建议任务 | 独立完成的部分 | 核对与实验重点 |
| --- | --- | --- |
| 小图表示与转换 | 自行组织邻接矩阵、edge list、CSR 的节点与边索引 | 有向边约定、自环、重复边、孤立点、空邻居和排序 |
| 邻居 sum/mean 聚合 | 先用可核对的小图独立组织逐节点版本，再组织张量版本 | 核对输出与梯度；显式估算边级消息是否物化 |
| GCN 与 GraphSAGE | 各自实现代表性层与最小多层组合 | 写清归一化、self 信息、邻居顺序及 full-batch/sampled 定义 |
| GAT | 自行表达边打分、每个目标节点邻域内归一化和加权聚合 | 核对分组 softmax、mask、多头与梯度，不把所有边当作一个归一化组 |
| 邻居采样与 graph batching | 自行组织有限邻居抽样、节点重编号、子图和目标节点 | 统计多层邻居增长、重复节点和重复编码；核对 loss 所覆盖的横截面 |
| Temporal Encoder + 图 | 自行连接股票历史编码与图层，记录编码次数 | 检查缓存是否跨参数更新、跨日期或改变计算图；同时比较目标与端到端吞吐量 |

GPU kernel 选题见 [Module 09 的 K10–K12](../09-profiling-and-optimization/README.md#gpu-kernel-建议清单)：gather/scatter-add、CSR 邻居聚合、分段 softmax。Apple GPU 使用 Metal，NVIDIA GPU 使用 CUDA。建议优先完成一个邻居聚合 kernel；覆盖重复目标、度数不均与空邻居，观察竞争、原子累加与数值次序，不只报告平均度数。

## 教程与阅读指南

1. **[Stanford CS224W — 课程主页](https://web.stanford.edu/class/cs224w/index.html)**：先选择 GNN/message passing 与 scalable GNN/sampling 主题的讲义，阅读邻域计算图和规模分析。课程作业可能包含完整模型调用，先看概念与图示。
2. **[Semi-Supervised Classification with Graph Convolutional Networks — GCN 原始论文](https://arxiv.org/abs/1609.02907)**：重点看层定义、归一化与计算成本；先实现小图核心，再对照作者实现。
3. **[Inductive Representation Learning on Large Graphs — GraphSAGE 原始论文](https://arxiv.org/abs/1706.02216)**：重点看聚合与邻居采样的组织，区分模型定义、训练抽样和推理计算。
4. **[Graph Attention Networks — GAT 原始论文](https://arxiv.org/abs/1710.10903)**：重点看边注意力、邻域归一化与多头组织，结合自身边表标注中间张量，不要求复现论文的完整数据集实验。

## 课堂作业 Notebook

[打开本课练习本](exercises.ipynb)。一个 Notebook 包含本课的多道任务；每题保留推导、预测、实现、核对与追问的空白作答位置，不含答案。

- 07.01：边表、CSR 与聚合语义如何核对？
- 07.02：GCN 与 GraphSAGE 的邻居统计相同吗？
- 07.03：GAT 的 softmax 究竟在哪些边之间进行？
- 07.04：减少邻居数一定提高完整训练效率吗？
