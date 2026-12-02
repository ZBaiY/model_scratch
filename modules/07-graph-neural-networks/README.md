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
