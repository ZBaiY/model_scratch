# Module 04 — Tree Models

## 学习目标

理解 CART、Decision Tree、Random Forest、Gradient Boosting、GBDT、histogram-based GBDT 的核心计算，以及 gradient/Hessian、split finding、feature binning、CPU/GPU parallelization、不规则计算与访存。

## 前置知识

已有概率统计与建模基础，能分析数组与硬件成本；依赖见 [ROADMAP.md](../../ROADMAP.md)。

## 核心问题

- 候选分裂搜索与节点数据组织如何决定成本？
- 树内、树间和 boosting 轮次间有哪些依赖与并行机会？
- 分箱改变哪些统计、近似误差与访存行为？
- 不规则访问为什么需要独立于 FLOPs 分析？

## 手搓任务

由学习者从可手工核对的回归树开始，独立实现核心分裂与预测，再逐步扩展到随机森林和梯度提升、直方图分裂。覆盖梯度与 Hessian 的适用目标；成熟库仅用于核对。

## 性能预测任务

预测股票数、特征数、树深、树数、bin 数对训练和推理成本的影响，区分精确搜索与近似搜索的比较条件。

## 建议实验

- 在相同数据与目标下比较分裂搜索方式。
- 分别改变特征数、深度和 bin 数，记录成本及预测变化。
- 比较可并行部分与串行依赖；有条件时测量 CPU/GPU 差异。

## 完成标准

能独立解释并实现核心树算法，核对分裂和预测；能估算搜索与存储成本、提出预测并验证，解释一种分箱或并行优化及其精度与硬件限制。
