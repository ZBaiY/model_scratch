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

## 建议手搓清单与框架边界

可以使用基础数组、排序与随机数；分裂评价、节点样本组织、建树和预测由学习者独立完成。scikit-learn、XGBoost、LightGBM 用作对照，不以 fit/predict 的调用作为手搓证据。

| 建议任务 | 独立完成的部分 | 核对与实验重点 |
| --- | --- | --- |
| 单特征回归树桩 | 候选阈值、分裂评价与叶节点预测 | 用小样本手工核对；覆盖重复值、空分支限制和相同增益 |
| 多特征 CART 回归树 | 节点划分、停止条件、训练数据索引与推理 | 比较不同节点组织的分配、复制与访问成本 |
| 随机森林 | bootstrap、特征抽样、树集合与预测聚合 | 固定随机性；分析树间并行与内存复用，不要求分布式实现 |
| 最小 GBDT | 自行组织 boosting 轮次、目标统计与树的贡献 | 先核对平方误差目标，再选适用目标验证 gradient/Hessian；区分不同叶值与正则化约定 |
| Histogram 分裂 | 自行组织训练集分箱、节点统计和候选分裂评价 | 检查 bin 边界、统计守恒、分箱拟合的时间边界及近似误差 |

建议从树桩推进到小树，再研究集成与直方图。GPU kernel 后续候选是 [Module 09 的 K09](../09-profiling-and-optimization/README.md#gpu-kernel-建议清单)：节点直方图统计；前缀扫描和候选分裂评价可作扩展。Apple GPU 使用 Metal，NVIDIA GPU 使用 CUDA。先复现一个热点，不要求实现完整 GPU GBDT 框架。

## 教程与阅读指南

先读机制和计算组织，资料中的完整算法与源码在独立实现遇到明确问题后再按需查阅。

1. **[Decision Trees — scikit-learn](https://scikit-learn.org/stable/modules/tree.html)**：重点看 Regression、Mathematical formulation、Complexity 与 Tips on practical use，核对 CART 的目标和成本假设；示例模型调用只作 reference。
2. **[Introduction to Boosted Trees — XGBoost](https://xgboost.readthedocs.io/en/stable/tutorials/model.html)**：阅读目标函数、树集合、树结构评价与分裂相关讨论。重点辨认训练目标、正则化及 gradient/Hessian 的角色，不先照搬建树过程。
3. **[Features — LightGBM](https://lightgbm.readthedocs.io/en/stable/Features.html)**：读 Optimization in Speed and Memory Usage 与直方图、树生长方式的说明；分布式与高级特性暂时略过。关注统计、数据组织与内存，而非只比较库的训练速度。

## 课堂作业 Notebook

[打开本课练习本](exercises.ipynb)。一个 Notebook 包含本课的多道任务；每题保留推导、预测、实现、核对与追问的空白作答位置，不含答案。

- 04.01：从树桩到小 CART，分裂搜索怎样组织？
- 04.02：随机森林中，哪些工作可以独立进行？
- 04.03：Gradient/Hessian 怎样进入 boosting 的一轮？
- 04.04：Histogram 分箱改变了什么？
