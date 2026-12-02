# Module 03 — Training Mechanics

## 学习目标

掌握 forward/backward、计算图、自动微分、gradient accumulation、batch construction、optimizer step、activation memory、gradient checkpointing、mixed precision、data loading 与 prefetching 的计算组织。

## 前置知识

理解张量与执行模型，熟悉微积分和梯度；与基础网络模块的配合方式见 [ROADMAP.md](../../ROADMAP.md)。

## 核心问题

- 反向传播依赖哪些前向数据？参数、梯度、优化器状态与激活何时存活？
- 累积梯度与扩大 batch 在什么条件下具有不同语义？
- checkpointing、混合精度、预取分别改变哪些资源和数值约束？
- 横截面目标允许怎样构造 batch？

## 手搓任务

由学习者独立组织一个最小可核对训练过程，明确前向、梯度、更新与数据加载边界，检查梯度与参数更新的正确性，不调用高级训练封装替代核心组织。

## 性能预测任务

估算训练各阶段成本与峰值内存，预测 batch size、梯度累积、checkpointing 和精度变化的影响，注明目标等价性条件。

## 建议实验

- 分别测量加载、前向、反向、更新及完整迭代。
- 控制有效 batch 和目标定义，比较累积方式。
- 分别改变激活保存策略、dtype 或预取方式，检查正确性与吞吐量。

## 完成标准

能独立解释和实现训练生命周期、验证梯度与更新、估算各类状态内存；能记录预测并设计控制变量实验，解释至少一种训练优化及其数值或目标限制。
