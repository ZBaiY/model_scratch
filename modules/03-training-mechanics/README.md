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

## 建议手搓清单与框架边界

本模块应亲手组织训练生命周期。基础张量运算、自动微分和 DataLoader 可用于特定对照，但不能用 Trainer、高级训练封装或现成 optimizer 代替需要独立实现的训练组织和更新规则。手动层反向传播的任务见 [Module 05](../05-neural-network-fundamentals/README.md#建议手搓清单与框架边界)。

| 建议任务 | 独立完成的部分 | 核对与实验重点 |
| --- | --- | --- |
| 最小训练迭代 | 自行组织前向、loss、梯度、更新与梯度清理 | 核对一次参数更新；明确每类张量的生命周期 |
| SGD，再到 momentum 与 Adam | 使用基础张量运算独立表达更新和状态维护 | 框架 optimizer 只作数值对照；覆盖连续多步、状态初始化和更新计数 |
| 梯度累积 | 自行组织 microbatch、loss 统计和更新边界 | 比较完整 batch 的梯度与更新；写清 reduction、样本权重和目标是否可分解 |
| batch 构造 | 自行组织日期、股票、标签与有效样本 mask | 不将跨股票或跨日期的依赖隐含到随机 batching 中；横截面目标需单独验证 |
| 训练内存账本 | 自行估算参数、梯度、优化器状态、激活和临时结果 | 写清 dtype、存储共享和峰值时刻；用测量核对，不套固定倍数 |
| 最小数据迭代与预取对照 | 先自行组织同步 batching，再以 DataLoader 作对照 | 分开记录取数、搬运、计算、完整迭代与额外缓冲内存 |

进阶建议：在已验证的小网络上独立设计一次激活重算实验，再与框架 checkpoint 对照；先核对输出和梯度，特别注意随机状态与有状态层。混合精度阶段使用框架 AMP 观察数值和资源变化即可，不要求实现通用自动混合精度系统；使用 AMP 不替代上面的训练与更新实现。

GPU kernel 选题建议是 [Module 09 的 K08](../09-profiling-and-optimization/README.md#gpu-kernel-建议清单)：先做 SGD 更新 kernel，后续可扩展到 Adam 或多张量更新。Apple GPU 使用 Metal，NVIDIA GPU 使用 CUDA。只有在基础版本与 profiling 证据具备后再做；不要求为每个训练步骤写 kernel。

## 教程与阅读指南

先读计算图与参数更新，再看内存、精度和数据加载专题。以下资料以 PyTorch 官方文档和教程为主；先阅读机制说明和图示，完整训练示例留作查阅，不作为本模块手搓任务的参考答案。

1. **[Autograd Mechanics — PyTorch](https://docs.pytorch.org/docs/stable/notes/autograd.html)**：推荐开篇。先读 How autograd encodes the history、Saved tensors、Locally disabling gradient computation 和 In-place operations with autograd。对应动态计算图、反向依赖、梯度记录范围与原地修改约束；多线程和复数自动微分暂时略过。
2. **[torch.optim — PyTorch](https://docs.pytorch.org/docs/stable/optim.html)**：作为参数更新的查阅入口，重点看 How to use an optimizer、Taking an optimization step，以及 Optimizer.zero_grad 和 Optimizer.state_dict 的说明。关注梯度、参数更新与优化器状态之间的边界，暂时不需要遍历所有优化算法和学习率调度器。
3. **[Hooks for Autograd Saved Tensors — PyTorch 教程](https://docs.pytorch.org/tutorials/intermediate/autograd_saved_tensors_hooks_tutorial.html)**：重点读开头关于反向传播为何需要保存张量、这些张量为何占用内存的解释。先建立 activation memory 的直觉，后面的 hooks、自定义打包与卸载实现可暂时跳过。
4. **[Current and New Activation Checkpointing Techniques in PyTorch — 官方博客](https://pytorch.org/blog/activation-checkpointing-techniques/)**：重点读 Activation Memory Basics、Activation Checkpointing，以及速度与内存权衡图。先理解保存与重算如何改变训练资源需求；Selective Activation Checkpoint 和 Memory Budget API 等进阶部分留作后续查阅。
5. **[Automatic Mixed Precision — PyTorch 教程](https://docs.pytorch.org/tutorials/recipes/recipes/amp_recipe.html)**，配合 **[Automatic Mixed Precision Examples](https://docs.pytorch.org/docs/stable/notes/amp_examples.html)**：前者用于了解 autocast、gradient scaling 及测量注意事项；后者重点查阅 Working with Scaled Gradients 下的 Gradient accumulation，关注累积过程与更新边界的约束。示例中的有效 batch 讨论不能直接视为本仓库横截面 IC、排序或组合目标的等价性证明，目标与 batching 的关系仍需独立分析。
6. **[Data Loading Optimization in PyTorch — 官方教程](https://docs.pytorch.org/tutorials/intermediate/intermediate_data_loading_tutorial.html)**：重点看 worker、prefetch、persistent workers，以及数据传输与计算重叠的机制。结合 **[torch.utils.data 文档](https://docs.pytorch.org/docs/stable/data.html)** 中的 batch_sampler、collate_fn、prefetch_factor 和 persistent_workers 查阅 batching 与预取接口。文中的合成数据性能结果仅代表其设定，自己的瓶颈和 worker 配置需要测量验证。

建议先读第 1、2 项，再读第 3、4 项形成训练内存的整体图景；混合精度、梯度累积和数据预取在完成最小训练过程后分别阅读与实验。计时方法沿用 [Module 02 的阅读指南](../02-cpu-and-gpu-execution/README.md#教程与阅读指南)。

## 课堂作业 Notebook

[打开本课练习本](exercises.ipynb)。一个 Notebook 包含本课的多道任务；每题保留推导、预测、实现、核对与追问的空白作答位置，不含答案。

- 03.01：能独立组织一次完整训练吗？
- 03.02：SGD、momentum、Adam 多维护了哪些状态？
- 03.03：梯度累积何时等价于完整 batch？
- 03.04：反向传播究竟必须保存哪些前向量？
