# Module 09 — Profiling and Optimization

## 学习目标

理解 CPU/GPU profiling、PyTorch Profiler、GPU utilization、peak memory、memory bandwidth、kernel execution time、data loading bottleneck、roofline model 与 end-to-end throughput；后期接触 Metal/CUDA 或 Triton 基础计算模型。

## 前置知识

需要可核对的学习者实现、张量与执行直觉；具体依赖见 [ROADMAP.md](../../ROADMAP.md)。Metal/CUDA/Triton 不作为初期门槛。

## 核心问题

- 如何把局部热点与完整训练关键路径连接起来？
- 高利用率是否足以证明效率，带宽或计算限制需要哪些证据？
- 采样、同步、预热与 profiling 本身会怎样影响测量？
- 优化能否保留正确性与目标，并在不同规模下成立？

## 手搓任务

由学习者为一个已有最小实现独立建立可重复的测量流程，定位成本并验证一个优化假设；具备充分证据后再按设备选择 Metal、CUDA 或后续 Triton 的最小计算任务。

## 性能预测任务

在 profiling 前画出预期时间与内存成本分布，估算 roofline 相关成本边界，预测热点改善对端到端吞吐量的影响及上限。

## 建议实验

- 对齐 CPU 时间线、设备 kernel、搬运、同步与加载证据。
- 固定输入与环境，每次只改变一个主要因素。
- 对优化前后同时验证数值、内存、局部时间和完整训练吞吐量。

## 完成标准

能独立解释测量范围与时间线，实现可核对测量流程，估算主要成本并作出预测；能用控制变量与 profiling 支持或否定瓶颈假设，解释至少一种优化及局限，不以指标单点改善代替完整效率判断。

## 建议手搓清单与框架边界

Profiler、计时 API、数值参考与成熟计算库可以使用；实验设计、被研究的核心实现、性能预测和优化修改由学习者完成。不要求重写 profiler、CUDA runtime、内存分配器或通用训练框架。torch.compile、cuBLAS、cuDNN 等可作成熟性能参考，其结果不记为学习者的 kernel 实现。

| 建议任务 | 独立完成的部分 | 核对与实验重点 |
| --- | --- | --- |
| 可复现计时 | 自行组织输入、预热、重复统计、同步与边界 | 分开记录 host、设备、搬运、初始化与端到端成本 |
| 训练时间与内存账本 | 自行标记数据加载、前向、反向、更新及等待 | 对照时间线与内存记录，检查重叠、异步与测量扰动 |
| 成本模型与瓶颈假设 | 自行估算 FLOPs、字节数、算术强度和可达边界 | 明确 dtype、缓存/DRAM 统计边界、硬件规格与实测带宽的区别 |
| 单变量优化 | 根据证据选择一个实现、布局或执行组织变化 | 数值验证后再计时，同时记录局部收益和端到端吞吐量 |
| 自定义 kernel 对照 | 选择下表中的具体任务并独立完成实现与优化 | 朴素版、自行优化版、成熟 reference 使用相同语义和测量边界 |

## GPU kernel 建议清单

建议亲手写代表性 kernel，建立从张量操作到硬件执行的联系。以下是本模块的选题清单，不是立即全部完成的前置要求；学习顺序和依赖以 [ROADMAP.md](../../ROADMAP.md) 为准。

进入前应能独立核对布局与存储、估算主要读写量、解释 host/device 数据流与同步，并读懂最小 profiling 时间线。完成基础张量版本后，Apple GPU 使用 Metal Shading Language，NVIDIA GPU 使用 CUDA C++；Triton 可作为后续另一种表达方式，不要求同时学习多套工具。CPU/纸面分析、MPS 基础算子、Metal kernel、Triton kernel、CUDA C++ kernel 的证据分别记录，不能混称。下表数学任务可复用，threadgroup/block、SIMD-group/warp、内存与同步按硬件分别核对。

| 编号 | 建议 kernel | 对应主题 | 独立验证与性能问题 | 建议优先级 |
| --- | --- | --- | --- | --- |
| K01 | Device copy 与 vector add | 执行、带宽、索引边界 | 非整齐长度、无效访问、规模变化；区分设备访存与 H2D/D2H 搬运 | 入门优先 |
| K02 | 矩阵 transpose | 布局、coalescing、shared memory | 非方阵与边界；比较实际落地的转置，不能拿元数据 view 当同义 reference | 入门优先 |
| K03 | Sum/max 与按行归约 | 线程协作、同步、数值次序 | 小长度、大长度、非整齐形状和空输入约定；同步范围是否正确 | 入门优先 |
| K04 | 简单逐元素运算融合 | 启动开销、中间存储 | 同一运算的分离与融合版本；核对 dtype、别名、读写量与小/大规模变化 | 入门优先 |
| K05 | 教学 GEMM | 数据复用、算术强度、分块 | 先有正确最小版，再独立优化；覆盖矩形与边界，不以追平 cuBLAS 为目标 | 稠密计算重点 |
| K06 | Row-wise softmax | 归约、数值稳定性、融合 | 不同宽度、极端值、mask 约定；可扩展 backward | 稠密计算重点 |
| K07 | LayerNorm | 统计归约、累计精度、参数广播 | 明确方差定义、epsilon 与 dtype；可扩展 backward，避免只测前向就推断训练收益 | 稠密计算重点 |
| K08 | SGD 更新，进阶 Adam/多张量更新 | 优化器状态、带宽、融合 | 多步更新、状态精度、参数规模与多小张量；比较完整 optimizer step | 训练专题 |
| K09 | 节点 histogram 统计 | 树模型、不规则写入、竞争 | gradient/Hessian 与计数守恒、bin 分布、竞争；scan 与分裂评价可作扩展 | 树模型专题 |
| K10 | Gather 与 scatter-add | 稀疏访问、重复索引、原子操作 | 重复目标、索引分布、竞争与浮点累加次序；不要承诺逐位一致 | 图计算入门 |
| K11 | CSR 邻居聚合 | 稀疏归约、度数不均、消息内存 | sum/mean 语义、孤立点、重复边与度数分布；重点核对边级临时张量 | 图计算重点 |
| K12 | Segmented softmax | GAT、变长分组归约 | 每个节点独立归一化、空分组、大度数、稳定性与负载分布 | 图计算进阶 |
| K13 | 单步 recurrent cell 逐元素融合 | RNN/LSTM/GRU、状态与启动成本 | 先固定 GEMM 的边界；核对状态和完整序列时间，不将融合等同消除时间依赖 | 时序专题 |
| K14 | Tiled attention 前向 | Attention、IO、跨块归一化 | 先验证教学版本，再研究内存高效组织；核对 mask、非整齐长度、误差与中间存储 | 综合挑战 |

建议优先完成 K01–K04，再选择 K05–K07，并按正在研究的模型挑选 K08–K13。K14 留到普通 attention、GEMM、归约与 profiling 均有证据后；完整 FlashAttention backward、Tensor Core GEMM、异步流水和多 GPU kernel 暂不列为基础要求。

每项先写自己的规格：输入/输出 shape、stride、dtype、数学定义、边界约定与容差。先独立实现并验证数值，再在性能运行前使用 [实验模板](../../experiments/TEMPLATE.md) 记录规模、主要分配与复制、读写量、时间和峰值内存预测；之后测量、解释偏差、提出一个优化假设并做控制变量实验。实际瓶颈与收益必须由证据支持，不将本表的研究问题当作测量结论。

性能对照需区分 kernel-only 与端到端，注明编译、分配、搬运是否计入，以及硬件、软件、预热、同步和统计方法。研究 backward 或训练优化时，除局部 kernel 外还需核对梯度、参数更新及完整迭代。MPS/Metal 是有效 GPU 实测；没有 NVIDIA GPU 时只将 CUDA 部分保留未测，不能据此忽略 Apple GPU。

## 教程与阅读指南

先读测量与时间线，再按所选 kernel 查阅硬件与集成文档。包含完成实现的教程只作后续 reference；先读接口、图示和约束，再独立尝试，不直接复制优化 kernel。

1. **[PyTorch Benchmark](https://docs.pytorch.org/tutorials/recipes/recipes/benchmark.html)** 与 **[PyTorch Profiler](https://docs.pytorch.org/tutorials/recipes/recipes/profiler_recipe.html)**：用于建立计时、算子、shape、内存和时间线之间的对应。基础计时方法也见 [Module 02](../02-cpu-and-gpu-execution/README.md#教程与阅读指南)。
2. **[Nsight Systems User Guide — NVIDIA](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)**：按需查阅 CUDA tracing、时间线、NVTX 与 profiling 范围，用于观察 host 提交、kernel、传输和等待；不必通读全部功能。
3. **[Nsight Compute Profiling Guide — NVIDIA](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)**：有明确 kernel 热点后阅读指标与 Roofline 分析，辨认访存、计算、资源约束及采集方法对结论的影响。
4. **[CUDA Programming Model](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html)** 与 **[CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html)**：对应 thread/block/warp、同步、访存、带宽和 coalescing；结合 K01–K07 按题查阅，优化示例留到自己的最小版完成后再比较。
5. **[Custom C++ and CUDA Operators — PyTorch 教程](https://docs.pytorch.org/tutorials/advanced/cpp_custom_ops.html)**：需要将自己的 CUDA kernel 接入 PyTorch 时查阅构建、注册、正确性检查与 autograd 集成边界。注册检查不能代替数值与梯度正确性验证，也不必为早期实验引入完整工程框架。
6. **[FlashAttention 原始论文](https://arxiv.org/abs/2205.14135)**：仅作为 K14 的后期资料；先读 IO 动机与成本，再在独立尝试后对照算法，不作为 CUDA 入门的第一项。
7. **[Metal Developer Tools — Apple](https://developer.apple.com/metal/tools/)** 与 **[Apple GPU counter statistics](https://developer.apple.com/documentation/xcode/analyzing-apple-gpu-performance-using-counter-statistics)**：Apple GPU 使用 Metal 时间线、资源与 counters，关注采集是否改变并行重叠；Nsight 的设备计数器不能用于替代 Apple GPU 的证据。
8. **[Metal threads/threadgroups](https://developer.apple.com/documentation/metal/creating-threads-and-threadgroups)** 与 **[Apple GPU resource storage modes](https://developer.apple.com/documentation/metal/choosing-a-resource-storage-mode-for-apple-gpus)**：对应 K01–K14 的 Metal 实现路径，先理解执行与资源约束，再看优化示例。

## 课堂作业 Notebook

[打开本课练习本](exercises.ipynb)。一个 Notebook 包含本课的多道任务；每题保留推导、预测、实现、核对与追问的空白作答位置，不含答案。

- 09.01：Roofline 的输入与统计边界怎么选？
- 09.02：内存快照、峰值和端到端时间分别是什么？
- 09.03：局部加速怎样影响完整训练？
- K01：Copy 与 vector add
- K02：实际落地的 transpose
- K03：Sum/max 与按行归约
- K04：逐元素融合
- K05：教学 GEMM
- K06：Row-wise softmax
- K07：LayerNorm
- K08：SGD 参数更新
- K09：节点 histogram
- K10：Gather/scatter-add
- K11：CSR 邻居聚合
- K12：Segmented softmax
- K13：LSTM 门与状态融合
- K14：在线分块 attention 前向
