# Module 02 — CPU and GPU Execution

## 学习目标

理解 CPU/GPU 计算模型、host/device memory、独显 PCIe 搬运与 Apple Silicon 统一内存的区别、GPU memory hierarchy、kernel launch、CUDA thread/warp/block 与 Metal thread/SIMD-group/threadgroup、memory coalescing、arithmetic intensity、compute-bound/memory-bound、异步执行、pinned memory 的适用范围与 kernel fusion。

## 前置知识

能描述 tensor 布局与读写成本；依赖见 [ROADMAP.md](../../ROADMAP.md)。不要求预先学习 Metal、Triton 或 CUDA；Apple GPU 可先用 PyTorch MPS 进行真实 GPU 实验。

## 核心问题

- 数据从主机到设备再到输出，经历哪些计算、传输和等待？
- 启动开销、访问组织、并行规模和算术强度如何影响时间？
- 异步执行下，测量的时间到底包含什么？

## 手搓任务

由学习者独立搭建最小张量计算与搬运实验，标明设备、数据流和同步边界。无 GPU 时先进行 CPU 实验与纸面 GPU 分析，记录未测部分。

## 性能预测任务

预测不同输入规模下启动、传输与计算的相对占比，以及连续访问、pinned memory 和融合对局部与端到端时间的可能影响。

## 建议实验

- 固定计算，比较包含与不包含搬运的计时范围。
- 改变规模和访问布局，检验带宽或计算限制的假设。
- 比较多次小操作与合并组织，检查同步和中间数据影响。

## 完成标准

能独立解释数据流与并行层次，实现最小实验并验证数值；能估算计算和传输成本、提出预测并正确计时，解释一种执行优化及失效条件，不把推测当成 profiling 结论。

## 建议手搓清单与框架边界

基础阶段允许用 PyTorch 张量算子触发 CPU/GPU 运算，但输入构造、执行组织、计时边界、预测和分析必须自行完成；这只能证明执行实验能力，不能记为手写 Metal/CUDA kernel。

| 建议任务 | 独立完成的部分 | 核对与实验重点 |
| --- | --- | --- |
| 最小计算与搬运实验 | 自行组织输入准备、设备搬运、计算、结果读取 | 分别定义设备常驻计算与包含搬运的端到端边界 |
| 输入规模扫描 | 固定运算，选择从小到大的输入与重复方式 | 运行前预测启动、传输和计算的相对占比 |
| 同步与计时对照 | 自行区分 host 提交耗时、设备执行时间和端到端时间 | 预热、同步、重复统计，以及读取结果引入的等待 |
| 布局与访问实验 | 使用已核对数值的连续与非连续输入 | 分开记录布局转换与计算本身的成本 |
| 小操作与融合实验 | 自行组织等价运算和观测方法 | 自动编译融合可作 reference，不能算手写融合 kernel |
| 搬运重叠实验（有 CUDA 环境后） | 自行安排 pinned/pageable、阻塞/非阻塞及 stream 对照 | 是否真的重叠需要时间线证据；分别核对 H2D 与 D2H 的数据有效性 |

具备布局、同步和 profiling 直觉后，建议亲手写 [Module 09 清单](../09-profiling-and-optimization/README.md#gpu-kernel-建议清单) 中的 K01–K04：copy/vector add、transpose、reduction、逐元素融合。Apple GPU 对应 Metal，NVIDIA GPU 对应 CUDA。每项先有正确的最小版本，再自行提出优化，不以调用框架算子替代。没有 NVIDIA GPU 不妨碍 MPS/Metal 实测，只将 CUDA 部分标为未测；没有可用 GPU 时才保留 CPU 与纸面分析。

## 教程与阅读指南

按“执行模型 → 正确计时 → 数据搬运 → 性能解释”的顺序阅读，先看前两份。资料中的示例供理解和查阅，本模块的实验组织与性能预测仍由学习者独立完成。

1. **[GPU Performance Background User's Guide — NVIDIA](https://docs.nvidia.com/deeplearning/performance/dl-performance-gpu-background/)**：推荐先读。重点是 GPU Architecture Fundamentals、GPU Execution Model 和 Understanding Performance，覆盖 SM、内存层次、并行执行、arithmetic intensity，以及 compute-bound / memory-bound。
2. **[PyTorch Benchmark — 官方教程](https://docs.pytorch.org/tutorials/recipes/recipes/benchmark.html)**：在设计第一个实验前阅读。关注 CPU 线程数、预热、重复测量，以及 GPU 异步执行下的同步与计时边界。
3. **[Programming Model — CUDA 官方指南](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html)**：补齐 host/device、kernel、grid、block、thread 的概念。先看文字与示意图，这个阶段不需要跟着写 CUDA C++。
4. **[A Guide on Good Usage of non_blocking and pin_memory() — PyTorch](https://docs.pytorch.org/tutorials/intermediate/pinmem_nonblock.html)**：建立基本执行模型后再读。关注 CPU↔GPU 搬运、pinned memory、异步传输与计算重叠的机制、时间线和适用条件。
5. **[CUDA C++ Best Practices Guide — NVIDIA](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html)**：作为专题参考，暂时只读 Timing、Bandwidth、Data Transfer Between Host and Device、Coalesced Access to Global Memory。对应计时边界、传输成本和访存组织，其余优化细节留到后面。
6. **[Performance Tuning Guide — PyTorch](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html)**：补充阅读 Fuse operations、CPU specific optimizations 和 Avoid unnecessary CPU-GPU synchronization，了解 kernel fusion、CPU 线程与 NUMA、隐式同步。

Apple GPU 路径补充以下资料，CUDA 的 pinned memory、PCIe 和 stream 假设不能直接套用到 Apple Silicon：

7. **[MPS backend](https://docs.pytorch.org/docs/stable/notes/mps.html)** 与 **[torch.mps](https://docs.pytorch.org/docs/stable/mps.html)**：先用 MPS 设备进行张量实验，重点查可用性、同步与内存统计范围。文档中新接口需与本机 PyTorch 版本对照。
8. **[Performing calculations on a GPU — Apple](https://developer.apple.com/documentation/metal/performing-calculations-on-a-gpu)** 与 **[Creating threads and threadgroups](https://developer.apple.com/documentation/metal/creating-threads-and-threadgroups)**：在准备手写 kernel 时阅读 Metal host/compute、grid 与 threadgroup；不用先做图形渲染项目。
9. **[Choosing a resource storage mode for Apple GPUs](https://developer.apple.com/documentation/metal/choosing-a-resource-storage-mode-for-apple-gpus)**：理解统一物理内存、shared/private 资源与同步；共享内存不代表张量设备转换没有成本。
10. **[Metal Developer Tools](https://developer.apple.com/metal/tools/)**：使用 Xcode Metal debugger 与 Instruments 的 Metal system trace 观察真实 GPU 工作、内存和依赖。

## 课堂作业 Notebook

[打开本课练习本](exercises.ipynb)。一个 Notebook 包含本课的多道任务；每题保留推导、预测、实现、核对与追问的空白作答位置，不含答案。

- 02.01：CPU 到 GPU 再到输出，边界在哪里？
- 02.02：异步执行下，怎样定义一次正确的计时？
- 02.03：输入扩大十倍，应该怎样预测？
- 02.04：布局、融合与搬运重叠如何做公平比较？
