# Module 09 — Profiling and Optimization

## 学习目标

理解 CPU/GPU profiling、PyTorch Profiler、GPU utilization、peak memory、memory bandwidth、kernel execution time、data loading bottleneck、roofline model 与 end-to-end throughput；后期接触 Triton/CUDA 基础计算模型。

## 前置知识

需要可核对的学习者实现、张量与执行直觉；具体依赖见 [ROADMAP.md](../../ROADMAP.md)。Triton/CUDA 不作为初期门槛。

## 核心问题

- 如何把局部热点与完整训练关键路径连接起来？
- 高利用率是否足以证明效率，带宽或计算限制需要哪些证据？
- 采样、同步、预热与 profiling 本身会怎样影响测量？
- 优化能否保留正确性与目标，并在不同规模下成立？

## 手搓任务

由学习者为一个已有最小实现独立建立可重复的测量流程，定位成本并验证一个优化假设；具备充分证据后再选择是否探索 Triton 或 CUDA 的最小计算任务。

## 性能预测任务

在 profiling 前画出预期时间与内存成本分布，估算 roofline 相关成本边界，预测热点改善对端到端吞吐量的影响及上限。

## 建议实验

- 对齐 CPU 时间线、设备 kernel、搬运、同步与加载证据。
- 固定输入与环境，每次只改变一个主要因素。
- 对优化前后同时验证数值、内存、局部时间和完整训练吞吐量。

## 完成标准

能独立解释测量范围与时间线，实现可核对测量流程，估算主要成本并作出预测；能用控制变量与 profiling 支持或否定瓶颈假设，解释至少一种优化及局限，不以指标单点改善代替完整效率判断。
