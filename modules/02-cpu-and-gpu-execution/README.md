# Module 02 — CPU and GPU Execution

## 学习目标

理解 CPU/GPU 计算模型、host/device memory、PCIe 搬运、GPU memory hierarchy、kernel launch、thread/warp/block、memory coalescing、arithmetic intensity、compute-bound/memory-bound、异步执行、pinned memory 与 kernel fusion。

## 前置知识

能描述 tensor 布局与读写成本；依赖见 [ROADMAP.md](../../ROADMAP.md)。不要求预先学习 Triton 或 CUDA。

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
