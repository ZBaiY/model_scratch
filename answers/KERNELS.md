# K01–K14：Metal / CUDA 参考规格与成本

两套文件按相同题号对应数学定义，不声称二进制、线程调度、峰值带宽或性能等价。Metal 本机验证情况见 [VALIDATION](VALIDATION.md)；CUDA 按要求未编译、未运行。

## 公共约定

浮点缓冲均为 contiguous FP32，索引为非负 UInt32；尺寸必须满足正数、缓冲长度与索引范围约束，避免乘积溢出 UInt32。所有输出由 kernel 写入。NaN/+inf 不在支持范围；softmax 可以用 -inf 表示屏蔽。输入输出不允许别名，所有 kernel 只提供 forward 或局部更新，GPU backward 不在这套基础实现中。

GPU 源码使用 a/b/c 输入、out 输出、ix/rp 索引和参数 P。`n/m/k/d/flag` 的含义在下表逐项定义；未使用参数保持 1 或 0。Float32 的非结合性使并行求和次序可能产生误差，默认测试容差 `atol=rtol=3e-4`，不要求逐位一致。

| 编号 / 函数名 | 输入与输出；参数约定 | 教学成本与实现边界 |
| --- | --- | --- |
| K01 `k01_copy`, `k01_add` | a/b `[n]` → out `[n]` | copy 最少 8n bytes；add 最少 12n bytes、n 次加法；不含 host/device 转换 |
| K02 `k02_transpose`, `_tiled` | a `[n,m]` → out `[m,n]` | 实际写出转置，最少 8nm bytes；提供朴素版与 16×16 tile、17 列 padding 的协作版 |
| K03 `k03_reduce` | a `[n]` → out `[ceil(n/256)]`；flag 0=sum、1=max | 每组 256 线程，group 内树形归约；全局标量需继续归约 partials，不假定跨 group 同步 |
| K03 `k03_rows` | a `[n,m]` → out `[n]`，同上 flag | 一线程处理一行，O(nm) 工作量，串行行内基线；不是协作优化归约 |
| K04 `k04_fused` | a/b/c `[n]` → `max(a*b+c,0)` | 约 16n bytes 的理想全局读写；融合避免中间数组，不保证小/大规模都更快 |
| K05 `k05_gemm`, `_tiled` | a `[n,k]`、b `[k,m]` → out `[n,m]` | 约 2nmk FLOPs；朴素版每个输出重复读取 2k 个输入，tile 版在 group 内共享输入；未使用矩阵硬件 |
| K06 `k06_softmax` | a `[n,m]` → out `[n,m]` | 每行减 max、计算和，再输出；一线程处理整行，多次读输入；全 -inf 行输出零 |
| K07 `k07_layernorm` | a `[n,m]`，b=gamma `[m]`，c=beta `[m]` | population variance、eps 默认 1e-5；两遍统计再输出，O(nm)，无 Welford/并行统计优化 |
| K08 `k08_sgd` | a=参数 `[n]`，b=梯度 `[n]` → out=更新后参数 | out-of-place，约 12n bytes；无 momentum/weight decay。Adam 的完整张量答案见 a03，不声称此 kernel 已实现 Adam |
| K09 `k09_histogram` | a=G `[n]`，b=H `[n]`，ix=bin `[n]`，m=bin 数 → out `[m,3]` | 每 bin 输出 count/G/H；无浮点原子，按 bin 扫 n 个样本，O(nm)，刻意保留低效基线 |
| K10 `k10_gather` | a `[n,d]`，ix `[m]` → out `[m,d]` | 读取 m 个 source 索引；理论工作 O(md)，实际内存事务取决于索引分布 |
| K10 `k10_scatter` | a=消息 `[m,d]`，ix=目标 `[m]` → out `[n,d]` | 每输出扫描所有 m 条消息，无原子，O(nmd)；可处理重复索引，性能远非标准原子 scatter 的复杂度 |
| K11 `k11_csr` | a `[n,d]`，rp `[n+1]`，ix=source `[E]` → out `[n,d]` | flag 0=sum、1=mean；空行零；工作 O(Ed+nd)，各输出行/feature 串行遍历邻居 |
| K12 `k12_segment_softmax` | a `[E]`，rp `[n+1]` → out `[E]` | 分段边界含空段，分别稳定归一化；工作 O(E+n)，一线程处理一段 |
| K13 `k13_lstm` | a=预先算好的 gates `[n,4d]`，b=旧 cell `[n,d]` → out `[n,2d]` | i/f/g/o 顺序，输出拼接 h/c；O(nd)，只融合门与逐元素状态更新，不包含 GEMM 或完整 BPTT |
| K14 `k14_attention` | a=Q、b=K、c=V `[n,d]` → out `[n,d]` | 1≤d≤64，flag 0=无 mask、1=causal；每 query 私有累加器、key block 16，O(n²d) 工作，输出与每线程局部状态不含 n² 全局概率 |

K03 的 Swift/Python 验证器为方便检查，在各 stage 后把 partials 读回 host 再提交下一 stage；这不是最优 GPU 执行组织，不能用其总耗时代表归约 kernel-only 性能。

K14 只是在线 attention 的教学前向。它没有跨 query 共享 K/V tile，也没有生产 FlashAttention 的 matrix hardware/warp 分工、重算反向或 dropout。编译器还可能将局部数组溢出到内存；“没有全局 n² 张量”不等于已经证明最少 IO 或高性能。

## 可迁移与不可直接照搬的部分

数学与数据依赖可以对齐，Metal threadgroup 与 CUDA block 的同步范围可作类比。实际 SIMD/warp 宽度、threadgroup/block 上限、shared/threadgroup memory、cache、访存合并和调度应分别核对设备与 pipeline。这里固定 16×16 或 256 是可验证的教学配置，不是任意设备上的最优配置。

Apple Silicon 的统一内存不会消除 kernel 的内存流量，Swift 的 shared buffer 也仍需等 command 完成再读。CUDA helper 显式分配显存并进行 H2D/D2H；两种 helper 的整个调用不是相同的性能边界。

## 验证与进一步优化

优先核对非 tile 整数倍、非方阵、重复索引、孤立点、空 bin、极端 softmax、归一化统计和 causal 行。改写并行方案时先保留这些约束，再比较局部与端到端性能。参考实现含少量代表性尺寸，不是越界检测或任意输入的安全 API；调用者需要保证规格。

原始任务见 [Module 09](../modules/09-profiling-and-optimization/README.md#gpu-kernel-建议清单)，进入条件与路线只由 [ROADMAP](../ROADMAP.md)维护。
