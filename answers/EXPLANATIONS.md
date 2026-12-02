# 01–09 原理与成本参考解答

以下是参考解答，不是实测结果。未特别说明时，张量有限、连续，dtype 为 FP32，每元素 4 bytes；一次乘加按 2 FLOPs，MB/GB 为十进制，MiB/GiB 为二进制。代码允许的 shape、mask 和状态约定优先于通用口头描述。

## 01 张量与内存

张量的逻辑索引通过 storage offset 与各维 stride 映射到存储元素：元素位置为 offset 加上各索引与 stride 的乘积之和。PyTorch stride 单位是元素，转成字节还要乘 element size；NumPy strides 的单位是字节。

连续 `[T,N,F]=[2,3,4]` 的 stride 是 `[12,4,1]`。交换股票与因子轴后，shape 为 `[2,4,3]`，stride 为 `[12,1,4]`，底层数据不需要重新排列。随后在因子轴去掉第一个元素，shape 为 `[2,3,3]`，storage offset 为 1。例如这个 view 的 `[1,2,1]` 指向原存储位置 19。[代码](01-tensor-and-memory/a01_tensor_memory.py) 对所有位置逐一核对。

view 改变解释方式，copy 新建数据；相同 shape 不保证相同连续性与访问代价。reshape 是否复制依输入布局而定。持有一个小 view 也可能使原来的大 storage 保持存活。索引赋值与先取索引结果再修改并非总有相同存储语义。

5000 股票 × 10000 因子的 FP32 矩阵有 5000 万元素，占 200 MB，约 190.7 MiB。保留 60 日则是 12 GB，约 11.18 GiB，仅为输入的逻辑大小。标准化还会产生均值、中心化、方差、输出及潜在临时结果；这些的生命周期决定峰值，不能只统计最终输出。反向图、缓存分配器与进程内存另算。

`standardize` 对每个日期/因子沿股票轴标准化，使用总体方差和 epsilon，输入要求有限，无缺失值。工作量 O(TNF)，主数据存储 O(TNF)；循环核对只用于很小规模。广播参数不意味着将其完整复制，但广播运算的输出与中间张量可能很大。

## 02 CPU/GPU 执行

host 构造数据和提交任务；GPU 按执行依赖处理 command/kernel；host 读取设备结果时必须保证数据有效。host 提交返回不等于设备已完成。要区分提交耗时、设备执行时间、同步后的 wall latency 与含数据准备/转换的端到端时间。

独显路径通常涉及 host memory、PCIe 与 device memory；Apple Silicon 采用统一物理内存，仍有资源访问权限、命令提交、同步、缓存与张量转换。[Apple 官方说明](https://developer.apple.com/documentation/metal/choosing-a-resource-storage-mode-for-apple-gpus)区分 shared/private 等资源；不能把 shared 等同于无需同步。

[计时参考](02-cpu-and-gpu-execution/a02_execution.py) 每次同步后记录起点，提交计算，再同步记录终点，报告多次 wall time 的中位数。它包含 Python 提交、输出分配和实际等待，不是 kernel-only 测量。resident 入口的输入已在设备；roundtrip 入口包含 CPU→设备转换及结果转回 CPU。CPU 路径中的 `.to('cpu')` 可能不复制，所以不能据此估算 GPU 搬运。

粗略成本下界为 max(FLOPs/可达算力, 字节数/可达带宽)，另需考虑启动与同步；搬运和计算若重叠，不能简单把每项耗时全部相加。小张量可能主要受提交/启动影响；大张量可能转向带宽或计算限制。这些只是运行前假设，需时间线与规模实验支持。

CUDA 的 block/warp 与 Metal 的 threadgroup/SIMD-group 有可类比的层次，但大小、调度、资源限制和最优配置不能照搬。Metal 路径以 [threads/threadgroups](https://developer.apple.com/documentation/metal/creating-threads-and-threadgroups)为准；CUDA 的访存优化参考 [NVIDIA 指南](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html)。

## 03 训练组织

一次更新分为前向、目标、反向、更新与梯度清理。反向需要哪些前向量由局部导数决定，而非“所有激活必须保存”。[重算参考](03-training-mechanics/a03_training.py)保存输入/权重，反向重新生成 tanh 输出并手动计算 VJP；它只覆盖确定性单层的一阶梯度，不是通用 checkpoint 系统。

SGD 为参数减去学习率乘梯度。momentum 维护速度；这里无 dampening、Nesterov 或 weight decay，初始速度为零。Adam 为每个参数维护一阶/二阶移动平均，按实际更新次数修正偏差，并把 epsilon 放在平方根外；与框架对照必须对齐这些约定。

对于总样本数 N 的可分解 mean loss，每个 microbatch 的 loss 应是该批样本 loss 的总和除以 N。不能对每批先 mean 后无权相加，尤其最后一个 batch 较小时。累积完后再更新；改变 momentum/Adam 的 step 次数会改变轨迹。

横截面 IC、排序或组合目标耦合股票。把一个日期切成子横截面，再累积各自 loss 的梯度，一般不是完整横截面 loss。即使 loss 可分解，BatchNorm、dropout、随机数、梯度裁剪、精度与参数更新边界也影响等价性；代码只证明有限输入下线性回归 MSE 的特定等价条件。

P 个 FP32 参数：参数 4P bytes，梯度 4P；Adam 两个同精度状态再加 8P，合计 16P。momentum SGD 通常另需 4P。此处未计激活、临时结果、master weights、分配器缓存或框架对象；混合精度不自动使全部状态减半。checkpoint 交换的是额外重算与较少保存，不保证吞吐量提升。

数据加载流水可看作加载、转换、计算的依赖图。预取增加缓冲区存活；瓶颈受 worker/IPC、内存带宽和计算共同影响。参考 `batches` 提供最小同步入口；DataLoader、AMP、通用多进程预取仍以框架专题材料为对照，不在这里重写进程调度或自动精度系统。

## 04 树模型

对节点的 gradient/Hessian 求和 G、H，加二次正则 lambda 后，Newton 叶值为 `-G/(H+lambda)`。两个子节点的增益为 `0.5*(GL²/(HL+lambda)+GR²/(HR+lambda)-G²/(H+lambda))`，未加叶数惩罚。平方误差 `0.5*(prediction-target)²` 的 gradient 为 prediction-target，Hessian 为 1。

[代码](04-tree-models/a04_trees.py) 的 CART 将 gradient 设为 -target、Hessian 为 1，因此叶值是均值；阈值取相邻不同取值的中点，优先保留首个严格更优分裂。数据全部相同、样本数限制或增益不为正时停止。严格正 Hessian 是这份简化参考的约束。

精确分裂的教学版为每个阈值重新生成 mask 和统计：节点有 n 个样本、F 个特征时，最坏 O(Fn²)，不是优化过的排序扫描 O(Fn log n)。递归还产生切片复制；这正是后续优化可以测量的成本。推理每个样本沿树走，成本 O(depth)，森林再乘树数。

Histogram 版本从训练数据拟合全局等宽 bin，节点内先按 bin 统计 count/G/H，再累积评价阈值。统计 O(Fn)，候选评价 O(FB)，另有 bucketize 的搜索成本；持有特征与节点副本的代价需另外统计。bin 数影响近似和内存；不能默认与精确搜索得到同一棵树。

RF 对样本 bootstrap，并在各节点选随机特征子集；GBDT 按轮次拟合当前 gradient 并缩放加入预测，boosting 轮次依赖前序结果。实现只覆盖标量回归、有限数值，不含分类、缺失分支、剪枝或分布式训练。CUDA/Metal 的 histogram 基线故意按 bin 扫所有样本，是 O(nB) 的正确性入口，不代表训练级 histogram 快路径。

## 05 网络基础

约定 X `[B,D]`、W `[D,H]`、bias `[H]`，前向 `Y=XW+b`。上游梯度 G `[B,H]` 时，`dX=GWᵀ`、`dW=XᵀG`、`db=sum_batch G`。前向 GEMM 约 2BDH FLOPs，两个反向 GEMM 约 4BDH；bias 和 activation 另计。保存输入/隐藏激活的成本随 B 增长，参数随 DH 增长。

ReLU 在零点本参考取梯度 0。MLP 手动反向保存输入、preactivation 和 hidden；[实现](05-neural-network-fundamentals/a05_neural_network.py)与 autograd 对比输入和所有参数梯度。有限差分使用 FP64 CPU 小输入检查 softmax，避免不可导点；不以 FP32/MPS 的默认误差替代高精度梯度检查。

稳定 softmax 先减行最大值，反向为 `p*(g-sum(g*p))`。mask 的 True 表示保留，全屏蔽行输出约定为零；有限输入及 -inf mask 可用，不支持 NaN/+inf。该约定必须与 reference 对齐。

LayerNorm 沿末维，使用总体方差。记 z 为标准化结果、r 为逆标准差、u 为上游梯度乘 gamma，则输入梯度为 `r*(u-mean(u)-z*mean(u*z))`。gamma/beta 梯度沿前面的所有轴归约。归一化的轴不正确，即使输出 shape 相同也改变模型。

负 IC 参考是单日期的正则化 Pearson correlation，不是 rank IC。中心化 p、y 后，分母为 `sqrt((sum(p²)+eps)*(sum(y²)+eps))`。预测梯度需计入分母和中心化；这份梯度在代码中单独手动实现并与 autograd 对照。不能把不同日期直接展平当成相同训练目标。

## 06 时序模型

序列 `[T,B,D]`，隐藏状态 `[B,H]`；batch 内股票通常可以并行，状态递推的时间轴有依赖。vanilla RNN 每步主要成本约 `2B(D+H)H` FLOPs，LSTM 四组门约为其四倍，GRU 三组投影有不同计算组织。训练需保存随 T 增长的反向数据，最小激活量级 O(TBH)，不含输入和多个门缓存。

[实现](06-sequential-models/a06_sequences.py)包含三种 cell 的显式局部反向与反向时间循环；共享权重梯度跨所有时点相加。LSTM 的 cell gradient 同时接收当前 hidden 的路径和下一时点的 cell 路径，遗漏任一路径都会出错。

这里 LSTM 门顺序为 i/f/g/o；GRU 使用 reset-before：candidate 的 hidden 投影输入为 r 乘旧 h，最终 hidden 为 z 乘旧 h 加 `(1-z)` 乘 candidate。这与某些框架的 reset-after 约定不同，不能直接拷贝参数就声称等价。代码用同一定义的 autograd 图核对手动 BPTT。

截断 BPTT 在边界断开梯度但可保留数值状态，改变优化所见的依赖范围；重置状态则连前向函数也改变。滑动窗口是否可复用编码，取决于初态、窗口定义、随机状态、参数是否更新、是否保留完整图和允许的时间信息。跨优化器更新复用旧 hidden 一般不是同一前向计算。

## 07 图模型

边方向约定为 src→dst。sum 聚合为对所有指向 dst 的边累加 source 特征；mean 再除入度。重复边重复计数，孤立点输出零。输入梯度把每条边的目标梯度累加回 source；mean 先除目标入度。[代码](07-graph-neural-networks/a07_graphs.py)通过稠密邻接矩阵另行核对，并实现该聚合的手动反向。

CSR 按目标节点排序，rowptr 表示每个目标的邻居区间；columns 为 source 索引。N 个节点、E 条边、D 维 FP32 特征，节点特征约 4ND bytes；若显式保存边消息，额外约 4ED。索引可用 4 或 8 bytes，必须在估算中注明。基础 sum 聚合工作量 O(ED)，通常需要单独分析不规则访问和竞争。

GCN 参考要求无向图约定、外部明确添加自环，使用对称度归一化；GraphSAGE 使用 self 与邻居 mean 的拼接后线性变换/ReLU；GAT 为每个 head 对边打分，在同一目标邻域内归一化，然后加权 source。这里没有 GAT dropout 或完整论文训练配置。

fanout s、L 层的邻域规模可能按 s 的幂增长，实际还受重叠和去重影响。采样会改变邻域统计、归一化和梯度，减邻居后的单步提速不能直接推出达到同等表现更快。代码提供单层、无放回邻居采样和局部重编号；多层训练、完整图 batching 与 temporal cache 实验应沿任务要求扩展，不虚构其测量结果。

## 08 Transformer

单 head 的 Q/K `[B,H,N,D]`、V `[B,H,N,Dv]`，分数 `S=QKᵀ/sqrt(D)`，概率 P 为带 mask 的 row softmax，输出 O=PV。上游 G 时，`dV=PᵀG`、`dP=GVᵀ`，softmax 得 dS，再得到 `dQ=dS K/sqrt(D)`、`dK=dSᵀ Q/sqrt(D)`。[代码](08-transformer/a08_attention.py)显式实现这条反向链。

完整分数/概率矩阵各有 BHN² 元素。B=1、H=8、N=5000 的一个 FP32 矩阵是 800 MB，约 762.9 MiB；尚未计另一矩阵、QKV、反向与 FFN。D=Dv 时两个主 attention GEMM 合计约 4BHN²D FLOPs；投影、softmax、FFN 另计。token 数放大十倍，二次部分的 FLOPs 与显式矩阵存储约百倍。

多头要核对 batch/head/token/feature 轴和 layout；causal mask 对时间 token 表示可用性，不能机械套到无时间顺序的股票 token。参考基础块采用 pre-norm、无 dropout；位置表示为偶数宽度 sinusoidal encoding。

online attention 为每个 query 保留运行最大值 m、归一化和 l、未归一化输出 a。新块最大值为 m' 时，旧 l/a 先乘 `exp(m-m')`，再加新块相对 m' 的指数权重及加权 V，最后输出 a/l。各块独立 softmax 后拼接无法得到同一分母。实现支持基础张量分块的可广播 mask 和全屏蔽行。

张量版 online 前向在不记录梯度时能避免完整 N² 概率落地；直接让 autograd 记录循环仍可能保存大量反向中间量，因此不能据此宣称训练显存也线性。Metal/CUDA K14 仅支持单序列、D=Dv<=64、无 mask 或 causal mask，是在线分块前向基线，没有复刻生产 FlashAttention 的协作 K/V tiling、矩阵硬件、dropout 或 backward。

## 09 性能分析

GEMM 理想最少数据量为 `(MK+KN+MN)*element_bytes`，前提是输入各读一次、输出写一次，不计布局转换、缓存写回与额外临时结果。算术强度是 FLOPs 除相应统计边界的 bytes，不应混用 DRAM 与 L1/shared memory 流量。

[成本函数](09-profiling-and-optimization/a09_profiling.py)给出的 roofline 时间只是理想下界，不是可达预测或实测瓶颈。硬件峰值还取决于 dtype、指令路径、形状、利用率和功耗状态。若一部分原占比 f，加速 s 倍且其他部分不变，端到端加速为 `1/(1-f+f/s)`；重叠、目标变化和额外重算可能使该假设不成立。

MPS `current_allocated_memory` 与 `driver_allocated_memory` 是不同范围的当前快照，不是峰值，也不能简单相加。统一内存还意味着 CPU/GPU 共享系统内存压力；进程 RSS、Metal 资源和张量逻辑 bytes 不是同一指标。[PyTorch MPS 文档](https://docs.pytorch.org/docs/stable/mps.html)列出同步与内存接口。

正确性入口不运行性能 benchmark。未来要先写输入规模、最大中间量、复制、边界、预热、重复数和预测，再测量。MPS 用同步 wall latency 或 Metal GPU 时间线；CUDA 可用 events、Nsight；Metal 用 Xcode GPU capture/Metal System Trace 等对应工具。Profiler 本身也有开销，应与常规计时分开。

kernel 的正确性检查、优化收益和完整训练表现是三种证据。本目录只记录实际验证过的正确性，不把答案生成、CPU 结果、Metal 结果或未运行 CUDA 当成学习者完成证据。
