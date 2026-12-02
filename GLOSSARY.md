# 技术概念索引

本文件提供定位入口，不预先填写学习任务答案。学习者形成概念笔记后，可在此补充 notes 中的链接；路线与进度分别见 [ROADMAP.md](ROADMAP.md) 和 [PROGRESS.md](PROGRESS.md)。

| 概念组 | 入口 |
| --- | --- |
| Shape、stride、layout、contiguous、view、copy、reshape、transpose、broadcasting、indexing、gather、scatter、dtype、向量化 | [01](modules/01-tensor-and-memory/README.md) |
| Host/device、PCIe、GPU memory hierarchy、kernel、thread、warp、block、coalescing、arithmetic intensity、compute/memory-bound、async、pinned memory、fusion | [02](modules/02-cpu-and-gpu-execution/README.md) |
| Forward/backward、计算图、autograd、gradient accumulation、optimizer、activation、checkpointing、mixed precision、prefetching | [03](modules/03-training-mechanics/README.md) |
| CART、Decision Tree、Random Forest、Gradient Boosting、GBDT、histogram、gradient/Hessian、split finding、binning | [04](modules/04-tree-models/README.md) |
| Linear、MLP、activation、normalization、loss、manual backward、GEMM、batched matrix multiplication | [05](modules/05-neural-network-fundamentals/README.md) |
| RNN、LSTM、GRU、BPTT、sequential dependency、temporal batching、hidden state | [06](modules/06-sequential-models/README.md) |
| Adjacency、edge list、sparse、message passing、GCN、GraphSAGE、GAT、aggregation、sampling、neighbor explosion、graph batching | [07](modules/07-graph-neural-networks/README.md) |
| Attention、multi-head、positional encoding、mask、FFN、residual、normalization、materialization、FlashAttention、memory-efficient attention | [08](modules/08-transformer/README.md) |
| CPU/GPU profiling、PyTorch Profiler、utilization、peak memory、bandwidth、kernel time、roofline、throughput、Triton、CUDA | [09](modules/09-profiling-and-optimization/README.md) |
| FLOPs、读写字节数、成本估算 | [01](modules/01-tensor-and-memory/README.md)、[02](modules/02-cpu-and-gpu-execution/README.md)、[09](modules/09-profiling-and-optimization/README.md) |
| IC、排序、组合目标、横截面 batching 与 sampling | [05](modules/05-neural-network-fundamentals/README.md)、[07](modules/07-graph-neural-networks/README.md) |
