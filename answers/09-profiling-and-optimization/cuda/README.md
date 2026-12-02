# NVIDIA CUDA：源码参考，未运行

按学习者明确要求，这套 CUDA 答案**未编译、未运行、未做 CUDA 数值或性能验证**。Metal 通过检查不构成 CUDA 验证证据。

[kernels.cu](kernels.cu) 提供与 Metal 同题号的 K01–K14 CUDA C++ kernel，以及一个用于小规模验证的 C ABI helper；[verify.py](verify.py) 是未来 NVIDIA 机器上的验证入口。两者不被 `answers/run_all.py` 导入，不会自动启动 CUDA。

输入、shape、dtype、数学定义和复杂度见 [KERNELS.md](../../KERNELS.md)。固定 256 线程归约与 16×16 tiled GEMM/transpose 是教学配置；histogram/scatter 是无原子的输出中心朴素实现，不声称性能接近成熟库。

## 未来在 NVIDIA 环境中构建与验证

以下仅为使用说明，本次没有执行。需要可用 NVIDIA GPU/driver、兼容 CUDA Toolkit/nvcc、C++ host compiler，以及安装 PyTorch 的 Python；Python 只把 CPU tensor 当作 host buffer/reference，不要求通过 PyTorch extension 构建。

在仓库根目录：

```bash
nvcc -std=c++17 -O2 --shared -Xcompiler -fPIC answers/09-profiling-and-optimization/cuda/kernels.cu -o answers/09-profiling-and-optimization/cuda/libreference.so
python3 answers/09-profiling-and-optimization/cuda/verify.py
```

命令针对 Linux `.so` 用法；平台、架构和 Toolkit 可能要求额外编译参数。未使用 `--use_fast_math`。未来运行失败时，必须区分编译/链接、driver/runtime、launch 及数值误差，不能先假设源码已通过验证。

## Host helper 的统计边界

`reference_run` 接收 host 指针，分配 GPU buffers，H2D、launch、检查 launch 错误、同步、D2H，再释放 buffers。该调用不是 kernel-only benchmark。用户指针、长度、索引与尺寸必须满足规格；这不是带全面输入校验的生产接口。

归约 helper 只返回每个 block 的 partial；Python 未来验证器重复调用直到一个标量，期间包含 host 往返。这是容易核对的教学组织，不是多 stage 的最优设备常驻方案。

kernel 没有注册到 PyTorch dispatcher，也没有 CUDA backward。手动模型 backward、optimizer 状态与框架对照在 [Python 答案](../../README.md)中；不能把本文件误解为完整自定义 autograd 扩展。

## 官方资料

- [CUDA Programming Model](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html)
- [CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html)
- [Custom C++ and CUDA Operators — PyTorch](https://docs.pytorch.org/tutorials/advanced/cpp_custom_ops.html)：日后需要接入 dispatcher/autograd 时再使用。
