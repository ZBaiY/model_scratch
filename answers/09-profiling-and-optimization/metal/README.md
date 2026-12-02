# Apple GPU：原生 Metal 参考答案

[kernels.metal](kernels.metal) 提供 K01–K14，[verify.swift](verify.swift) 使用 Swift/Metal framework 运行并与独立 CPU 循环结果核对。题号、输入规格和复杂度见 [KERNELS.md](../../KERNELS.md)。

## 运行

在仓库根目录：

```bash
xcrun swift answers/09-profiling-and-optimization/metal/verify.swift
```

需要可用 Metal GPU 与 Apple developer tools。runner 读取相邻 `.metal` 源码，调用 Metal 的运行时 library 编译，创建 compute pipeline 和 shared buffers，设置 buffer/参数，按规格 dispatch threadgroups，等待 command 完成后读取结果。未安装、升级 Python 依赖，也未依赖 PyTorch 新版 `compile_shader`。

本机是 M2 Pro；此入口实际在其 GPU 上验证，而不是 CPU fallback。全套检查约 37 个数值场景，覆盖全部题号；详细状态见 [VALIDATION](../../VALIDATION.md)。入口没有性能计时，也没有与框架做速度比较。

## 边界

Swift helper 每次调用创建 buffer、提交 command 并同步，因此适合正确性检查。shared storage 利用统一物理内存，但 CPU 输入数组仍通过 buffer 创建过程写入资源；不能视为完全零复制或 resident kernel-only benchmark。

`k02_transpose_tiled`、`k05_gemm_tiled`、`k03_reduce` 使用 threadgroup memory 和 barrier。其他多个 kernel 刻意以一线程一行/段、输出中心扫描作为朴素答案，尚未针对 Apple SIMD-group 优化。所有输出 out-of-place，不接入 PyTorch autograd；模型层的手动 backward 在 Python 参考中。

## 官方资料

- [Performing calculations on a GPU](https://developer.apple.com/documentation/metal/performing-calculations-on-a-gpu)：host 提交与 compute kernel 的最小关系。
- [Creating threads and threadgroups](https://developer.apple.com/documentation/metal/creating-threads-and-threadgroups)：grid/threadgroup 的组织与协作。
- [Choosing a resource storage mode for Apple GPUs](https://developer.apple.com/documentation/metal/choosing-a-resource-storage-mode-for-apple-gpus)：统一内存中的资源模式和权限。
- [Metal Developer Tools](https://developer.apple.com/metal/tools/)：Xcode Metal debugger 与 Instruments 的时间线、资源和 counters。
- [PyTorch MPS](https://docs.pytorch.org/docs/stable/mps.html)：基础张量路径的同步和内存接口；新版文档中的额外接口需检查本机版本是否支持。
