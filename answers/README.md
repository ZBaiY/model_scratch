# 课堂作业与参考答案

这里按 **9 课、每课一个文件夹、每课一个 Notebook 含多个任务** 组织。`modules` 是学生练习本，`answers` 是相同问题的参考本；题号、题面、输入约定和追问逐项对应，共 50 道任务。第 09 课在性能问题之后包含 K01–K14 Metal/CUDA 题。

| 课程 | 学生版 | 参考版 |
| --- | --- | --- |
| 01 张量与内存 | [无答案练习本](../modules/01-tensor-and-memory/exercises.ipynb) | [参考答案与运行输出](01-tensor-and-memory/answers.ipynb) |
| 02 CPU/GPU 执行 | [无答案练习本](../modules/02-cpu-and-gpu-execution/exercises.ipynb) | [参考答案与运行输出](02-cpu-and-gpu-execution/answers.ipynb) |
| 03 训练组织 | [无答案练习本](../modules/03-training-mechanics/exercises.ipynb) | [参考答案与运行输出](03-training-mechanics/answers.ipynb) |
| 04 树模型 | [无答案练习本](../modules/04-tree-models/exercises.ipynb) | [参考答案与运行输出](04-tree-models/answers.ipynb) |
| 05 网络基础 | [无答案练习本](../modules/05-neural-network-fundamentals/exercises.ipynb) | [参考答案与运行输出](05-neural-network-fundamentals/answers.ipynb) |
| 06 时序模型 | [无答案练习本](../modules/06-sequential-models/exercises.ipynb) | [参考答案与运行输出](06-sequential-models/answers.ipynb) |
| 07 图模型 | [无答案练习本](../modules/07-graph-neural-networks/exercises.ipynb) | [参考答案与运行输出](07-graph-neural-networks/answers.ipynb) |
| 08 Transformer | [无答案练习本](../modules/08-transformer/exercises.ipynb) | [参考答案与运行输出](08-transformer/answers.ipynb) |
| 09 性能与 GPU kernel | [无答案练习本](../modules/09-profiling-and-optimization/exercises.ipynb) | [参考答案与运行输出](09-profiling-and-optimization/answers.ipynb) |

## 怎样做一课

1. 打开 `modules/课程/exercises.ipynb`，先完成一题的推导与数据组织。
2. 在运行前填写成本与性能预测，独立写实现和数值核对。
3. 写下实际观察、与预测的偏差和追问回答，再进入下一题。
4. 需要核对时才打开同课 `answers.ipynb`，比较定义、实现、输出和局限。

学生版仅有题目、输入约定和空白作答位置；没有实现片段、预填输出、隐藏测试或答案引用。你已有的 `modules/01-tensor-and-memory/work_1.ipynb` 原样保留。

## 参考本怎样运行

每课参考本从头运行即可：公共环境 → 逐题回答 → 本题实现 → 数值核对与输出 → 追问回答。核心 Python 实现直接展示在代码格里；同一课前面定义的函数可以被后面的题复用。每课能独立启动，不依赖先运行其他课。

基础题自动选择可用 MPS，否则使用 CPU；树与邻居采样题明确在 CPU 上。第 09 课的 Metal 题调用本课 `metal/verify.swift --only Kxx`，只 dispatch 对应题目的 GPU kernel 并保存输出。CUDA 对应实现只在 Markdown 中展示，Notebook 中没有 CUDA 编译或启动命令。

题目和答案由学习者明确授权创建。答案生成、Agent 的运行核对和阅读完成不等于学习者掌握；路线仍以 [ROADMAP](../ROADMAP.md)为准，实际完成证据仍只维护在 [PROGRESS](../PROGRESS.md)。

## 文件与辅助入口

每个课程文件夹包含 `answers.ipynb`、课程索引和原来的 `.py` 参考代码。第 09 课另含 `metal/` 与 `cuda/` 源码及运行说明。根目录 `common.py`、`run_all.py` 仅用于可选脚本检查，不是额外课程或任务系统。

在仓库根目录可运行原有小规模检查：

```bash
python3 answers/run_all.py --device cpu
python3 answers/run_all.py --device mps
xcrun swift answers/09-profiling-and-optimization/metal/verify.swift --only K01
```

这些检查不自动做性能 benchmark。性能实验先填写 [实验模板](../experiments/TEMPLATE.md)，没有实测不填写吞吐量、延迟或峰值内存结论。

- [原理与成本补充说明](EXPLANATIONS.md)
- [K01–K14 完整规格和成本边界](KERNELS.md)
- [Metal 的运行说明](09-profiling-and-optimization/metal/README.md)
- [CUDA 源码与未来构建说明：未编译、未运行](09-profiling-and-optimization/cuda/README.md)
- [实际验证记录](VALIDATION.md)

Apple Silicon 的 GPU 可以做真实 MPS/Metal 实验；CUDA 对应 NVIDIA。统一物理内存不代表张量设备转换和同步零成本，两条路径的结果与性能证据分别记录。
