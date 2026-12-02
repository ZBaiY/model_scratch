# Model Scratch

以个人实验培养 Machine Learning Engineering 计算直觉：从数学表达式走到算法、张量、计算图、内存与硬件执行。面向已有数学、Python、量化研究与建模经验的学习者，最终目标是独立实现、预测性能、定位瓶颈并验证优化假设。

## 使用入口

- [AGENTS.md](AGENTS.md)：Agent 协作规范的唯一权威来源。
- [ROADMAP.md](ROADMAP.md)：学习路线与依赖关系的唯一权威来源。
- [PROGRESS.md](PROGRESS.md)：实际学习进度与能力状态的唯一权威来源。
- [GLOSSARY.md](GLOSSARY.md)：术语与模块入口。

## 目录用途

| 目录 | 内容 |
| --- | --- |
| [modules](modules/) | 九个模块的目标、问题、任务与完成标准 |
| [experiments](experiments/README.md) | 独立控制变量实验与统一空白模板 |
| [notes](notes/README.md) | 学习者经过验证的理解、估算与开放问题 |
| [benchmarks](benchmarks/README.md) | 性能测量条件、原始结果与统计口径 |
| [references](references/README.md) | 高质量参考资料索引 |
| [reviews](reviews/README.md) | 对学习者实现的只读审查记录 |

从路线选择任务，先写问题与成本估算，再由学习者实现与验证；性能运行前留下预测，运行后对比并记录可迁移的理解。实验模板见 [experiments/TEMPLATE.md](experiments/TEMPLATE.md)。各记录通过相对链接互相引用，避免重复维护结果。

默认场景是股票日频横截面预测，也可用小规模合成数据隔离计算因素。仓库服务于计算学习，不承担生产研究平台职责。

当前初始化仅建立文档与目录，没有实现、依赖或实验结果。开始任务前由学习者给出下一条指令。
