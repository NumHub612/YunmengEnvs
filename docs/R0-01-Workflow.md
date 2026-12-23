# R0-01 最小 Workflow 重构说明

## 目标

配置到运行只保留一个公开入口：

```text
Orchestrator → Workflow.run() → result
```

## 默认路径移除的内容

- RunContext 及其激活作用域；
- ComponentRegistry 和启动时的组件注册；
- Task、SimulationTask、EstimationTask 包装；
- 启动阶段的 Git、环境和配置摘要采集；
- App 对 Builder、Task 和参数签名的分别处理。

这些能力后续由独立的运行证据/工件模块按需实现。

## 保留的核心能力

| 能力     | 执行路径                                               |
| -------- | ------------------------------------------------------ |
| 模拟     | Workflow → Scheduler → Model.update()                  |
| DDS 率定 | Workflow → Calibrator.fit() → 参数/reset/run 契约      |
| 梯度训练 | Workflow → GradientTrainer.fit() → Solver/Torch 计算图 |
| 模型耦合 | Workflow → Scheduler → links/ports/adapters            |

ModelAssembly 只负责模型实例化。SchedulerBuilder 只负责模拟图装配。EstimatorBuilder 只负责率定模型、观测、估计器和损失准备。

## 验证

`tests/test_workflow.py` 覆盖：

- 模型只初始化一次，max_steps 正确传递；
- 默认路径不调用 Git；
- DDS 单参数和多参数率定；
- YAML 驱动的真实 Torch 混合求解器训练；
- 两个模型的 PULL 和 index 适配器数据交换；
- 多层 YAML 引用、循环检测和旧配置诊断。

完整使用示例见 [Workflow 使用指南](Workflow.md)。

## 重构问题：

1. scheduler没有add、settings、add_callback、link接口约定（simulation.py），来自具体实现。
