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

1. scheduler没有add、runtimes、add_callback、link接口约定（simulation.py），来自具体实现（workflow章节还有很多其他类也是类似问题，
   例如adapter.set_mapping，m.get_last_error等等）；self.\_instances_port等没定义的具体实现；
   current_time是否也存在问题，不能反应模型真实进度。
2. model的input/output命名格式没有显式规则统一，现在是隐式要求的。
3. 部分接口中参数没有类型标注，尤其是项目自有类型。
4. test_workflow中是从零开始构建的一套冒烟测试吗，不依赖接口外的具体实现，那么这个测试是用于接口协议的测试吗？
5. 如何保持不同model/solver/operator的参数统一，我的意思是相同含义的参数不要一个模型一个名字，尽量统一命名，减少使用者记忆负担。
6. remove_callback，callback是否也可以按id来管理，而不是实例。
7. Scheduler.init中要如何指定loop?当前配置驱动下实际就无法配置。
8. 为什么训练模式下要builder.finish，而模拟模式下不需要？
9. import torch,现在每个用到的地方都要守护导入过于繁琐，是否可以统一导入？
10. 当前支持的端到端训练和jaxfluid/jaxcfd相比有什么异同？
11. ym_losses的方式提供loss，风格有点突兀，是否可以也采用simplefactor模式？工厂模式和注册模式混用是否容易导致混乱？

### R0-01 后续接口收敛清单

以下事项纳入 R0 的后续接口工作，不进入当前最小 Workflow 的启动链路：

- **Composition 与时间**：待真实 `IComposition` 实现后再引入 `attach()`；模型当前时间、目标时间和不同本地步长由独立时间契约验证。
- **Dataset 与 Mesh**：Mesh 负责空间拓扑，IElementSet 负责数据位置，Quantity/TimeSpan/IValueSet 分别描述物理意义、时间和数值，通过端口组合，不合并为大型接口。
- **端口命名**：模型实例 ID 唯一且运行期不变；局部端口名在所属模型内唯一；完整端口 ID 统一为 `<model.id>.<item>`，source/target 方向显式校验。
- **参数词汇**：相同语义使用同一名称，统一 `time.step`、`tolerance`、`max_iterations`、`relaxation`、`seed`、`backend`、`device` 等；跨组件参数使用 `<model>.<solver-or-operator>.<parameter>` 完整路径。
- **函数式训练**：现有 Torch 多步展开训练与 JAX 纯函数、不可变状态、jit/vmap/grad 路径分别评估；函数式后端仅在存在明确性能和科学需求时启动。
- **测试分层**：当前 Workflow 测试包含最小集成模型、真实 Torch 求解器和合成 DDS 目标；后续按 contract/integration/numerical 分层，保留真实数值验收。
