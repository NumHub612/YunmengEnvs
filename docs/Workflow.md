# Workflow 使用指南

从配置到运行只有一个公开步骤：

```python
result = Workflow(orchestrator).run()
```

模型初始化、模拟、率定、训练和清理由 Workflow 内部完成。默认路径不创建 RunContext、ComponentRegistry、Task 或 provenance 记录。

## 1. 模拟

```yaml
schema_version: "0.1"
experiment: diffusion-baseline
task: simulation

run:
  seed: 42
  max_steps: 100
  log_freq: 10

models:
  demo:
    from: model.yml
```

命令行：

```bash
python app.py scenario.yml
```

Python API：

```python
from argparse import Namespace
from yunmeng.workflow import Orchestrator, Workflow

orchestrator = Orchestrator(Namespace(config="scenario.yml"))
result = Workflow(orchestrator).run()
```

Workflow 内部创建 Scheduler、装配模型和 links、初始化模型，并将 `max_steps/timeout` 传给 Scheduler。

## 2. 模型率定

```yaml
schema_version: "0.1"
experiment: diffusion-calibration
task: estimation

estimation:
  target: target
  parameters: [nu]
  estimator:
    type: Calibrator
    params: {max_evals: 100, seed: 42}
  loss:
    type: mse
    params: {variable: u}
  data:
    xs: [1.0, 2.0]
    ys: [[2.0], [2.0]]
    field: u

models:
  target:
    from: target_model.yml
```

DDS 使用目标的 `parameter_names/get_parameters/set_parameters/parameter_bounds/reset/run` 契约。`parameters` 可省略，此时使用目标声明的全部参数。

## 3. 梯度训练

```yaml
estimation:
  target: target
  estimator:
    type: GradientTrainer
    params:
      lr: 0.003
      epochs: 60
      n_steps: 50
  loss:
    type: mse
    params: {variable: u}
  data:
    xs: [0.01, 0.02]
    ys: [[0.0, 1.0], [0.0, 0.98]]
    field: u
```

训练梯度继续由 Solver、DataHub、神经算子和 Torch 管理，不依赖 Workflow 身份或证据组件。

## 4. 模型耦合

```yaml
models:
  source:
    from: source.yml
  target:
    from: target.yml

links:
  source_to_target:
    source: {model: source, item: u}
    target: {model: target, item: u}
    adapters:
      - type: index
        params: {index: 0}
```

Scheduler 继续使用 PULL/LOOP、端口和适配器。组件证据注册不参与数值交换。

## 5. 可选 YAML 外接

大章节可以复用现有的 `from` 字段外接：

```yaml
estimation: {from: estimation.yml}
models: {from: models.yml}
```

被引用文件可以继续通过 `from` 绑定其他 YAML。相对路径按当前文件目录解析，循环绑定会报告完整链路。`from` 是唯一的章节绑定时才展开 `.yml/.yaml` 文件；`from: data.npz` 等数据引用保持原义。配置不需要预先拆成许多小文件。

## 6. 生命周期边界

| 层级 | 接口 | 职责 |
|---|---|---|
| Workflow | `run()` | 配置到结果的统一入口 |
| Scheduler | `initialize/step/run` | 模型组合和时间循环 |
| Model | `initialize/update/finish` | 耦合模型生命周期 |
| Solver | `initialize/step/reset` | 数值状态推进和试验重置 |
| Estimator | `fit/evaluate` | 率定与训练动作 |
| Operator | `build/forward` | 静态装配与单次求值 |

Workflow 内部只调用所需接口，不把各层细节合并成新的公共协议。

## 7. 后续运行证据

代码版本、环境、配置摘要、组件关系和报告在需要保存工件时独立采集。普通模拟、率定和训练不在启动阶段执行这些操作。

## 9. Callback 配置与清理

Model/Scheduler callback 使用稳定 ID 管理：

```yaml
run:
  callbacks:
    - id: step-logger
      class: my_project.callbacks.StepLogger
      params:
        prefix: "[demo]"
```

Callback 构造函数接收 `callback_id` 和 `params`。`remove_callback("step-logger")` 按 ID 删除，同一执行器中的重复 ID 会报错。

模拟与率定均由 Workflow 在 `finally` 中清理模型；直接使用 Scheduler 的高级调用方需要显式调用 `finish()`。

后续 Dataset/Mesh、端口与参数命名、Composition 和函数式训练演进纳入 [R0-01 后续接口收敛清单](R0-01-Workflow.md)。
