# 项目开发路线图

本文是 YunmengEnvs 的可执行开发路线图。规划以三个递进研究课题为主线，将每项工作拆分为可独立建立 feature 分支、独立验收的功能模块。接口尚未冻结，允许通过参考实现调整契约。

## 1. 研究主线与成果目标

### 博士研究主线

> **面向城市复合洪涝的可信机理—AI 协同建模与自主推演。**

三个研究阶段分别解决参数反演、耦合求解和自主推演问题：

```text
R1：噪声与缺测下的代理辅助稳健率定
  解决反问题，建立多事件数据、率定和泛化评价基础
        ↓
R2：守恒约束多保真神经修正的管网—地表耦合模拟
  解决正问题，形成博士核心数值算法贡献
        ↓
R3：领域中间表示与运行证据图驱动的可验证自主推演
  解决模型自动构建、运行验证和决策分析，形成前沿特色
```

### 2028 年申请时的目标成果组合

| 研究阶段 | 目标成果形态 | 主要证明 |
|---|---|---|
| R1 | 论文正式录用或发表 | 能独立提出并完成一项可复现的 AI 率定研究 |
| R2 | 核心实验完成并投稿 | 具备持续的数值方法与博士研究深度 |
| R3 | 原型、任务集和初步结果 | 具备清晰的创新方向和后续研究可行性 |

三篇论文不要求同时完成或录用。阶段出口以科学证据为准，不以功能数量为准。

## 2. 开发原则

- **一个研究问题对应一组必要功能**：不为论文之外的模型库扩张占用关键时间。
- **先建立可信基线**：机理模型、传统率定和普通代理必须先于复杂 AI 方法。
- **独立测试不参与调参**：最终测试事件、地形和工况不参与训练或模型选择。
- **接口随参考实现收敛**：每项核心契约至少由两个算法或场景验证。
- **运行证据是公共基础设施**：三个课题复用同一 `run_id`、事件、指标、图和报告体系。
- **LLM 不代替数值判断**：确定性程序负责验证、评分和动作，LLM 负责工具组织、解释和报告。
- **每个 feature 可独立验收**：范围、依赖、测试、文档和产物完整后再合并。

## 3. 总体依赖

```text
R0 共享研究底座
  ├─ R1 代理辅助稳健率定
  │    ├─ 多事件数据集与模型工件 ───────────────┐
  │    └─ 率定和泛化基准 ───────────────┐       │
  ├─ R2 守恒多保真神经修正              │       │
  │    ├─ 一二维耦合与 AI 求解基准 ─────┼───────┤
  │    └─ AI 监控、OOD 与回退证据 ──────┼───────┤
  └─ 基础运行事件与实验产物             │       │
       └────────────────────────────────┴───────┴─→ R3 可验证自主推演

R1 + R2 + R3 形成的方法与场景
  └─ 后续优化调度、JOSS、三维、水质、LBM、JAX 和分布式扩展
```

## 4. R0：共享研究底座

目标：建立三个课题共同使用的配置、实验、观测、接口和运行证据基础。R0 只开发支撑近期研究的最小集合，不单独追求完整框架。

具体工作包、依赖、双周排期和量化验收门禁见 [R0 共享研究底座：具体开发计划](R0.md)。

| 建议分支 | 功能范围 | 验收标准 | 依赖 |
|---|---|---|---|
| `feature/run-context-identity` | 定义 `run_id`、组件实例 ID、父级关系、配置摘要和代码版本 | 日志、结果、图和报告可由同一 `run_id` 关联 | 无 |
| `feature/config-schema-strict` | 建立版本化场景、模型、率定和实验 Schema；未知字段报错 | 拼写错误、缺字段和非法引用均产生带路径的诊断 | 无 |
| `feature/experiment-artifact-layout` | 统一配置快照、种子、数据、权重、指标、图和报告目录 | 实验可重复运行并定位全部输入输出 | run-context |
| `feature/test-pyramid-separation` | 区分单元、契约、数值验证、训练实验和工程场景 | 快速测试与长时实验可独立运行，结果由断言决定 | 无 |
| `feature/core-state-context` | 定义 `State`、`FieldSet` 和 `EvaluationContext`，明确当前、历史、阶段和迭代状态 | 同一算子可对不同状态求值；参考路径支持 `new_state = advance(old_state, ...)` | 无 |
| `feature/operator-contract-v1` | 以 `evaluate(state, context)` 替代隐式 DataHub 输入，声明空间贡献、后端和可微能力 | 新算子无需了解 Model、Scheduler 或 LLM；空间结果与时间格式无关 | core-state-context |
| `feature/time-advance-contract` | 空间贡献与时间推进分离，时间推进器形成完整时间步系统 | 后向 Euler 与 Crank–Nicolson 复用同一空间算子；公共流水线不写死时间格式 | operator-contract |
| `feature/equation-discretization-binding` | 方程语义项与 FDM/FVM、数值格式及 AI 参数分离，由独立绑定器选择实现 | 同一方程配置可切换两种扩散离散而不修改方程声明 | config-schema/operator-contract |
| `feature/base-solver-pipeline` | 下沉边界、状态构造、算子遍历、时间推进、贡献装配、求解、提交和回调 | FDM/FVM/混合求解器不再复制完整 `step()`；显式状态转移通过回归 | time-advance/equation-binding |
| `feature/estimation-contract-v1` | 统一参数名称、边界、运行、重置和模型级率定接口 | DDS 与代理率定驱动同一目标，无旧命名适配 | base-solver-pipeline |
| `feature/observation-dataset-contract` | 站点、断面、轨迹、多事件、噪声、缺测和时间对齐 | 训练、验证和最终测试可按事件严格隔离 | artifact-layout |
| `feature/runtime-event-core` | 定义统一事件、组件、时间、指标、严重度和证据引用 | Model、Solver、Estimator 产生同构事件 | run-context |
| `feature/runtime-probes-basic` | 采集生命周期、耗时、残差、极值、NaN/Inf 和错误 | `off/basic` 可切换，TRAIN 不引入计算图依赖 | runtime-event-core |
| `feature/run-summary-report` | 无 LLM 生成配置、性能、率定、事件和结果摘要 | 一次参考实验生成可独立阅读的报告 | runtime-probes-basic |

**阶段出口**：一份配置和一组数据可以重复生成相同实验、指标、图和报告；后续论文功能共享这些产物。

## 5. R1：泛化感知的代理辅助稳健率定

### 论文课题

> **Generalization-Aware Surrogate-Assisted Calibration of Urban Drainage Models under Noisy and Incomplete Observations**

核心问题：代理辅助率定能否减少真实模型调用，同时提高噪声、缺测和未见降雨事件下的稳健性。

### 功能分支

| 建议分支 | 功能范围 | 验收标准 | 依赖 |
|---|---|---|---|
| `feature/urban-drainage-reference-model` | 建立自研或外部一维排水参考模型及标准调用适配 | 标准算例通过，多事件可批量运行，模型版本可追踪 | R0 |
| `feature/calibration-baseline-dds` | 完成 DDS/差分进化等传统率定基线 | 单参数和多参数率定通过，越界与重置行为正确 | estimation-contract/reference-model |
| `feature/noise-missing-observation-generator` | 生成可控噪声、随机/连续缺测和观测布局方案 | 噪声与缺测配置可复现，原始数据不被覆盖 | observation-dataset |
| `feature/generalization-event-partition` | 建立率定、验证、最终测试事件划分和防泄漏检查 | 独立测试事件不参与训练、调参和代理选择 | observation-dataset |
| `feature/surrogate-calibration-model` | 训练参数—响应代理，保存权重、归一化和数据版本 | 代理可独立评估，并通过真实模型复核 | calibration-baseline/partition |
| `feature/active-learning-calibration` | 按误差、不确定性或信息增益选择下一组真实模型计算 | 相比随机采样减少达到同等误差的真实调用次数 | surrogate-calibration-model |
| `feature/calibration-uncertainty-metrics` | 参数后验/集合、预测区间、覆盖率和失败率指标 | 指标与参考统计实现一致，报告包含不确定性 | surrogate/active-learning |
| `feature/multievent-calibration-benchmark` | 合成孪生＋公开/实际管网，多噪声、缺测和独立事件实验 | 自动生成传统、普通代理和主动学习率定的统一结果表 | 本阶段前述功能 |
| `feature/paper-a-artifacts` | 固定论文配置、数据、权重、图、表和英文报告输入 | 一条命令重建论文主要结果与关键图 | multievent-benchmark |

### 必做对照与指标

- 对照：DDS/差分进化、集合或贝叶斯基线、普通代理、主动学习代理；
- 消融：单事件/多事件、固定划分/泛化感知评估、随机/主动采样；
- 指标：水位与流量误差、洪峰与峰现时间、跨事件退化、参数区间覆盖率、真实模型调用次数和失败率。

**阶段出口**：论文一的英文稿、可复现 benchmark、代码 release 和一套可用于申博陈述的初步结果。

## 6. R2：守恒约束多保真神经修正与耦合求解

### 论文课题

> **Conservation-Constrained Multi-Fidelity Neural Correction for Coupled Sewer–Surface Flood Modeling with Out-of-Distribution Fallback**

核心问题：神经修正能否提高管网—地表耦合模型的精度和速度，同时保持守恒、稳定及分布外可控性。

### 功能分支

| 建议分支 | 功能范围 | 验收标准 | 依赖 |
|---|---|---|---|
| `feature/linear-solver-controls` | 统一算法、初值、容差、预条件和收敛诊断 | 返回残差、迭代数和收敛原因 | core-state-context |
| `feature/2d-shallow-water-baseline` | 二维结构化浅水方程、湿干处理、边界和参考格式 | 经典算例、守恒、网格收敛和稳定性验证通过 | time-advance/linear-controls |
| `feature/2d-gpu-performance` | 设备常驻、后端选择、性能剖析和批处理 | 给出 CPU/GPU、网格规模、耗时、显存和加速比 | 2d-baseline |
| `feature/model-time-contract` | 明确模型当前时间、目标时间、内部子步和交换时间语义 | 不同本地步长模型可按目标时刻交换数据 | R0 |
| `feature/composition-exchange-v1` | 统一 Composition、端口、适配和执行；分离数据连接、迭代策略、模型角色与控制角色；默认复制交换 | DAG、非法环、单位、时间和回滚测试通过；代理无需新增耦合类型；内部 Mesh/Network 与交换 ElementSet 解耦 | model-time-contract |
| `feature/1d-2d-conservative-coupling` | 管网/河道与地表的水位、流量交换和守恒控制 | 总水量与界面交换误差达标，通过独立模型对照 | composition-exchange/R1/2d-baseline |
| `feature/multifidelity-training-dataset` | 组织一维、粗/细二维、观测和多工况数据 | 数据保真度、网格、工况和版本均可追踪 | R1/multievent-dataset |
| `feature/conservation-neural-correction` | 通量形式神经修正、软约束和硬守恒投影对照 | 零初始化等价物理；报告精度、守恒、非负和稳定性 | multifidelity-dataset/operator-contract |
| `feature/neural-surrogate-baseline` | 一个全代理求解器，用于与局部修正公平比较 | 与混合模型使用相同数据划分和评价指标 | multifidelity-dataset |
| `feature/ai-runtime-monitors` | 修正比例、输入偏移、不确定性、守恒和模型版本监控 | 可在运行证据中定位 AI 行为和异常 | conservation-correction/runtime-probes |
| `feature/uncertainty-ood-fallback` | 分布外检测、滞回、物理回退和恢复 | 报告覆盖率、误报、漏报及回退后误差 | ai-runtime-monitors |
| `feature/multifidelity-solver-policy` | 一维/二维、粗/细网格和代理/机理路径选择 | 在给定精度和时限下比较单一路径与自适应路径 | uncertainty-ood-fallback |
| `feature/paper-b-artifacts` | 固定多保真配置、权重、消融、性能和风险报告 | 一键重建论文主要图、表和回退时间线 | 本阶段前述功能 |

### 必做对照与指标

- 对照：一维、机理耦合、粗网格、纯代理、无约束修正、无回退混合模型；
- 独立测试：未见降雨、暴雨—风暴潮组合、不同地形、网格、时间步和长时程；
- 指标：洪涝范围、水深、流量、总质量、界面交换误差、加速比、显存、OOD 误报/漏报和回退后误差。

**阶段出口**：论文二的完整方法与实验、二维可验证基线、混合求解 release 和博士核心研究证据。

## 7. R3：领域中间表示与运行证据图驱动的自主推演

### 论文课题

> **Verification-Guided Autonomous Flood Scenario Modeling Using Domain Intermediate Representations and Runtime Evidence Graphs**

核心问题：LLM 能否在形式化模型表达、工具调用和数值验证反馈约束下，自主完成可复现的洪涝场景构建、推演和决策分析。

### 功能分支

| 建议分支 | 功能范围 | 验收标准 | 依赖 |
|---|---|---|---|
| `feature/domain-ir-spec` | 定义 EquationSpec、OperatorSpec、ModelGraph、ScenarioSpec、ExperimentSpec 和 DecisionSpec | IR 可验证、可序列化并映射到实际配置 | config-schema |
| `feature/config-static-analyzer` | Schema、单位、边界、参数、网格、稳定性和资源预评估 | 每项结论包含规则 ID、配置路径、证据和严重度 | domain-ir-spec |
| `feature/runtime-state-graph` | 构建配置—组件—运行—结果—事件的拥有、交换和执行图 | 可输出 JSON 图，覆盖 AI 回退和实际运行路径 | runtime-probes-basic |
| `feature/analysis-tool-api` | 提供配置、图、事件、指标、关键点、情景和工件查询 | LLM 无需解析原始日志即可获取结构化证据 | runtime-state-graph/run-summary |
| `feature/decision-indicator-score` | 水深、提前量、超警历时、暴露度、不确定性评分和区间预案 | 相同输入产生相同评分与预案，规则可审计 | analysis-tool-api |
| `feature/verification-feedback-agent` | LLM 生成受约束 IR，调用验证和计算工具并根据失败反馈修正 | 完成配置纠错、场景构建和实验执行任务集 | domain-ir/config-analyzer/tool-api |
| `feature/result-keypoint-analysis` | 总体、站点、断面、区域、时段、峰值和情景对比 | 所有数值可由工具复算并附数据引用 | analysis-tool-api |
| `feature/llm-decision-report` | 生成配置、运行、结果、评分和预案的可追溯报告 | 事实、推断和建议分栏，LLM 不修改评分与动作 | decision-score/keypoint-analysis |
| `feature/autonomous-scenario-benchmark` | 建立配置错误、场景构建和决策分析任务集及对照方法 | 比较直接生成、Schema、工具和完整验证反馈 | 本阶段前述功能 |
| `feature/report-provenance` | 关联 run、配置、代码、数据、权重、图、指标和报告版本 | 报告事实可追溯到具体证据 | llm-decision-report |

### 必做对照与指标

- 对照：LLM 直接生成、LLM＋Schema、LLM＋工具、完整 IR＋证据图＋验证反馈；
- 指标：配置有效率、数值验证通过率、任务完成率、规则执行一致率、事实准确率、证据覆盖率、人工修改次数、复现率和调用成本；
- 决策评价：误报、漏报、提前量、代价敏感损失和预案执行一致性。

**阶段出口**：论文三的原型系统、公开任务集、消融结果和申博研究计划的前沿特色。

## 8. 后续扩展

以下方向不进入前三篇论文的关键路径，按研究需要启动。

| 建议分支 | 扩展目标 | 启动条件 |
|---|---|---|
| `feature/differentiable-calibration` | 物理参数、初始场和边界的可微率定 | R1 完成且存在明确梯度优势假设 |
| `feature/learned-solver-acceleration` | 学习初值、预条件或粗网格修正 | R2 基线稳定且线性求解成为瓶颈 |
| `feature/control-action-contract` | 决策变量、控制端口、动作时间和人工确认 | 决策评分和预案模型已验证 |
| `feature/surrogate-accelerated-optimization` | 代理加速优化、高保真复核和主动采样 | R1/R2 代理可信 |
| `feature/multiobjective-reservoir-gate` | 防洪、供水、生态等多目标优化 | 有真实调度场景与约束数据 |
| `feature/water-quality-extension` | 源汇、反应和水动力—水质耦合 | 核心多场接口经 R2 验证 |
| `feature/lbm-reference-solver` | 非 PDE 项装配型算法和格子领域结构 | 需要检验算法兼容性 |
| `feature/jax-functional-kernel` | 纯函数状态转移、JIT、grad 和批量 | 后端能力确有 JAX 需求 |
| `feature/3d-reference-solver` | 三维场、稀疏求解、内存和性能扩展 | 有三维科学问题 |
| `feature/joss-release-preparation` | 稳定 release、研究使用证据、公开开发史和软件论文 | R1/R2 已被真实研究使用 |

## 9. 接口冻结门槛

接口按研究证据逐步冻结：

| 契约包 | 冻结前必须通过的验证 |
|---|---|
| Core Contract v0.1 | 显式状态输入、函数式状态转移、方程—离散绑定、两种空间算子、两种时间格式、统一求解器生命周期和线性求解诊断 |
| Estimation Contract v0.1 | DDS、代理率定、多事件重置、参数边界和不确定性实验 |
| AI Contract v0.1 | 神经修正、全代理对照、权重工件、运行监控和 OOD 回退 |
| Integration Contract v0.1 | 一二维交换、不同本地步长、适配误差和 LOOP 回滚；默认复制交换；内部领域拓扑与交换 ElementSet 解耦；预留独立可微交换能力 |
| Analysis Contract v0.1 | 运行图、分析工具、关键点、评分、证据报告和自主任务集 |

冻结后通过配置版本、迁移说明和弃用周期演进。

## 10. 每个 feature 的完成定义

- **范围**：只包含计划内功能，接口变更有设计记录；
- **实现**：公共流程无重复，错误包含组件和配置上下文；
- **测试**：单元、契约或数值验证与功能匹配，结果由断言决定；
- **复现**：配置、种子、数据、权重、代码和结果引用完整；
- **观测**：新运行模块接入必要事件、性能和计算指标；
- **数值**：提供守恒、收敛、解析解、公开算例或独立模型对照；
- **AI**：提供数据隔离、强基线、消融、跨工况和分布外评价；
- **决策**：评分、规则和动作确定可审计，并验证执行后果；
- **LLM**：事实、推断和建议可区分，数值结论可由工具复算；
- **文档**：更新能力状态、配置、接口、示例和论文产物索引。

## 11. 当前执行顺序

采用“核心契约链”和“R1 研究链”并行推进的方式。核心契约链防止后续返工，R1 研究链避免论文工作被接口建设完全阻塞。两条链在 `urban-drainage-reference-model` 和 `calibration-baseline-dds` 处汇合。

### A 链：核心契约优先

1. `feature/test-pyramid-separation`
2. `feature/run-context-identity`
3. `feature/config-schema-strict`
4. `feature/core-state-context`
5. `feature/operator-contract-v1`
6. `feature/time-advance-contract`
7. `feature/equation-discretization-binding`
8. `feature/base-solver-pipeline`
9. `feature/estimation-contract-v1`

**A 链门禁**：同一空间算子通过两种时间格式、同一方程声明通过两种离散实现、四类现有算子通过显式状态契约后，才能将公共求解流程用于新模型。

### B 链：R1 数据与实验准备

1. `feature/experiment-artifact-layout`
2. `feature/observation-dataset-contract`
3. `feature/generalization-event-partition`
4. `feature/noise-missing-observation-generator`
5. `feature/runtime-event-core`
6. `feature/runtime-probes-basic`
7. `feature/run-summary-report`

B 链优先使用已有模型和只读数据，不另行建立一套配置、状态或率定语义。

### 汇合：R1 论文方法

1. `feature/urban-drainage-reference-model`
2. `feature/calibration-baseline-dds`
3. `feature/surrogate-calibration-model`
4. `feature/active-learning-calibration`
5. `feature/calibration-uncertainty-metrics`
6. `feature/multievent-calibration-benchmark`
7. `feature/paper-a-artifacts`

### R2 数值基线

1. `feature/linear-solver-controls`
2. `feature/2d-shallow-water-baseline`
3. `feature/model-time-contract`
4. `feature/composition-exchange-v1`
5. `feature/1d-2d-conservative-coupling`

R1 论文进入稳定实验后，可并行推进 R2 数值基线；R3 只在 R1/R2 已产生可复用模型、数据和验证任务后启动。

## 12. 投稿与软件发布路线

- **论文一**：优先考虑环境建模、水文水动力方向的订阅制期刊；
- **论文二**：优先考虑水环境、计算地学和环境建模方向的订阅制期刊；
- **论文三**：优先考虑环境建模与科学计算工作流方向的订阅制期刊；
- **JOSS**：待稳定 release、真实研究使用、公开开发史和文档完整后单独准备；
- **开题材料**：以 R1 的录用成果、R2 的核心实验和 R3 的原型组成连续证据链。

框架功能服务于科学贡献，论文重点始终是方法、强基线、独立验证、适用边界和不确定性。
