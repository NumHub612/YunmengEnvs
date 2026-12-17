# 项目开发计划

本文是可执行的功能开发计划。每个功能项原则上对应一个独立 feature 分支，包含明确的范围、依赖和验收条件。当前接口尚未冻结，计划中允许进行契约调整。

## 1. 开发策略

### 长期目标

建设配置驱动、AI 原生、可验证、可集成的环境流体智能建模与计算框架，覆盖：

- 一二维水动力、水文、水质及其他环境流体算法研究；
- AI 算子、AI 求解器、AI 率定和多保真计算；
- 水文—管网—河道—地表—地下水模型集成；
- 运行时监控、全局状态图和 LLM 分析报告；
- 城市洪涝、水库群和闸泵站优化调度。

### 近期主线

1. 核心接口、配置、实验与监控底座；
2. 一维水动力/水文 AI 率定垂直链路；
3. 二维水动力 GPU 与 AI 求解垂直链路；
4. 一二维集成和城市洪涝场景；
5. LLM 分析、验证反馈与优化调度。

同一阶段只保留少量活跃分支。长期方向通过接口扩展点和参考算例保留，不同时展开完整实现。

### 分支约定

- 分支名：`feature/<领域>-<功能>`；
- 一个分支只解决一个可独立验收的功能；
- 接口调整与大规模实现分开提交；
- 新算法至少附带一个最小数值测试和一个参考算例；
- 新运行模块同步提供事件、指标和报告接入；
- 文档、配置 Schema、测试和实现同步更新。

## 2. 里程碑与依赖

```text
M0 文档、配置、运行身份和契约测试
  └─ M1 核心状态、算子、时间推进、求解控制与运行时事件
       ├─ M2 一维模型 + AI 率定 + 神经修正
       │    └─ 论文方向 A：可微/代理辅助率定与跨事件泛化
       ├─ M3 二维 GPU + AI 求解 + 不确定性回退
       │    └─ 论文方向 B：守恒多保真机理—神经求解
       └─ M4 模型时间、组合、适配、一二维耦合与城市洪涝
M1 + M2/M3 的结构化证据
  └─ M5 LLM 配置分析、结果报告与验证反馈
       └─ 论文方向 C：领域中间表示与可验证自主建模
M3 + M4
  └─ M6 水库群和闸泵站优化调度
M7 三维、水质、LBM、JAX 与分布式扩展按研究需求启动
```

## 3. 接口演进工作包

这些工作包优先于大规模模型开发，并通过参考实现验证。

| 建议分支                                  | 接口调整                                                                | 验收条件                                                       |
| ----------------------------------------- | ----------------------------------------------------------------------- | -------------------------------------------------------------- |
| `feature/core-state-context`              | 定义 `State`、`FieldSet`、`EvaluationContext`，明确当前、历史和阶段状态 | 同一算子可对当前状态、RK 阶段状态和 Newton 迭代状态求值        |
| `feature/equation-discretization-binding` | 方程语义项与 FDM/FVM、格式和 AI 参数分离；编译职责移出纯方程声明        | 同一方程配置可切换两种扩散离散而不修改方程定义                 |
| `feature/operator-contract-v1`            | 算子采用显式状态输入；元数据声明输入、输出、维度、后端和可微能力        | 最小算子无需了解 Scheduler、Model 或 LLM                       |
| `feature/time-advance-contract`           | 空间贡献与时间推进分离                                                  | 后向 Euler 与 Crank–Nicolson 复用同一空间算子                  |
| `feature/solver-public-contract`          | 收缩求解器必需方法，装配、训练、快照作为可选能力                        | 新固定方程求解器只实现必要的生命周期与状态接口                 |
| `feature/backend-capability-matrix`       | 声明后端、设备、梯度、批量和 JIT 支持                                   | 不支持的能力在初始化时给出明确错误，文档自动或半自动生成能力表 |
| `feature/estimation-contract-v1`          | 统一参数命名、边界、运行、重置和模型级率定接口                          | DDS 与梯度率定驱动同一目标，无旧命名适配分支                   |
| `feature/model-time-contract`             | 明确当前时间、目标时间、内部子步和数据时间语义                          | 两个不同本地步长模型能按目标时刻交换数据                       |
| `feature/coupling-semantics-v1`           | 分离数据连接、迭代执行、模型类型和控制角色                              | 代理模型无需新增耦合类型即可替换物理模型                       |
| `feature/snapshot-semantics`              | 区分 TrialState、SolverState 和 Checkpoint                              | 分别通过试验重置、耦合回滚和跨进程恢复测试                     |

## 4. M0：项目与实验基础

目标：统一文档、配置、运行身份、实验产物和质量入口。
| 建议分支 | 功能范围 | 验收标准 | 依赖 |
|---|---|---|---|
| `feature/docs-information-architecture` | 重建首页、导航、愿景、架构、AI、监控、LLM 和开发计划 | 文档构建通过，无失效导航和空占位主页 | 无 |
| `feature/run-context-identity` | 定义 `run_id`、组件实例 ID、父级关系、配置摘要和代码版本 | 同次运行的日志、结果、图和报告可用同一 `run_id` 关联 | 无 |
| `feature/config-schema-strict` | 为场景、模型、求解器、算子和任务建立版本化 Schema；未知字段报错 | 拼写错误、缺字段和非法引用均产生带配置路径的诊断 | 无 |
| `feature/experiment-artifact-layout` | 统一配置快照、种子、权重、数据、指标、图和报告目录规范 | 同一实验可重复运行并准确定位全部输入输出 | run-context |
| `feature/contract-test-toolkit` | 提供算子、求解器、参数、快照、后端和生命周期测试基类/工具 | 一个外部示例组件可复用契约测试 | core-state-context |
| `feature/test-pyramid-separation` | 区分单元测试、契约测试、数值验证、训练实验和工程场景 | 快速测试与长时训练可独立执行，失败由断言决定 | contract-test-toolkit |

**阶段出口**：新贡献者能从文档理解项目边界；每次实验有唯一身份和可复现产物；测试不再只打印 PASS/FAIL。

## 5. M1：核心计算与运行时观测底座

目标：冻结 Core Contract v0.1 的候选语义，并形成最小全局运行视图。

| 建议分支                            | 功能范围                                                      | 验收标准                                               | 依赖                         |
| ----------------------------------- | ------------------------------------------------------------- | ------------------------------------------------------ | ---------------------------- |
| `feature/datahub-state-history`     | 将当前状态访问、历史缓冲和派生缓存职责分开                    | 当前场、历史场和 TRAIN 图行为均有独立测试              | core-state-context           |
| `feature/base-solver-pipeline`      | 下沉边界、算子遍历、求解、提交、状态和回调公共流程            | FDM/FVM/混合求解器不再复制完整 `step()`                | operator/time-advance        |
| `feature/linear-solver-controls`    | 统一算法选择、`x0`、容差、最大迭代、预条件和诊断结果          | CG/直接法实验返回残差、迭代数和收敛原因                | core-state-context           |
| `feature/nonlinear-solver-baseline` | 增加 Picard 或 Newton 参考路径及收敛策略                      | 一个非线性扩散算例可独立更换外层求解策略               | time-advance/linear-controls |
| `feature/runtime-event-core`        | 定义 `RuntimeEvent`、级别、时间、组件、指标、严重度和证据引用 | Scheduler、Model、Solver 产生同构事件                  | run-context                  |
| `feature/runtime-probes-basic`      | 采集生命周期、步耗时、当前时间、残差、极值、NaN/Inf 和错误    | `off` 与 `basic` 模式可切换，TRAIN 不引入图依赖        | runtime-event-core           |
| `feature/runtime-state-graph`       | 构建拥有、交换和执行关系；保存周期快照与事件流                | 可输出 JSON 图，定位到具体模型、求解器、算子和端口     | runtime-probes-basic         |
| `feature/monitor-rules-supervisor`  | 阈值、滞回、异常事件与确定性动作分离                          | Monitor 不直接改状态；回退/减步/终止由 Supervisor 执行 | runtime-state-graph          |
| `feature/run-summary-report`        | 无 LLM 生成配置摘要、性能、收敛、事件和结果指标报告           | 一次参考运行生成可独立阅读的 HTML 或 Markdown 报告     | runtime-state-graph          |

**阶段出口**：核心算法可替换，公共步进唯一，线性求解可诊断，运行证据可查询，监控采样不会强制每步主机同步。

## 6. M2：一维模型、AI 算子与 AI 率定

目标：形成“配置—观测—率定/训练—独立验证—预报—报告”的第一条完整科研链路。

| 建议分支                                   | 功能范围                                                          | 验收标准                                           | 依赖                           |
| ------------------------------------------ | ----------------------------------------------------------------- | -------------------------------------------------- | ------------------------------ |
| `feature/1d-transport-baseline`            | 一维对流—扩散—反应参考模型，统一物理参数与数值配置                | 解析解/制造解、收敛阶和守恒测试通过                | M1                             |
| `feature/1d-river-hydrology-baseline`      | 一维河道或概念性水文参考模型，支持断面、入流、糙率/产流参数和观测 | 标准算例通过，至少一个多事件场景可用于独立率定验证 | M1/observation-dataset         |
| `feature/boundary-context-timeseries`      | 时间序列、常数、 prescribed 与依赖状态边界上下文                  | 边界长度、单位、时间和状态访问有明确测试           | M1                             |
| `feature/observation-dataset-contract`     | 站点/断面观测、轨迹、多事件数据、缺测和时间对齐                   | 训练、验证和测试可按事件严格隔离                   | artifact-layout                |
| `feature/calibrator-api-unification`       | 统一 DDS 等无梯度率定与新参数契约                                 | 完成单参数和多参数率定，越界和重置行为正确         | estimation-contract            |
| `feature/differentiable-calibration`       | 物理参数、初始场和指定边界的梯度率定                              | 梯度通过有限差分检查，结果与无梯度基线比较         | backend-capability/calibrator  |
| `feature/ai-correction-operator-v1`        | 局部神经残差、归一化、零初始化、权重工件和可选守恒约束            | 纯物理等价初始化、训练前后和跨事件指标可复现       | observation/backend-capability |
| `feature/surrogate-assisted-calibration`   | 代理模型、主动采样或贝叶斯优化，返回机理模型复核                  | 报告达到同等误差所需的真实模型调用次数             | calibrator/observation         |
| `feature/ai-runtime-monitors`              | 修正幅度、loss、梯度范数、参数越界、输入偏移和模型版本监控        | 全局图可定位 AI 算子并显示当前模型版本             | ai-correction/runtime-graph    |
| `feature/multievent-calibration-benchmark` | 多事件、多参数、噪声和稀疏观测基准                                | 包含 DDS、可微、代理辅助和混合率定的统一结果表     | 本阶段前述功能                 |

**阶段出口**：形成第一篇论文所需的可复现数据、强基线、消融实验和工程报告。

## 7. M3：二维 GPU 与 AI 求解器

目标：建立可信二维基线，再研究 AI 加速、闭合和代理路径。

| 建议分支                              | 功能范围                                          | 验收标准                                           | 依赖                           |
| ------------------------------------- | ------------------------------------------------- | -------------------------------------------------- | ------------------------------ |
| `feature/2d-shallow-water-baseline`   | 二维结构化浅水方程、湿干处理、边界和参考格式      | 经典解析/文献算例、守恒、网格收敛和稳定性验证通过  | M1                             |
| `feature/2d-gpu-performance`          | Torch 或 JAX 候选后端、设备常驻、性能剖析和批处理 | 给出 CPU/GPU、网格规模、每步耗时、显存和加速比     | 2d-baseline/backend-capability |
| `feature/2d-ai-closure`               | 地形、阻力或粗网格闭合的神经修正及物理约束        | 跨地形、边界和网格测试；报告守恒和极值行为         | 2d-gpu/ai-correction           |
| `feature/learned-solver-acceleration` | 学习初始猜测、预条件或粗网格修正                  | 精度容差不放松，比较迭代数、总耗时和失败回退       | 2d-gpu/linear-controls         |
| `feature/neural-surrogate-solver`     | 一个全代理求解器参考实现及统一权重加载            | 通过求解器生命周期测试，可与混合求解器公平比较     | 2d-gpu/observation             |
| `feature/uncertainty-ood-fallback`    | 不确定性、分布外检测、滞回和物理回退              | 构造分布内外工况，评估覆盖率、误报、漏报和回退结果 | ai-runtime-monitors/surrogate  |
| `feature/multifidelity-solver-policy` | 一维/二维、粗/细网格和代理/机理路径选择           | 在给定精度和时限下与单一路径比较成本与风险         | uncertainty-fallback           |
| `feature/2d-ai-benchmark-report`      | 固定数据、权重、配置、图表和消融实验              | 一键重建论文主要表格和图，运行时证据完整           | 本阶段前述功能                 |

**阶段出口**：形成博士主线所需的核心方法、二维验证和精度—速度—风险证据。

## 8. M4：模型集成与一二维耦合

目标：验证 OpenMI 风格接口，形成可组合的水文与水动力模型图。

| 建议分支                              | 功能范围                                               | 验收标准                                     | 依赖                         |
| ------------------------------------- | ------------------------------------------------------ | -------------------------------------------- | ---------------------------- |
| `feature/model-lifecycle-time-v1`     | 对齐模型状态机、当前时间、目标时间和内部子步           | 生命周期、结束、失败和重初始化契约测试通过   | model-time-contract          |
| `feature/composition-scheduler-v1`    | 统一 Composition、LinkSpec、ExecutionPlan 和 Scheduler | DAG、LOOP、非法环、失败传播和回滚有契约测试  | model-lifecycle-time         |
| `feature/exchange-adapters-v1`        | 单位、时间、点/面/区域和自定义保守映射                 | 单位错误被拒绝，时间语义明确，映射误差可查询 | composition-scheduler        |
| `feature/1d-2d-conservative-coupling` | 河道—地表水位/流量交换和守恒控制                       | 耦合总水量误差、界面稳定性和独立模型对照达标 | exchange-adapters/M2/M3      |
| `feature/surrogate-linkable-model`    | 将代理求解器封装为同端口模型组件                       | 物理与代理组件可在同一场景配置中互换         | surrogate-solver/composition |
| `feature/integrated-runtime-graph`    | 展示跨模型交换、版本、时间差、适配和回退               | 可从全局图定位交换阻塞和耦合误差来源         | runtime-graph/composition    |
| `feature/urban-flood-reference-case`  | 水文/管网/河道/二维地表中选取可验证的最小组合          | 历史或公开事件复盘、指标、关键点和报告完整   | 本阶段前述功能               |

**阶段出口**：Integration Contract v0.1 冻结候选；模型集成由真实耦合算例验证。

## 9. M5：LLM 配置分析与结果报告

目标：基于结构化证据完成从配置到结果的智能分析，再逐步引入验证反馈自主建模。

| 建议分支                              | 功能范围                                                   | 验收标准                                             | 依赖                         |
| ------------------------------------- | ---------------------------------------------------------- | ---------------------------------------------------- | ---------------------------- |
| `feature/config-static-analyzer`      | Schema、单位、边界覆盖、参数、网格、时间、稳定性和资源预估 | 每项结论包含规则 ID、配置路径、证据和严重度          | config-schema                |
| `feature/analysis-tool-api`           | 提供配置、运行图、事件、指标、关键点、情景和工件查询工具   | LLM 无需解析原始日志即可获取结构化证据               | runtime-graph/run-summary    |
| `feature/llm-config-analysis`         | 生成合理性、质量、风险和预评估报告                         | 硬性错误由验证器判定；LLM 推断与事实分栏             | config-analyzer/tool-api     |
| `feature/result-keypoint-analysis`    | 总体评估、站点/断面/区域/时段分析、峰值和情景对比          | 所有数值可由工具复算，报告附曲线与数据引用           | tool-api                     |
| `feature/report-provenance`           | 报告关联 run、配置、代码、数据、权重、图和指标版本         | 报告中的事实可追溯到具体证据                         | result-keypoint              |
| `feature/verification-feedback-agent` | LLM 生成受约束的方程/模型图/实验计划，执行验证并修正       | 建立任务集，评价完成率、验证通过率、人工修改和复现率 | 本阶段前述功能及稳定核心接口 |
| `feature/llm-analysis-evaluation`     | 构造配置错误、数值异常和结果解释基准                       | 报告幻觉、错误漏检和错误修正均有定量评估             | verification-feedback-agent  |

**阶段出口**：LLM 的研究价值体现在领域中间表示、验证反馈和可复现任务集，而非单纯文本生成。

## 10. M6：优化调度与闭环应用

目标：在可信模型与代理基础上支持水库群和闸泵站联合调度。

| 建议分支                                     | 功能范围                                     | 验收标准                                    | 依赖                            |
| -------------------------------------------- | -------------------------------------------- | ------------------------------------------- | ------------------------------- |
| `feature/control-action-contract`            | 决策变量、控制端口、动作时间、约束和人工确认 | 控制动作与模型状态、参数和观测量明确区分    | model-time-contract             |
| `feature/optimization-problem-schema`        | 目标、约束、决策空间、情景和评价指标配置化   | 同一问题可切换至少两种优化算法              | control-action                  |
| `feature/surrogate-accelerated-optimization` | 代理加速评价、高保真复核和主动采样           | 比较优化收益、真实模型调用次数和约束违背    | surrogate-model/optimization    |
| `feature/multiobjective-reservoir-gate`      | 防洪、供水、生态等多目标及闸泵约束           | 输出 Pareto 方案、约束检查和可解释对比      | optimization/urban-case         |
| `feature/closed-loop-evaluation`             | 预报—推演—评估—执行建议—事后复盘             | 全链路有 run ID、审批、动作、结果和偏差记录 | integrated-graph/multiobjective |

## 11. M7：算法与规模扩展

这些分支用于验证架构扩展性，按研究和实际需求启动。

| 建议分支                                 | 验证目标                             | 最小验收                                   |
| ---------------------------------------- | ------------------------------------ | ------------------------------------------ |
| `feature/water-quality-extension`        | 源汇、反应、多变量和水动力—水质集成  | 一个对流扩散反应及一个耦合算例             |
| `feature/lbm-reference-solver`           | 非 PDE 项装配型算法与格子领域结构    | 一个标准 LBM 算例，不强求复用 FEM/FVM 网格 |
| `feature/3d-reference-solver`            | 三维场、稀疏求解、内存和后端扩展     | 一个三维标准算例及规模性能报告             |
| `feature/jax-functional-kernel`          | 纯函数状态转移、JIT、grad 和批量能力 | 一个参考算子与求解路径通过 JAX 变换        |
| `feature/distributed-partition-baseline` | 分区、halo、通信和并行诊断           | 一个二维算例的并行一致性与扩展性测试       |

## 12. 论文与开题对应关系

| 成果             | 核心问题                                                          | 依赖功能                 |
| ---------------- | ----------------------------------------------------------------- | ------------------------ |
| 论文 A：AI 率定  | 可微、代理辅助和混合率定是否在跨事件与稀疏观测下具有优势          | M2 全部                  |
| 论文 B：AI 求解  | 守恒神经修正、多保真加速和不确定性回退能否兼顾精度、速度与风险    | M3 全部                  |
| 论文 C：自主建模 | 领域中间表示与数值验证反馈能否提高 LLM 建模的正确性和可复现性     | M5 全部，复用 M2/M3 场景 |
| 开题主线         | 面向河网—地表或沿海城市洪涝的可信多保真机理—AI 协同建模与自主推演 | M2、M3、M4，M5 作为特色  |

框架功能不直接替代科学贡献。论文应围绕方法、强基线、独立验证、适用边界和不确定性展开。

## 13. 每个 feature 的完成定义

一个功能分支只有同时满足以下条件才合并：

- 范围：只包含计划内功能，接口变更有简要设计记录；
- 实现：公共路径无重复实现，错误信息包含组件和配置上下文；
- 测试：单元、契约或数值验证与功能相匹配，结果由断言判定；
- 文档：状态标记、配置、接口和使用示例同步更新；
- 可复现：配置、种子、数据、权重和结果引用完整；
- 可观测：新运行模块接入必要事件和性能指标；
- 验证：数值算法提供守恒、收敛、解析解或公开算例中的适用证据；
- AI：提供训练/验证/测试隔离、基线、权重工件和运行行为指标；
- LLM：事实、推断和建议可区分，数值结论可由工具复算。
