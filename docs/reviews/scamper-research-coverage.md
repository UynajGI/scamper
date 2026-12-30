# Scamper 科研包基线 · A01

2026-12-29，218 工作区，计划基线 `d406c067a734`。新用例验证统一入口的实际使用流程。旧 QMC 记录独立列示，原报告保留 `verified=false`。

## 外部使用流程与实现范围

以下对照依据公开论文、文档和部分官方检索摘要。验证对象为 Scamper 的下游调用，未运行这些外部软件。分包实现与数值检查见[验收记录](scamper-upgrade-acceptance.md)。

| 参考资料 | 用户工作流 | Scamper 的对应选择 |
|---|---|---|
| [ALPS 2.0](https://doi.org/10.1088/1742-5468/2011/05/P05001) | Python 组织模拟输入和批次 | B01、G02 使用类型化参数网格和显式进程参数，保留本地 JSON 格式 |
| [Carlo.jl](https://doi.org/10.21468/SciPostPhysCodeb.49) | 并行调度、回火与检查点管理 | E01、H02 按逻辑任务维护随机流，恢复时核对已提交的样本与状态 |
| [TRIQS 3.3](https://triqs.github.io/triqs/3.3.x/userguide/c%2B%2B/hdf5/tutorial.html) | HDF5 科学对象回读 | B02、G01 保留物理量维度、复数分量和协方差。格式互操作仅涵盖 Scamper 自有数据 |
| [NetKet 统计接口](https://netket.readthedocs.io/en/stable/api/_generated/stats/netket.stats.statistics.html) | 二维链样本与分裂 R̂ | C02 同时报告秩归一化分裂和折叠 R̂、有效样本与退化原因 |
| [QMCPACK 方法手册](https://qmcpack.readthedocs.io/en/develop/methods.html) | 检查点保存构型与随机数状态 | E01 在确定性模型中回放并复核状态。回放耗时随已完成步数增长 |
| [ALF 2.0](https://doi.org/10.21468/SciPostPhysCodeb.1) | 预定义模型与哈密顿量的适用条件 | D02、D03 为键矩阵 SSE 声明基序、守恒量和支持的扇区 |
| [HOOMD-blue 4.0](https://hoomd-blue.readthedocs.io/en/v4.0.0/) | 自定义操作与触发写出 | D01、D03 分开注册更新、测量与检查点能力 |

## 研究者可复用的接口

分类相对计划基线 `d406c067a734`。同一工作项可能同时使用旧接口和新增入口。表中的“待验证”只描述运行环境与适用条件。

| 分类 | 工作项 | 入口与使用条件 |
|---|---|---|
| 可直接复用 | A01–A03、D01–D03 | `scamper` 保留三包命名空间。经典侧用 `ClassicalMC`、`PairInteraction`、`TrialEvaluator` 和 `Observable`，量子侧用 `SseTfim`、`BondMatrixModel` 和 `SseObservable`。下游实现 `MonteCarlo` 与 `FromParams` 即可接入 `Scheduler` |
| 需扩展 | B01–B03 | [TaskGrid](../../Carlo.rs/src/job/grid.rs) 将轴、约束和派生参数展开为可迭代的任务。`GridTask::stream_key` 提供逻辑随机流，[archive](../../Carlo.rs/src/output/archive.rs) 保存每条链的测量区间和保留级别 |
| 需新增 | C01–C03 | [单链](../../Carlo.rs/src/diagnostics/series.rs)和[多链](../../Carlo.rs/src/diagnostics/chains.rs)诊断接收热化后的序列。用 [reanalyze](../../Carlo.rs/src/output/reanalyze.rs) 从保留样本重算配对误差，输出与原始档案分开保存 |
| 需扩展 | E01、E02 | [Session](../../Carlo.rs/src/job/resume.rs) 按已提交边界恢复确定性单流任务。[精度控制](../../Carlo.rs/src/diagnostics/precision.rs) 把检查间隔、样本下限和误差目标交给调用方指定 |
| 需新增 | E03 | [无序平均](../../CMC.rs/src/observables/disorder.rs) 先区分无序样本和热重复。[权重分析](../../QMC.rs/src/analysis/weights.rs) 保留相位分母、祖先分组和近似约束信息 |
| 需新增 | F01、F02 | [BAR 与 MBAR](../../Carlo.rs/src/evaluable/multistate.rs) 适用于正权且有重叠的状态。[经典有限尺寸分析](../../CMC.rs/src/observables/scaling.rs) 提供 `binder_point`、`crossings` 和 `fit`，由下游选择区间与修正项 |
| 需扩展 | F03 | [量子外推](../../QMC.rs/src/analysis/extrapolation.rs) 以 `TauGrid::from_blocks` 组织虚时间均值和协方差。`reweight_sse` 使用展开阶数，`fit_slices` 用于离散时间片外推 |
| 需新增 | G01、G02 | [Python 读取器](../../python/scamper_io/reader.py) 支持分段归档和独立分析结果。[Job](../../python/scamper_io/jobs.py) 通过 `research` 运行四站环的 CMC 或 SSE 任务 |
| 需扩展 | H01–H03、J01、J02 | [作业数组](../../Carlo.rs/src/job/slurm.rs) 负责生成预览，Carlo 后端分配进程和随机流。交付包的依赖、数据格式及恢复条件见[迁移说明](scamper-upgrade-compatibility.md) |
| 待验证 | H01、H02 | 实际集群的队列策略、作业重提和多节点通信取决于部署环境。当前接口保留显式的资源请求与分片标识 |

### 三个独立扩展入口

[extensions](../../scamper/README.md#extending-scamper-from-rust) 从同一个 Cargo 示例提供以下入口。复用时可从 `tests/research` 中选取对应模块，业务依赖只需 `scamper`。

| 模式 | 下游调用 | 能力范围 |
|---|---|---|
| `classical` | [非均匀键与局域场](../../scamper/tests/research/custom_classical.rs)和[约束更新](../../scamper/tests/research/classical_update.rs) | `SpinTrial` 通过 `System` 计算试探能量，从同一个 `BatchSpinMove` 求磁化变化。`SpinDelta` 让 `FixedMagnetization` 同时读取两者，无需给通用 `ThermodynamicDelta` 增加领域字段 |
| `quantum` | [三站 XY 链](../../scamper/tests/research/custom_quantum.rs)和[键关联差](../../scamper/tests/research/bond_measure.rs) | 基矢为 `dd, du, ud, uu`。键交换守恒向上自旋数，热迹包含全部扇区。固定扇区抽样需要求解器提供相应的初始化与更新规则，当前示例在构造前拒绝该请求 |
| `sampler` | [二能级模型](../../scamper/tests/research/custom_sampler.rs)和[能力声明](../../scamper/tests/research/capabilities.rs) | 从 `<RayonBackend as Backend>::Rng` 取得随机数类型。用户定义转移、测量与预算。`Occupation` 和 `Spin` 配对保留，归档可重新分箱。该示例未定义检查点模式 |

### 方法来源

- Newman 与 Barkema 的 *Monte Carlo Methods in Statistical Physics*（1999）介绍平衡分布、详细平衡和自旋更新。Landau 与 Binder 的 *A Guide to Monte Carlo Simulations in Statistical Physics* 介绍矩和有限尺寸标度。两本教材均收录于工作区 `docs/ref/`。交点与数据塌缩另见 [Binder 的累积量](https://doi.org/10.1007/BF01293604) 和 [Fisher 与 Barber 的标度理论](https://doi.org/10.1103/PhysRevLett.28.1516)。
- [Vehtari 等的多链诊断](https://doi.org/10.1214/20-BA1221) 给出秩归一化、折叠和尾部有效样本量的定义。调用方需区分目标分布、链来源与观测量。
- [Bennett 双态估计](https://doi.org/10.1016/0021-9991%2876%2990078-4) 与 [Shirts 和 Chodera 的多态估计](https://doi.org/10.1063/1.2978177) 对应自由能分析。状态之间缺少重叠时，跨组的自由能差无法由样本确定。
- [Sandvik 的量子自旋讲义](https://arxiv.org/abs/1101.3281) 与 [Syljuåsen 和 Sandvik 的有向循环方法](https://doi.org/10.1103/PhysRevE.66.046701) 说明 SSE 展开、局域算符及更新。具体基序和常数平移由模型给出。

## 四包与测试发现

[根清单](../../Cargo.toml) 统一版本 `0.1.0-dev2`、Rust 2021。各行据包清单和 `src/lib.rs`。数字为 `tests/*.rs` 入口数，含 `suite.rs`，不计单测、文档测试和目录内模块。

| 包 | 默认 / 可选特性 | 可直接复用的公开入口 | 集成测试发现 |
|---|---|---|---|
| [carlo-rs](../../Carlo.rs/Cargo.toml) | 空。`hdf5` 引入 hdf5、tempfile，`mpi` 引入 mpi 并开 derive | `carlo_rs::{MonteCarlo, Context, TaskMaker, Run, RunConfig, Scheduler, Measurements, jackknife, Results}`，`cli`、`output` | 7 个，含 `suite`、`cli_binary`、`mpi_errors`、`r0_checkpoint`。另有 `carlo-rs` 二进制 |
| [cmc-rs](../../CMC.rs/Cargo.toml) | 默认 `hypergraph`。另有 `allocation-probe`、`io`、`temporal`、`cache-audit`，`hdf5`、`mpi` 转发 Carlo | `cmc_rs::{ClassicalMC, IsingModel, System}`，`algorithms`、`observables` | 1 个 `suite`，子目录经 `#[path] mod` 登记 |
| [qmc-rs](../../QMC.rs/Cargo.toml) | 空。`hdf5`、`mpi` 转发 Carlo | `qmc_rs::lattice::{SseTfim, SseTfimModel, SseTfimSampler}`，`prelude::SseTfim`、`capabilities` | 81 个，含 `suite` 和独立的 `adapters_lattice`、`sse_bond_matrix`、`r0` 等 |
| [scamper](../../scamper/Cargo.toml) | 自身为空，依赖保留 CMC 默认 `hypergraph`。仅 `hdf5`、`mpi` 分别转发三包 | [根导出](../../scamper/src/lib.rs) `scamper::{carlo_rs, cmc_rs, qmc_rs}` | 基线无集成入口。并行新增 `research_e2e`，见下表 |

四包沿用 Cargo 自动发现。包内单测随库或二进制，文档示例单列。顶层 `tests/<名>.rs` 可按目标选取，嵌套模块需由入口引入。[增量选择](../../.github/scripts/test-changed.py) 按路径选包和目标，条件特性、release 专有用例、`#[ignore]` 和多进程测试须另核对。

| 范围 | 证据与待办 |
|---|---|
| 既有独立消费者，已通过（历史） | [qmc-consumer](../../.github/tests/qmc-consumer/Cargo.toml) 自有 `[workspace]`，直接依赖 QMC、Carlo 和随机数库。`tests/fermion.rs` 检查带符号自旋结构及 HDF5 部分分箱与 RNG 恢复，`spin.rs` 检查 XXZ 副本合箱和横场自定义观测，`mpi.rs` 检查进程数、秩与控制进程。四组合及双进程见下文。未覆盖 CMC 或统一入口 |
| A01 独立工程 | [测试入口](../../scamper/tests/research_e2e.rs) 在 `CARGO_TARGET_TMPDIR` 下生成独立 `[workspace]`，只依赖默认特性的 `scamper`。以父工程锁文件为起点离线解析下游依赖，重放时加 `--locked`，核对完整标准输出。独立工程运行结束后移除，构建缓存与父工程隔离 |
| A02、A03 物理对照 | [独立入口](../../scamper/tests/research/main.rs) 比较同一四站环的热浴更新和 SSE 采样。无向边为 `(0,1) (1,2) (2,3) (3,0)`，`J=1, β=0.5, h=0`。两侧自旋本征值均为 ±1。每站能量与每站误差都按总量除以 4 |

## 四站环复现

在仓库根目录执行下列命令。首次运行需已缓存锁文件指定的依赖。默认测试运行两条短链并逐字节重放。第二条命令单独运行标记为 `ignored` 的长检。

```bash
cargo test --locked -p scamper --test research_e2e -- --nocapture
cargo test --locked --release -p scamper --test research_e2e -- --ignored --nocapture
```

外部工程从 `RngStreamKey::new(base).with_chain(id).seed()` 派生各链的调度种子，调度器按 `Initialization` 阶段初始化。经典链从全正构型开始。SSE 链输出初始化种子、原始阶数、绝对磁化和近邻关联，算符串容量 64。逐条核对 `SseEnergy = 4 − SseOrder / β`。枚举 16 个构型得到简并度 2、12、2，配分函数 27.048782764334526，总能量参考值 −2.145374415963298。

长检使用 CMC 基种子 122901、SSE 基种子 122902，每种算法 64 条链，每链先热化 2,048 次再测量 16,384 次。单链输出为每 128 次测量一箱的误差。算法间比较使用 64 个链均值的样本标准差除以 8，差值标准误按两侧标准误平方和开方。逐链检查样本数、随机种子与有限性，要求每侧的误差在 3 个标准误以内、标准误为正且不大于 0.02。

218 上的 Rust 1.100.0 在 `20261229T142445.557990Z` 和 `20261229T143131.815893Z` 两次校准中得到相同的 198 行输入、初始化、逐链与汇总记录。两次沿用相同种子，样本量按每种算法 64 链计算。独立复算检查了 128 个不同的调度种子、每条链 128 箱、每站量与总量的换算。缺失和非有限记录均为 0。

| 求解器 | 链数 | 总能量均值 | 标准误 | 与精确值之差除以标准误 | 判定 |
|---|---:|---:|---:|---:|---|
| CMC 热浴 | 64 | −2.144687653 | 0.002064277 | 0.332690 | 通过 |
| QMC SSE | 64 | −2.142740250 | 0.004946945 | 0.532483 | 通过 |

CMC 与 SSE 的总能量均值之差为 −0.001947403，标准误为 0.005360364。两侧各自与枚举结果对照。`20261229T142804.195040Z` 的独立工程短链及锁定重放通过。首次运行中 rustup 并发更新导致编译失败，日志与后续各次运行见[迭代台账](../plans/2026-12-29-scamper-research-upgrade-plan.md#81-迭代台账)。

## 旧 QMC 交付逐项复核

218 本机索引：`A` 为 `.qmc-overnight/acceptance-1229.json`（18:30），判据见同目录 `assess-1229.py`、`verify-1229.py`。以下 `R`、`D`、`I` 分别指 `target/qmc-close-1229/` 下的 `accepted/`、`final/delivery-main/`、`final/delivery-main/isolated/`。这些本机证据随构建目录清理可能丢失。**已替代**表示有后续同项或定向证据，原失败保留。未验证包括未跑或缺少同一候选的证据。

| A 中的目标 | 旧记录 | 后续证据与处置 |
|---|---|---|
| debug 普通目标 | 26/93，67 未结 | **已通过** 66 个未结项。`R/debug-run.log` 总计 92/93。**失败** `debug-carlo-rs-doc` 编译找不到 `jiff`，退出 101。**已替代** `R/main-doc.log` 后续 Carlo 5、QMC 4 个文档测试通过，原批次仍缺一项 |
| release 普通目标 | 26/93，67 未结 | **已通过** 全部 67。`R/standard.json` 和各目标日志共 93/93，1860 通过、91 忽略、0 过滤 |
| `mapping`、`packages` | 仅 F4-W2、R4a 完整，9/118 用例通过 | **已通过** 按 `packages[].tests[]` 的 `(target,name)` 逐对查 `R/QMC.rs-test-<target>.log`，原 109 个未结用例均恰有一条同名 `ok`，对应目标退出 0。合计 52/52 组、118/118 个不同用例，仅限映射回归 |
| `ignored_missing`、清单与执行 | 已覆盖 7，列缺 23，清单未齐 | **已通过** 原 23 对均能在 `R/extra.json` 找到成功的单例。完整 91 项中，84 项单例通过，5 项见 `R/mpi.json`（10 次、合计 27 秩），`mpi_child` 由 `distributed_errors` 覆盖，余 1 项见下一行 |
| `r0` 的 `default_resume::legacy_samples` | 完整清单补出 | **失败** `R/extra-run.log` 的 86 次中两次旧样本回放报状态不匹配。**已替代** `R/worm-final-{hdf5,mpi}.log` 各通过同名用例，`worm-final-{generated,corruption}.log` 另过 2+1 项。修复见 `d406c06`，`worm-final.sha256` 四文件与工作区相符 |
| `strict` | `scale_diagmc_prod` 已过，另两项未结 | **已通过** `R/strict-*.json` 分别为 `scale_diagmc_prod` 4、`scale_fermion_fft` 1、`suite` 中 `fermion_ctaux::release_ctaux_ed_diagnostics` 1。末项过滤 563 个 |
| `delivery`、`consumer ranks` | `delivery-4` 仅登记 7/18 步 | **已替代** `D/summary.tsv` 有 15 步退出 0。原 7 步为 `fmt`、`consumer-fmt`、`lib-{none,hdf5,mpi}`、`consumer-{none,hdf5}`。补齐 `consumer-mpi`、库和消费者各自的 `hdf5,mpi`、`lint`、`mpi-build`、`ranks`、`rust100`、`clippy`。库为 check，消费者为 test，`D/ranks.log` 两秩各过 1 项 |
| `archive-1`、`archive-2`、`unpacked`、可重复性 | 无归档哈希 | **失败** `D/archive-1.log` 验包时 Carlo 无法解析 `chrono`，退出 101。**已替代** `I/archive-{1,2}.log` 均退出 0，`1.sha256` 与 `2.sha256` 逐字节一致（Carlo、QMC 两包）。`I/unpacked.log` 2+1+2 通过，消费者用 `[patch.crates-io]` 指向解包目录 |
| `snapshot integrity`、候选交付 | 原检查未满足 | **已替代** `D/changed.txt` 为空，仅说明该轮结束时清单无变化。**未验证** 当前同源交付。核对时 `R/source.sha256` 的 568 项中 45 项不同，`D/files.sha256` 的 1049 项中 5 项不同，含 Worm 两文件。J01/J02 须冻结同一候选，复跑上述矩阵、四包离线消费与旧数据迁移 |
| `remote_ci`、`manual` | 远端 CI 未执行，审批和发布人工处理 | **未验证** 未见对应远端运行结果。候选报告补 CI 链接，审批和正式发布由维护者决定 |

### 两份未结目标索引

按 `A.debug.pending_or_failed` 与 `A.release.pending_or_failed` 去前缀求交集。`qmc_rs` 是库，`carlo-doc`、`qmc-doc` 是文档（debug 原名 `<包>-rs-doc`），其余为 QMC 集成目标。每项对应 `R/<原标签>.log`。两列各为 54+13 项。

| 原未结范围 | 目标名 | 去向 |
|---|---|---|
| 两者共有 3 | `carlo-doc qmc-doc qmc_rs` | debug 的 `carlo-doc` 失败后已替代，其余已通过 |
| 两者共有 17 | `adapter_errors adapters_lattice afqmc_windows analysis_deac analysis_resummation auxiliary_fields continuum_worm dqmc_canonical_fixed_field electronic_structure external_spin fciqmc fermion_fft_coupled fermion_fft_literature fermion_fft_reporting fermion_fft_strict fock_extensions impurity_general_interaction` | 已通过 |
| 两者共有 13 | `input_validation kanamori_carlo kanamori_cthyb kanamori_matrix_trace phase_projection r0 r2b_carlo r2b_dimer r2b_g4 r2b_two_particle r4c_carlo r4c_ctint r4c_graph` | 已通过 |
| 两者共有 21 | `r4c_interacting r4c_time_centered scale_afqmc_literature scale_diagmc_prod scale_dqmc_fixed_field scale_fermion_w5w6 scale_fft_dqmc_literature scale_impurity_prod scale_impurity_w6 scale_resummation_d1 scale_sign_prod scale_smoke scale_steady_prod scale_steady_w7 scale_var_w5w6 scale_variational_w5 sse_bond_matrix steady_inchworm_keldysh suite variational_phase_e3 worm_long_range` | 已通过 |
| 仅 debug 13 | `adapters_impurity adapters_steady architecture characterization dqmc_thermal impurity_cluster_test lattice_observables mps_variational multiorbital_ed r2b_inchworm scale_fermion_fft variational_r4a zscore_seeds` | 已通过 |
| 仅 release 13 | `auxiliary_projected auxiliary_upstream fermion_projector impurity_delta_audit r4c_time scale_fermion_prod scale_impurity_p2 scale_lattice_boson_prod scale_lattice_prod scale_lattice_w4 scale_mixed_p2 scale_var_w7w8 variational_power` | 已通过 |

## 按问题类型保留边界

| 已修复的实现问题 | 待复验的交付问题 | 开放科学问题 |
|---|---|---|
| Dense Worm 压缩后旧检查点校验见上表，保留损坏状态拒绝测试 | [Carlo](../../Carlo.rs/VALIDATION.md) 的历史框架统计与本次目标分开。新候选复核文档、依赖、打包和恢复，A01 单独留存外部输出 | [CMC](../../CMC.rs/VALIDATION.md) C04 关联渗流、C05 Gibbs 体积分辨率、C07 无序与热历史保留原阈值和反例。[QMC](../../QMC.rs/VALIDATION.md) F3-W1 相位分母、F3-W3 约束投影偏差仍为专项。`research-1229.json` 是 R2c 旧数据再分析，严格 FFT 分母可分辨 0/4、历史退出 1。旧 38/40、11/12 不计入新计划 |
