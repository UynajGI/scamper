# QMC.rs 开发计划：Family 地图、联邦式分层与演进路线

> 日期：2026-10-30

[2026-12-28 05:28 验收](../../QMC.rs/VALIDATION.md#accept-0528)补充 4×4 公开方格配对、开壳层和原世界线平均相位上界。四站后代合并估计新留出 36/42 组通过，8×8 正则热浴 U=20 的 Szz 双初态差为 24.449 SE。第一阶段限定生产 38/40，第二阶段 11/12。

2026-12-28 的[全量回归](../../QMC.rs/VALIDATION.md#accept-2359)已通过。第一阶段实现 40/40，限定生产 38/40。第二阶段实现 12/12，限定生产 11/12，新增通过 R2a、R2b、R3a、R3b、R4c 的已验范围。两阶段分别计数，R2c 复核 F3-W1 与 F3-W3。具体参数及失败记录见[验收报告](../../.qmc-overnight/accept-2359.md)。[02:35 循环配对复验](../../QMC.rs/VALIDATION.md#accept-0235)补充开边界 U=8 的 12 组有限窗通过记录。另行验证的补偿重采样全配对使 384 个八链分母通过，48 步留出能量仍超限。无行列式 FFT 的相位分母仍未通过。
> 范围：`QMC.rs`（package `qmc-rs`），约 19k 行
> 状态：计划稿。本轮只定义架构与路线，不改代码。
> 关联：`research/vmc/DESIGN.md`（variational family 的权威分层设计）
> 后续：[QMC.rs 第二阶段研究底座扩展计划](2026-11-26-qmc-rs-research-expansion-plan.md)。新计划覆盖现有六族及新增求解器的 Carlo.rs 接入、上游源码索引与扩展工作包。
>
> **2026-12-27 验收**　[第一阶段](2026-10-30-qmc-textbook-coverage.md)实现 40/40，限定生产 38/40。[第二阶段](2026-11-26-qmc-rs-research-expansion-plan.md#research-status-2026-12-26)实现 12/12，限定生产 6/12。[11:17 冻结回归](../../QMC.rs/VALIDATION.md#accept-1117)和[专项证据](../../.qmc-overnight/accept-1227.md)记录适用条件、原始失败和独立复验。
>
> **实施状态（2026-10-30，分支 `feat/qmc-federated-families`）**
> P0 特征化、P1 API 重置、P2 lattice 观测计划、P3 泛型 adapter 已落地；
> P5 的格式化、clippy、README、示例已同步。参数解析去重已在后续收口完成，见 §9.7。
> P4 provenance 仍是可选项。新增 `CustomSpinModel` builder 作为低门槛
> 自定义哈密顿量入口；新增 F1 的 Trotterized TFIM PIMC（Wolff 团簇更新），
> 已与 `2 x 2` 精确枚举和两格点 ED 对齐；新增 F2 的 CT-INT SIAM
> 单杂质 Anderson 求解器，已与原子极限和单浴能级 ED 对齐（含符号修正）；
> 新增 F3 的共享行列式能力（LU / 逆 / Sherman–Morrison）与 2/4 格点
> Hubbard DQMC（等时 Green 函数比值更新、Hirsch 能量估计器），已与半填充
> ED 对齐（非相互作用、U=1、能量与解析非相互作用二聚体）；新增 F4 的 fixed-node DMC（`WaveFunction::sign` +
> 节点跨越拒绝），已用两自旋全同费米子谐振阱（1s+2p，E=4ω）验证；
> 新增 F2 的 CT-AUX SIAM 求解器（辅助 Ising 场 + 展开阶数相互作用能估计），
> 已与原子极限/单浴能级 ED 对齐；新增 F3 的晶格 CT-INT 与晶格 CT-AUX
> （Hubbard 链），已与 2/4 格点半填充 ED 对齐；CT-INT/CT-AUX 均新增杂质
> Green 函数（Dyson/顶点修正，8 点网格），已与 ED 谱表示对齐。新增 F2 的
> CT-HYB 段表示求解器（段/满线插入、对换、边界翻转），原子极限、单浴/双浴 ED
> 与同种子可复现性均已通过。关键修正是负时差杂化矩阵的反对易边界符号：加入后
> 段行列式在多段扇区非平凡，密度与双占据与 ED 对齐。行列式能力已按
> 规则二抽取到 `capabilities/`；架构门修复了路径匹配 bug，现在真实执行 family
> 隔离检查。新增 F6 的首个入口：驱动/耗散两能级系统的量子轨迹（quantum-jump）
> 稳态 Monte Carlo，已与 Lindblad/Bloch 稳态对齐，并建立独立 `steady/` family。
> 新增 F4 的 PIGS 路径积分基态内核（谐振子中心 bead 的方差投影到 1/(2ω)）；
> 新增 F1 的 canonical Bose–Hubbard 路径积分求解器（共享 CSR 图、小体系精确核、
> heat-bath 路径采样）、TFIM SSE（有限 M、对角更新 + 空间-时间簇更新）与
> **连续时间 TFIM worldline**（连续翻转时间、无 Trotter），均已与 2/4 格点 ED 对齐。
> 新增 Heisenberg SSE 确定性 loop（对角 + 交换算子串、逐 loop 1/2 翻转），
> 2 格点二聚体与 4 格点链 ED 对照通过；解析延拓补齐 Bryan 奇异值截断
> （`analysis::maximum_entropy_svd`）；新增半满 Hubbard 的 Gutzwiller
> 投影 VMC（Slater 行列式 × `g^{N_double}`），2/4 格点半满 ED 对照通过；
> CT-HYB 增加无限 U 约束段（禁止双重占据，大 U ED 对照）；新增 RBM 神经
> 量子态（SR 训练，4 格点 TFIM 变分能量与 ED 差 ~1e-5）与 t-VMC 实时演化
> （2 格点淬火与精确时间演化差 <0.05）；新增 F3 的约束路径 AFQMC，
> 半满 2/4 格点 Hubbard 基态能量与 ED 差 <0.02；新增 Heisenberg SSE
> 的对角测量 post-measurement 条件化，4 格点 ED 对照通过。随后加入非对角
> 总自旋测量的 post-measurement SSE（Baweja 2025 的 sign-free NN 单态类，
> 4/6 格点 ED 对照，平均符号恒为 +1；NNN 三重态与一般结果仍缺）。
> 新增 F5 的图展开种子（Holstein tadpole + sunset，声子 Fock ED 验证）。新增 F1 的 TFIM 键展开 worm（固定尾、闭扇区归一化 Green 函数，8×2/4×4 空间-时间精确枚举）与 F4 的 `GfmcKernel` 调度器入口（复用已验证的分支/种群/forward-walking 内核，精确本征态下混合/纯估计量均为 E0）。
> 全部 QMC 测试（167 单元 + 207 集成 + 架构/特征化/observable 套件）通过。

## 1. 摘要与决策

QMC.rs 当前已落地五个 family：lattice、impurity、variational、fermion、steady。但教材语料（`docs/ref/` 与 `docs/ref/md/monte-carlo/`）覆盖的算法远不止这四类：SSE、PIMC/PIGS、CT-INT/CT-AUX/CT-HYB、DQMC/AFQMC、DiagMC、稳态 QMC、NQS 都在其中，另有一批属于 CMC 的经典 MC。

因此本计划分两层：

1. **架构层**：联邦式 family 模板。每个 family 是一条独立产品线，内部按 L0-L5 分层；family 之间零内部依赖，只共享 Carlo 宿主契约和经过"规则二"检验的通用能力。
2. **算法层**：一张完整的 family 地图，标明每个教材算法家族的落位方式（扩展现有 family / 新 family / 共享能力 / 不属于 QMC.rs）、当前状态、依赖顺序。

本轮实施只覆盖架构层的前几个阶段（P0-P5）。算法层是地图与依赖顺序，不是本轮的实现承诺。

### 决策清单

| 编号 | 决策 | 理由 |
|---|---|---|
| D1 | 单 crate `qmc-rs`，用模块可见性和依赖规则强制边界 | 与 `research/vmc/DESIGN.md:137` 一致；拆分成本高于收益 |
| D2 | "family" = 一条算法产品线，不是固定三个；新 family 按准入模板加入 | 教材算法远多于当前实现 |
| D3 | family 之间零内部依赖；跨 family 只共享 Carlo 契约与约定（列名、错误映射位置、参数校验 helper） | 共享状态/核/测量类型会制造伪抽象 |
| D4 | 共享数学能力只在出现**第二个真实消费者**时抽取（规则二） | 避免为未来预建抽象 |
| D5 | 允许破坏性 API；不保留 deprecated shim | prerelease，README 已声明无稳定性保证 |
| D6 | 第一优先级是 lattice 的可选/可扩展观测计划，其次根 API 与 prelude，再次自定义模型扩展 | 用户已确认的痛点排序 |
| D7 | 不统一 impurity 三个 solver 的构造入口，不做 per-solver 观测选择 | 三套表示本就不该合并；避免 3 倍表面积 |

### 用户可见的变化（本轮范围）

| 场景 | 现在 | 计划完成后 |
|---|---|---|
| 找入口 | `qmc_rs::LatticeSpinQmc` 等 123 个平铺名字 | `qmc_rs::prelude::*` 或 `qmc_rs::lattice::LatticeQmc` |
| 选观测 | 固定输出 22 列，无法选择 | `observables=energy,m2z` 只输出所选列 |
| 加观测 | 改 crate 源码 | 实现 `LatticeObservable<M>` 注入 plan |
| 自定义模型 | adapter 写死 `SpinLatticeModel` | `LatticeQmc<MyModel>` 端到端运行 |
| impurity 比较 | 三套列名与 basis 语义靠人读源码 | 入口保持独立；元数据 provenance 列为可选后置 |
| variational | `Run::from_parts` | 不变（`WaveFunction` 已是开放扩展点） |

## 2. Family 地图：教材算法全景与落位

### 2.1 术语

- **Family**：一条算法产品线，有自己的状态表示、更新核、估计器与适配层。可以独立演进，不要求与其他 family 共享内部类型。
- **Solver**：family 内的具体实现。例如 impurity 目前有 wormhole / cluster / occupation 三个 solver。
- **Capability**：被两个及以上 family 使用的数学或数据能力（如行列式线性代数、虚时间网格）。只有第二个消费者出现时才抽取。

当前代码的实际构成是 **5 个 family、18 个 solver**：

| Family | Solver | 状态 |
|---|---|---|
| lattice | 连续时间 directed loop（自旋）；连续时间 TFIM worldline；Trotterized TFIM PIMC（Wolff）；TFIM 键展开 worm（Green 函数）；TFIM SSE（对角 + 簇）；Heisenberg SSE（确定性 loop）；canonical Bose–Hubbard 精确核；Gutzwiller 投影 VMC（半满 Hubbard） | 已实现 |
| impurity | wormhole（自旋-玻色）、cluster（纵向自旋-玻色）、occupation（cavity QED）、CT-INT（SIAM）、CT-AUX（SIAM）、CT-HYB（SIAM） | 已实现 |
| variational | VMC、DMC（nodeless + fixed-node）、GFMC（同一分支/种群内核的调度器入口）、PIGS | 已实现 |
| fermion | Hubbard DQMC（HS 场、Green 函数比值更新）；Hubbard CT-INT；Hubbard CT-AUX | 已实现 |
| steady | 驱动/耗散两能级系统的量子轨迹稳态 Monte Carlo | 已实现 |

### 2.2 完整地图

| 编号 | Family | 代表方法 | 语料依据 | 状态 | 落位方式 |
|---|---|---|---|---|---|
| F1 | 晶格 worldline / path-integral | 连续时间 directed loop、连续时间 TFIM worldline、loop、worm、SSE（离散）、晶格玻色子、PIMC | Evertz 2003；Alet–Wessel–Troyer 2005；Avella–Melko 2013；Sandvik 2019；Prokof'ev 1998/2001；Motoyama 2021；Barker 1979 | 部分实现（directed loop + CT TFIM worldline + PIMC/Wolff + TFIM 键展开 worm + TFIM/Heisenberg SSE + canonical Bose–Hubbard 精确核路径积分（含 V），2×2 方格验证） | 扩展现有 `lattice` family；lattice boson worldline 与大体系核待补。多能级局域空间的 directed-loop 起点平衡尚需独立 worm 形式；连续时间玻色子尝试已验证失败并撤回 |
| F2 | 量子杂质 | 自旋-玻色 wormhole/cluster/occupation；CT-HYB/IncHworm；CT-INT/CT-AUX impurity；多杂质/推迟相互作用 | Gull 2011；Weber 2022；Otsuki 2013；Winter 2009；Strand 2024；Langheld 2025 | 部分实现（bosonic 三 solver + CT-INT/CT-AUX SIAM + Green 函数 + ED 验证的 CT-HYB + 无限 U 约束段） | bosonic 子族已完成；fermionic 子族已有 CT-INT/CT-AUX、Green 函数、ED 验证的 CT-HYB 与无限 U 约束段；CT-HYB Green 函数与 IncHworm 待补 |
| F3 | 行列式 / 辅助场（费米晶格） | DQMC、CT-INT、CT-AUX、AFQMC（phaseless）、Hirsch–Fye、determinant-free FFT 变体 | Gubernatis–Kawashima–Werner 2016；Becca–Sorella 2017；Gull 2011；Iazzi–Troyer 2015；Cai 2025；Kong 2025；Weber 2025；Kent 2020 | 共享行列式 + Hirsch–Fye/DQMC + CT-INT/CT-AUX + 约束路径 AFQMC（Carlo adapter、2/4/6 格点半满 ED）已落地；determinant-free FFT 未实现 | `fermion/` family + `capabilities/determinant`；Hirsch–Fye 即现有 DQMC 的离散 HS 场实现 |
| F4 | 投影 / 基态 / 变分 | VMC、DMC、fixed-node DMC、GFMC、reptation、PIGS、NQS、t-VMC | Foulkes 2001；Umrigar 1993；Carleo 2010；Carleo–Troyer 2017；Carleo 2016；Casiano-Diaz 2023；Baroni–Moroni 1998 | 部分实现（VMC/DMC + fixed-node；`GfmcKernel` 将同一分支/种群控制与 forward-walking 内核暴露为调度器一等入口；PIGS + 端部 reptation；RBM NQS + SR + t-VMC（Carlo adapter）；晶格 Gutzwiller VMC；对称投影第一激发态 DMC） | 扩展现有 `variational` family（`research/vmc/DESIGN.md` 权威）；激发态待补 |
| A | 后处理 | MaxEnt 解析延拓（Newton/χ² 选 α） | Gubernatis 2016 §12/附录 O | 部分实现 | `analysis/` |
| F5 | 图展开 / 微扰展开 | DiagMC、CDet、CT-INT electron-phonon、quantum quasi-MC 微扰展开 | Gull 2011 §II；Maček 2020；Strand 2024（IncHworm 属 F2） | 部分实现（tadpole + sunset、SCBA rainbow、频率空间 rainbow DiagMC；quantum quasi-MC Halton 路径积分） | `diagrammatic/` family 已建立；crossed 图/CDet 待补 |
| F6 | 非平衡 / 稳态 | Keldysh 实时 QMC、steady-state QMC、post-measurement QMC、t-VMC（与 F4 重叠） | Erpenbeck–Gull–Cohen 2023；Baweja 2025；Carleo 2016 | 部分实现（两能级量子轨迹稳态；Heisenberg SSE 对角测量的 post-measurement 条件化；非对角总自旋测量的 NN 单态 sign-free 类 `NonDiagonalPostMeasurementHeisenberg`） | 新 family `steady/`；Keldysh CT-QMC 与 NNN 三重态/一般结果 post-measurement 待补 |
| C | 横切能力 | 费米子行列式线性代数、虚时间/围道网格、符号记账、improved estimators、统计与误差分析、图拓扑、bath 离散化 | 跨多篇 | 零散存在 | 规则二抽取到 `capabilities/`，或留在首个消费者内部 |

### 2.3 三种落位方式

1. **扩展现有 family**（不新建模块）
   - F1 的 SSE：复用 `PositiveOperatorModel` 的算子目录与 scattering 表，新增离散时间表示与 kernel。
   - F1 的晶格玻色子：新增 boson `LocalHilbertSpace` + worm/PIGS 更新，复用 `graph` 与算子目录。
   - F4 的 fixed-node DMC / reptation / NQS：沿 `WaveFunction` 与 `optimizer` 扩展。
   - 判据：模型/状态与现有 family 同源，只是表示或更新方式不同。

2. **新建 family**（新顶层模块）
   - F3 `fermion/`：状态是行列式/辅助场，模型是单粒子基 + 相互作用，更新是行列式比值；与 worldline 家族不共享状态。
   - F5 `diagrammatic/`：状态是图/展开阶数，更新是图元插入删除；与现有 family 无共享状态。
   - F6 `nonequilibrium/`：时间在复平面上，测量协议不同。
   - 判据：状态表示与更新机制都是新的；只允许依赖共享叶子与 Carlo。

3. **共享能力**（`capabilities/`）
   - 只在第二个消费者落地时抽取。
   - 候选：`determinant`（F3 + F4 的 Slater）、`imaginary_time`（F1 + F2 + F3）、`sign`（F2 + F3）、`improved_estimators`（F1 + F2）。
   - 在抽取前，能力代码归首个消费者所有；抽取时只移动纯数学/数据结构，不移动物理语义。

### 2.4 不属于 QMC.rs 的语料

教材语料里混有大量非量子 MC 内容，必须明确分流，避免 QMC.rs 膨胀：

| 类别 | 代表 | 归属 |
|---|---|---|
| 经典 MC 算法 | Metropolis、heatbath、Swendsen–Wang/Wolff、parallel tempering、population annealing、Wang–Landau/entropic、hybrid MC、microcanonical、event-chain、flow-based MCMC、self-learning MC、长程预判 | `CMC.rs` / `Carlo.rs`（QMC 只复用宿主契约，不依赖 CMC kernel） |
| 图搜索 / 游戏 AI | MCTS 系列 | 不在本仓库范围内 |
| 机器学习与统计物理 | RBM、flow、ML-for-physics、神经网络态（作为 sampling 方法的部分归 CMC/Carlo；作为 ansatz 的部分归 F4） | 按用途分流 |
| 渗流 / 社会 / 经济物理 | percolation、epidemic、voting、econophysics | `scamper` / `CMC.rs` |
| 格点场论 | lattice gauge、flow-based MCMC | 目前不在 QMC.rs 范围；若引入，按 F3/F6 的新 family 处理 |

### 2.5 新 family 准入模板

任何新 family（F3/F5/F6 或未来的）加入时必须回答：

1. **表示**：状态是什么？为什么不能复用现有 family 的表示？
2. **模型**：模型接口是什么？是否与现有模型同源？同源则优先扩展，不新建。
3. **核**：更新机制是什么？热路径是否静态分派？
4. **测量**：估计器需要哪些 view 数据？是否有 improved estimator？
5. **适配**：是否有内置参数目录（`FromParams`）？还是只支持 `Run::from_parts`？
6. **边界**：是否 import 了其他 family？只允许依赖 `graph`、`algorithm`、`capabilities` 与 Carlo。
7. **验证**：ED / 解析极限 / 符号检验 / z-score / 同种子位级测试，至少覆盖一个独立参照。
8. **文档**：VALIDATION.md 写清验证域与已知限制；prelude 只在有官方快速开始时增加条目。

## 3. 现状与债务

### 3.1 已核实的债务

| 位置 | 现状 | 用户影响 |
|---|---|---|
| `QMC.rs/src/lib.rs:29-107` | 平铺 123 个导出，靠 `Vertex as LatticeVertex`、`VertexKind as LatticeVertexKind` 避冲突 | 新手不知道从哪开始；内部类型泄漏到根命名空间 |
| `QMC.rs/src/lattice/mc.rs:92-131` | `measure` 硬编码 22 列（17 物理 + 5 诊断） | 不能选子集、不能加观测、必须改 crate |
| `QMC.rs/src/lattice/observables.rs:47-98` | `measure_observables` 返回固定 `LatticeObservables` 结构体，且绑定 `SpinLatticeModel` | 无法泛化到自定义模型；无法按需计算 |
| `impurity/spin_boson/*/mc.rs` | 三个 solver 分别硬编码 41 / 24 / 13 个 `ctx.measure` | 列名前缀、basis 语义不一致，跨 solver 分析要读源码 |
| 各 `mc.rs` 的 `FromParams` | 参数解析散落，错误转成 `CarloError` 字符串 | 无 typed config，解析逻辑重复 |
| `lattice/updates.rs:82` vs `lattice/mc.rs:17` | 引擎已是 `ContinuousLatticeEngine<M: PositiveOperatorModel>`，adapter 写死 `SpinLatticeModel` | 扩展点存在但用户用不到 |
| `tests/` | lattice/impurity 没有固定列名、列序、同种子结果的测试 | 重构没有行为护栏 |

### 3.2 为什么不能靠"抽公共层"解决

- 三个 family 的 `LocalHilbertSpace` 已经各自存在：lattice 是泛型 trait + `SpinSpace`，impurity 是 `Spin = i8`，variational 是 `Config: AsRef<[f64]>`。强行统一会把三种语义塞进一个 trait。
- `QmcKernel<C, R>` 只被 lattice 和 impurity 使用，variational 有意不用它。它是**两 family 的轻契约**，不是全 crate 的算法接口。
- QMC 的 `CsrGraph` 与 CMC 的 `CsrLattice` 不变量不同：前者每个邻居带 edge id 且拒绝重边/自环，后者是多重图 + bond 表。合并会把 CMC 语义拖进 QMC。
- impurity 的 `core/`（operators、`BasisTransform`、sign metadata、estimator）是"同一物理问题内共享"的正确粒度；这说明共享应发生在 family 内部，而不是 crate 顶层。

## 4. 设计原则与用户旅程

### 4.1 旅程 A：跑一个标准模型（大多数研究者）

```rust
use qmc_rs::prelude::*;

let mut params = Params::new();
params.set("beta", 8.0);
params.set("model", "heisenberg");
params.set("topology", "square");
params.set("Lx", 4);
params.set("Ly", 4);
params.set("observables", "energy,m2z,chi_z_raw");

let results = Scheduler::new(RayonBackend::new(1), RunConfig::default())
    .run_one::<LatticeQmc>(&params);
```

要求：一条路径、一个入口类型、参数可发现、默认列名稳定。

### 4.2 旅程 B：只测我关心的量，或加自己的量

要求：名字可选；子集只计算所选；自定义观测不改 crate；自定义观测允许持有自己的累计状态。

### 4.3 旅程 C：接入自己的模型

要求：不修改 QMC.rs；实现一个公开 trait；能复用现有 kernel、schedule、观测；外部 crate 测试证明这条路径。

### 4.4 旅程 D：新增一个算法 family（维护者视角）

要求：按 §2.5 的模板落地；不触碰现有 family；共享能力只在第二个消费者出现时抽取；验证域与限制写入文档。

### 4.5 分层判据：什么该共享

每次想抽公共层时问三个问题：

1. **状态表示相同吗？** 不同 → 不共享类型。
2. **数学/估计器可复用吗？** 公式相同 → 共享函数，不共享状态。
3. **用户把它们当同一个产品吗？** 不是 → 不共享入口。

只有 Carlo 宿主契约三个问题全过。这也是本计划拒绝"统一 Spec / State / SampleView"的原因。

### 4.6 工程原则

- 高内聚：一个 family 的物理、表示、核、测量、适配都在自己的模块内。
- 低耦合：family 间零 import；到 `CarloError` 的转换只发生在 adapter。
- KISS：不引入全局 registry、不引入 dyn 热路径、不为未来可能的 family 预建抽象。
- 热路径静态分派；`dyn` 只出现在用户自定义观测边界。
- 破坏式清理优先于兼容层。

## 5. 目标架构

### 5.1 模块树

```text
QMC.rs/src/
  lib.rs            # 仅 crate docs 和模块声明，零 pub use
  prelude.rs        # 两条官方快速开始所需的类型
  adapters/carlo.rs # crate 内共享的参数读取、错误构造和 CSV 解析
  algorithm.rs      # QmcKernel + UpdateSchedule（lattice/impurity 共用）
  graph.rs          # CsrGraph：保留在根，因为 F1 与 F3 都要用
  capabilities/
    determinant.rs  # 规则二已满足：DenseMatrix / InverseMatrix / LU / Sherman–Morrison
  lattice/
    local_space.rs  # 从 crate 根移入（仅 F1 使用）
    model.rs
    configuration.rs
    vertex.rs
    updates.rs
    scattering.rs
    observables.rs  # 新：trait + view + plan + BuiltinObservable
    mc.rs           # LatticeQmc<M>
    error.rs
  impurity/
    core/           # 家族内共享：operators / basis / sign / estimator
    fermionic/      # CT-INT / CT-AUX SIAM；独立 core，不与 bosonic basis/sign 混用
    spin_boson/
      model.rs, bath.rs, observables.rs
      wormhole/     # 独立表示与核
      cluster/      # 独立表示与核
      occupation/   # 独立表示与核
  variational/      # 权威分层见 research/vmc/DESIGN.md，本计划不改
  fermion/
    hubbard.rs      # Hubbard 模型、HS 传播子、晶格 G0、Green 函数与权重
    dqmc.rs         # HS 场 Metropolis + 等时 Green 函数比值更新
    ctint.rs        # 晶格 CT-INT（site+time 顶点，det G0²）
    ctaux.rs        # 晶格 CT-AUX（site+time+aux spin）
    mc.rs           # DqmcHubbard / CtintHubbard / CtauxHubbard adapter
  # 未创建、但地图中已预留的顶层槽位：
  # diagrammatic/     F5
  # nonequilibrium/   F6
```

`graph.rs` 留在根，而不是移入 `lattice`：F3 的行列式/辅助场算法同样需要 CSR 拓扑。它满足"同一数学 + 两个真实消费者（F1 已实现、F3 已列入路线）"的共享条件。`local_space.rs` 只服务 F1，移入 `lattice`。

### 5.2 Family 内部分层

| 层 | lattice (F1) | impurity (F2) | variational (F4) |
|---|---|---|---|
| L0 数据/契约 | `graph`（共享）+ `local_space` + `error` | `core/{operators,local_hilbert,imaginary_time,kernel}` | `error` `wavefunction` 基础类型 |
| L1 模型 | `model`（operator catalog / builder） | `spin_boson/{model,bath}` | `hamiltonian` |
| L2 状态表示 | `configuration` `vertex` | 三 solver 各自表示 | walker population（kernel 内） |
| L3 更新核 | `updates` `scattering` | 各自 updates / cluster_builder / transfer | `kernel/{vmc,dmc}` |
| L4 测量 | `observables`（plan） | 各自 observables + `core/estimator` | `estimators` |
| L5 宿主适配 | `mc.rs` | 各自 `mc.rs` | `adapters/carlo.rs` |

Variational 的 `optimizer` 是 kernel 之外的**外循环**，不塞进 L3；这是该 family 自己的分层，其他 family 不需要模仿。

### 5.3 依赖规则（可机械检查）

| 编号 | 规则 |
|---|---|
| R1 | `lib.rs` 只放 crate 文档和模块声明，零 `pub use` |
| R2 | family 之间零 `use crate::<other_family>` |
| R3 | 共享叶子（`algorithm`、`graph`、未来的 `capabilities`）不依赖任何 family |
| R4 | `carlo_rs::` 只出现在 `*/mc.rs`、`*/adapters/carlo.rs` 和 `prelude.rs`；impurity 的 `Evaluator` 注册 helper 例外 |
| R5 | 物理模块返回 family 自身错误；`CarloError` 转换只发生在 adapter |
| R6 | `CsrGraph` 归根 `graph`；CMC 的 `CsrLattice` 不动 |
| R7 | 热路径静态分派；`dyn` 只允许用于用户自定义观测 |
| R8 | 内置观测名是字面量；plan 构造拒绝空名、重复名、保留前缀 `_ll_` |
| R9 | 新 family 只能新增顶层模块，不得修改其他 family 的内部；共享能力必须走规则二 |

执行方式：新增 `tests/architecture.rs`，用 `std::fs` 遍历 `src/**/*.rs` 做 allowlist 断言，不引入新依赖。review 是第二道防线。

### 5.4 根 API 与 prelude

`lib.rs` 只保留：

```rust
pub mod algorithm;
pub mod graph;
pub mod impurity;
pub mod lattice;
pub mod prelude;
pub mod variational;
```

`Vertex` / `VertexKind` 的重名随平铺导出一起消失，用户写 `lattice::Vertex`。

prelude 只放两条官方快速开始（`Scheduler::run_one` 与 `Run::from_parts`）需要、且多数用户会用到的类型：

```rust
// Carlo 宿主
pub use carlo_rs::{
    Context, FromParams, MonteCarlo, Params, Results, Run, RunConfig, Scheduler,
};
// 共享轻契约与拓扑
pub use crate::algorithm::{QmcKernel, UpdateSchedule};
pub use crate::graph::CsrGraph;
// lattice
pub use crate::lattice::{
    BuiltinObservable, EdgeCoupling, LatticeObservable, LatticeObservablePlan,
    LatticeQmc, LatticeQmcError, SiteCoupling, SpinLatticeModel, SpinModelBuilder, SpinSpace,
};
// impurity（三个入口保持独立，但都是常用入口）
pub use crate::impurity::{
    Bath, ImpurityError, ImpurityModel, ImpurityQmc, LongitudinalSpinBosonClusterQmc,
    OccupationWorldlineQmc, PowerLawBath, SingleModeBath,
};
// variational
pub use crate::variational::{
    ContinuumHamiltonian, DmcKernel, GaussianTrap, HarmonicTrap, VariationalError, VmcKernel,
    WaveFunction,
};
```

高级类型（vertex、term catalog、measure view、optimizer、checkpoint tag）只走模块路径。未来 family 落地时才增加对应 prelude 条目。

### 5.5 明确不共享的东西

| 项目 | 决定 | 理由 |
|---|---|---|
| `LocalHilbertSpace` | 保持各 family 自己一份 | 三者语义不同；统一会强迫无关实现 |
| `CsrGraph` vs `CsrLattice` | 不合并 | 不变量不同；跨 crate 合并只增加耦合 |
| `QmcKernel` | 只给 lattice + impurity 用 | variational 的采样单元是 walker population |
| fermion determinant | 已抽取到 `capabilities/` | DQMC + CT-INT/CT-AUX 两个真实消费者，规则二满足；只含纯线性代数 |
| 虚拟时间网格 | 暂不抽取 | 同上 |
| 符号记账 | 只共享约定，不共享类型 | 各 family 的权重结构不同 |

## 6. lattice 观测计划（本轮第一优先级）

### 6.1 用户可见行为

- 不设 `observables` 参数 → 现有 22 列，顺序与名字完全不变。
- `observables=default` / `all` → 同上。
- `observables=none` → 不测量（只跑更新）。
- `observables=energy,m2z,chi_z_raw` → 只输出所选列。
- 未知名字 → `CarloError::InvalidConfig { field: "observables", .. }`，列出可用名字。
- 自定义观测：builder 注入，不能通过 `FromParams`（Params 无法命名外部类型）。

### 6.2 类型设计

```rust
pub trait LatticeObservable<M: PositiveOperatorModel>: Send + Sync {
    fn name(&self) -> &'static str;
    fn measure(&mut self, view: &mut LatticeMeasureView<'_, M>)
        -> Result<f64, LatticeQmcError>;
}

pub struct LatticeMeasureView<'a, M: PositiveOperatorModel> {
    configuration: &'a LatticeConfiguration,
    model: &'a M,
    stats: &'a LatticeUpdateStats,
    worldlines: Option<WorldlineIndex>,       // 惰性、只建一次
    site_magnetizations: Option<Vec<f64>>,    // 惰性、共享
}

impl<'a, M: PositiveOperatorModel> LatticeMeasureView<'a, M> {
    pub fn new(
        configuration: &'a LatticeConfiguration,
        model: &'a M,
        stats: &'a LatticeUpdateStats,
    ) -> Self;
    pub fn configuration(&self) -> &LatticeConfiguration;
    pub fn model(&self) -> &M;
    pub fn stats(&self) -> &LatticeUpdateStats;
    pub fn worldlines(&mut self) -> Result<&WorldlineIndex, LatticeQmcError>;
    pub fn site_magnetizations(&mut self) -> Result<&[f64], LatticeQmcError>;
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum BuiltinObservable {
    MagnetizationZ, AbsMagnetizationZ, M2Z, M4Z,
    StaggeredMagnetizationZ, StaggeredM2Z, ChiZRaw, StaggeredChiZRaw,
    Energy, EnergyPerSite, ExpansionOrder, DiagonalOrder, OffDiagonalOrder, VertexDensity,
    NearestNeighborSzCorrelation, EdgeVertexFraction, AverageSign,
    DiagonalAcceptance, MeanLoopSteps, BounceFraction, SpatialExitFraction, AbortedLoops,
}

impl BuiltinObservable {
    pub const ALL: [Self; 22];            // 顺序 = 现有输出顺序
    pub const fn name(self) -> &'static str;
    pub fn from_name(name: &str) -> Option<Self>;
    fn measure<M: PositiveOperatorModel>(
        self,
        view: &mut LatticeMeasureView<'_, M>,
    ) -> Result<f64, LatticeQmcError>;
}

enum PlanEntry<M: PositiveOperatorModel> {
    Builtin(BuiltinObservable),
    Custom(Box<dyn LatticeObservable<M>>),
}

pub struct LatticeObservablePlan<M: PositiveOperatorModel + 'static> {
    entries: Vec<PlanEntry<M>>,
}

impl<M: PositiveOperatorModel + 'static> LatticeObservablePlan<M> {
    pub fn default_set() -> Self;
    pub fn from_names(names: &[&str]) -> Result<Self, LatticeQmcError>;
    pub fn none() -> Self;
    pub fn with_custom(self, obs: impl LatticeObservable<M> + 'static)
        -> Result<Self, LatticeQmcError>;
    pub fn names(&self) -> impl Iterator<Item = &'static str> + '_;
    pub fn measure_all(
        &mut self,
        view: &mut LatticeMeasureView<'_, M>,
        emit: impl FnMut(&'static str, f64),
    ) -> Result<(), LatticeQmcError>;
}
```

关键点：

- `name` 返回 `&'static str`，避免 `measure(&mut self)` 与 `name(&self)` 的借用冲突；名字本来就是静态约定。
- 内置项走 `match` 静态分派；只有 `PlanEntry::Custom` 走 `dyn`。
- `measure_all` 只依赖回调，不依赖 Carlo 的 `Context`，观测实现与宿主解耦。
- 自定义观测拿到的是只读 view；需要跨采样累计的状态放在观测自身的 `&mut self` 里。

### 6.3 Adapter 集成与借用

```rust
fn measure(&mut self, ctx: &mut Context<Self::Rng>) {
    let Self { configuration, engine, observables, .. } = self; // 不相交借用
    let mut view = LatticeMeasureView::new(
        configuration,
        engine.model(),
        engine.stats(),
    );
    observables
        .measure_all(&mut view, |name, value| ctx.measure(name, value))
        .unwrap_or_else(|error| panic!("lattice measurement failed: {error}"));
}
```

`observables` 是 adapter 的独立字段，不需要 `Arc`/`RefCell`。

### 6.4 默认输出逐位不变的实现约束

- 默认 plan 的 22 项顺序必须与 `lattice/mc.rs:95-130` 的 `ctx.measure` 调用顺序一致：

  `MagnetizationZ, AbsMagnetizationZ, M2Z, M4Z, StaggeredMagnetizationZ, StaggeredM2Z, ChiZRaw, StaggeredChiZRaw, Energy, EnergyPerSite, ExpansionOrder, DiagonalOrder, OffDiagonalOrder, VertexDensity, NearestNeighborSzCorrelation, EdgeVertexFraction, AverageSign, DiagonalAcceptance, MeanLoopSteps, BounceFraction, SpatialExitFraction, AbortedLoops`

- 内置项必须复用现有求和路径：`site_time_averaged_magnetizations`、`average_edge_correlation`、`configuration.expansion_order()` 等，不得重写公式。
- `view` 的 `worldlines` / `site_magnetizations` 缓存保证多个内置项共享同一次计算。
- `measure_observables(configuration, model, stats)` 保留为 full-bundle 便利函数：内部用默认 plan + 同一个 view，逐项填入 `LatticeObservables` 的 17 个物理字段。它只是包装，不是第二条计算路径。

### 6.5 模型侧增补

为了让内置观测泛化到任意 `PositiveOperatorModel`，trait 增加两个测量能力：

```rust
pub trait PositiveOperatorModel: Send + Sync {
    // ...现有方法...

    /// 基态 `state` 在 `site` 上的对角磁化，供内置观测使用。
    fn site_magnetization(&self, site: usize, state: BasisState) -> f64;

    /// 交错观测的规范相位；默认无规范。
    fn gauge_phase(&self, site: usize) -> f64 { 1.0 }
}
```

- `SpinLatticeModel` 的实现分别委托给 `SpinSpace::m`（`local_space.rs:145`）与现有 gauge 符号。
- `site_magnetization` 故意**不设默认值**：默认 0 会让自定义模型的磁化观测静默出错；强制实现者显式表态。
- 这是对公共 trait 的破坏性变更，但当前工作区只有 `SpinLatticeModel` 一个实现。

### 6.6 迁移影响

- `measure_observables(configuration, model)` 保持两参数物理 bundle；诊断观测需要的统计量由 `LatticeMeasureView` 携带，不进入 bundle。
- `LatticeObservables` 结构保留（物理测试大量使用），但不再是 adapter 的唯一输出路径：默认 plan 与 bundle 共用同一组内置实现。
- 默认行为由 P0 特征化测试锁定位级一致。

## 7. 自定义模型扩展路径

### 7.1 lattice：泛型 adapter

```rust
pub struct LatticeQmc<M: PositiveOperatorModel + 'static = SpinLatticeModel> {
    configuration: LatticeConfiguration,
    engine: ContinuousLatticeEngine<M>,
    observables: LatticeObservablePlan<M>,
    // warmup-only schedule adaptation 状态
}

impl<M: PositiveOperatorModel + 'static> MonteCarlo for LatticeQmc<M> { /* ... */ }
impl FromParams for LatticeQmc<SpinLatticeModel> { /* 仅内置模型目录 */ }
```

- 自定义模型走官方路径：`LatticeQmc::new(model, beta, schedule, rng)` + `Run::from_parts`。
- 低门槛路径：`CustomSpinModel::builder(graph, space).terms(...).build()` 直接编译公开的 `OperatorTerm`，不需要手写完整 trait。
- `FromParams` 只服务内置模型目录；这不是限制，而是承认字符串参数无法表达任意 Rust 类型。
- 外部 crate 测试 `tests/lattice/custom_model.rs`：定义自有 `PositiveOperatorModel` + 自定义观测 → sweep → 测量 → 结果包含所选内置列与自定义列。

### 7.2 impurity：文档化 Custom 通道

- 不重构三个入口。
- 将 `ImpurityModelKind::Custom` + `InteractionChannel`（`spin_boson/model.rs`）文档化为受支持扩展路径，补一个外部测试，验证现有 public 构造器是否足够；不足的部分记录为缺口，不在此阶段扩大 API。
- F2 的 fermionic 子族（CT-HYB 等）不沿用 bosonic `core`，按新 solver 组处理，避免把自旋-玻色的 basis/sign 假设带进费米子。

### 7.3 variational：保持现状

- `WaveFunction` 已是开放扩展点；`research/vmc/DESIGN.md` 是权威设计。
- 不实现泛型 `FromParams`；自定义 ansatz 继续走 `Run::from_parts`。
- 只补一个外部的自定义 `WaveFunction` 测试/示例，作为扩展契约的证明。

### 7.4 扩展契约分级

| 级别 | 内容 | 保证 |
|---|---|---|
| 稳定扩展点 | `PositiveOperatorModel`、`LatticeObservable`、`WaveFunction` | 文档 + 外部 crate 测试 |
| 受支持但较底层 | `ContinuousLatticeEngine<M>`、`LatticeConfiguration`、`WorldlineIndex` | 可用，但不承诺语义稳定 |
| 内部 | solver 的 configuration / updates / scattering 表 | 不承诺 |

## 8. impurity 的边界

### 8.1 为什么不统一三个入口

wormhole、cluster、occupation 解决的是同一大类物理问题，但表示与更新机制不同。统一入口会迫使三套状态共享构造参数、basis 约定和列名，收益只是"看起来整齐"，代价是每次改一个 solver 都要考虑另外两个。用户已明确不把这件事排在前面。

### 8.2 列名与 basis 语义

- 现状保留：wormhole 无前缀 + `Sampled*`/`Physical*`/`Chi*`；cluster 全前缀 `Cluster*`；occupation 全前缀 `Occupation*`。
- 在文档中写清楚：wormhole 对 `rabi`/`rotated_impurity` 采样在旋转基，`MagnetizationSigmaZ` 是物理 `<σx>`；occupation 不旋转。
- 跨 solver 比较必须在分析层显式换算，不能靠列名猜。

### 8.3 provenance（可选后置）

目标：把 solver 名、模型名、basis 轴映射、列语义写进 `Results` 元数据（`Carlo.rs/src/results.rs:79-116` 已支持 `metadata.attributes`）。

```rust
pub struct ColumnSemantics {
    pub basis: &'static str,
    pub axis: Option<&'static str>,
    pub estimator: &'static str,
}
pub struct ImpurityProvenance {
    pub solver: &'static str,
    pub model: String,
    pub basis: [String; 3],                    // sampled X/Y/Z -> physical
    pub legacy_columns_basis: &'static str,
    pub exceptions: BTreeMap<&'static str, ColumnSemantics>,
}
impl ImpurityProvenance {
    pub fn to_json(&self) -> serde_json::Value;
    pub fn stamp(&self, results: &mut Results);
}
```

注意：`Scheduler::run_one` 没有暴露 MC 的 finalize hook，adapter 无法直接写结果元数据。可选路径：

1. 用户走 `Run::finalize_with_mc` 拿到 `(Results, MC)`，再调用 `mc.provenance().stamp(&mut results)`（CMC 的 `Spec::stamp` 是同类先例，`CMC.rs/src/percolation/spec.rs:507-509`）。
2. 给 Carlo 的 `MonteCarlo` 增加默认的 provenance 方法，由 scheduler 落盘；这是跨 crate 变更，单独立项。

在该决定做出前，provenance 不阻塞主线。

## 9. 路线图

路线图分两条轴：**A. 架构基础**（本轮实施）与 **B. 算法 family 扩展**（地图与依赖顺序，不承诺本轮实施）。

### 9.1 A：架构基础

| Phase | 范围 | 关键文件 | 验收门 | 可独立发布 |
|---|---|---|---|---|
| P0 特征化 | 固定列名/列序、同种子位级结果、固定 sweep 后的统计计数 | `QMC.rs/tests/{lattice,impurity}/characterization.rs`、`tests/suite.rs` | HEAD 上全绿；不改 `src/` | 是 |
| P1 API 重置 | 零根导出、prelude、`local_space` 移入 lattice、架构规则测试、迁移导入 | `lib.rs`、`prelude.rs`、`tests/architecture.rs`、tests/examples、`research/rabi_finite_T` | P0 绿；workspace 测试绿；doc 构建干净 | 是 |
| P2 观测计划 | trait/view/plan/builtin；adapter 持有 plan；`observables=`；模型测量能力 | `lattice/observables.rs`、`lattice/mc.rs`、`lattice/model.rs`、`local_space.rs` | 默认 22 列名/序/值位级等于 P0；子集正确；外部自定义观测通过 | 是 |
| P3 泛型 adapter | `LatticeQmc<M>`；泛型 `MonteCarlo`；默认模型 `FromParams`；impurity Custom 调查 | `lattice/mc.rs`、`tests/lattice/custom_model.rs` | 外部 crate 自定义模型端到端 | 是（依赖 P2） |
| P4 provenance（可选） | solver/basis/列语义元数据 | `impurity/provenance.rs`、三个 `mc.rs` | rotated Rabi 的采样 Z→物理 X 可断言；P0 列不变 | 是（依赖 P1） |
| P5 收尾 | 共享参数解析、文档和示例、prelude quick start、API 审计 | `src/adapters/carlo.rs`、README、examples | 架构测试、doctest、clippy 通过 | 是 |

依赖关系：

```text
P0 ──> P1 ──> P2 ──> P3
         └──> P4（可选，可与 P2/P3 并行）
P5 最后
```

### 9.2 P0 特征化：先给重构装上护栏

- 列集合：lattice 22、wormhole 41、cluster 24、occupation 13；lattice 额外固定**顺序**（`BuiltinObservable::ALL` 将复用它）。
- 同种子位级：同一进程内跑两次，断言 `Estimate.mean.to_bits()`、`Estimate.error.to_bits()` 与数组估计一致。固定 `RayonBackend::new(1)` + 固定 `base_seed`。
- 更新统计：固定 20 个 sweep 后断言 `LatticeUpdateStats` 的整数计数（diagonal add/remove proposals/accepts、loops、loop_steps、bounces、spatial_exits、aborted_loops）；wormhole/cluster 同理。
- 只写测试，不改 `src/`。物理正确性继续由 ED / analytic limits / z-score 测试负责；P0 只做**重构检测器**。

### 9.3 P1 API 重置

- 改写 `lib.rs` 为六个 `pub mod`（含 `graph`）。
- `git mv` `local_space.rs` 到 `lattice/`，更新内部路径；`graph.rs` 留在根。
- 新增 `prelude.rs`（内容见 5.4）。
- 新增 `tests/architecture.rs`，实现 R1/R2/R4/R6/R9 的文本检查。
- 机械迁移 52 处测试/示例根导入、`research/rabi_finite_T/src/wormhole_fss.rs:21` 的 `qmc_rs::QmcKernel`。
- `scamper` 只 `pub use qmc_rs;`（`scamper/src/lib.rs:24`），不受影响。

### 9.4 P2 观测计划

- 在 `lattice/observables.rs` 实现 6.2 的类型；把现有 estimator 拆成内置实现，复用原求和函数。
- `LatticeSpinQmc` 增加 `observables` 字段与 `observables()/set_observables()`；`new` 默认 `default_set()`。
- `FromParams` 解析 `observables=`；`validate_params` 提前拒绝未知名字。
- 内置 plan 的测量路径不得出现 `dyn`；自定义项才走 `Box<dyn ...>`。
- `measure_observables` 的签名不变；物理测试调用点不需要迁移。
- 验收：P0 默认 gate 全绿；`observables=none` 不产生任何 scalar 估计；子集只产生所选列；外部测试注入自定义观测。

### 9.5 P3 泛型 adapter

- 重命名 `LatticeSpinQmc` → `LatticeQmc<M = SpinLatticeModel>`。
- `MonteCarlo` 实现泛型化；`FromParams` 只保留默认 M。
- `tests/lattice/custom_model.rs` 作为外部 crate：自定义 local space、operator catalog、两个内置观测 + 一个自定义观测。
- impurity Custom 通道：先验证 `InteractionChannel::new` + `ImpurityModel` 的 public 构造是否足够；够则补测试，不够则记录缺口，不在此阶段扩 API。

### 9.6 P4 provenance（可选）

- 新增 `impurity/provenance.rs`；三个 adapter 提供 `provenance()`。
- 测试：rotated Rabi 的 `basis` 映射为 sampled Z → physical X；`MagnetizationSigmaZ` 的 `ColumnSemantics.basis == "sampled"`。
- 若决定走 `Scheduler` 主路径，先改 Carlo，再回到本阶段。

### 9.7 P5 收尾

- 已将重复的必填参数读取、配置错误构造与浮点 CSV 解析迁至 crate 内的 `adapters/carlo.rs`。各 adapter 继续决定缺省值、空字段和错误文案。回归覆盖缺参、错类型和无效 CSV 片段，架构测试、characterization、doctest 和两个快速开始示例均通过。
- README 与 crate docs 改成新入口；prelude quick start 做成 doctest。
- `cargo fmt --all -- --check`、`cargo clippy --workspace --all-targets --all-features`、`cargo test --workspace --all-features`、两个 example 跑通。

### 9.8 B：算法 family 扩展地图（不承诺本轮实施）

顺序按"复用程度 × 依赖关系"排，不按物理热度排。

| 阶段 | Family / 能力 | 代表方法 | 依赖 | 复用点 |
|---|---|---|---|---|
| E1 | F1 扩展：离散 SSE + loop improved estimators | SSE、loop 改进估计器 | P2 观测计划 | TFIM SSE 与 Heisenberg 确定性 loop 均已落地（有限 M 算子串、2/4 格点 ED 验证）；Heisenberg 的 loop-improved off-diagonal 键相关已落地并对照 ED；其他 improved estimators 待补 |
| E2 | F1 扩展：晶格玻色子 + worm | Bose–Hubbard worldline、worm、DSQSS | E1 或 P3 | 复用 `graph`、算子目录；新增 boson local space 与 worm 更新。TFIM 的 PIMC/Wolff、键展开 worm 与 canonical Bose–Hubbard 精确核路径积分已落地；boson worldline/worm 待补 |
| E3 | F3 新 family：行列式能力 + DQMC + AFQMC | DQMC（HS 场、Green 函数比值、符号测量）、约束路径 AFQMC | 无（但建议在 E1/E2 之后） | `fermion/` 已建立；共享行列式、等时 Green 函数比值更新与 2/4 格点半填充 ED 验证已完成；约束路径 AFQMC 与半满 2/4/6 格点 ED 对齐。下一步：掺杂/更大晶格、impurity Green 函数 |
| E4 | F3 扩展：CT-INT / CT-AUX / CT-HYB | 相互作用展开、辅助场展开、杂化展开、IncHworm | E3 | CT-INT 与 CT-AUX 的 SIAM 版本、晶格 CT-INT 与晶格 CT-AUX 均已落地；CT-HYB 已落地并与单浴/双浴 ED 对齐；IncHworm 待补 |
| E5 | F4 扩展：fixed-node DMC / GFMC / reptation / PIGS / NQS / t-VMC | 固定节点、无偏投影、reptation、路径积分基态、神经量子态 | P3 与 `WaveFunction` 签名扩展 | 沿 `research/vmc/DESIGN.md` 的 L3-L5；fixed-node 已落地（sign + 节点拒绝，两费米子谐振阱验证）；`DmcKernel` 已含分支/种群控制与 forward-walking（GFMC 核心）；PIGS 已落地（中心 bead 投影、离散路径方差对照、半路径集体平移、真正的端部 regrowth reptation）；NQS 基态（RBM + SR）与 t-VMC 实时演化已落地；`GfmcKernel` 已把 GFMC 暴露为 Carlo.rs 任务 |
| E6 | F5/F6 新 family：DiagMC、稳态/实时 QMC | DiagMC、CDet、quantum quasi-MC、steady-state QMC | E3（行列式/图展开基础） | 各自新建顶层模块；只依赖共享叶子 |
| E7 | 横切能力：sign-problem 机器 | Majorana、fermion bag、phaseless、PT-symmetric 基 | E3/E4 | 规则二满足后抽到 `capabilities/`；否则留在首个消费者 |

关键判断：

- **E1/E2 是"同族扩展"，不是新 family**：它们复用 lattice 的模型目录，风险最低，最适合验证 family 模板。
- **E3 是分水岭**：行列式/辅助场是当前最大的空白；它需要新的线性代数、符号记账和 Green 函数测量，不能塞进 worldline 家族。
- **CT-HYB 的归属是一个开放问题**：它物理上是杂质问题，但数学上是行列式/杂化展开；建议先作为 F2 的 fermionic 子族立项，共享 F3 的行列式能力，而不是强行并入 bosonic `impurity/core`。
- **NQS/t-VMC** 沿 variational 的 L5 走，不新建 family。
- **PIGS** 可落在 F1（路径积分基态）或 F4（投影）；立项时按状态表示决定，不预先抽象。

### 9.9 下一轮的具体入口（已排序）

1. **CT-HYB Green 函数（F2 收尾）**：Gull 2011 Eq. (104) 的段估计器
   `G(τ) = Σ_ij M_ji δ̃(τ, s_j − e_i)`，`M = Δ^{-1}`，只覆盖连通段贡献；
   full-line/trivial 线的散射项与 Δ 的正负时间分支需要额外项。实测
   connected 段求和叠加 G0/full-line 的 5 种加性组合都无法复现 ED 的符号
   与形状（~1.6 vs -0.4），说明 trivial-line 是依赖空区间的非连通贡献，
   不是常数项；需要 Werner 2006 的完整段构造或独立 worm 采样。在补齐前
   保持 density/double occupancy 的已验证状态。ED 参照
   `tests/impurity/ctint.rs::exact_green_function`。
2. **F1 SSE**：从 Avella–Melko 2013 Eq. (1.32)–(1.38) 的 TFIM 算子分解出发，
   先做小体系 pair-update 并精确对角化；必须同时确定 AFM/FM 幺正等价下的
   常数能移与 `|M|` 对照，现有 `PimcTfim` 作为交叉验证锚点。
3. **F5 首个条目**：先评估以现有 CT-INT 图展开为参照的最小 DiagMC/自能估计器
   范围，再决定新建 `diagrammatic/` family。
4. ~~**NQS t-VMC**~~：已落地 `lattice::nqs::tvmc`（复 RBM、Dirac–Frenkel
   方程、Euler 步进）；2 格点 TFIM 淬火的 `⟨σz0 σz1⟩(t)` 与精确时间演化
   差 <0.05。

### 9.10 教材算法覆盖矩阵

Gubernatis–Kawashima–Werner 2016（502 页）的 50+ 算法已逐项映射到
F1–F6/层级，标注状态、伪代码可用性、验证锚点与优先级；P0 清单
（Heisenberg loop、矩阵乘积稳定化、correlated sampling、Gutzwiller、
MaxEnt/Bryan）见
[2026-10-30-qmc-textbook-coverage.md](2026-10-30-qmc-textbook-coverage.md)。

### 9.11 目标完成度审计（2026-10-30 快照）

> 快照说明：本节保留 2026-10-30 的审计时点。2026-10-31 起的 live 状态以
> [教材覆盖矩阵的 work-package ledger](2026-10-30-qmc-textbook-coverage.md)
> 为准；FFT、CT-HYB Green、TFIM worm、GFMC、弱测量、F6-W7 等已完成项
> 已在该表收口，本节个别行可能落后于代码。
>
> 结论：目标**尚未完成**。F1–F4 的主要算法已落地并有 ED/解析验证；
> F5 仅有图展开种子与 quantum quasi-MC；F2/F3/F6 仍有明确缺口。
> 本节把原始目标的每个显式条目映射到代码与测试证据，避免用“测试全绿”
> 代替需求覆盖。

| 目标条目 | 代码证据 | 测试/验证证据 | 状态 |
|---|---|---|---|
| F1 directed loop | `src/lattice/updates.rs` | `tests/lattice/lattice_continuous.rs`、`lattice_ed.rs` | done |
| F1 SSE（TFIM/Heisenberg） | `src/lattice/sse/`、`sse_heisenberg/` | `tests/lattice/sse.rs`、`sse_heisenberg.rs`（2/4 格点 ED） | done |
| F1 loop / worm | directed loop 为闭合 loop；Heisenberg loop-improved off-diagonal 估计器已落地；TFIM 键展开 worm 已落地 | 覆盖矩阵 §5.2.6；2/4 格点 ED；`tests/lattice/worm.rs` 空间-时间精确枚举 | done（TFIM；Heisenberg 独立 worm 待补） |
| F1 晶格玻色子 / PIMC | `src/lattice/boson/` canonical 精确核（含 V）；`pimc/` | `tests/lattice/boson_pimc.rs`（2/4 格点链、2×2 方格、V≠0）、`pimc.rs` | partial（worldline/worm 缺；连续时间尝试已撤回） |
| F1 worm | `src/lattice/worm/`（TFIM 键展开） | `tests/lattice/worm.rs`（8×2/4×4 空间-时间精确枚举、adapter） | done（TFIM worldline；Heisenberg 独立 worm 待补） |
| F1 其他 | `lattice/gutzwiller/`、`sse_heisenberg/{sampler,post_measurement}.rs` | Gutzwiller 2/4 格点 ED；Heisenberg `S^z` 关联/结构因子/比热/磁化率 4 格点 ED；post-measurement 4 格点 ED（对角）；非对角 NN 单态 4/6 格点 ED | done（对角测量；非对角仅 NN 单态） |
| F2 自旋-玻色三 solver | `src/impurity/spin_boson/` | `tests/impurity/` 簇/占据/wormhole | done |
| F2 CT-INT / CT-AUX | `src/impurity/fermionic/{ctint,ctaux}.rs` | ED 密度/双占据/Green | done |
| F2 CT-HYB | `src/impurity/fermionic/cthyb.rs` | 单/双浴 ED、无限 U、同种子 | done（密度/双占据；Green 缺，阻塞见 §9.9） |
| F2 IncHworm | — | — | missing |
| F3 DQMC / Hirsch–Fye / 稳定化 | `src/fermion/{dqmc,hubbard,stabilization}.rs` | `tests/fermion/dqmc.rs`（2/4 格点 ED 的密度/双占据/能量/等时 Green、β=8、解析非相互作用能量） | done |
| F3 晶格 CT-INT / CT-AUX | `src/fermion/{ctint,ctaux}.rs` | `tests/fermion/` 2/4 格点 ED | done |
| F3 AFQMC | `src/fermion/afqmc.rs` + `AfqmcHubbard` | 2/4/6 格点半满 ED；U=0 精确 | done（mixed double 有 trial bias） |
| F3 determinant-free FFT | — | 文献在 `docs/ref/Kong...`，未实现 | missing |
| F4 VMC/DMC/fixed-node/GFMC/PIGS/reptation | `src/variational/` | `tests/variational/`（解析/ED/方差；`gfmc.rs` 调度器路径） | done |
| F4 NQS / t-VMC | `src/lattice/nqs/`（RBM、SR、复 RBM、adapter） | 2/4 格点 ED；2 格点淬火；轨迹平均 | done（更大体系/更高阶积分待补） |
| F4 Gutzwiller / correlated sampling | `lattice/gutzwiller/`、`variational/estimators/correlated.rs` | 2/4 格点半满 ED；谐振子方差比 | done |
| F4 激发态 | `variational/wavefunction/odd.rs`（`OddHarmonicTrap`） | 固定节点 DMC，谐振子 `5ω/2` | partial（对称投影第一激发态） |
| F5 图展开种子 | `src/diagrammatic/holstein.rs`（tadpole+sunset、SCBA） | 声子 Fock ED（固定阶/弱耦合 SCBA） | partial |
| F5 quantum quasi-MC | `src/diagrammatic/quasi_mc.rs` | 解析 Gaussian、2-bead 稠密网格、伪随机对照 | done |
| F5 全阶 DiagMC / CDet | `diagrammatic/holstein.rs::rainbow_diagmc_self_energy` | 声子 Fock ED，g=0.1，误差 <0.02 | partial（rainbow 频率空间；g=0.3 的 g⁴ 余项为实部主导，简单 nested/crossed 候选均为纯虚，完整 crossed 图集待推导；CDet 缺） |
| F6 稳态 QMC | `src/steady/`（两能级量子轨迹） | Lindblad/Bloch 稳态 | done（两能级） |
| F6 post-measurement | `sse_heisenberg/post_measurement.rs` | 4 格点 Heisenberg ED（对角测量）；4/6 格点 ED（非对角 NN 单态，`average_sign() = +1`） | partial（NN 单态 sign-free 类已落地；NNN 三重态与一般结果缺） |
| F6 Keldysh | — | — | missing |

**验证证据（本审计时点）**：166 单元 + 193 集成（7 ignored）+ 4 架构 +
6 特征化 + 8 输入校验 + 5 lattice observable + 5 impurity cluster +
1 doctest 全绿；`cargo fmt --check`、`cargo clippy --all-targets` 干净；
分支 `feat/qmc-federated-families`，未 push。

**未完成项优先级（下一轮）**：以 coverage ledger 的 `no/partial` 行为准；
当前主要包括 F1-W2 Heisenberg worm、F2-W1 IncHworm、F2-W2 DMFT、
F5-W2 CDet、F6-W1 Keldysh、F6-W5 一般非对角测量。目标在这些项补齐前
不应标记完成。

## 10. 非目标

- 拆 workspace crate（D1）。
- 在本轮实现任何新 family（F3/F5/F6）；本轮只做架构基础。
- 合并 `CsrGraph` 与 CMC `CsrLattice`。
- 跨 family 的 `Spec` / `State` / `SampleView` / `Kernel` 抽象。
- 预建 `capabilities/`：行列式、虚时间、sign 等只在第二个消费者出现后抽取。
- 热路径 `dyn` 分派。
- 全局可变观测名 registry。
- 统一 impurity 三 solver 入口；per-solver 观测选择。
- deprecated shim / 兼容别名。
- 共享错误大枚举：`CarloError` 是宿主边界，family 错误保持 typed。
- 把 `QmcKernel` 强加给 variational。
- 把经典 MC、MCTS、ML-for-MC、渗流/社会/经济物理塞进 QMC.rs。

## 11. 风险与开放问题

| 风险 | 缓解 |
|---|---|
| `PositiveOperatorModel` 增补必填方法破坏外部实现 | 当前工作区只有一个实现；文档给出实现模板；在 README 标注 |
| `dyn LatticeObservable<M>` 要求 `M: 'static` | 现有模型都是 owned 数据；未来若出现借用型模型再评估 |
| P0 位级断言对线程数/调度敏感 | 固定单线程 + 固定 seed；只比较同一构建内的两次运行，不硬编码浮点常数 |
| P2 默认值位级漂移 | 强制复用原求和函数；默认 gate 逐列比较 |
| 破坏性 API 影响下游 | 一次性机械迁移；workspace 全量测试作为 gate；`scamper` 不受根命名影响 |
| provenance 需要 Carlo hook | 后置；先支持 `finalize_with_mc` 路径 |
| 新 family 侵蚀边界 | 准入模板 + `tests/architecture.rs`；共享能力必须满足规则二 |
| 教材语料范围过大导致路线失焦 | §2.4 明确分流；Phase B 只做地图，不作为本轮承诺 |

开放问题（不阻塞当前路线）：

1. **F3 的第一个 solver**：DQMC（最简单、行列式比值）还是 CT-INT（与现有相互作用展开思路更近）？建议 DQMC 作为行列式能力的载体，再上 CT-INT/CT-AUX。
2. **CT-HYB 的归属**：F2 fermionic 子族，还是 F3 的杂质特例？建议 F2，但共享 F3 的行列式能力。
3. **PIGS 的归属**：F1 的路径积分基态，还是 F4 的投影 family？按状态表示决定。
4. **AFQMC 的归属**：F3（辅助场）还是 F4（投影）？按是否使用 trial state 与 phaseless 约束决定；可能需要跨 F3/F4 的能力共享，但类型不共享。
5. **impurity 未来是否也需要观测选择**？等出现真实跨 solver 分析需求再评估。
6. **`LatticeObservables` 结构是否长期保留**，还是最终被 plan 的 typed 结果替代？
7. **非自旋模型（晶格玻色子）如何定义 `site_magnetization` 的语义**？可能需要改成 `diagonal_density` 或按模型提供观测适配。
8. **provenance 走 `Scheduler` 主路径**需要 Carlo 增加协议，是否值得为所有 MC 统一？

## 12. 参考

### 12.1 教材与综述

- Becca & Sorella, *Quantum Monte Carlo Approaches for Correlated Systems*（2017）：VMC/DMC/AFQMC 的统一视角。
- Gubernatis, Kawashima & Werner, *Quantum Monte Carlo Methods: Algorithms for Lattice Models*（2016）：worldline、SSE、DQMC、CT-QMC 的算法地图。
- Foulkes et al., *Quantum Monte Carlo simulations of solids*, RMP 73, 33（2001）：投影/变分 family 的边界。
- Gull et al., *Continuous-time Monte Carlo methods for quantum impurity models*（2011）：CT-INT / CT-AUX / CT-HYB 与符号问题。
- Sandvik, *Stochastic series expansion methods*（2019）；Avella, Mancini & Melko（2013）：SSE 与 loop 改进估计器。
- Evertz, *The loop algorithm*（2003）；Alet, Wessel & Troyer（2005）；Syljuåsen & Sandvik（2002）：worldline、directed loop、scattering 权重。
- Prokof'ev, Svistunov & Tupitsyn（1998）；Prokof'ev & Svistunov（2001）：worm 算法。
- Motoyama et al., *DSQSS*（2021）；Wei et al.（2021）；Casiano-Diaz et al.（2023）：晶格玻色子、worm、PIGS。
- Barker（1979）；Ceperley & Alder（1980）；Martoňák et al.（1998）：PIMC。
- Iazzi & Troyer（2015）：费米晶格 CT-INT；Kong et al.（2025）：determinant-free FFT 变体。
- Cai et al.（2025）；Weber et al.（2025）；Kent et al.（2020）；Kim et al.（2018）：AFQMC / QMCPACK。
- Strand, Kleinhenz & Krivenko（2024）：IncHworm 杂化展开。
- Weber（2022）；Otsuki（2013）；Winter et al.（2009）；Langheld et al.（2025）；De Filippis et al.（2020）：自旋-玻色杂质与 wormhole。
- Erpenbeck, Gull & Cohen（2023）；Baweja et al.（2025）：稳态与非平衡测量。
- Maček et al.（2020）：quantum quasi-Monte Carlo 微扰展开。
- Carleo & Troyer（2017）；Carleo et al.（2016）；Baroni & Moroni（1998）；Carleo et al.（2010）：NQS、t-VMC、reptation。

### 12.2 语料路径

- 转换后的 markdown：`docs/ref/md/monte-carlo/`、`docs/ref/md/vmc/`。
- 原始 PDF：`docs/ref/`（不随仓库跟踪）。
- 书目清单：`docs/ref/md/monte-carlo/书目清单.csv`。

### 12.3 内部文档

- `research/vmc/DESIGN.md`：variational family 的权威分层与债务规避决定。
- `QMC.rs/README.md`：已实现模型、参数、验证域与算法路线图。
- `QMC.rs/VALIDATION.md`：物理验证清单与已知限制。
- 根 `AGENTS.md`：第一性原理、KISS、测试围绕风险与边界。
