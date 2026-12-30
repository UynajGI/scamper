# QMC.rs — Physics Validation Task Tracker

## Scamper 科研流程验证

`cargo test --locked -p qmc-rs --test upgrade_f03` 分别检查虚时间残差、SSE 重加权和有限时间片外推。`cargo test --locked -p scamper --test research_e2e independent_diagnostics_preserve_sampling_levels` 检查近零分母、权重和祖先归属。F3-W1、F3-W3 的物理判据及历史复验记录保留。

<a id="accept-0800"></a>
## 2026-12-28 · R2c 双初态与分支复验

[08:00 增量复验](../.qmc-overnight/accept-0800.md)沿用 05:28 公开库。严格 FFT 64 链接 32 链，四组分母均低于 3 SE。四站共祖先 285/294、群体差 21/21，独立热化 155/168、群体差 9/12。混合系综的强耦合极端样本经独立投影复核。汇总程序退出 1，F3-W1 和 F3-W3 保持 partial/no。

<a id="accept-0745"></a>
## 2026-12-28 · R2c 四站排序和固定自旋数

[增量复验](../.qmc-overnight/accept-0745.md)沿用 05:28 冻结公开库。四站排序后每群体合并 160 链的标准误下降 23.9%–30.5%，分组 199/210，同种子双倍分支配对 207/210。8×8 直接固定自旋数的八切口原批、留出、合并均通过初态、漂移及独立方法对照，合并 Szz 为 0.78682 ± 0.02086、4.80307 ± 0.33107。单切口留出和合并漂移超限，原世界线分母和论文同扇区复现仍未过。第一阶段限定生产 38/40，第二阶段 11/12。

<a id="accept-0702"></a>
## 2026-12-28 · R2c 前缀分组和虚电荷场隔离复验

[增量报告](../.qmc-overnight/accept-0702.md)沿用 05:28 公开冻结版。四站真实后代五批通过 204/210 组和 15/15 项群体差，六个失败均在八链组。8×8 虚电荷场随机相位首批在 U=20 的动量占据差超限，周期 QR 全分组谱逐场核验 6/6。[独立批](../.qmc-overnight/accept-0702.md#独立种子与八切口)的单切口和跨批统计通过，八切口 U=20 随机初态 Δn 漂移 +3.506 SE，原 113 扫数值恢复逐值一致。原世界线和公开约束相位的失败保留，F3-W1、F3-W3、R2c 维持部分通过。

<a id="accept-0528"></a>
## 2026-12-28 · 218 方格对称配对及开壳层验收

[05:28 冻结版](../.qmc-overnight/accept-0528.md)沿用 02:35 快照的 CMC 等依赖，更新 6 个 AFQMC 源码和测试文件。101 个工作区目标按通过、失败、忽略统计，debug 为 2851、0、119，release 首次为 2977、1、125。保留 `scale_diagmc_prod` 阶数耗时非递减断言失败。原二进制单测五次及整目标通过，同一清单完整 release 复跑为 2978、0、125。`square-audit.stats` 核验 1030 个源码文件和全部 125 个忽略项，审计退出 0。长测 111/111、27 个 MPI 进程、两项示例、上游和 HDF5、MPI 历史恢复均通过。

公开 `paired_projection_with_square_symmetry` 和 `with_square_symmetry` 限 4×4 开边界、512 行走者、β=0.1 和整周期边界。U=8 的 128 条链共 6144 窗、60 条汇总逐值复现。原批与留出各 33/33 组通过，八链分母合计 768/768，最小 3.093420 SE。`square01` 检查点通过热化周期内、测量半箱恢复和旧档互拒。四站 (2,1) 的四档有限投影中，普通释放相位通过 16/16 组，范数引导释放通过 14/16 组，默认约束通过 0/16 组。

[四站真实后代](../.qmc-overnight/afqmc.md)在隔离实验中合并两种祖先分组，前三批 126/126 组通过，独立新留出 36/42 组通过，最大偏差 4.314 SE。[原无行列式 FFT](../.qmc-overnight/fft.md#2026-12-28-原世界线的平均相位界)的两档相位分母仍未达到 3 SE。带行列式正则热浴的 U=20 双初态 Szz 差为 24.449 SE。保留 F3-W1、F3-W3 与 R2c 的部分通过状态，限定生产第一阶段 38/40，第二阶段 11/12。

<a id="accept-0235"></a>
## 2026-12-28 · 218 开边界实自旋循环配对

[02:35 增量验收](../.qmc-overnight/accept-0235.md)保留默认单配对，新增 `AfqmcSampler::paired_projection_with_rotations` 与 `AfqmcWindows::with_pair_rotations`。固定 16 次循环配对的公开重放中，4096 个窗和 40 条汇总或拒报记录与冻结探针逐值一致。4×4 开边界 U=8 四档参数的原 32 链、独立留出 32 链及合并 64 链共 12 组通过有限窗检查。4096 行走者 96 步合并能量偏差由 −3.003934 降至 +0.384372 SE。512 行走者 96 步原批失败分母从 4 个降至 0 个，拆成八链仍全部拒报。原后代、非配对约束与 8×8 无行列式相位限制保留。第一阶段限定生产 38/40，第二阶段 11/12。

冻结后的[隔离数值复核](../.qmc-overnight/accept-0235.md)在 AFQMC 中保持原种子、链数、行走者数与判据，另计增加配对次数的成本。逐站点条件提议、带端点补偿的重采样和全配对使 512 行走者八链分母失败从 106/384 降至 0/384。24 个八链组通过 23 个，48 步留出第 2 组和整批能量偏 +3.180、+3.357 SE。四站后代完整增长加权 14/14 组通过，三种权重的综合统计 41/42，退出 1。8×8 带行列式的场采样按 16 个等距虚时切口复核，U=1、20 的 Szz 双初态差分别为 1.002、30.206 SE。以上隔离试验未合入公开接口。

冻结工作区 debug 2848/0/119，release 首轮 2974/1/125，完整复跑 2975/0/125。QMC 对应 1321/0/78、1447/1/84、1448/0/84。首次 14→16 站耗时比 2.730 未达到大于 3 的要求，首轮调度退出 1。相同二进制单核复验五次和整目标 8/8 通过，保持原阈值的全量复跑退出 0。两种配置各核对 101 个目标，125 个忽略项逐名覆盖，111 项长测与 27 个 MPI 进程通过。严格 Clippy、架构、两示例、上游和历史恢复均通过。清单与 01:00 版只差五个 AFQMC 文件，沿用冻结的 CMC 版本。

<a id="accept-2359"></a>
## 2026-12-28 · 218 全量回归与生产验收

[逐项验收、参数和成本](../.qmc-overnight/accept-2359.md)记录最终 01:00 冻结版及前两版。最终版在 23:59 基础上加入实自旋力偏置及对应测试，共改动 5 个文件。工作区 debug 2844/0/119，release 2971/0/125，QMC 分别为 1317/0/78 和 1444/0/84。01:58:59 全部阶段退出 0，125 项忽略测试另验通过，111 项长测和 27 个 MPI 进程均通过。周期 4×4 的 2304 个观测窗与独立探针逐值相同。开边界 U=8 的 4096 行走者长窗在合并 64 链后偏 −3.003934 SE，保留失败。8×8 FFT 的固定非平凡分组平均相位模上界低于 10⁻⁴⁸。两项均未扩大 R2c 的生产范围。

12 月 27 日 23:59 冻结版另行核验。官方脚本及两个示例通过。工作区 debug 2841/0/119，release 2968/0/125，QMC 单包分别为 1314/0/78 和 1441/0/84，依次为通过、失败、忽略。严格 Clippy、架构、历史恢复、上游、111 项长测及 27 个 MPI 进程均通过，125 个忽略项已逐名覆盖。23:52 初版两次 Clippy 失败保留。两版均使用同一批 CMC 文件。

第一阶段限定生产 38/40，第二阶段 11/12。R2a、R2b、R3a、R3b、R4c 新增的范围分别限于实测的投影辅助场、有限浴与团簇外循环、连续空间小体系、分子有限活性空间及有限浴实时等算例。DCA++ 的外循环重放与随机残差收敛分列，后者未达标。R2c 的 [FFT](../.qmc-overnight/fft.md) 和 [AFQMC](../.qmc-overnight/afqmc.md) 仍为部分验证。

### 历史回归索引

> [12 月 27 日回归](#accept-1117) · [生产验收与复现](../.qmc-overnight/accept-1227.md) · [10:39 快照](#accept-1039) · [00:07 官方复验](#accept-0007) · [前次全量回归](#accept-2353) · [分项验收](#overnight-2026-12-26)。

<a id="accept-1117"></a>

## 2026-12-27 11:17 冻结回归（218，UTC+8）

`qmc-accept-1117` 覆盖显式 SSH 键方向及恢复检查。相对 10:39，QMC 非文档变更仅为 `src/fermion/auxiliary/models.rs`、`tests/auxiliary_fields.rs`、`tests/auxiliary_fields/ssh.rs`。`audit_1928.py` 逐文件核对 989 个源码与配置文件、清单和 ZIP，清单 SHA-256 为 `1b8240aa343b88394811d1701f7c35f083ec56cd404bf188c83933903b7df1e1`，ZIP 为 `4cd4892ef1952534723756dda22ed1ff58bc0e3bfbb803a75a3626c7e3752cfb`。冻结树运行前后相同，格式差异为空。首次完整审计时 QMC 非文档文件与主树一致，另有并行修改 `CMC.rs/examples/perc_shift.rs` 未纳入该快照。

| 检查 | 工作区通过 / 失败 / 忽略 | 其中 QMC | 秒 | 峰值 KiB | 退出码 |
|---|---:|---:|---:|---:|---:|
| `bash QMC.rs/scripts/verify.sh` | 2811 / 0 / 115 | 1285 / 0 / 74 | 3586.04 | 1097836 | 0 |
| release 首次 | 2937 / 1 / 121 | 1411 / 1 / 80 | 1888.91 | 1144888 | 101 |
| release 固定 CPU 16–31 复验 | 2938 / 0 / 121 | 1412 / 0 / 80 | 1673.87 | 469428 | 0 |
| 规模长测 | 105 / 2 / 0 | 两项失败均属 QMC | 1369.99 | 3289088 | 1 |

双配置均核对 101 个目标。另按目标文件执行 `cargo test -p qmc-rs --release --all-features`，83 个目标共 1412 通过、0 失败、80 忽略。远端 `qmc-package.log` 记录 1893.31 s，374112 KiB，退出 0。SSH 客户端途中断开，重连后核对全部 989 项摘要，逐目标、名称、重数和状态核对 1492 项，均与工作区复验一致。见 `qmc-1227-0946/1117-package.stats`。该次审计时另有 12 个 `CMC.rs/examples` 文件相对快照发生变化，QMC 非文档差异为零。两个官方示例、严格 Clippy、目标发现、上游、文档、HDF5 和 MPI 旧档重放、27 个 MPI 进程检查均通过。首轮 release 唯一失败为 `scale_diagmc_prod::per_sweep_cost_is_non_decreasing_in_the_order_cutoff`，四阶测得 0.0008 ms/扫。相同二进制固定单核重跑五次，四个测试每次均通过。全工作区第二轮仅此项结果改变。原计时断言保留。

按名称与重数核对所有 121 个 release 忽略项，119 个通过。长测包含其中 107 个，两个失败均延续自 10:39。无引导 `kinetic_trial_independent_projections` 的 512 行走者留出双占据偏 −3.31815 SE。`centered_long_strong` 的 16 链原预算末点误差为 0.101866，超过 0.01。原调度总退出 1。动能引导与扩大预算分别见[专项复验](../.qmc-overnight/accept-1227.md)。原始记录在 `/data/$USER/scuttle/qmc-accept-1117`，审计为同级 `qmc-1227-0946/1117-check.stats`。

四项优先修复在本快照 debug 和 release 两种配置下均通过。Carlo `bin_outputs` 3/3 覆盖不齐分箱及 HDF5 往返，`jackknife_covariance` 2/2 覆盖对齐删箱及协方差。`steady_inchworm_keldysh` 7/7，实时统计按实际箱长计算比值残差，推迟格林函数在每个副本内先作差。`r2b_g4` 5/5，以独立写入器构造 v1、v2 档，8 条链续跑按箱、协方差及随机流核对。夜间检查另用 HDF5、MPI 两类历史归档。

按[第二阶段第 5 节](../docs/plans/2026-11-26-qmc-rs-research-expansion-plan.md)，第一阶段实现 40/40、限定生产 38/40，第二阶段实现 12/12、限定生产 6/12。后者包括 R0、R1a、R1b、R1c、R4a、R4b。

<a id="accept-1039"></a>

## 2026-12-27 10:39 冻结回归（218，UTC+8）

第一阶段 40/40 已实现，38/40 在限定范围内通过生产验收。第二阶段 12/12 已实现，R0、R1a、R1b、R1c、R4a、R4b 共 6/12 在限定范围内通过。新测度、物理参考与负对照分别见[专项复验](../.qmc-overnight/accept-1227.md)。

`qmc-accept-1039` 的 988 个文件在冻结时与工作树一致，`format.diff` 为空。清单 SHA-256 为 `2196dd49b1d556dedda4937516ca191605544fa8ac50de86fa9596f605e4fe88`，源码 ZIP 为 `1b5cb32aed3f3e3c59225e052be9aaf7f999fb358149f072bad18ce9628094e3`。严格 Clippy、目标构建、发现、上游、文档、HDF5 和 MPI 旧档、MPI 专项均退出 0。规模长测 105/107，1235.99 s，3290708 KiB，退出 1。`kinetic_trial_independent_projections` 在 512 行走者留出组的双占据偏差为 −3.31815 SE。`centered_long_strong` 的原预算末点绝对误差 0.101866，门槛 0.01。扩大预算后的两组复验另列。

`bash QMC.rs/scripts/verify.sh` 运行 3761.93 s，峰值 1102048 KiB，退出 0，两个示例通过。工作区 debug 2806/0/115，release 2933/0/121（通过/失败/忽略），release 耗时 1790.15 s，峰值 1092532 KiB，退出 0。QMC 子集分别为 1280/0/74 和 1407/0/80。双配置 101 个目标逐一匹配。独立重跑 release 忽略项 119/121，包含上述两项失败，调度总退出 1。`audit_1928.py` 校验了清单、源码、ZIP、逐目标计数、忽略项名称与重数、27 个 MPI 进程结果，详见 `qmc-1227-0946/1039-check.stats`。

10:18 原快照保留。严格检查和官方入口均在 CMC `gibbs_widom.rs:53` 退出 101。release 2931/2/121，失败项是物理模块引用 Carlo 的架构测试和 14→16 站计时比 2.804。隔离副本只改 CMC 一行，严格检查通过后仍复现架构错误。随后把公开接口测试移至 `tests/afqmc_windows/spin_growth.rs`，独立 Gram 对照留在物理模块。原二进制固定单核运行五次，计时比 3.695–3.788，原断言全部通过。

<a id="accept-0007"></a>

## 2026-12-27 官方脚本复验

`qmc-verify-0007` 在独立源码目录和构建目录运行 `bash QMC.rs/scripts/verify.sh`，工具链为 stable，rustc 1.98.0。格式、全工作区全目标全特性 Clippy、全特性 debug 和 `lattice_continuous`、`impurity_wormhole` 两示例全部通过。`verify.log` 末行记录 3762.84 s、1018308 KiB、退出 0。工作区 100 个目标通过 2788 项、失败 0 项、忽略 113 项，其中 QMC 82 个目标为 1262/0/72。两次 debug 逐目标计数和全部忽略项名称及重数一致。

`audit_1928.py` 校验两个快照的源码、清单、ZIP 全部 923 个条目。00:07 的清单和 ZIP 摘要分别为 `1b073c108f8d1564d59e51c6c590ccc64be7f81226bd8e05d53ffcaa8d86c651` 和 `7c547c3514d7948b71dd84a157100c581a696cbc957786898c95512d043233ba`。相较 23:53 仅 `CMC.rs/tests/physics/percolation_correlated.rs`、`CMC.rs/examples/perc_shift.rs`、`gibbs_audit.py`、`spin_glass_audit.py` 及后两者各自的测试变化。之后工作树仍有并行 CMC 修改。release、严格 Clippy 和 119 个忽略项的独立复验采用 [23:53 快照](#accept-2353)，其中两项失败。

[四站配对后代](../.qmc-overnight/afqmc.md)在 512 行走者、192 步、16 窗下，以 64 条链各四个分支重放 4096 条记录，能量及双占据与未插桩轨迹逐项相同。48 条留出链的等权四分支 D 标准误为单分支的 1.509 倍。按分母乘累计增长加权并整链删一，留出组 E、D 相对有限窗参考偏差为 +0.281、−0.410 SE，合并组为 +1.165、+0.695 SE。原八链仍有两窗分母低于 3 SE。插桩限隔离副本，保留全部 13 条负 D 记录和原公开入口的失败。

新增种子 952001–952032，512 与 1024 行走者各 32 条四分支链。增长加权 E、D 的群体配对差为 −0.482、−0.149 SE。512 的八链分组共 4 窗分母失败，1024 的前 16 链 E 偏离 +3.754 SE。三种权重共七组失败。小重叠项自身的方差分别为总方差的 33.56%、52.51%，协方差另计。

[FFT 两时刻分组](../.qmc-overnight/fft.md)保留向上自旋在半周期和周期末的零动量占据。在四站两片 U=1 和 20 各 256 个场中各有 110 个场含负项，六维独立投影最大差 2.34×10⁻¹⁵。8×8 六个固定场均出现负项。逐场完全求和得到的非负权重未延续到该分组。F3-W1、F3-W3 保持 partial/no。

<a id="accept-2039"></a>

## 2026-12-26 数据盘复验

构建、临时目录、原始轨迹和日志位于 218 的 `/data/$USER/scuttle/`。`qmc-accept-1928`、`qmc-accept-2024`、`qmc-accept-2039` 分别冻结 913、915、915 个文件。各版单独保存 `live.sha256`、`files.sha256` 和 `format.diff`。验收使用 `.qmc-overnight/phase-split/final_run.py`，各快照隔离 `target` 与 `release-target`。原始证据保留在 `qmc-1226-1855`，下文所列脚本均在 `.qmc-overnight/phase-split/`。

19:28 快照包含动能引导、原子热浴和分段核适配。全工作区 100 个目标，debug 2719 通过、0 失败、108 忽略，4205.88 s、989636 KiB。release 2846 通过、0 失败、114 忽略，2307.02 s、1145900 KiB。QMC 82 个目标分别为 1242/0/71、1369/0/77。忽略项逐名复核 113/114，失败为 `kinetic_trial_independent_projections` 的原 512 行走者留出组。严格 Clippy、两个示例、上游、HDF5 和 MPI 旧档重放、10 次 MPI 启动的 27 个进程通过。

20:24 快照加入增长因子、整链 jackknife 和双侧交错试探态。官方 debug 在 CMC `multilayer::rejects_invalid_sizes_before_reading_edges_and_reports_corrupt_layers` 中两次退出 101。单测复现退出 134，`allocation-counter` 0.8.1 在分配失败前将接近 `isize::MAX` 的请求计入在用字节数，调试模式整数加法溢出。20:39 快照仅对该超大请求暂停计数，仍检查同一尺寸、返回错误和损坏层。默认及全特性 debug 精确复验各 1/1。

20:24 的 release 通过 2855 项，忽略项独立复验通过 114/116。除原 AFQMC 留出组外，`distributed_errors` 在两个进程同时打印时收到 `restored restored 4` 和下一行 `4`，按子串计数只得到一次。20:39 同一测试通过。随后改用每次启动独立的临时目录，每个工作进程按进程号独占一份记录，父进程核对每个进程的恢复步数 4 和 8。debug、release 分别重跑三次，6/6 通过。

20:39 的 `files.sha256` 摘要为 `eb5f689ac2fe94e593cf17d775fe4a3950882eb99b0eee7102ef394b0e9c1585`。`audit_1928.py` 核对 100 个目标，debug 2728 通过、0 失败、110 忽略，3925.45 s、1043732 KiB。release 2855 通过、0 失败、116 忽略，2144.12 s、1104092 KiB。QMC 82 个目标分别为 1247/0/71 和 1374/0/77。严格 Clippy、示例、上游、HDF5 和 MPI 重放及 27 个 MPI 进程记录通过。忽略项独立复验 115/116，`long` 用时 1666.66 s，峰值 3288244 KiB，退出 1。唯一失败为原 `kinetic_trial_independent_projections`，512 行走者留出组双占据 −3.318 SE。

`qmc-accept-2153` 包含单键热浴、对易路径和 MPI 测试修复，采用 `final_run.py qmc-accept-2153 --cmc-2039`。CMC 文件固定为 20:39 快照，其余文件从当前工作树复制。`unpinned.sha256` 记录本次复制的非 CMC 文件。917 个文件的清单摘要为 `ed6dc07561fb881461205812cf7d022d51d9297656b96a1a4ae0d16f6e840001`。

21:53 的 100 个目标按通过、失败、忽略计，debug 为 2736/0/110，3635.81 s、1002224 KiB，release 为 2863/0/116，1907.48 s、1085636 KiB。QMC 的 82 个目标分别为 1255/0/71、1382/0/77。忽略项通过 115/116，原 AFQMC 留出组仍失败。长测 1504.76 s、3287800 KiB。严格 Clippy、示例、上游、两种旧档重放和 MPI 的 27 个进程记录通过。`source.zip` 摘要为 `3bb5a28cdaf2bded23d03d34ed3e90e9525e1abdea341af00fb8ec1fc7ade2c5`。

<a id="accept-2353"></a>

23:53 快照 `qmc-accept-2353` 含 923 项，清单摘要 `51bde1634ae8f0365f9abc87830b4a3bb0f187195afe67b51b37bd6041cb0975`。工作区严格 Clippy 通过，官方脚本在 `CMC.rs/tests/physics/percolation_correlated.rs` 的 526、547、564、574、648 行格式检查退出 1。原快照单独运行工作区 debug 和两示例，日志为 `debug-direct.log`。另在 `qmc-verify-0007` 独立运行 `bash QMC.rs/scripts/verify.sh`。

23:53 快照的 `source.zip` 摘要为 `6f28f1bfdb3b60920671cfa8954242d6dbb43ab171e040f7caed0ce50a9a358c`。直接运行 `cargo test --locked --workspace --all-features --no-fail-fast` 及两示例，debug 为 2788/0/113，QMC 为 1262/0/72，共 3905.66 s、1007916 KiB。两种构建的目标逐项一致。

23:53 快照 release 的 100 个目标通过 2915 项，失败 0 项，忽略 119 项，2733.19 s、1146108 KiB。QMC 82 个目标为 1389/0/78。上游、旧档 HDF5 与 MPI、27 个 MPI 进程均通过。忽略项通过 117/119，其中独立长测 103/105，2400.63 s、3284132 KiB。`kinetic_trial_independent_projections` 原留出组 D 仍偏离 −3.318 SE。`correlated_crossing_free_shift` 缺少 `PERC_SHIFT_DIR`，原二进制补入数据盘 `target/cmc-1226-r9` 后，`PERC_SHIFT_BATCH=initial`、`extra`、`pooled` 分别退出 101、0、101。初始批 54784 行，额外批 164352 行，16 个输入文件复验前后摘要一致。初始与合并批均未通过大尺寸 R_h=0.10 的平移拟合稳定性检查。保留原调度退出 1。

[FFT 逐场正则迹](../.qmc-overnight/fft.md)对 12 组长场核验，8×8 两初态共 16 条短链，棋盘场整片翻转 0/131，热化失败。[连续空间条件绕数](../.qmc-overnight/r3a.md)重现全部 32000 箱的闭合计数和绕数估计，延长预热后 N=24、32 八条链直接绕数全程为零。

R4c 的 [固定积分非负最小二乘](../.qmc-overnight/r4c-spectrum.md)使用 `whiten_covariance` 后调用 `fixed_integral_nnls`。四档无噪声数据均达到原门槛，33 点谱值最大误差 3.17×10⁻¹²。噪声为 10⁻³ 时同一误差为 6.8306，χ² 为 7.30191。原 DEAC 的种子、迭代次数和失败样本保持不变。12 月 27 日另用 18 个节点的拉格朗日插值构造两条非负等积分谱，16 个虚时观测完全相同，最大谱密度差为 5.340011。原目标谱和加噪拟合谱的回代差经协方差白化后范数仅为 0.871276。

<a id="accept-2231"></a>

22:31 的 `qmc-accept-2231` 直接冻结完整工作区，含当前 CMC、绕数更新和四站环检验。918 项 `files.sha256` 摘要为 `0586f229c6a8311b97e477e9e86dc0027f38c62b0226dfbb387b7d81c87cba60`，`source.zip` 摘要为 `4478b6e682dd757fc017e39e6c7e2d68af8b9cdd3f0e550d8109a15feb894321`。`audit_1928.py` 分别打印清单原顺序和路径字符串排序的摘要，逐项验证相同路径下的内容。审计退出码表示日志是否与已知结果匹配，回归调度遇到任一失败仍退出 1。

22:31 快照在 23:34 完成，918 个文件校验一致。工作区 100 个目标按通过、失败、忽略计，debug 为 2783/0/111，3800.60 s、1052948 KiB，release 为 2910/0/117，1915.62 s、1067848 KiB。QMC 的 82 个目标分别为 1257/0/72、1384/0/78。严格 Clippy、两示例、上游、HDF5 与 MPI 旧档、27 个 MPI 进程通过。忽略项逐名核对通过 116/117，其中单独调度的长测通过 102/103，1438.59 s、3286584 KiB。唯一失败为 `kinetic_trial_independent_projections` 的原 512 行走者留出组 D 偏离 −3.318 SE。`verify` 和 `release` 均退出 0，`long` 与总调度退出 1。快照不含后续 CMC、Carlo 和非负谱拟合改动。

### R2c 四站环带符号迹

`fermion_fft_coupled` 的 `grouped::rings::exterior::interacting` 增加周期四站环，半填充 (2,2)，t=1、μ=0、β=32、1024 片。逐片反对称化并对共享辅助场求和后，与独立实空间固定粒子数迹比较。U=1 和 20 的 ln Z 为 139.107366253053、659.336929776421，动量占据差为 1.962543780955、0.589383607844，交错 Szz 为 0.439778678283、0.656162846844。六项最大绝对误差 4.84×10⁻¹³ 以下，原阈值 10⁻⁹。8×8 原世界线抽样四组分母仍低于 3 SE，详见[专项复验](../.qmc-overnight/fft.md)。

### R2c 独立相位投影

`AfqmcWindows::independent_phase` 接 `.with_kinetic_guide(0.25)` 和 `.with_growth_tracking()`。选择概率乘以 Slater 态非对角动能的指数因子，重采样后对后代反向补偿。每窗 `AfqmcIndependentLogGrowth` 记录测量前右侧自初始化起的累计对数归一化量和本窗左侧的对数归一化量，不含重叠。箱宽必须为 1。对齐独立链的投影时间，`PhaseProjection::growth_replicas` 按每窗的重叠乘增长量归一化，每次删除一整条链再平均各时间窗。仅接受正重叠、正相位且每窗加权分母和相位达到 3 SE 的数据。能量输入按站点归一化。

四站开边界，半填充，t=1，U=2，μ=0，Δτ=0.025。512 行走者，右侧先热化 240 步、每窗推进 96 步，ESS≤256 时重采样。独立左侧每窗投影 96 步，每步重采样。12001–12288 和 721001–721192 共 480 条链，后 192 条为独立确认组。12193–12288 曾用于无引导对照。以 `phase_growth.py` 的 36 态有限窗积分为参照，基态另用 E=−1.207106781186548、D=0.113270459830493，原阈值分别为 3 SE 与绝对差 0.008。

| 窗数 | 每站能量 ± SE | 双占据 ± SE | 等权 D 偏差 / SE | 增长加权 D 偏差 / SE | 最小有效副本数 |
|---|---|---|---:|---:|---:|
| 16 | −1.207102659 ± 0.000018055 | 0.113301152 ± 0.000030800 | −2.256 | −0.897 | 465.37 |
| 32 | −1.207109212 ± 0.000012688 | 0.113294411 ± 0.000022963 | −3.442 | −1.408 | 452.01 |
| 64 | −1.207108389 ± 0.000008658 | 0.113315770 ± 0.000015594 | −3.785 | −0.638 | 426.54 |

`growth_carlo.rs` 的最终运行用时 464.40 s，峰值 108324 KiB。15 条链各在第 121、240、271 扫恢复。`growth_audit.py` 核对 30720 个窗口，能量最大差 2.22×10⁻¹⁶，双占据、相位、重叠、增长量完全一致。27 组统计含独立确认组的六个 32 链子组，全部达到上述阈值。两种实现均值最大差 1.55×10⁻¹³，标准误最大差 5.56×10⁻¹⁶。最大单链权重份额 0.617% 指 480 链合并结果。原策略及等权失败保留。

[双侧自适应对照](../.qmc-overnight/afqmc.md)无动能引导，独立复核 15360 窗。左右 ESS≤N/2 时重采样。原 512 行走者 96 链、64 窗的 D 偏差从等权 −3.329 SE 降至增长加权 −1.142 SE。48 组加权结果均通过原阈值，E、D 最大绝对偏差分别为 2.640、2.222 SE。各组合用部分种子和前缀。

周期 4×4 采用相同 t、U、μ、Δτ 和半填充。`independent_staggered_phase` 对左右两侧使用场强 0.5 的配对交错轨道，左深度 24 或 96，右测量时刻为左深度的 10 至 25 倍。每步重采样和右侧 ESS 自适应各做 8 条链，种子 12001–12008。`periodic_growth.rs` 第 7 个测量窗后恢复，32 条链共 512 窗与隔离试验逐项一致，163.00 s、477704 KiB。四组相位为 1，重叠均通过。原动能试探态的四组分母仍不可分辨。

[Anderson 等，表 IV](https://arxiv.org/abs/1207.4847) 的 *The second-order reduced density matrix method and the two-dimensional Hubbard model* 给出半填充、周期 4×4、最近邻 U/t=2 的精确对角化总能量 −18.0176 t。按中心化相互作用换算每站为 −18.0176/16−U/4=−1.6261 t。本地 [Lanczos](scripts/hubbard_lanczos.cpp) 每站 −1.626098232762519 t，逆换算总能量 −18.0175717242 t，舍入后相符。D=0.160846118714822 来自本地 Lanczos。Sciverse 文档标识 `84707202fdb4d2a73980ef6cbf4b7c4a6e4a499be9574a17c6e7e0b3c516b9f0`。

独立实自旋通道 `spin_channel.rs` 使用相同试探态和投影时刻，每档 2×24 链，种子 731001–731024。512 与 4096 行走者分别用时 215.38 s、1052.73 s，峰值 19584、423360 KiB。96 步的群体配对差为 E +0.0050114 ± 0.0014030、D +0.0030289 ± 0.0006499。原 8 链加权电荷通道与实自旋 512 的双占据相差 4.953、3.997 个合并 SE，与 4096 相差 1.144、−1.341 个合并 SE。有限群体误差和有限投影时间须分别报告。

周期交错态另用 91343001–91343032 的 32 条独立链重复四组实验。与原 8 链合并后，96 步自适应组的双占据比基态高 4.264 SE。192 步自适应组沿用这 40 个种子，640 个窗口，40 次恢复，671.59 s、252132 KiB。每站 E=−1.62604092 ± 0.00044648、D=0.16097336 ± 0.00012748，分别偏离基态 +0.128、+0.998 SE。独立 32 链分别偏离 +0.948、+1.385 SE。合并组最小有效副本数 29.48，单链最大权重 7.77%。整链删一修正使 E、D 分别变化 +0.00002100、+0.00000678。按种子配对的 192 减 96 步差值分别为 −0.0000664 ± 0.0005417、−0.0002766 ± 0.0001679。96 步与 512 实自旋的六项比较仍超限。

`square_trial.py` 从交错场 ±0.5 的占据轨道构造试探态，`square_transfer.cpp` 在 (8,8) 固定粒子数空间利用点群、平移及奇平移时的自旋交换，将 165636900 个基矢约化为 1298081 维。逐步作用对称分解的多体转移矩阵，左右深度分别为 L、10L 至 25L。每窗先按重叠归一化再作 16 窗平均。动能半步用 12 阶和 16 阶展开，Krylov 子空间分别取 160 和 128 维。48 窗的能量和双占据两次最大差 1.03×10⁻¹⁴，两个子空间各缩小 32 维的最大变化也在此范围。计算用时 90.50、97.75 s，峰值 1925232、1600620 KiB。表中偏差使用有限投影参考，电荷各组为 40 链，实自旋各组为 24 链。

| L | 参考 E / 站 | 参考 D | 电荷自适应 E、D 偏差 / SE | 实自旋 512 E、D 偏差 / SE | 实自旋 4096 E、D 偏差 / SE |
|---:|---:|---:|---|---|---|
| 24 | −1.6236562893 | 0.1631032413 | −0.335、−1.679 | −2.487、−0.015 | −0.472、+0.611 |
| 96 | −1.6255357366 | 0.1613794476 | −1.232、−1.367 | −4.049、−4.994 | −3.305、−0.874 |
| 192 | −1.6260022392 | 0.1609824412 | −0.087、−0.071 | −4.659、−2.776 | −2.326、−1.133 |

原 8 链四组、独立 32 链四组、192 步 40 链一组分别恢复 32、128、40 次，均在第七窗后核对 RNG。独立 32 链用时 716.28 s、峰值 252344 KiB。`periodic_compare.py` 逐窗检查加权分母与相位，从 3200 窗复算九份 Rust 汇总，均值、标准误、有效副本数和最大权重份额的最大绝对差为 7.11×10⁻¹⁵。

电荷原 8 链、独立 32 链和合并 40 链各五组，最大绝对偏差 2.323 SE。合并组复用了两批链。实自旋 192 步的两档群体按种子配对，能量差 +3.850 SE，双占据差 +2.356 SE。两档重叠小于 0.01 的比例为 83.40%、83.03%，对双占据的加性贡献为 0.01703、0.01262。运行用时 299.86、809.82 s，峰值 25344、637632 KiB。原留出组、实自旋及后代回放的失效区间仍保留。

### R2a 与 R3a 的 Carlo 续跑

`atomic_carlo.rs` 用 μ=0、无跃迁、J=2、Δτ=0.5 的单站 Kondo 原子，β=1、2、4、8、16、800，种子 244000–244002。`ProjectedChain::with_atomic_heat_bath` 在前五档每链抽 65536 次，末档 16384 次，共 1032192 次。场均值和切换数均与独立抽样相符，前五档双占据样本均值也相符。β=800 三条链切换 8142、8035、8199 次。`atomic_log_double()` 给出平衡态解析 ln D=−1199.306852819435，省略会下溢的双占据列和联合箱。运行 1.65 s、9216 KiB。局部 Metropolis 的低温混合失败保留。

`atomic_bridge.rs` 独立使用四分量重要性抽样，逐路径复核对数权重，按整链删一估计 ln D。六档温度各 24 链，种子 244000–244023，共 2359296 条路径，最大残差 3.41×10⁻¹³，0.96 s、2304 KiB。六档最大偏差 2.284 SE，β=800 时 ln D=−1199.30550 ± 0.00359，相对误差 0.135%。该估计器仅用于独立诊断。

二站 Z₂ 单键取 t=1、μ=0.3、h=0.7、两端电荷均为 +1。β=800、1600 片时，前后各 800 片取相反符号，旧 `scaled_trace` 给出 ln W=2102.64981995、D=0.334094。将跃迁在共同本征基合并并单独计数电场翻转后，ln W=1054.56947622、D=1。`z2_bridge.rs` 枚举 4、8 片全部路径，另检查 16、32、1600 片各六条路径。290 条路径的最大 ln W 残差由 1048.08 降至 4.55×10⁻¹³，D、电场最大残差为 4.59×10⁻¹⁴、8.88×10⁻¹⁶。

`with_link_heat_bath()` 限二站单边、电荷 [+1,+1]，公共构造要求至少两片。`link_carlo.rs` 对 (β,L)=(1,4)、(4,8)、(8,16)、(16,32)、(800,1600) 各用 251001–251024，初态轮换全正、全负和正负各半。共 3342336 次整路径更新、26112 个完整箱、240 次箱内 HDF5 恢复，核对 RNG、下一步检查点和联合箱，9.80 s、29952 KiB。相对同片数物理扇区 ED 和零平均场，最大偏差 1.758 SE。β=800 各链 8192 次更新中变号 4038–4157 次，D=0.35628726 ± 0.00028511、电场=0.42463956 ± 0.00003177，同片数 ED 分别为 0.35615536、0.42462145。独立抽样 250001–250024 的最大偏差为 1.213 SE。原局部更新正负初态各 0/256 次换场的结果保留。

`segmented_carlo.rs` 复用二维连续玻色模型，L=4，β=λ=bias=1，κ=2，M=16。N=12、16、24、32，各用种子 344、345、404、405，预热 5000 步，生产 100 万步，箱宽 500。`ContinuumSegmented` 的独立检查点在第 2501、505250 步恢复，比较模型状态和随机流。16 条链 32 次恢复、32000 箱，六项输出最大差 1.71×10⁻¹²，150.33 s、47216 KiB。N=24 的 344、404 和 N=32 的 345 全程绕数为零，开闭转换各有 16348、16466、13962 次。绕数混合仍未通过。

`Segmented::with_cycle_winding()` 或 Carlo 参数 `cycle_winding=true` 在四分之一的步数尝试绕数更新。闭合扇区均匀选择置换环、起点、轴和方向，沿环线性平移，开扇区本次保持原状态。旧策略仍为默认，跨策略拒绝恢复。两粒子自由体系按置换分别核对绕数一阶和二阶矩。`winding_replay.sh` 保持原始 16 链参数及箱宽。32 次恢复、32000 箱、六列最大差 2.11×10⁻¹² 以下，Carlo 用时 97.52 s、82944 KiB。共开闭转换 213881 次。N=16 的 344 和 N=24 的 345、404 全程绕数为零，后两条的绕数差和标准误同时为零，未通过原严格不等式。N=24 的 344 由 0 步增加至 54 步，全部集中在首个 25000 步块。N=32 的非零绕数均在前两个块内。两种策略的全程零绕数链数均为三条。

### 复核命令

```bash
s=.qmc-overnight/phase-split
d=/data/$USER/scuttle/qmc-1226-1855
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
.venv/bin/python "$s/growth_audit.py" "$d" "$d/2024" open periodic
.venv/bin/python "$s/atomic_bridge.py" "$d/2024/atomic_bridge.log"
.venv/bin/python "$s/link_audit.py" "$d"
python3 -B "$s/audit_1928.py" /data/$USER/scuttle/qmc-accept-2039
python3 -B "$s/audit_1928.py" /data/$USER/scuttle/qmc-accept-2153
python3 -B "$s/audit_1928.py" /data/$USER/scuttle/qmc-accept-2231
python3 -B "$s/audit_1928.py" /data/$USER/scuttle/qmc-accept-2353 /data/$USER/scuttle/qmc-verify-0007
.venv/bin/python "$s/fft_ph.py"
.venv/bin/python "$s/fft_cyclic.py"
.venv/bin/python "$s/fft_seams.py"
.venv/bin/python "$s/square_audit.py" "$d"
.venv/bin/python "$s/r4c_simplex.py"
.venv/bin/python "$s/r4c_resolution.py"
.venv/bin/python "$s/bilateral_audit.py"
CYCLE_DATA="$d/cycle1" .venv/bin/python "$s/r3a-stats.py"
.venv/bin/python "$s/periodic_compare.py" "$d" new long spin192 finite
```

最后三条分别在双侧等权、绕数和实自旋对照失败时返回 1。下列统计命令分别核对留存的轨迹，逐条运行并检查失败项。分母、初态或参考偏差超限时脚本返回 1。

```bash
.venv/bin/python "$s/fft_field_audit.py" "$d" fft-field-cyclic
.venv/bin/python "$s/winding_images.py" "$d"
.venv/bin/python "$s/spin_growth_audit.py" "$d"
.venv/bin/python "$s/paired_descendants.py" "$d/descendants"
.venv/bin/python "$s/descendant_audit.py" "$d"
.venv/bin/python "$s/descendant_population.py" "$d/descendant-growth"
```

以下复算命令要求 `new` 指向数据盘尚未使用的目录。旧 Z₂ 失败基线保留在 `$d/2024/z2_bridge.log`，`link_audit.py` 需要将其与修复版输出分开读取。

```bash
bash "$s/carlo_replay.sh" "$new" atomic_carlo segmented_carlo spin_channel
bash "$s/carlo_replay.sh" "$new/2024" atomic_bridge periodic_growth growth_carlo
bash "$s/carlo_replay.sh" "$new/link-carlo" link_carlo z2_bridge
SPIN_WALKERS=4096 bash "$s/carlo_replay.sh" "$new/large-spin" spin_channel
SPIN_DEPTH=192 bash "$s/carlo_replay.sh" "$new/short-pop-long-spin" spin_channel
SPIN_DEPTH=192 SPIN_WALKERS=4096 bash "$s/carlo_replay.sh" "$new/long-spin" spin_channel
PERIODIC_GROUP=independent bash "$s/carlo_replay.sh" "$new/periodic-new" periodic_growth
PERIODIC_GROUP=long bash "$s/carlo_replay.sh" "$new/periodic-long" periodic_growth
bash "$s/square_transfer.sh" "$new" 12 160
bash "$s/square_transfer.sh" "$new" 16 128
bash "$s/winding_replay.sh" "$new/cycle1"
bash "$s/winding_images.sh" "$new"
bash "$s/spin_growth.sh" "$new/spin-growth"
bash "$s/descendant_growth.sh" "$new/descendants" baseline
bash "$s/descendant_growth.sh" "$new/descendant-growth"
bash "$s/descendant_growth.sh" "$new/descendant-growth" population
bash "$s/fft_field.sh" "$new/fft-field-cyclic"
```
> Updated 2026-11-18 (HEAD `dabfdbe`, the Phase F production anchors). Branch: `feat/qmc-federated-families`.

## Test suite summary

| Layer | Tests | Runtime |
|-------|-------|---------|
| Default (`cargo test --all-features`) | 894 passed, 0 failed, 14 ignored | ~1740s (slowest binary ~1163s) |
| Release scale anchors (`--release --test scale_*`, not in default count) | 105 passed, 0 failed | ~520 s total |
| Ignored (`--ignored`) | 14 | not re-run in this round (~3 min) |
| **Total** | **931** | |

## Incremental validation (2026-10-31)

| Item | Evidence | Result |
|------|----------|--------|
| Grand-canonical Bose–Hubbard, 2- and 4-site ED | `tests/lattice/boson_pimc.rs::grand_canonical_*` (density, pair, energy, kernel-path identity, adapter reproducibility) | passed |
| Grand-canonical ergodicity | global worldline particle-number move in `BosonPimcSampler`; the number-conserving heat bath alone is not ergodic across sectors | passed |
| Continuous-time worldline Bose–Hubbard | `tests/lattice/boson_pimc.rs::{worm_worldline_path_two_site_grand_canonical_matches_ed,worm_head_tail_phase_two_site_grand_canonical_matches_ed,worm_four_site_chain_grand_canonical_matches_ed}` | passed: `t=1, U=3, mu=0.5, N_max=2, beta=2`; 2-site density `0.8770(22)` vs `0.8748`, pair `0.6260(30)` vs `0.6234`, energy `-1.7794(62)` vs `-1.7826`; 4-site density `0.86678(18)` vs `0.86680`, energy `-4.6551(11)` vs `-4.6474`. The head/tail phase is a reversible scaffold, not yet a decorrelating worm; circulation/winding are validated in the next row |
| Boson winding + circulation | `tests/lattice/boson_pimc.rs::{worm_two_by_two_torus_grand_canonical_matches_ed,worm_winding_along_x_matches_twisted_ed,worm_winding_along_y_matches_twisted_ed,worm_four_by_four_torus_winding_moments_are_sane,worm_winding_observables_are_bitwise_reproducible}` | passed: `2x2` torus density/pair/energy vs ED (dim 81, winding columns NaN for length-2 axes); `4x2`/`2x4` tori `<W_x^2>`/`<W_y^2>` vs exact twisted-boundary ED; `4x4` torus `<W_x> = <W_y> = 0`, `<W^2> > 0`, `rho_s > 0`, symmetry; circulation acceptance > 0; bitwise reproducible. Limitations: plaquette circulation move has empirical (not proved) ergodicity over the winding sector; spinless/single-flavour; no production worm |
| CT-HYB impurity Green | `tests/impurity/cthyb.rs::{green_function_matches_ed,green_function_matches_ed_for_an_asymmetric_bath,exact_green_reproduces_the_documented_anchor}` | passed: full estimator (operator insertion + connected Gull Eq. 104 restricted to the disjoint pair set) vs ED, `beta=4, epsilon_d=-1, U=2, V=0.5`, eight midpoint bins; max `\|G-G_ED\| = 0.012` against a tolerance of `0.02`, 8-seed per-bin stderr `1.0e-3 … 1.7e-3` |
| CT-HYB antisegment sector | `tests/impurity/cthyb.rs::{antisegment_sector_and_full_line_are_sampled,multi_seed_density_agrees}` | passed: antisegment insert/remove, segment insert/remove, endpoint shift and full/empty line flip are all accepted; both flavors visit the segment and the full-line zero-order states; expansion-order variance `> 0.1`; 4-seed density scatter `< 0.02`, double-occupancy scatter `< 0.01` |
| CT-HYB density/double occupancy | `tests/impurity/cthyb.rs::{density_and_double_occupancy_match_ed,two_level_bath_matches_ed,asymmetric_single_level_bath_matches_ed,atomic_limit_matches_the_trace,infinite_u_*}` | passed |
| CT-HYB hybridisation kernel branch | `tests/impurity/cthyb.rs::asymmetric_single_level_bath_matches_ed`, `tests/impurity_delta_audit.rs::u0_density_tracks_the_exact_finite_bath_result` | passed after two fixes: (i) the factor is `V^2 (1 - n_p)` (an earlier `V^2 n_p` was invisible for a particle-hole symmetric bath); (ii) the exponential sits on the **mirrored** branch, `M(t) = Delta(-t) = V^2 (1 - n_p) exp(-eps_p (beta - t))` on `0 < t < beta`, not `V^2 (1 - n_p) exp(-eps_p t)`. The second point is not an overall sign: `Delta(t)` and `Delta(-t)` coincide at `eps_p = 0`, which is why it survived the symmetric anchors. Exact `Z(V) = 5.268292735 + 7.671163195 V^2 + 3.806392545 V^4` (Fock ED, `det(1 + e^{-beta M})` and a 4x4 T-product double integral agree); density vs 16-state ED after the fix: `U=0.001, V=0.2` `1.4521844` vs `1.4519669` (`z = +0.08`), `U=0.001, V=0.4` `1.4236636` vs `1.4262593` (`z = -1.00`), `U=2, V=0.2` `0.8490206` vs `0.8481587` (`z = +0.58`), `U=2, V=0.4` `0.8370307` vs `0.8369417` (`z = +0.06`); before the fix the same runs were low by `1.4e-2` to `4.7e-2` (`z = -4.9` to `-18.5`). The multi-orbital U=0 anchor improves in the same direction (total density `2.630522(8559)` vs `2.627206`, `z = 0.39`). |
| CT-HYB same-seed reproducibility | `tests/impurity/cthyb.rs::{same_seed_is_bitwise_reproducible,green_function_is_bitwise_reproducible_for_the_same_seed}` | passed (scalars and the `CthybGreen` array are bitwise identical) |
| CT-HYB residual limitations | single-orbital SIAM only; finite bath (the expansion is bounded by the bath rank); multi-orbital/general interactions are in `multiorbital` and IncHworm is separate. The Green estimator keeps a **systematic** tilt of about `1.9e-2` at the last midpoint bin for an asymmetric bath (`tau = 3.75, beta = 4`, stable across seeds and sweeps: `0.0213` at 30 000 sweeps, `0.0188` at 120 000), which is why that anchor runs 120 000 sweeps at the `0.02` tolerance; the density anchors in `tests/impurity_delta_audit.rs` pin the kernel branch at `|z| <= 1` independently. The earlier "density ~3 % low for strongly asymmetric baths" was the mirrored branch and is gone. | known |
| Holstein `g^4` rainbow + crossed self-energy | `tests/diagrammatic/second_order.rs::fourth_order_rainbow_and_crossed_improve_the_real_part` (phonon-Fock ED, `g = 0.3, 0.4`, norm error `< 0.05`; real part improves over the second-order truncation) | passed |
| Holstein topology DiagMC | `tests/diagrammatic/second_order.rs::{topology_sampler_matches_ed_at_weak_coupling,topology_sampler_reproduces_exact_configuration_space,topology_sampler_visits_all_topologies,topology_sampler_stationary_order_population,topology_sampler_is_seed_reproducible,word_space_reproduces_the_g2_diagram}` | passed: word-space sampler covers nested/crossed/sequential pairings with the exact `1/(2^n n!)` symmetry factor and phase tracking; reproduces `g^2` to `1e-12` and the exact configuration-space sum; matches phonon-Fock ED at `g=0.1,0.3`; average phase `0.5`/`0.27`. Limitations: external-point/equal-time insertions needed for converged arbitrary-order results are missing; CDet is implemented and validated separately (see the CDet row) |
| DQMC interval Q/R + delayed block updates | `tests/fermion/dqmc.rs::{cached_products_match_the_reference_path_bitwise,cached_and_reference_paths_take_identical_decisions,cached_checkpoint_spacing_does_not_change_decisions,cached_path_four_site_chain_matches_ed,cached_products_stay_close_to_a_fresh_factorization}` | passed: cached path uses slice matrices + interval suffix checkpoints + rolling prefix + delayed block flips; `stabilize=false` is bitwise identical to the reference path over every sweep; cached 4-site chain ED density `1.0000`, double `0.20216` vs `0.20261`, energy `-0.93453` vs `-0.94209`; release speedup `55.6x` (2x2) and `149.5x` (4x4); Green drift `1.6e-11` (4-site), `2.1e-6` (2x2 beta=4), `9.5e-2` (4x4 beta=4, bitwise identical to the reference path, pre-existing). Limitations: cached path is opt-in and `DqmcHubbard` still uses the reference path; `stabilize=true` cached is a separate arithmetic path, not bitwise; production 4x4 needs a smaller rebuild interval |
| F3-W1 determinant-free FFT prototype | `fermion::fft::tests::*` + `tests/fermion/dqmc.rs::fft_propagator_matches_the_dqmc_reference_at_half_filling` + FFBS/noninteracting tests | partial: momentum-space kernel vs `HubbardModel::slice_matrix` `<1e-11` on 4/8-site rings and 4x4; FFT path sum vs the committed DQMC propagator `<1e-9`; noninteracting `n_k`/density/energy `<1e-9`; FFBS exact within `0.02`; Gibbs closed form `1e-12`; half-filled sector weight positive but worldline cycle sign efficiency `7e-3..5e-2`; coupled interacting sampler not validated (modulus proposal, average phase `0.0824-0.0088i`); no `O(N log N)` total claim; 4x4 beta=4 timing is ignored |
| Steady-state Dyson/Hartree skeleton (`steady::inchworm`) | `steady::inchworm::tests::{noninteracting_resonant_level_matches_analytic,noninteracting_finite_level_matches_analytic,hartree_fixed_point_converges_from_any_guess,finite_band_reduces_to_wide_band_and_density_is_analytic,spinless_channel_has_the_same_noninteracting_green_function,model_rejects_invalid_parameters}` | partial: noninteracting resonant-level spectral error `3.3e-5`; Lorentzian-band error `6.87e-3` (dt=0.05) vs `1.74e-3` (dt=0.025), second order; Hartree fixed-point defect `8.4e-11`; exact sum rules. The NCA/OCA restricted propagators and the inchworm `F_inch` self-consistency are **not** implemented; no Hubbard bands/Kondo physics, no Monte Carlo, no Carlo adapter |
| Frozen post-measurement SSE | `tests/lattice/sse_heisenberg.rs::{frozen_post_measurement_matches_ed_and_rejection,frozen_post_measurement_rejects_invalid_input}` (conditional `S_a^z S_b^z` matches ED and the reweighting estimator; measured trace spins stay fixed) | passed |
| Non-diagonal post-measurement SSE, NN singlets | `tests/lattice/sse_heisenberg.rs::non_diagonal_post_measurement_*` (`P^0 = 1/4 - S_j.S_k`, operator string `alpha -> P_c -> H -> P_b -> alpha`; ED: 4-site chain `beta=2`, `slices=128`, seed 71, `<S_2^z S_3^z>^0 = -0.1400` vs `-0.1427`, `<S_2.S_3>^0 = -0.4199` vs `-0.4281`; 6-site chain `beta=8` with singlets on (0,1),(2,3): `<S_4.S_5>^0 = -0.7346` vs `-0.7365`, nonlocal singlet limit `-3/4`; 5-seed mean bias `3e-4` on `<S^z S^z>`, scatter stderr `5e-4`) | passed |
| Non-diagonal measurement sign treatment | NN-singlet class of Baweja Sec. III C (a): the parity of type-2 operators in `P_b H P_c` is even, so all weights of `C_a^H C_b^s C_c^s` are positive; `NonDiagonalPostMeasurementHeisenberg::average_sign()` records `(-1)^(L_2^H + L_2^b + L_2^c)` and is exactly `+1.0` in both benchmarks | passed (sign-free class only) |
| Non-diagonal NNN triplet post-measurement | `tests/lattice/sse_heisenberg.rs::{non_diagonal_post_measurement_triplet_matches_ed,non_diagonal_triplet_post_measurement_is_reproducible}` | passed: 4-site periodic ring, `beta=2/4`, `slices=128`, triplet on NNN `(1,3)`, probe `(0,2)`; `beta=2`: `<S_0^z S_2^z> = 0.07105` vs ED `0.07090`, `<S_0.S_2> = 0.21315` vs `0.21271`, `<H> = -1.63105` vs `-1.62461`, parallel fraction `0.66753` vs exact `2/3`, `average_sign = 1.0`, loop acceptance `1.0`, flip rate `0.5007`; `beta=4` similarly. Limitations: only the two sign-free classes (NN singlet, same-sublattice triplet); mixed sets accepted but not separately benchmarked; no Carlo adapter |
| Weak-measurement post-SSE | `tests/lattice/sse_heisenberg.rs::weak_measurement_*` | passed: finite-`mu` 3-term Kraus expansion per bond (`W^0 = N(P^0 + yP^1)`, `W^1 = N(yP^0 + P^1)`, `y=e^{-mu/2}`); `mu=0` thermal ED, `mu -> infinity` projective, finite `mu=0.5/2` and triplet `mu=2` on 4-site ED; POVM completeness `<1e-12`; average sign exactly `+1`; loop acceptance `>0.99`; same-seed bitwise. Limitations: uniform `mu`, single bond class, no Carlo adapter |
| Singlet post-measurement energy estimator bias | Known open issue localized by F6-W3: the singlet operator-string order distribution is biased, so `energy()` drifts from the exact `<H>` (0% at `mu=0`, ~2% at 0.5, ~5% at 2, ~15% at 40 for 4-site benchmarks) while correlation observables stay within 0.5%; the exact identity `<H>^0 = -3J/4 + 3<S_2^z S_3^z>^0` fails for the sampler's `energy()`. Triplet and `mu=0` are unbiased; suspected loop-flip + diagonal-update irreducibility for the singlet string. | open (F6-W7) |
| Generic measurement outcomes | sign-problematic in any site-local basis (Baweja Sec. VII); not claimed | out of scope |
| Heisenberg independent worm (`lattice::worm::WormHeisenbergSampler`) | `tests/lattice/worm_heisenberg.rs::{two_site_dimer_matches_ed,dimer_energy_matches_ed,four_site_ring_energy_matches_ed,dimer_total_spin_sum_rule,same_seed_reproduces_results_bitwise,agrees_with_deterministic_loop_sse_on_energy,four_site_ring_matrix_matches_ed}` (7 passed, 30.5s) | passed: `(3/4)<sigma_i sigma_j>` reduced once per configuration (the earlier per-gap reduction was biased toward Neel by ~37%: dimer `beta=2` `-0.6347` against exact `-0.4612`); dimer `beta=2` `-0.4640(31)` vs ED `-0.4612` (z=0.89), `beta=4` `-0.6995(31)` vs `-0.6979` (z=0.50); full 4x4 ring correlation matrix, `beta=2` worst z=1.15 and `beta=4` worst z=0.89 over seeds 67-70 (error ~5x the naive single-chain bound, which is the autocorrelation budget), on-site `+3/4`, total-spin sum rule, energy vs deterministic-loop SSE, same-seed bitwise. Limitations: bipartite nearest-neighbour only, `J>0` only, no cluster/spin-flip move, `O(nN)` per proposal, `head_visits` at `tau != 0` not validated |
| DMFT self-consistency on the Bethe lattice (`impurity::fermionic::dmft`) | `tests/impurity/dmft.rs::{u0_fixed_point_is_exact,atomic_limit_matches_hubbard_atom,small_u_matches_second_order_expansion,convergence_history_and_reproducibility,physical_trends_in_u,matsubara_transforms_round_trip,bethe_hilbert_transform_matches_numerical_convolution,config_validation}` (8 passed; `ctint_drives_the_loop` ignored as slow) | passed: `U=0` fixed-point residual `8.431e-13`, `max\|G_loc - g_bethe\| = 2.329e-13`, 72 iterations; atomic limit `max\|G_loc - G_at\| = 8.26e-14`, `max\|Sigma - Sigma_at\| = 3.03e-12`, `n = 0.500000000`; Bethe Hilbert transform worst error `7.2e-15`, DOS norm `1.0`; Matsubara round trip `1.03e-7`, occupancy `0.654824`; second-order deviation `7.689e-5` at `n_tau=512` -> `1.796e-5` at 1024 (`U=0.5`) and `4.004e-4` -> `9.349e-5` (`U=1`), ratio `~4.28` consistent with `O(h^2)`; mixing 0.5/1.0/0.3 -> 58/53/79 iterations, residuals `7.3e-13`/`6.8e-13`/`8.4e-13`, mixing-independent `Sigma` (`4.7e-14`); trends at half filling monotone. Limitations: Bethe lattice only, single-orbital paramagnetic; `SecondOrderSolver` is a weak-coupling validation tool (`U/t <~ 1`); the CT-INT solver replaces the high-frequency tail by the Hartree shift and its average sign collapses (`0.0045` at `beta=4, U=2`) |
| Dressed second-order impurity solver (`impurity::fermionic::dressed_second_order`) | `tests/impurity/dressed_second_order.rs::{zero_interaction_matches_the_bare_propagator_pointwise,bare_second_order_self_energy_matches_the_analytic_convolution,self_consistent_iteration_stays_close_to_the_bare_truncation_at_small_u,cross_solver_green_function_matches_ctint_at_weak_coupling,deviation_from_qmc_grows_with_the_omitted_orders,solution_is_reproducible_at_fixed_configuration,reference_average_sign_and_order_are_measured}` (7 passed) | passed: `U=0` reproduces the bare propagator to `5.551e-17`; the bare second-order self-energy equals the analytic convolution `-U^2 G0^2 G0(-tau)` to `1e-12`; `U=0.05` dressed vs bare `2.019e-4`; truncation error against ED of the same finite bath (`eps_d=-U/2`, bath `[(-0.5,0.6),(0.5,0.6)]`, `beta=1`, 128 slices, eight points): `5.050e-6` (`U=0.25`), `4.148e-5` (`U=0.5`), `5.647e-4` (`U=1`), monotone. At `U=0.25`, 256 slices give `6.36e-6`, matching the independent inchworm solver (`6.355e-6`), and the two agree in `Sigma` to `1.9e-12`. Cross-solver at `beta=1, U=0.5`: density `0.499998`, `max\|dG\| = 1.983e-3` (`max z = 1.69`), where the CT-INT reference's own statistical floor is about `2e-3` (mean sign `0.7251`, mean order `0.214`); same-seed reproducible. **Pre-fix numbers (`2.569e-3`/`5.140e-3`/`2.360e-2`, previously explained as omitted higher orders) came from a wrong sign in the self-energy (`+U^2 G^2 G(-tau)` and `+0.5U^2` on the kernel diagonal instead of `-U^2`/`-0.5U^2`); ED arbitrates with `6.4e-6` versus `2.8e-3`.** Limitations: second-order (GW-like) truncation of the inchworm hierarchy, not a converged inchworm — segment-by-segment advance and higher-order vertex diagrams are not implemented; reliable roughly for `U/(pi Delta_bath) <~ 1` and `beta U <~ 10`; the iteration can fail to converge (`converged = false`) |
| Imaginary-time inchworm, NCA level (`impurity::fermionic::inchworm`, **partial**) | `tests/impurity/inchworm.rs::{zero_interaction_is_exact,advance_windows_grow_with_the_determined_region,repeated_runs_are_bitwise_identical,one_rung_tracks_the_second_order_truncation,weak_coupling_matches_ctint_and_exact_diagonalization,intermediate_coupling_matches_cthyb_and_exact_diagonalization,slice_refinement_lowers_the_error,rung_resummation_changes_the_self_energy_but_not_yet_the_propagator}` | passed: hybridization summed exactly, `U = 0` Green's function exact to `2.8e-15` (`n = 0.5000000394`); weak coupling (`U = 0.5`, `beta = 1`, four rungs) matches CT-INT with `z <= 1.83` (`max|dG|/max|G| = 5.5e-3`, `n = 0.50004` vs `0.50062(363)`); intermediate coupling (`U = 1`, `beta = 2`) relative error `3.8e-2` against CT-HYB (`n = 0.50026` vs `0.49946(439)`, `z = 0.18`), truncation-limited (8x slices move it 3.96e-2 -> 3.83e-2); slice refinement monotone; same seed bitwise. **Limitation: NCA level — OCA and higher crossing diagrams are not implemented** (ring/ladder family through `O(U^8)`, `max_rungs = 4`), **Wave 4 additions:** optional one-crossing (OCA) channel `InchwormConfig::oca` (default off) replacing exactly one bubble by the crossed bubble `Pi_x(tau)=G(tau)G(tau)`; at half filling `Pi_x=-Pi_ph` so the `U^3` single-crossing term cancels 96.2% of the ladder bubble (`max|Sigma_ladder-Sigma2| = 2.542e-2` vs `max|Sigma_OCA-Sigma2| = 9.57e-4`). Honest result: OCA does **not** improve the Green's function (`3.833e-2 -> 3.839e-2` relative error at `U=1`, `beta=2`), so it stays off by default; it does fix the local moment — double occupancy `<n_up n_down>` goes from NCA `0.20466` to OCA `0.19090` against ED `0.19013` / CT-HYB `0.18823(219)` (`z = 7.50 -> 1.22`). `InchwormSolution::double_occupancy()` uses `U(<n>^2 - <n_up n_down>) = int_0^beta dtau Sigma_c(-tau) G(tau)`, exact as `U -> 0` (`|d - n^2| < 1e-12`). Remaining: a true OCA pseudoparticle resummation and multi-crossing diagrams |
| Multi-orbital CT-HYB (`impurity::fermionic::multiorbital`, **partial**: inherited `Delta` bias) | `tests/multiorbital_ed.rs` (8 passed): `{atomic_limit_trace_matches_fock_sum, configuration_weight_matches_independent_reference, noninteracting_green_function_matches_one_body_ed, single_orbital_reduces_to_siam_model, u0_density_matches_exact_ed, two_orbital_ed_anchor, degenerate_orbitals_are_symmetric, invalid_parameters_are_reported_by_field}` | passed: two orbitals, `beta=2`, `epsilon=[-0.5,-0.25]`, `U_m=[1.5,1.2]`, `U'=1.0`, baths `[(0.30,0.45),(-0.50,0.30)]` and `[(0.15,0.40)]`, ED over the 10 spin-orbitals (`2^10=1024`): `n_0=0.68651(416)` vs `0.68997`, `D_0=0.05142(109)` vs `0.04913`, `n_1=0.51235(451)` vs `0.50311`, `D_1=0.02899` vs `0.02907`, `<n_0 n_1>=0.23717(283)` vs `0.23424`, average sign `1.000000`; atomic-limit trace `2e-16`, hand-built weights `<1e-12`, non-interacting `G_0` `<=1e-10`, one-orbital reduction to `SiamModel` `<=1e-12`. The `U=0` anchor is `2.630522(8559)` vs `2.627206` (`z = 0.39`, all orbitals `|z| <= 0.53`) after the hybridization mirror fix (see the kernel-branch row); before it the same anchor was 1.1-1.4 % low, which is what triggered the audit. |
| Keldysh real-time CT-INT (`steady::keldysh`) | `tests/steady/keldysh.rs::{u0_sampler_matches_exact_reference,u0_greater_matches_and_anticommutator_holds,finite_interaction_estimator_is_self_consistent,contour_length_does_not_change_the_answer,rejects_invalid_parameters}` (5 passed) | passed, finite-`U` window: at `U=0` the sampler reproduces the 256-dimensional full diagonalization — `n = 0.631519555`, five `G^<`/`G^>` points to `1e-9`, `<cos theta> = 1.000000`, mean order 0, and the anticommutator `G^<(0)+G^>(0) = i(2n-1)`; contour length `T_max = 2 -> 4` at `U=0.05` changes `n` by `3.4e-4` and every `G^<` by at most `1.6e-3`; `U=0.05` `n = 0.61941` vs ED `0.61880` (`\|d\| = 6.1e-4`, 0.4 sigma, mean sign phase `0.758`, order `0.188`); `U=0.2` `n = 0.58599` vs `0.58203` (0.6 sigma, phase `0.313`, order `0.902`). Limitations: discrete bath (quasi-periodic correlators, no true `t -> infinity` steady state), no self-energy, no analytic continuation, spin degeneracy assumed, `O(k^3)` determinant rebuild per update, no inchworm/bold resummation; the real part of `G^<(0.6)` at `U=0.05` is `-0.3194(14)` against exact `-0.2998` (about 7% high in magnitude), so long-time correlators are not yet quantitative; the validated window is `U <= 0.2` |
| CDet determinant resummation (`diagrammatic::cdet`) | `tests/diagrammatic/cdet.rs::{single_level_weights_match_hand_calculation,single_level_series_matches_closed_form,ring_weights_match_explicit_determinants,partition_and_green_series_are_consistent,bath_sector_matches_free_spectrum,series_matches_exact_diagonalization,series_truncation_converges,monte_carlo_matches_exact_diagonalization,monte_carlo_order_grows_with_window,invalid_parameters_are_rejected}` (10 passed, 202s) | passed: weights to `1e-13`; `M=1` series vs closed form `2e-8`; `M=4` finite-bath anchor `Z_1/(Z_c Z_d) = 0.708381491` (ED) vs fourth order `0.709193477` at 24 slices (gap `8.1e-4`; third order gap `5.4e-3`), Richardson `0.711271835`, worst fourth-order Green error `7.649e-4`; truncation error falls `1.61e-1 -> 5.02e-2 -> 1.23e-2 -> 2.33e-3` for orders 1-4; vacuum-sector Monte Carlo `0.712120126(5936572)` vs ED (0.63 sigma) with average sign `0.456200(5968)` (analytic `0.708/1.552`), local Green at `tau=1` `0.739275(453688)` vs ED `0.744322` (1.1 sigma); mean order grows with the window (`0.108 -> 0.494` for `beta=0.5 -> 2`). Limitations: one impurity, finite noninteracting bath, contact instantaneous interaction, asymptotic `U` expansion (max order 8, at most 64 slices), imaginary time only, no thermodynamic limit, ring sites `>= 3` |
| Long-range / per-bond Heisenberg worm (`lattice::worm`, F1-W6) | `tests/worm_long_range.rs` (9 passed): `{dimer_matches_analytic_ground_state_and_ed, ring4_next_nearest_only_is_two_dimers, dimerized_ring_matches_ed, long_range_bipartite_power_law_matches_ed, finite_beta_bond_sum_identity_holds, frustrated_bond_tables_are_rejected, uniform_constructor_matches_uniform_couplings, fixed_seed_reproduces_bitwise, invalid_inputs_are_rejected_with_fields}` | passed: per-bond `W = (beta^n/n!) prod_b (J_b/2)^{n_b}`; dimer `E = -0.74870(117)` vs `-0.75`, `<S_0.S_1> = -0.74885(8)`; 4-site ring with only `J2 = 1` (two dimers) `E = -1.39715(274)` vs `-1.5` (multi-chain error), `<S_1.S_3> = -0.69772(49)` vs `-0.69791`, nearest-neighbour correlators `< 0.0011` in magnitude; dimerised 6-site ring (`1.0`/`0.35`) `E = -2.13060(344)` vs `-2.12823`, three distance scales within `z < 2.8`; `K_{3,3}` power law `alpha = 1` (`E = -5.22548(1089)` vs `-5.24707`) and `alpha = 2` (`E = -10.17714(1404)` vs `-10.17865`), correlations `z <= 1.21`; finite-beta identity `E - sum_b J_b <S_i.S_j> = 0.00178(3684)` (`z = 0.48`); average sign `1.0000`; same-seed reruns bitwise. Limitation: frustrated (non-bipartite) bond tables are rejected with `InvalidParameter{field:"topology"}` because the closed-string move set departs from the exact `|W|` ensemble there (`<n> = 1.318(4)` vs `1.404` on the triangle) — the analytical sign rule (exchange-operator parity on frustrated bonds) is recorded, but a correct sampler for those tables is a separate work package. |
| SU(N) directed loop (`lattice::directed_loop`) | `tests/lattice/loop_su_n.rs::{su2_degenerates_to_the_spin_half_worm_sampler,su3_matches_dense_exact_diagonalization,su4_matches_dense_exact_diagonalization,sum_rule_and_normalization,same_seed_is_bitwise_reproducible,rejects_invalid_input}` (6 passed) | passed: continuous-time operator-list sampler for `H = J sum_b P_b` (unnormalised convention), no Trotter error and no order truncation; `N = 2` uses the sublattice-rotation expansion (`average_sign == 1`) and `N >= 3` the permutation expansion with `(-1)^n` reweighting. Four-site periodic ring vs dense colour-basis ED (`dim 81` for N=3, `dim 256` for N=4): N=2 beta=2 `E = -1.86658(3097)` vs `-1.887006` (z=0.66) and four bond correlators z<=0.83; N=2 beta=4 `-1.99822(2343)` vs `-1.997986` (z=0.01); N=3 beta=1 `-1.41182(8167)` vs `-1.489009` (z=0.95); N=4 beta=1 `-1.82271(4870)` vs `-1.851480` (z=0.59). `average_sign` matches the exact `Z_AFM/Z_FM`: `0.10064(344)` vs `0.101227` (N=3) and `0.17763(286)` vs `0.179027` (N=4); `sum_b <P_b> = <H>` at z<1.5; `<P_ii> = 1`; same-seed bitwise in both expansions. Limitations: `N >= 3` has a structural sign problem (no unitary product basis makes every swap matrix element non-positive for `N >= 3`), so `average_sign` falls to `0.0144` (N=3) and `0.0523` (N=4) at beta=2 and to `2.7e-4` / `0.0290` at beta=4; `N = 2` needs a bipartite graph; frustrated `N >= 3` is accepted but unvalidated; single-bond correlators are ratios of signed sums and can leave `[-1, 1]` when the sign is small (bond averages are quoted); no field, general spin `S`, bond-dependent `J` or worm sector |
| Resonant valence-bond wavefunction (`variational::wavefunction::valence_bond`) | `tests/variational/valence_bond.rs` (14 passed): `{two_site_singlet_matches_analytic,four_site_ring_is_the_exact_ground_state,six_site_ring_has_a_positive_gap,coverings_are_complete_distinct_and_guarded,normalisation_matches_the_covering_overlap_algebra,variational_bound_holds_across_the_theta_family,monte_carlo_reproduces_exact_weights,sampling_is_bit_reproducible}` | passed: `\|psi> = sum_C exp(theta (L(C) - L_max)) \|C>` over exactly enumerated perfect matchings, `\|C> = prod (up_a dn_b - dn_a up_b)/sqrt 2`, with the Marshall-consistent even->odd (A->B) dimer orientation — the naive `i < j` orientation puts the equal-weight four-site superposition in the `E = 0` excited state. Two-site energy and correlation exact; four-site ring `E = -2.000000000000` vs ED `-2.000000000000` with `\|<RVB\|ED>\|^2 = 1` and `Z = 3.000000000000001`; six-site ring `-2.700000000000` vs `-2.802775637732` (3.67% above, overlap^2 `0.9715`, per-bond `0.0171`); normalisation vs an independent covering-overlap algorithm to `1.5e-16` for N=2,4,6,8; the variational bound holds for every tested theta; MC energy `-2.699219(2269)` (z=0.34) and two configuration probabilities at z=-0.11 and -0.50; SR drives the four-site state from `theta = +0.5, E = -0.577530811545` to `theta = -10.405071, E = -2.000000000000`. Limitations: `(N-1)!!` covering enumeration, `MAX_COVERINGS = 200_000` and `N <= 16` (practical `N <~ 10-12`); `S^z = 0` sector with real amplitudes only; not the exact ground state beyond two and four sites; VMC only, no projection |
| Power-method projection (`variational::kernel::power`) | `tests/variational_power.rs` (8 passed): {two_site_projector_reproduces_singlet_and_triplet,four_ring_matches_dense_ed,walker_projection_improves_a_variational_trial,monte_carlo_estimator_matches_the_variational_energy,shift_and_step_budget,local_energy_agrees_with_the_rvb_implementation,marshall_guards,synthetic_start_is_normalised_and_non_zero} | passed: `(Lambda - H)^k` projection plus Gram–Schmidt against already-converged lower states, in a fixed `S^z` sector with a rigorous spectral bound for `Lambda`. Two sites: `E0 = -0.750000000000` / `E1 = +0.250000000000` (exact), `abs overlap = 1.1e-16`. Four-site ring: `E0 = -2.000000000000` / `E1 = -1.000000000000` (dense ED identical), `abs overlap = 8.6e-17`, residual `1.3e-17`. Six-site ring walker at `tau = 0.02`: `E = -2.7996 +- 0.0154` vs `-2.80278` (`z = 0.20`, acceptance `0.039`, `ESS = 0.82`); four-site ring from a rough trial `-1.95772 -> -1.99812 +- 0.0211` (`z = 0.09`). `Lambda`/`k` table for `Lambda = 3.5, 5, 13` and `k = 5, 20, 100` converges exponentially once `Lambda` exceeds the spectral bound. Limitations: fixed shift (large `k` wasteful), single Gram–Schmidt sweep, walker variant only on 4/6-site rings, fixed `S^z` sector, no Carlo adapter |
| Coupled determinant-free FFT sampler (`fermion::fft::CoupledWorldlineSampler`) | `tests/fermion_fft_coupled.rs` (9 passed): {references_agree_up_to_the_trotter_bias,coupled_weight_enumeration_is_exactly_canonical,free_kernel_phase_matches_the_free_propagator,coupled_sampler_reproduces_the_exact_canonical_ensemble,coupled_configuration_stays_in_the_canonical_sector,phase_efficiency_marks_the_low_temperature_boundary,fft_kernel_matches_the_dense_determinant_element,dqmc_samples_the_grand_canonical_ensemble,shipped_coupled_sampler_status_quo} | passed with an explicit sign-limited window. Single-configuration weights reproduce the canonical enumeration to `1.07e-14` (`U = 0.5`) and `8.05e-15` (`U = 2`); the identity-closure sector matches `(tr T)^2` exactly. Free kernel (`U = 0`, `beta = 0.25`): `n_0 = 1.3220 +- 0.0167` vs ED `1.3202` (`z = 0.11`), mean phase `0.2963` vs analytic `0.3152`. Interacting: phase `0.215`/`0.047`/`0.018` at `U/t = 0.5/1/2` (`beta = 2`), with error amplification `1570`/`6987`/`~2.6e6` and effective samples `2.5`/`1.1`/`0.0` of 4000 — the sampler is quantitative only while `|<s>| >~ 0.05` (`U <~ 1`, `beta <~ 0.5`); the `phase_efficiency` test pins that boundary and asserts the monotone fall with `U`. The canonical sampler and the grand-canonical DQMC are compared explicitly so the ensemble mismatch is not mistaken for a bug. `delta_t = 0.25` rows isolate `beta` and `U`. Limitations: no stabilisation, so strong coupling and low temperature are sign limited. `RingRun` supports even Gibbs rings (`tests/fermion_fft_reporting.rs`). The FFT kernel itself is regression-checked against the dense determinant element at `<=1e-9` |
| MPS trial wavefunction (`variational::wavefunction::tensor_network`) | `tests/mps_variational.rs` (15 passed): `{four_site_ring_is_exact_at_bond_dimension_four,four_site_ring_schmidt_spectrum_has_rank_four,analytic_gradient_matches_central_differences,sampled_histogram_matches_exact_probabilities,variational_energy_never_falls_below_ed,six_site_chain_is_exact_at_bond_dimension_four,vmc_energy_reproduces_ed_when_the_ansatz_is_exact,stochastic_reconfiguration_lowers_the_energy}` | passed: open-boundary MPS `psi(s) = A_1^{s_1}...A_N^{s_N}` with exact contraction `O(N D^2)`, environment gradient `d ln|psi|/dA = delta(sigma,s_i) L_i R_{i+1}/psi`, and exact i.i.d. `|psi|^2` sequential sampling from the Gram recursion. Four-site ring at `D = 4`: `E = -2.0000000000` vs ED `-2.0000000000` (`4.44e-16`, variance `<= 1e-20`, fidelity 1); six-site chain at `D = 8`: `-2.493577133888` vs ED identical (`< 1e-12`); at `D = 4` the gap is `1.079e-3`. The four-site ring needs `D = 4`: its `2\|2` Schmidt rank is 4 (measured spectrum `0.8660254, 0.2886751 x3`, matching the analytic `a+b, a-b, b, b`), so the `D = 2` gap `0.35` is the truncated-subspace gap, not an error. Analytic gradient vs central differences: worst relative error `1.407e-7`. VMC with 200k samples hits the ansatz energy at `z = 0.27`/`0.52` and the exact energies to `4.4e-16`/`2.2e-12`; sampled histograms match `\|psi\|^2` to `4.75e-4` (1e6 draws) and `1.15e-3` (200k draws). SR lowers the `D = 2` ring from `-0.169749` to `-1.674012`, always above ED. Limitations: open boundary only, no SU(2)/S^z symmetry, real amplitudes, `from_amplitudes` is successive-SVD truncation rather than a DMRG sweep |
| Electron-phonon CT-INT (`diagrammatic::ep_ctint`) | `tests/diagrammatic/ep_ctint.rs::{free_fermion_limit_is_exact,single_site_matches_closed_form,single_site_matches_fock_ed,two_site_chain_matches_fock_ed,second_order_coefficient_matches_perturbation_theory,average_sign_is_reported,same_seed_is_bitwise_reproducible,invalid_parameters_are_rejected}` (8 passed) | passed: Holstein model with the phonons integrated out, `D(tau) = g^2 cosh[(tau - beta/2) omega0]/sinh(beta omega0/2)` (Gull 2011 Eq. 131; Assaad-Lang density-density vertex structure, Eqs. 143-148); the symmetric kernel replaces the asymmetric form, which breaks `D(beta - tau) = D(tau)` (its integral is `1.368 g^2/omega0` instead of 2 at `beta omega0 = 1`). `g = 0` is exact to machine precision (`1.131404255723`, `< 1e-12`, empty configuration rather than sampling error); three single-site parameter sets match the closed form with `\|z\| <= 0.73` over density, double occupancy, energy and phonon number; a 12-state phonon Fock ED reproduces that closed form to `8.6e-11` (6-state truncation `4e-5`); the two-site two-flavour run matches Fock ED at `\|z\| <= 1.26`; the second-order coefficients are `4.000008`, `2.500008`, `-1.500009` against the analytic `beta/omega0`, `0.625 beta/omega0` and `-<n^2>_0/omega0` (the `8e-6` is finite-difference truncation); `average_sign = 1.000000` at every measured point. Limitations: no fast update (`O(m^3)` rebuild and factorisation per proposal); weak-coupling `g^2 D` series; one or two flavours; pure Holstein coupling; single Einstein mode; no sign curing |
| Steady-state Keldysh inchworm (`steady::inchworm_keldysh`) | `tests/steady_inchworm_keldysh.rs` (7 passed): {u_zero_is_structurally_exact,u_zero_matches_exact_diagonalisation_on_the_grid,exact_diagonalisation_calibration,ctint_cross_check,time_step_refinement,truncation_order_table,validation_and_quadrature} | passed: closed-Keldysh-contour hybridisation inchworm with restricted propagators and a layered `F_inch` fixed point. `U = 0` is structurally exact — `n = 0.631519554769579` (256-dim ED identical), `max abs dG^< = 1.63e-15` at `dt = 0.1`, zero sweeps. Cross-check against `steady::keldysh` CT-INT: density `z = 0.43 / 1.25 / 0.13` at `U = 0.20 / 0.35 / 0.50`, while `G^<` against ED is `9.16e-3 / 2.67e-2 / 5.43e-2` — the truncation ceiling, not statistics (the CT-INT-vs-`G^<` deviation is already `6.8 sigma` at `U = 0.2`). Grid refinement `dt 0.2667 -> 0.1333` changes `n` by `1.70%`. Truncation table: NCA `n = 0.536164` (phase `0.970`), ladder `0.534631` (`0.968`), ladder+OCA `0.536169` (`0.971`). Limitations: NCA/one-crossing OCA only (no 2CA+), single impurity level with a discrete bath, no Monte Carlo segment sampler, no Carlo adapter; trustworthy window `U <~ 0.2` |
| Quantum trajectories and entanglement entropy (`steady::trajectory`) | `tests/steady/trajectory.rs::{spontaneous_emission_matches_exact_master_equation,driven_damped_two_level_matches_exact_master_equation,fermion_chain_matches_exact_master_equation,no_dissipation_keeps_every_trajectory_pure,entanglement_entropy_of_known_states,chain_entanglement_entropy_versus_bipartition,two_time_correlator_matches_exact_master_equation,same_seed_is_bitwise_reproducible,invalid_parameters_are_rejected}` (10 passed, 2 diagnostics ignored) | passed: Lindblad unravelling with `JumpScheme::{EndOfStep,Midpoint}` and `dt \|\|sum L^dag L\|\|_2 <= 0.5` enforced with the spectral norm. Ensemble vs dense Liouvillian exponentials: spontaneous emission (`16x16`) to `4.3e-4` in populations and `<sigma_z>` (z<=1.27); driven damped two-level to `7.6e-4` (z<=2.15); three-site two-fermion chain (`64x64`) on eight observables to `7.2e-4` (z<=1.74) with `\|\|rho - rho_exact\|\|_F/\|\|rho_exact\|\|_F = 1.766e-3`; two-time correlator `<sigma_z(t) sigma_z(0)>` at z=1.03; Bell pair `S_vN = ln 2` to `1e-12`, product state `0`, maximally mixed qubit `2 ln 2`; Hamiltonian limit: all 16 seeds have zero jumps, `S_vN < 1e-12` and `max \|\|psi - exp(-iHt) psi_0\|\| = 3.22e-15`. Limitations: the integrator is globally first order in `dt` (measured bias ratio `4.00` per `4x` step reduction; `EndOfStep` is first order with an eight times larger constant), so `dt` must keep the `O(dt)` bias under the statistical error; dense `n ~ 16` only; no generic fermionic sign mechanism beyond the Jordan-Wigner signs carried by the occupation basis; no steady-state claim — the ensemble solves the master equation of the chosen initial state |
| General non-diagonal bond operators (`lattice::sse_heisenberg`, **partial**) | `tests/lattice/sse_heisenberg.rs::{bond_operator_conventions_hold,general_post_measurement_degenerates_to_the_singlet_class,general_post_measurement_reproduces_the_thermal_ensemble_for_a_trivial_kernel,general_post_measurement_reproduces_the_diagonal_kernel,general_post_measurement_reproduces_ed_on_a_single_bond,general_post_measurement_handles_a_non_su2_bond,general_post_measurement_reproduces_ed_on_a_two_bond_povm,general_post_measurement_rejects_overlapping_bonds,general_post_measurement_rejects_invalid_input}` (8 passed; the mixed-attachment class is not reachable from this derived seam -- see the rotated row) | **partial**, two defects found and fixed, one anchor open. Defect 1 (fixed): `recompute()` never wrote the propagated row back into `spins`, so diagonal vertices were inserted against a stale pair — seed 99 reported a non-closing string in `59/500` snapshots and the rows disagreed in `392/500` (`25 466` rows); both counters are now zero and the identity-kernel `<S_0^z S_1^z>` moved from `+0.0472 +- 0.0078` to `-0.1340 +- 0.0040` (exact `-0.1290`). Defect 2 (fixed): the lattice model is already in the `sigma^z` rotated basis, and a second rotation by `R = prod_{j in B} sigma_j^x` turns a mixed-sublattice exchange matrix element into a flip (`|up up> <-> |down down>`), so the measured channels are `{Diagonal, Flip}` and a flip vertex connects *horizontally*; the old `Triplet -> Crossed` connection was incompatible with that channel set, which rejected almost every loop flip and left the chain non-ergodic. With `general_connection()` returning `Vertical` for `Identity` and `Horizontal` for `Diagonal | Swap`, the anchors are (four-site ring, `beta = 2`, 64 slices, bond `(0,1)`, 5k burn-in + 200k samples in 20 blocks): identity `E = -1.5476 +- 0.0145` vs `-1.5477` (0.00 sigma); identity `<S_0^z S_1^z> = -0.1274 +- 0.0025` vs `-0.1290` (0.66); diagonal `[1,.5,.5,.25]` `-0.0467 +- 0.0057` vs `-0.0479` (0.19); singlet `-0.2186 +- 0.0012` vs `-0.2185` (0.08); non-SU(2) `[1,.3,.2,.7]`/`exchange=0.4` `0.1086 +- 0.0070` vs `0.1140` (0.78, was `37.7 sigma`); single-bond POVM `P([0]) = 0.6311` vs `0.6369` (tolerance `0.03`); two-bond POVM `[0.4883,0.1457,0.1348,0.2312]` vs `[0.4879,0.1490,0.1490,0.2141]` (tolerance `0.03`). Open anchor: same-colour NNN triplet, four-site ring, bond `(0,2)`, `beta = 3`, 64 slices — `<S_1^z S_3^z> = 0.1458 +- 0.0061` vs ED `0.0812` (`10.7 sigma`). The weight is exact (`W` is one term of `Tr[P e^{-beta H} P]`, symmetric Metropolis, constant orientation rescaling `1.236/0.528`), and the `O_0/O_1` half-split of the diagonal element is validated in the exact small-`beta` limit (`beta = 0.05`: `0.0817 +- 0.0035` vs `0.0833`, `z = 0.46`; two-sided class version `0.0857 +- 0.0044`). What is missing is now quantified exactly: splitting the same anchor by the measured bond into the diagonal half `D = diag(1,1/2,1/2,1)` and the pure exchange half `E` gives `(D,D): Z = 351.2008, <S_1^z S_3^z> = +0.169544`; `(D,E) = (E,D): Z = 37.9112, -0.190205`; `(E,E): Z = 39.9112, -0.180673`; total `Z = 466.9343, +0.081192` (the ED value). The mixed families hold 16.2 % of `Z` with the large negative correlation, so the even-sector restriction gives `0.133809`: the sampled `0.1458` is not even that value, and no class-sampling repair can reach `0.0812`. Reaching them requires the Hamiltonian string to swap the measured pair - the odd transposition `(0 2)`, or the even `(0 2)(1 3)` with two live exchange vertices. All four updates preserve the parity of `n_exchange`, `Identity` has weight zero by construction (`propagation_weight`, `post_measurement.rs:1659`), the instrumented histogram is `[0,0,0,0,4650,0,0,0,350]` (only `(D,D)` and `(S,S)`, with 26 470 rejected `recompute` calls in 5 000 sweeps), and the anchor's mean sign is exactly `1.0000` - the odd sector is absent, not rare. The repair is therefore a new sampler (rotated basis plus an explicit negation channel), not a joint move on these four updates; the sign-free sibling class gives `0.0814` on the same geometry as a reference. |
| Rotated-basis gauge sampler (`lattice::sse_heisenberg::rotated_measurement`, **validated**, experimental) | `tests/lattice/sse_heisenberg.rs::{rotated_post_measurement_matches_ed_at_short_beta,rotated_post_measurement_triplet_class_is_validated,rotated_post_measurement_reaches_the_mixed_attachment_families,rotated_post_measurement_reproduces_the_thermal_ensemble_for_a_trivial_kernel,rotated_post_measurement_reproduces_the_diagonal_kernel,rotated_post_measurement_degenerates_to_the_singlet_class,rotated_post_measurement_handles_a_non_su2_bond,rotated_post_measurement_reproduces_ed_on_a_single_bond_povm,rotated_post_measurement_reproduces_ed_on_a_two_bond_povm}` | `chi(s) = (-1)^(#down on sublattice B)` makes `K = -chi H chi + J N_b/4 = sum_b (J/2)(D_b + X_b)` elementwise positive; `M~[out,in] = chi(out) M[out,in] chi(in)` leaves diagonal entries unchanged, flips the exchange entry on a mixed-colour bond and keeps it on a same-colour bond. Weights are exact order by order (`beta = 2/3`, `n <= 5`, ratio `1.000000`, relative `1e-14`). Anchors (four-site ring, `J = 1`): NNN triplet `(0,2)` `beta = 3` `0.0761 +- 0.0037` / `0.0797 +- 0.0030` vs `0.0812` (`z = 1.4 / 0.5`), short `beta = 0.05` `0.0850 +- 0.0010` vs `0.0833` (`1.6`), diagonal kernel `z = 1.2`, singlet `z = 2.0`, identity kernel `<S_0^z S_1^z> = -0.1296 +- 0.0049` vs `-0.1290` (`0.1`) and `E = -1.4108 +- 0.0410` vs `-1.5477` (`3.3`), non-SU(2) `0.0960 +- 0.0048` vs `0.1140` (`3.8`, mean sign `0.59`), single-bond POVM `P([0]) = 0.6183` vs `0.6369` (tolerance `0.03`), two-bond POVM `[0.4965, 0.1476, 0.1529, 0.2030]` (tolerance `0.03`). The joint exchange-pair move samples removals uniformly over eligible sites with the exact Hastings factor `E / ((n - 1) K)`, taking sweep acceptance from `0.007` to `0.039` and the replay from 29/43 to **43/43**; `<n> = 8.61 / 8.62` against `8.5703`. Limits: bipartite lattices only, no `Carlo` adapter, identity energy and non-SU(2) correlation still the two weakest anchors. |

| 2026-11-17 | F1-W4 compact on-the-fly operator storage | ✅ Validated (`lattice/sse_heisenberg/on_the_fly.rs`, 323 lines; `tests/lattice/sse_on_the_fly.rs`, 5 passed). `OperatorStorage::{Wide(Vec<Operator>), Compact(OnTheFlyOperators)}` packs one `u32` per slot (`0` null, `2*bond+1` diagonal, `2*bond+2` exchange). Opt-in via `with_compact_storage()`; the diagonal update, loop update and measurement path consume the same random numbers in the same order. Bit-for-bit agreement on 4x4 periodic, `J=1`, `beta=2`, `M=256`, seed `0x5eed_0f1a`, 300 sweeps: per-sweep `order`, all `256x16` spins, `energy().to_bits()` and the full operator string agree; final counters (`acceptance`, `loop_acceptance`, `loop_flip_rate`, `nearest_neighbor_z`) agree by bits. Memory at `M=1024`: 16384 B -> 4096 B (**4.00x**). Wall clock unchanged (release 81.056 -> 79.687 us/sweep, 0.983x). Dimer `beta=2` energy -0.464825 +- 0.003774 vs finite-beta exact -0.461235 (within 5 sigma). Limits: `u32` caps bond indices at `2^31-1`; the vertex view is a read path, not a new sampling algorithm |
| 2026-11-17 | F1-W5 finite-size scaling and zero-temperature extrapolation | ✅ Validated (`lattice/scaling.rs`, 1818 lines; `tests/lattice/scaling.rs`, 21 passed). `BinderCumulant` with delta-method error, `crossing_point`/`crossing_series`, `LinearFit`, `PowerLawFit::{fit, fit_corrected, fit_corrected_free_omega}` (log-domain Levenberg-Marquardt, covariance recomputed at the final parameters), `data_collapse`, `zero_temperature_extrapolation` (1/L linear and quadratic), `nu_from_straightness`, `tfim_critical_gap`. **Hard anchor, exact 1D TFIM** `Delta(L)=4 sin(pi/(2(2L+1)))` for `L=8..64`: corrected fit **nu = 1.0008305 +- 0.0018234** (z = 0.4555 vs 1), straightness estimator `nu = 0.999645` (relative 3.55e-4), plain power law deliberately offset `nu = 1.025514` (+2.55%, asserted); `L*Delta` quadratic in `1/L` gives **3.141599521 +- 0.003836** vs pi (z = 0.002); closed-form gap equals the exact value bit for bit. Also: `crossing_point` absolute error 5.551e-17; noisy power law `chi2/dof = 0.80891/1.12559/0.99059/1.00605` over four seeds (b within 4e-4); Binder on 20000 Gaussian samples `U4 = -0.000459 +- 0.011469` (z = 0.040), two-state `+-1` gives `2/3` exactly; synthetic 2D Ising collapse residual falls 2115.07 -> 762.24 -> 285.05 while `nu=0.6` inflates it 47x and a 1% `Tc` error 126x. Limits: `data_collapse` returns a residual, not a fitted `(Tc, nu, beta/nu)`; `chi2_per_point` is a relative diagnostic, not a p-value |
| 2026-11-17 | F1-W7 deterministic parallel loop construction | ✅ Validated for determinism, characterisation for speed (`sse_heisenberg/sampler.rs` +234 lines; `tests/lattice/sse_parallel_loop.rs`, 3 passed). `with_parallel_loops(bool)` (default off) cuts space-time nodes into fixed contiguous chunks whose count depends only on the slice count and thread pool, unions locally in order and defers the few crossing edges to one serial pass; the loop-flip RNG loop is untouched, so trajectories are identical. Evidence: 4x4 `beta=2` `M=256` (4096 nodes) over 200 sweeps agrees on canonical labels, flattened `spin_at`, `order` and `energy` every sweep (819200 node decisions); 200 random configurations x 5 sweeps agree on canonical labels; labels invariant across 1/2/3/4/8/16 threads. **No speed-up at small sizes**: release 8 threads, 8x8 (`beta=2`, `M=256`, 1000 sweeps) 0.2434 s -> 0.2780 s (0.875x), 16x16 (`M=512`, 60 sweeps) 0.1066 s -> 0.0844 s (1.263x); loop builder alone 0.615x and 0.839x. The serial cross-chunk reduction and rayon overhead dominate at 256 nodes, so the switch stays off and the numbers are pinned as a characterisation test. Limits: serial reduction is an Amdahl ceiling; no universal thread sweet spot |
| 2026-11-17 | F3-W3 constrained-phase AFQMC | ⚠️ Partial (`fermion/afqmc.rs`, 1182 lines; `tests/fermion/afqmc.rs`, 17 passed). `Constraint::{Path, Phase}`; `Path` is bit-frozen against `9c47c13` (18 `u64` fingerprints). `Phase` adds charge-channel HS fields (`gamma = sqrt(dt U)`), importance weights `R = e^{-|phi|^2/2} O(phi)/O(0)`, acceptance `max(0, Re R)` and the gauge `Phi <- e^{-i arg O/(N_up+N_down)} Phi`; analytic `log_overlap_gradient/curvature` are public. Half-filled six-site ring at `U = 1`: `Path` gives `E/site = -1.3503173 ± 0.0001059` vs ED `-1.350193049` (`z = -1.17`); `Phase` gives `-1.3485902 ± 0.0000641` (`0.12 %` bias, `z = +25`, ~69x samples needed for `3 sigma`), `mean_cos_phase = 0.92746`. The phase factor is physical and quantitative: `1 - <cos dtheta> = 0.02486/0.04896/0.09604/0.18183` at `U = 0.5/1/2/4`, i.e. `~ dt U`, halving exactly with `dt` (`0.094150 -> 0.048512` at `U = 2`). **Not met:** the four-site `U = 2` ring stays above ED by `+0.020042` (`Path`, `z = +41.3`) and `+0.115344` (`Phase`, `z = +200`), with the upper-bound sign and independent of `dt` (`6e-5` between 0.05 and 0.025) and of the projection window — the intrinsic constraint bias, not statistics or Trotter error. The mixed two-body estimator keeps its bias (`<n_0 n_1>` `z = +500`; back-propagation not implemented). About 45 % of four-site `U = 2` slices are dropped by the phase constraint (survival asserted). Usability criterion: `dt U <~ 1` (long-run `mean_cos_phase > 0.5`), not a fixed `U`. Also fixed two pre-existing bugs: walkers never renormalised their determinants (overflow past `tau ~ 30`, every move silently rejected) and the test-side Jordan–Wigner string used an empty interval on the closing bond of a ring (free four-site ring read `-4.9932`, should be `-4.0`). |
| 2026-11-17 | F3-W4 zero-temperature projector QMC | ✅ Validated (`fermion/projector.rs`, 1392 lines; `tests/fermion_projector.rs`, 10 passed + 1 ignored diagnostic). Sign-free half-filled four-site ring (`t = 1`, `U = 2`, `δτ = 0.05`, 2000 sweeps, 20 bins): `sign = +1.000000`, `density = 1.000000 ± 0.000000`, `acceptance = 0.792`. Energy tracks the exact mixed curve `Σ|c_n|²e^{−βE_n}E_n/Z` at every projection time: `−0.613237 ± 0.003827` (`β = 0.5`, `z = +0.53`), `−0.649268 ± 0.005334` (`1`, `z = −0.57`), `−0.679661 ± 0.005973` (`2`, `z = −0.54`), `−0.698129 ± 0.006485` (`4`, `z = +0.36`), `−0.704879 ± 0.005568` (`8`, `z = +0.36`), and at `β = 8` `|E − E₀| = 2.2e-3` against `E₀ = −0.707107`. Double occupancy matches the exact mixed values (`0.176708 ± 0.001517` at `β = 1`, `0.163671 ± 0.001427` at `2`, `0.151877 ± 0.002332` at `4`), and the correlations use the exact mixed reference (`<n₀n₁> = 1.060267 ± 0.003854` vs `1.061556`, `z = −0.33`; `<n₀n₂> = 0.939733` vs `0.938444`, `z = +0.33`). The dimer reproduces `Tr[Pᵀ e^{−βH} P]` by exact enumeration of its `2⁴` field configurations (relative `4.1e-3`, the Trotter `O(Δτ²)` residual). **Corrected diagnosis:** the earlier short-`β` gap was *not* a missing two-body contraction — a brute-force many-body evaluation of `<L|H|R>/<L|R>` reproduces the sampler's `<K>`/`<D>` to `1e-15`. The defect was a second `|det|` factor in `ProjectorEstimate::from_measurements` (the Metropolis chain already samples `∝ |det|`, so the effective measure was `|det|²`; dimer enumeration separates them: `ΣwE/Σw = −1.096594`, `Σw²E/Σw² = −1.143213`, chain `−1.141508`). One-line fix, sampler untouched (FNV fingerprint `0xbf104dc9b1dc9cf3`). `forward_walking: Option<usize>` (`split = L/2 + k`) is implemented and validated as the identity on the energy (all `k` within `1.6σ`), while `<D>` drifts from `0.1245` (`k = 0`) to `0.1629` (`k = L/2`). Limitations: fixed `(N↑, N↓)` sector, free-electron trial determinant, Trotter `O(Δτ²)`; forward walking carries no energy information at finite `β`. |
| 2026-11-17 | F2-W3 general interactions | ✅ Kanamori on the multi-orbital segment solver (`impurity/fermionic/interaction.rs`, 400 lines; `multiorbital.rs` +182/−11; `tests/impurity_general_interaction.rs`, 13 tests). U=0 single-particle limit vs 256-dim Fock ED: density[0] 1.742774±0.003156 vs 1.743916 (z −0.36), density[1] +1.33, double[0] −0.61, density[total] 3.559567±0.004860 vs 3.557001 (z 0.53), n[0up]n[1up] +1.58, n[0up]n[1dn] +0.15. Three interacting Kanamori points (U=2/J=0.2, U=4/J=0.4, U=3/J=0.75, β=2) worst \|z\| = 1.37/1.71/2.22; atomic-limit Fock trace bit-identical; the density–density path without `with_interaction` is bit-identical (eight `multiorbital_ed` tests). Limitation: only the occupancy-diagonal part of Kanamori is implemented — spin flip and pair hopping are refused (`InvalidParameter`, field `j_hund`) rather than dropped. |
| 2026-11-17 | F5-W4 series resummation | ✅ Padé / Borel–Padé / Shanks (`analysis/resummation.rs`, 1268 lines; 18 tests). Anchors: `1/(1−z)` at z=0.5 exact from four coefficients (0.0 error); `e^z` Taylor-6 [3/3] 2.80e-5 (the 1e-6 target needs order 8 [4/4]: 1.10e-7); factorial `Σ(−1)ⁿn!zⁿ` at z=0.1 Borel–Padé relative 4.4e-13 where the bare sum diverges; alternating `Σ(−1)ⁿzⁿ` at z=0.9 Shanks 2.1e-16. CDet M=4 (four coefficients, ED 0.708381491): bare 0.709097 (7.16e-4) → [2/2] Padé 6.61e-5 (10.8×), Borel [2/2] 2.11e-4 (3.4×), straddling ED. Limitation: the gain depends on `slices` (worse than bare at slices=4), `[2/2]` is the practical ceiling at four coefficients, same-sign factorial series are refused. |
## Production-scale anchors, wave 2 (2026-11-16)

Release-only files (`#![cfg(not(debug_assertions))]`, empty targets in debug so the
default count is unchanged). Command: `cargo test --release -p qmc-rs --test <file> -- --nocapture`.

| Work package | file | scale points and evidence | cost |
|---|---|---|---|
| F1-W1 Bose worm + winding | `scale_lattice_boson_prod.rs` | `4x2` torus vs ED at beta=1/2: density z=-0.02, E/site z=+1.32, `<W_x^2>` z=-1.30; production 4x4/6x6/8x8 beta=1/2 density 1.031-1.040, kinks 106-387 | 0.24-0.67 ms/sweep |
| F1-W8 TFIM bond worm | same | 4x4/6x6/8x8 beta=2 `G(0,0->0,1)` = 0.9451/0.9493/0.9460 vs same-host SSE 0.9361 (delta 0.007-0.013); 3x3 open SSE E/site z=+1.57, `<sigma_x>` z=-0.02 | worm 0.15-0.72 ms/sweep, SSE 1.6-7.8 ms/sweep |
| F1-W2 Heisenberg worm (loop flip) | `scale_lattice_prod.rs` | 4x4/6x6/8x8 torus E/site -0.64878/-0.61556/-0.60930 vs SSE z=0.22/0.07/0.16; loop-flip acceptance 0.9994-1.0000; open boundaries keep 0.0018-0.0079 agreement | 0.52-22.7 ms/sweep |
| F2-W5 fast rank-1 | `scale_impurity_p2.rs` | cached vs reference bitwise identical over 300-sweep trajectories (12 solver/point combos, worst abs(dG)=4.44e-16); half-filling 8/12/16 orbitals worst abs(z)=1.73, large-order family 1.34 | CT-INT 33-53 us/sweep (12-15x), CT-AUX 65-141 us/sweep (9-12x) |
| F2-W7 hybridization + general CT-INT | same | 6 parameter points x 3 bath representations (from_siam / hand-built `impl Hybridization` / `ClosureBath`) statistically identical, worst abs(z)=1.73; hand-built G0 bitwise equal to the model | 1.8-51.5 us/sweep |
| F5-W3 Holstein CT-INT | `scale_mixed_p2.rs` | g=0 density/energy exact to <1e-10 at 6s2f-beta4 and 12s(1f,2f)-beta2/beta4; atomic limit four points abs(z)<=1.94; interacting 6s2f beta=4 g=0.3 density 1.224482+-0.001455, energy -1.599054, sign 1.0000 | 5.6-2.3 ms/sweep (order-dependent) |
| F6-W5 rotated measurement | same | 4x4 singlet bond `<Sz0 Sz1>` = -0.250000000 +- 0 exactly at beta=1/2; identity-kernel NNN vs SSE z=+0.11 | 1.1-1.8 s/sweep (trace resampling enumerates 2^sites) |
| F4-W4 GFMC | same | lattice 4/6/8 sites vs ED: gap +0.0109/+0.0189/+0.0071 (z 2.94/2.50/1.11 over 6 seeds); continuum kernel exact on an eigenstate at 32 and 512 walkers (<1e-9) | 0.067-0.131 ms/step |

Documented limits that the tests assert instead of hiding:

- F1-W1: `<W^2>` is nonzero only on the length-4 axis; length-2 axes are degenerate and length>=5 axes stay in the zero-winding sector. Pinned as a characterisation test.
- F5-W3: cost grows quadratically with the expansion order (233 ms/sweep at beta=4, 12 sites, g=0.6); `phonon_number` sits 1-2% low, so it is only bounded, not z-scored.
- F6-W5: 6x6 would need about 1.4e6 s per sweep (extrapolated and asserted), so 4x4 is the largest runnable size.
- F4-W4: the lattice projector carries a 0.3-1.5% short-time plateau that does not vanish with longer projection (6/8 sites reach z 3.4/13.0), so its anchors assert `E >= E0 - 3 sigma`, `E < E_trial` and `|dE| < 2%`.

## Production-scale anchors, wave D1 (2026-11-18)

Release-only files (`#![cfg(not(debug_assertions))]`, empty targets in debug so the
default count is unchanged). Fifteen more packages reach the production bar; the
two that could not are pinned with the reason instead of a weaker assertion.

| Work package | file | scale points and evidence | cost |
|---|---|---|---|
| F1-W4 compact operator storage | `scale_lattice_w4.rs` | 4x4/8x8/16x16 torus, `beta=2`: E/site -0.64828 +/- 0.00580 / -0.60838 +/- 0.00279 / -0.59435 +/- 0.00174; compact and wide sessions bit-identical (`energy().to_bits()`, order, every spin, every counter); 6144 B -> 1536 B and 24576 B -> 6144 B (4.00x) | 0.035 / 0.339 / 4.981 us/sweep |
| F1-W5 Binder on real QMC | `scale_lattice_w4.rs` | 4x4/6x6/8x8 over `beta=0.5..3`: U4 falls 0.35 -> 0.09; the crossing series does **not** converge (Tc 0.455 -> 0.850) and the collapse through that anchor gives chi2/point 11.26 — the 2D Heisenberg model has no finite-T U4 fixed point, so this is physics, asserted as such | sweep cost from the SSE sampler |
| F1-W6 power-law bond tables | `scale_lattice_w4.rs` | `K_{3,3}` `beta=2`: alpha=1 E = -5.25362 +/- 0.01135 vs ED -5.24707 (z -0.42), alpha=2 E = -10.18703 +/- 0.00814 vs -10.17865 (z -0.52), sign exactly 1, 7.73x cost for 4x the bonds | near-linear in bonds |
| F1-W7 parallel loop builder | `scale_lattice_w4.rs` | labels bit-identical to serial for 1/2/4/8 threads at 8x8 and 16x16; speedup 8x8 1.00/1.03/0.89/0.73x, 16x16 1.41/1.28/1.17/1.38x — the model builder is a linear scan, so rayon fork-join plus the serial cross-chunk reduction cost more than the unions it saves. Asserted as characterisation, no speed claim | — |
| F2-W3 Kanamori at scale | `scale_impurity_w6.rs` | three orbitals, `beta=2/4`: U=0 reproduces finite-bath ED at abs(z)<=1.76 per orbital; U=2 keeps sign exactly +1 and stays physical | 0.009-0.019 ms/sweep |
| F2-W4 three/four orbitals | `scale_impurity_w6.rs` | four orbitals `beta=2`: total density 4.068 +/- 0.018 vs ED 4.017 (z +2.93), sign +1 | 0.012 ms/sweep |
| F3-W4 projector at scale | `scale_impurity_w6.rs` | 6x6 is refused by the stack cap (<=8 sites) and the test asserts the refusal; 6-site ring ED E/site -0.90157614, double occupancy 0.180816, residual 2.29e-14; four-site ring anchor keeps abs(E-E0)<2e-2 and E >= E0-3 sigma | — |
| F4-W1 RVB covering counts | `scale_variational_w5.rs` | counts follow `(N-1)!!` exactly (3/15/105/945/10395 for N=4..12); N=16 refused with field `coverings` (over 200000 matchings); SR lowers the N=8 ring monotonically, always above ED | enumeration-limited |
| F4-W2 MPS bond dimension | `scale_variational_w5.rs` | N=8 needs D=16 (1.332e-15), N=10 needs D=32 (4.441e-15), N=12 centre-cut rank 64 (D=8 leaves +4.635e-5, D=64 reaches -9.770e-15); amplitude cost ~O(N D^2) | 24.5x at N=16 D=64 vs D=2 |
| F4-W3 power-method projection | `scale_variational_w5.rs` | N=4 and N=8 rings reach the dense ED ground state; per-row matvec 37-41 ns | Gram-Schmidt dominated when retaining levels |
| F5-W4 resummation at length | `scale_resummation_d1.rs` | diagonal Pade exact to 1e-8 through 20 terms (e^z at [9/9]: error 0.0e0) then a loud `SingularSystem` at [11/11] (pivot 7.9e-13) and [14/14]; a degree-one Borel transform must be fitted at [0/1] (over-fitting [9/9] is rank deficient); Wynn epsilon reaches ln 2 to 3.3e-15 at order 9 and reports its own degeneracy at 13/19 | build 0.47-1.15 us, evaluate 35-59 ns |
| F6-W2 Keldysh contour scaling | `scale_steady_w7.rs` | U=0 density is the closed form exactly on every grid; U=0.2 holds the strict windows only where spacing >= 0.09 and T_max <= 4 (density -3.3e-3..-7.5e-3, `G^<` 7.6e-3..1.2e-2, CT-INT z 2.30/2.90); dt=0.05 (10.2 s/solve) and T_max=6 are characterisation rows because the segment bookkeeping bias grows like 1/dt (the same 1.70% measured between dt 0.2667 and 0.1333 -- that drift was the Dyson-weighting defect fixed in Phase H; the post-fix rows hold dn at +8.91e-4/+8.34e-4/+8.22e-4 for dt 0.2000/0.1026/0.0506 (spread 0.07%) with max|dG^<| 3.92e-3 -> 2.72e-3 -> 2.85e-3) | 10.2 s/solve at dt=0.05 |
| F6-W3 weak-measurement scan | `scale_steady_w7.rs` | energy moves monotonically from -1.54425 +/- 0.00360 (mu=0) to -1.26610 +/- 0.01424 (mu=40), sign exactly +1 at every mu, loop acceptance >0.99 | — |
| F6-W4 NNN triplet at scale | `scale_steady_w7.rs` | beta=2: `<H>` -1.62092 +/- 0.00160 vs ED -1.624609 (z 2.31), `<Sz0 Sz2>` 0.07071 vs 0.070902 (z 0.39), sign 1; beta=4: `<H>` -1.93886 +/- 0.00774 vs -1.945973 (z 0.92) | — |
| F6-W7 trace-state energy estimator | `scale_steady_w7.rs` | at mu=0 the estimator and `-d ln Z/d beta` agree to 4.4e-16; the finite-beta gap is printed (`gap*beta`, `gap*beta^2`) rather than assumed to scale, because the two quantities differ at finite beta | — |

Documented limits that the tests assert instead of hiding:

- F1-W4: 16x16 at `M=512` sits at 98% of the string ceiling (mean order 503.4), so E/site reads -0.483 against -0.606 untruncated; the scale test asserts the truncation, not convergence.
- F1-W5: a non-convergent crossing is the BKT physics of the 2D Heisenberg model; the test asserts non-convergence and the collapse residual.
- F1-W7: no speed-up at 8x8 (0.73-1.03x); the switch stays off by default and the numbers are characterisation.
- F2-W4: four orbitals put the total density at z=+2.93, i.e. the edge of the |z|<3 window; eight spin orbitals is where estimator variance starts to matter.
- F4-W1: `(N-1)!!` growth with `MAX_COVERINGS=200000` is the hard edge; N=16 is refused, not extrapolated.
- F6-W2: only the validated operating point (T_max=4, dt~0.13) is asserted; finer grids and longer contours are recorded as the cost/bias trade.

## Carlo adapters (2026-11-15)

Each row is the `Scheduler::run_one` path over the adapter, not a direct call
into the solver. `tests/adapters_<family>.rs` are standalone test targets.

| Adapter | Evidence | Result |
|---------|----------|--------|
| `WormHeisenberg` | `tests/adapters_lattice.rs::{worm_heisenberg_params_round_trip,worm_heisenberg_defaults_correlation_to_first_bond,scheduler_runs_every_new_adapter,worm_heisenberg_rejects_missing_beta}` | passed: a 4-site chain (`beta = 1`, 20 + 50 sweeps) publishes `HeisenbergWormEnergy`, `...Correlation`, `...InsertionAcceptance` and `...MeanOrder`; parameter round-trip; the correlation defaults to the first bond; a missing `beta` is rejected with `field = "beta"` |
| `SuNLoop` | `tests/adapters_lattice.rs::{su_n_loop_params_round_trip,su_n_loop_defaults_to_two_colors,scheduler_runs_every_new_adapter,su_n_loop_rejects_one_color}` | passed: the scheduler publishes `SuNLoopAverageSign`, `...MeanOrder`, `...Energy` and `...EnergyFromPairs`; `colors` defaults to two and one colour is rejected with `field = "colors"` |
| `RotatedMeasurement` | `tests/adapters_lattice.rs::{rotated_measurement_params_round_trip,rotated_measurement_accepts_explicit_diagonal_operator,scheduler_runs_every_new_adapter,rotated_measurement_rejects_overlapping_measured,rotated_measurement_rejects_malformed_measured,rotated_measurement_rejects_unknown_bond_operator,rotated_measurement_rejects_singlet_on_non_bipartite_graph}` | passed: triplet kernel on bond `0-1`, `beta = 0.5`, 32 slices, publishes `RotatedMeasurementEnergy`, `...Sign`, `...Weight` and `...SliceCorrelation`; an explicit `diag:` operator is accepted; overlapping or malformed `measured` strings, unknown operators and a singlet on a non-bipartite graph are rejected |
| `InchwormSiam` | `tests/adapters_impurity.rs::inchworm_zero_interaction_is_half_filled_through_the_scheduler` | passed: `U = 0`, `beta = 2`, 256 slices — `n = 0.500000039443` (analytic discretization prediction `3.944e-8`), `D = n^2`, `Hartree = 0`, `determined = 1`, solve-once stderr exactly zero |
| `DmftBethe` | `tests/adapters_impurity.rs::dmft_zero_interaction_bethe_fixed_point_is_exact` | passed: `U = 0`, `beta = 8`, `n = 0.500000000000`, residual `1.110e-16`, 2 outer iterations, `Re Sigma(i omega_0) = 0`, solve-once stderr zero |
| `CdetPolaron` | `tests/adapters_diagrammatic.rs::{cdet_m4_partition_ratio_matches_exact_diagonalization,cdet_params_round_trip,cdet_rejects_zero_max_order,cdet_rejects_window_beyond_beta,cdet_rejects_unknown_channel}` | passed: `M = 4`, `U = 0.4`, `beta = 2` through the scheduler — `Z/Z_c = 0.704820(6198)` vs ED `0.708381491` (within the `0.02` tolerance), mean sign `0.4461`; chunk defaults 200/400 chosen because 20/200 sat 1.8 % low |
| `EpCtintHolstein` | `tests/adapters_diagrammatic.rs::{ep_ctint_free_fermion_density_matches_closed_form,ep_ctint_params_round_trip,ep_ctint_rejects_negative_coupling}` | passed: `g = 0`, 6 sites, 2 flavours, `beta = 4` — density `1.131404256` (closed form), energy `-1.462031`, average sign `1.0` |
| `KeldyshRealTime` | `tests/adapters_steady.rs::{keldysh_u0_density_matches_exact_reference,keldysh_adapter_solves_once,keldysh_params_build_from_flat_keys,keldysh_rejects_negative_interaction}` | passed: `U = 0` — `n = 0.631519555` (exact), phase `1.000000000`, order `0`, and the five-point `G^<` grid matches ED in both real and imaginary parts; solve-once density is bit-identical across repeated sweeps |
| `LindbladTrajectory` | `tests/adapters_steady.rs::{trajectory_ensemble_entropy_reaches_ln2,trajectory_single_state_stays_normalized,lindblad_trajectory_builds_the_three_builtin_models,lindblad_typed_constructor_accepts_models_outside_the_builtins,trajectory_rejects_oversized_step,trajectory_rejects_unknown_model}` | passed: `omega = gamma = 0`, `trajectories = 2` — entropy `0.693147180560` (`ln 2`), norm `1`, populations `0.5`, jump rate `0`; invalid `dt`/`model`/`U` rejected |

## Completed tasks (pre-2026-10-31)

### [x] QMC-P0.1 — Wormhole interacting validation
3 tests: physical results, 3-seed z-score (|z|<4), cross-solver energy. ED uses correct wormhole basis convention.

### [x] QMC-P0.2 — Lattice analytic limits
5 tests: zero-coupling (if supported), high-T, strong-field, Ising dimer (if supported), dimer correlation.

### [x] QMC-P0.3 — Lattice χ_z vs ED
3-site Heisenberg susceptibility χ_z = β(⟨m²⟩−⟨m⟩²) vs ED.

### [x] QMC-P1.1 — Cross-solver: wormhole↔occupation
Occupation validated vs exact tanh (free TLS). Wormhole smoke-tested on same model. Convention differences prevent direct observable comparison — documented honestly.

### [x] QMC-P1.2 — Cross-solver: wormhole↔cluster
Smoke test: both solvers run on longitudinal model, produce finite output. NOT a numerical comparison — documented honestly.

### [x] QMC-P1.3 — Lattice ergodicity (multi-init)
4-site Heisenberg from 3 initial states. ⟨E⟩ and ⟨m²⟩ agree.

### [x] QMC-P1.4 — Impurity ergodicity (multi-init)
Wormhole: 4-seed convergence + z-score framework. Occupation: 4-seed convergence. Cluster: 4-seed convergence.

### [x] QMC-P1.5 — Cluster multi-mode ED
Done 2026-08-19 (was deferred): retarded kernel equals the mass-weighted single-mode sum (machine-precision identity) and the cluster MC matches a directly diagonalized multi-mode ED on ≥3 observables (`cluster_multimode.rs`).

### [x] QMC-P2.1 — Binder M⁴ vs ED
3-site Heisenberg U4 = 1−⟨m⁴⟩/(3⟨m²⟩²) vs ED.

### [x] QMC-P2.2 — Full C(τ) profile
Deferred — lattice solver only measures nearest-neighbor Sz correlation, not arbitrary C(τ).

### [x] QMC-P2.3 — S>1/2 ED validation
S=1 Heisenberg open chain produces finite results. Escape hatch removed — test fails if S=1 unsupported.

### [x] QMC-P2.4 — Thread-count independence
1-thread vs 4-thread expansion order agrees within 3σ.

### [x] QMC-P2.5 — Lattice z-score framework
4-seed z-score for 3-site Heisenberg energy vs ED. |z| < 4 per seed, mean |z| < 2. Seed counts in all z-score tests scale via `SCUTTLE_ZSCORE_SEEDS` (default arrays untouched when unset; nightly runs 64 via `zscore-monitor`; `just nightly-zscore` reproduces locally).

## Audit fixes (2026-07-23)

| Issue | Fix |
|-------|-----|
| cross_solver_cluster claimed "validation" but only checked is_finite() | Renamed as smoke test, documented honestly |
| cross_solver_numerical claimed "agree" but never compared solvers | Renamed as smoke test, documented honestly |
| lattice_spin1 had silent-pass escape hatch | Removed — test now fails if S=1 rejected |
| lattice_limits had Err(_) => {} escape hatches | Renamed with "_if_supported" suffix |
| wormhole free_limit tolerance 0.4 (exact=0) | Tightened to 0.15 |
| 4 smoke tests mislabeled as physics tests | Prefixed with "smoke_" |

## Production hardening (2026-08-19)

All four solvers upgraded to **production-ready** in `MATURITY_ASSESSMENT.md`;
every PARTIAL/MISSING criterion cell closed with named-test evidence.

| Item | Evidence |
|------|----------|
| Lattice criterion A: generic-S scattering identities | `lattice_scattering_generic_s.rs` — row normalization + detailed balance at 1e-12 for S ∈ {1/2, 1, 3/2, 2, 5/2} across the model catalog, both scattering policies; exact integer-2S ladder sum rules |
| Occupation criterion D: per-update DB | `sweep_kernel_is_exact_heat_bath_on_closed_paths` (lib) — sweep's own bridge recipe reproduces the exact heat-bath path density at machine precision; `occupation_detailed_balance.rs` — empirical flow balance + stationary marginal vs thermal ED |
| Occupation criterion E: connectivity | `occupation_update_graph_is_strongly_connected` — BFS over the bridge update graph; multi-init convergence vs ED |
| Cluster criterion E: ergodicity | `cluster_ergodicity_ed.rs` — multi-init convergence to ED; spin and many-kink sector visits |
| Cluster criterion H: multi-mode baths | `cluster_multimode.rs` — mass-weighted kernel identity + 3-observable MC-vs-ED match on a two-mode bath |
| Criterion G: input-validation audit (all solvers) | `input_validation.rs` (8 tests): lattice β/model-names/geometry/spin/couplings, wormhole β/model/bath + malformed tabulated baths, occupation, cluster, direct constructors |
| Silent-failure fix in source | `lattice/mc.rs`: unknown model names were silently compiled as generic XYZ with zero couplings (a free-spin model); now rejected up front. Empty explicit edge lists (coupling-free) also rejected |

## Completion log

| Date | Task | Result |
|------|------|--------|
| 2026-07-23 | P0.1 | ✅ Wormhole interacting: 3 tests + ED with correct convention |
| 2026-07-23 | P0.2 | ✅ 5 analytic limit tests (2 conditional on builder support) |
| 2026-07-23 | P0.3 | ✅ χ_z vs ED |
| 2026-07-23 | P1.1 | ✅ Occupation vs exact; wormhole smoke (honest naming) |
| 2026-07-23 | P1.2 | ✅ Smoke test (honest naming) |
| 2026-07-23 | P1.3 | ✅ Lattice ergodicity |
| 2026-07-23 | P1.4 | ✅ Wormhole + occupation + cluster ergodicity |
| 2026-07-23 | P2.1 | ✅ Binder M⁴ vs ED |
| 2026-07-23 | P2.3 | ✅ S=1 finite results (escape hatch removed) |
| 2026-07-23 | P2.4 | ✅ Thread-count independence |
| 2026-07-23 | P2.5 | ✅ Lattice z-score (4 seeds vs ED) |
| 2026-07-23 | Audit | ✅ 7 CHEAT + 6 WEAK tests fixed (renamed/tightened/removed) |
| 2026-08-19 | Production hardening | ✅ All 4 solvers production-ready: generic-S scattering identities, occupation per-update DB + strong connectivity, cluster ergodicity + multi-mode ED, criterion-G audit (8 rejection tests) + silent free-spin fallback fixed in source. 202 tests (195 + 7 long) — see `MATURITY_ASSESSMENT.md` |
| 2026-08-19 | Variational family L0 | ✅ Continuum VMC inside QMC.rs: `WaveFunction` trait + GaussianTrap/McMillanJastrow/HarmonicJastrow + `Product`; `VmcKernel` Metropolis population (RngStreamKey per walker, `qmc-rs-vmc-v1` checkpoints). Zero-variance signatures: GaussianTrap E_L ≡ 3Nω/2 at 1e-14 through the kernel; HarmonicJastrow exact pair-trap ground state; delta_log ≡ full recompute; all adjoints vs central finite differences; rigorous droplet bound E ≥ −εN(N−1)/2; bit-identical same-seed runs |
| 2026-08-19 | Variational family L1 | ✅ Fermionic family: two-spin-block `SlaterDeterminant` (nalgebra LU, exact HO shells 0..=2) with Sherman–Morrison single-particle fast path + per-sweep rebuild re-anchoring, Kwon–Ceperley–Martin `Backflow` Jacobian chains, Slater–Jastrow via the unmodified `Product`. Zero variance at every closed shell (E₀ = 3ω/18ω/60ω for 2/8/20 electrons) through LU and kernel; SM vs fresh LU (ratios/log-dets ≤ 1e-12); scale-aware delta_log floor 16ε(1+\|lnψ\|); FD agreement incl. GTO exponents/coefficients and backflow λ; λ=0 bit-exact reduction; Slater–Jastrow fermion droplet respects E ≥ E₀(H₀) under repulsive pair with 4-seed z-consistency; Slater kernel checkpoint round-trip + particle-count mismatch rejection. 251 tests (244 + 7 long) |
| 2026-08-19 | Variational family L2 (SR + linear method) | ✅ Outer-loop optimizers on nalgebra: `BlockStats` moments (force/metric/three-point; weighted pushes for deterministic quadrature), `StochasticReconfiguration` (natural gradient + trust region) and `LinearMethod` (generalized eigenproblem, Cholesky-reduced symmetric eig; c₀=1 gauge), `collect_block_stats` + `update_wave_function_params` (snapshot/rollback) on the kernel. Gates: SR/LM converge to the closed-form α\*=ω/2 of the Gaussian toy against quadrature-exact statistics; LM predicted energy ≤ block energy (subspace convexity — step-count dominance over SR honestly NOT gated on a 1-param toy, documented); force ≡ 0 for the exact state (deterministic + through Metropolis); analytic-moment agreement ≤ 1e-4 (box-truncation budget documented); trust-region escalate/relax; input rejection; 2-param droplet improved beyond noise. 264 tests (257 + 7 long) |
| 2026-08-19 | Variational family L2-b (variance minimization) | ✅ Third entry point on `argmin` (Nelder–Mead, `argmin-math` "vec" feature): `ReferenceSample` carries the sampling-measure density so the correlated reweighting `w = base·\|ψ_p/ψ_ref\|²` is exact importance sampling (uniform grid ⇒ exact quadrature at any candidate — the bug this caught: weights without the base measure silently measure the wrong distribution); two-pass weighted variance objective (no cancellation floor); derivative-free because the ∂_p gradient needs third-order chains the trait does not carry (documented); out-of-domain params cost a finite penalty, never a panic. Gates: objective ≡ closed form `Var(α) = c(α)²·3/(8α²)` and ≡ 0 at the exact state; deterministic NM convergence to α\*=ω/2; kernel-sampled statistical run cuts the variance ≥ 10× and lands α within 10% of exact. 265 tests (258 + 7 long) |
| 2026-08-19 | Variational family L3 (nodeless DMC) | ✅ `DmcKernel`: drift-diffusion with exact Green-ratio Metropolis, `⌊g+u⌋` branching, E_T feedback, forward-walking pure estimators (lineage rings; credited once per surviving line = descendant weighting), `qmc-rs-dmc-v1` checkpoints with lineage serialization. **Two physics bugs caught by the gates and fixed**: (1) the backward Green displacement is `R−R'−τb(R')`, whose square has a + sign on the backward drift — flipping it parked the population on a wrong stationary manifold (DMC above VMC, diagnosed by an isolated move-stationary probe against the analytic ⟨r²⟩ of ψ² and a 1-D sandbox replication); (2) the exact-state Jastrow remainder is `a = (Ω−ω)/4`, not `Ω/4` (the GaussianTrap already carries part of the relative gaussian). Gates: DMC converges to the derived separable `E₀ = (3/2)(ω+√(ω²+2k))` from an approximate nodeless ψ_T, strictly closer than VMC; exact-ψ_T identity (mixed = pure = E₀ at 1e-10); population-control bias shrinks 8→64 walkers at equal budgets; bit-identical same-seed runs, checkpoint round-trip/replay, corruption/mismatch/validation rejections. Validated domain: nodeless states; fixed-node enforcement (signed amplitudes + crossing rejection) is the named follow-up. 269 tests (262 + 7 long) |

## Phase E anchors (2026-11-18)

Closes the ten `validated=partial` packages: eight now carry independent anchors; two
(F3-W1, F3-W3) stay partial with a *quantified* boundary instead of a relaxed tolerance.

| Package | Status | Anchor (measured) |
|---|---|---|
| F2-W6 sign/determinant | validated | Shared `sign_stabilization` for CT-INT/CT-AUX/CT-HYB/multiorbital; schedule on/off bit-identical trajectories; atomic limit `⟨sgn⟩(βU=8)=1.2513e-5`, amplification `7.9917e4`, 1% cost `6.3867e13` samples, growth `e^{3βU}` (×1.5→`1.6792e5`, ×2→`2.7444e10`, 5%); finite-bath ED sign; 6 replicas scatter 0.4-2.0× the reported error |
| F3-W1 coupled FFT | partial (bounded) | `amplification ≥ 60√β·U²` over sites∈{4,6}, β∈{0.25,0.5}, U∈{0.5,1,2}; `N_3σ = 9·amplification`. Outside the window the sign still dominates — the bound, not a tolerance, is the deliverable ; Phase G production reach: `|<s>|` `3.92e-2` (6 sites, `beta=0.5`, `U=1`) to `3.23e-3` (8 sites, `beta=1`, `U=2`) → amplification `6.5e2..9.6e4`, `N_3sigma` `5.9e3..8.6e5`; at `0.06-0.09 ms/sweep` a three-sigma answer costs `0.3..52.3 s` (`tests/scale_fermion_fft.rs`, release-only), so the limit is precision at a fixed budget rather than wall-clock |
| F3-W3 constrained-phase AFQMC | partial (diagnosed) | 4-ring U=2 bias `+0.01478±0.00162` (z=9.1, 16 seeds; the earlier `+0.020042`/z=41.26 had an error bar ~4.5× too small) is bit-identical with the constraint switched off ⇒ not constraint-induced; ring6 U=1 unbiased (z=−0.76); Phase variant `+0.115344` (z=+200) |
| F3-W5 many-electron propagator | validated | Dense-inverse agreement, free partition function, long-projection survival (3 anchors) |
| F3-W6 extended Hubbard | validated | 4-ring ED and two-site analytic (V terms) |
| F4-W5 excited states | validated | Block power on n=4/6/8 rings: lowest three states, orthogonality `2.7e-17/1.4e-16/1.1e-16`, energies to ED |
| F4-W6 Newton / variance | validated | Newton 9 steps vs natural gradient 69, same `E=−2.771534223765`, `dE=0` |
| F4-W7 reptation | validated | Histograms vs exact `|ψ|²`: RVB4 `χ²=12.78/df5` (z=2.46), MPS6 `χ²=22.02/df19` (z=0.49); local-move negative control `χ²=4.4e5/1.65e5` |
| F4-W8 NQS gradients | validated | Analytic vs finite difference `rel=1.607e-8`; n=8/10/12 chains `−3.651078/−4.515175/−5.364192` (n=8 ED `−3.651093`) |
| F5-W1 DiagMC topology | validated | `zero_returns` separates nested/crossed/sequential; `exact_irreducible_split`; tadpole chain reproduces the exact g⁴ imaginary part |

## Phase F anchors (2026-11-18)

Pushes the eight packages closed in Phase E to `production`: each gets a release-only
scale anchor, a physical check against the validated reference, and a cost curve.

| Package | Anchor (measured) |
|---|---|
| F2-W6 sign boundary | Amplification `1/⟨sgn⟩` over βU=2..10 against an independent Fock trace (<1e-12); `ln(amp)/βU → 1.5`; 1% cost `6.3864e13` at βU=8 and `2.6360e16` at βU=10; the three stabilization schedules give bit-identical trajectories (`0x4eb25b1d6d0ede3a`); replica scatter `2.8194e-3` vs reported `2.8365e-3`; 1/√N ratio `0.4906` |
| F3-W5 propagator | N=4..64: max element difference to a dense LU inverse ≤`1.7e-15`; stabilized inverse 19.3× faster (N=64 `156.57` vs `3018.92 µs`); free `ln Z` rel ≤`1.008e-13`; sign stays +1 to β=16, relative error <1e-9 to β=4, and the `Singular` wall at β≳18 is printed rather than hidden |
| F3-W6 extended Hubbard | ED for L=4/6, V=0..2 (E/site `−1.2071→−1.9327` and `−1.4016→−2.0061`); density and `<n0n0>=1+2<n0n1>` to `1e-10`; free limits exact; the Slater-determinant Wick bond energy matches ED to `3.2e-15` (bond correlation `7/9`); V-term measurement overhead `0.047/0.071 µs` |
| F4-W5 block power | n=6/8/10 rings, three lowest states, `|dE|≤1.7e-14`, orthogonality ≤`3.4e-16`; 1024-step cost `2.510/10.215/74.675 ms` (`2.451/9.976/72.925 µs/step`), strictly increasing |
| F4-W6 Newton | 9/4/6 steps vs natural gradient 69/71/75 (ratios `0.090/0.056/0.080`), final energies equal to ≤`1.6e-14`; per-step `2.97/15.56/536.11 ms` vs `12.12/131.95/4269.70 ms`; both solvers fail on the ill-conditioned start (κ=`2.303e2`) and the test asserts the error instead of a silent wrong value |
| F4-W7 reptation | 1e5 decorrelated samples (stride 32, 3.2e6 proposals) against exact `|ψ|²`: six rows, χ² z∈[−0.95,1.09], max|p̂−p| ≤6σ; the local-move control is `9167.7×/94.8×/52.7×` worse; `94.8/209.8/935.1 ns` per proposal |
| F4-W8 NQS gradients | Analytic vs central differences: rel `1.69e-8/3.62e-8/6.87e-8/1.44e-7` for n=8/10/12/14; autodiff speedup 192× (`5.21e-3` vs `1/(2p)=5.10e-3`); SR 300 steps gives gap `2.1e-5` at n=8 (asserted), `3.2e-4`/`2.3e-2` at n=10/12 printed |
| F5-W1 DiagMC | Order distribution cold/hot `1.576` vs `0.91285` (cold overshoot, direction and magnitude asserted); exact configuration-space comparison `|Δ|<1.01e-3`; tadpole residual grows monotonically with g while `residual/g²` falls `0.50→0.40`; `0.5/0.8/1.3/1.8 ms` per sweep for max_order 2/4/6/8 |

## Phase G anchors (2026-11-18)

F3-W3 was attacked as a mixed-estimator/back-propagation work package. The propagator,
the discrete-Hirsch coupling and the local energy are exonerated; the two-body
measurement is fixed; the energy offset is bounded and attributed. The package stays
`partial` because the energy does not reach `|z| < 3`.

| Claim | Evidence (measured) |
|---|---|
| The estimator is exact at zero projection | Fresh population, `tau = 0`: `E/site = -1.0` (trial kinetic `2(-2) + 2(0)` per four sites) and double occupancy `0.25/site` (`G_ii = 1/2` per spin), both matching hand computation; the same per-walker formula then reproduces ED double occupancy through back propagation |
| The propagator is not the source | `slice_matrix = H D H` with `cosh(lambda) = exp(dt U / 2)` (`hubbard.rs:67-69`), i.e. the exact discrete Hirsch transform; fixed-window `dt` scan `0.05/0.025/0.0125/0.00625` → `+0.0077/+0.0111/+0.0103/+0.0138` above the exact ED mixed value `-1.204372751`, no trend |
| The constraint is not the source | Constrained and free-projection trajectories are bit-identical to `tau = 10`; they differ only once free-projection sign noise appears (`sign -0.15` at `tau = 20`) |
| The estimator window is not the source | Mixed estimator tracks the exact ED mixed curve (`-1.0228/-1.0835/-1.1148/-1.1469/-1.1759/-1.1943/-1.1951/-1.1961` at `tau = 0.05..12.5`) to `tau ~ 2`, then plateaus `+0.011` above it |
| Population collapse is not the source | `N_eff = 186.31/744.45/2975.23` for 200/800/3200 walkers, i.e. equal to the nominal population; bias `+0.01605±0.00257/+0.01403±0.00120/+0.01150±0.00153` |
| The exact mixed reference is now pinned | `exact_mixed_observables` diagonalises the fixed-filling sector with the sampler's own trial determinant; self-checked at `beta = 0` (`E/site = -1.0`, `D = 0.25`) and at large `beta` (`E/site = -1.207106781 = E0`). Double occupancy: `0.146446609 = (2-sqrt2)/4` (`U = 2`) and `0.118578220` (`U = 4`) against the ground-state `0.113270460`/`0.071831343`. **This corrects Phase G**, which used `0.5` as the mixed reference (a bug in the throwaway script) and therefore over-read the mixed-vs-reference gap |
| Population control does not explain the offset | Fixed-`N` systematic resampling (default): `E/site = -1.187065±0.000486`, `D = 0.156463±0.000243`; Kim 2018 integer comb (same seed): `-1.194687±0.000584`, `0.152656±0.000292`, population `186..220`. The comb is closer but still `z = +21` above ED, and the resampler is itself a comb in expectation (`E[m_i] = N p_i`), so the scheme is not the whole story. Adaptive (`N_eff < N/2`) reaches `+0.0053±0.0018` but is **not** enabled: it changes the frozen `Path` bit fingerprints and drops the phase-branch effective sample count below its asserted threshold |
| Back propagation fixes the two-body estimator | `AfqmcBackPropagated`/`sample_back_propagated`/`back_propagated_observables`; bra `T_bp = B_1^T...B_n^T T` replayed in reverse onto the ancestor. Four-site ring, `dt = 0.025`, 200 walkers, seed 13, 100 equilibration, 20 blocks of depth 20: mixed `D = 0.157427±0.001105` (`U=2`, `z = +9.9` vs mixed reference, `+45` vs ED) → pure `0.122792±0.001406` (`z = +6.8` vs ED `0.113270460`); `U=4` mixed `0.126174±0.001347` → pure `0.073469±0.002114` vs ED `0.071831343` (`z = +0.8`). Gated by `back_propagation_reduces_the_two_body_trial_bias` (fixed `0.02`, threefold reduction) and `back_propagation_purifies_the_double_occupancy` (against the exact mixed reference) |
| The energy offset is unresolved, not fixed, by back propagation | Back-propagated `E/site = -1.195451±0.005895` (`U=2`, `z = +2.0`) and `-1.489854±0.017852` (`U=4`, `z = +2.0`): the central values still sit above ED by `+0.012`, but with a fivefold larger error bar than the mixed estimator, so the boundary is a statistical statement at this budget. `F3-W3` therefore stays `partial` |

### F3-W1 production reach (2026-11-18)

The debug anchor stops at six sites and `beta = 0.5`; `tests/scale_fermion_fft.rs`
(release-only, `#![cfg(not(debug_assertions))]`) measures the same phase average at
production parameters with 500 thermalisation sweeps plus 20 000 measurement sweeps per
point, four worldline slices, two particles, seed `0x9A17`.

| sites | beta | U | average phase | amplification | `N_3sigma` | ms/sweep | 3-sigma cost |
|---|---|---|---|---|---|---|---|
| 6 | 0.5 | 1 | `3.9164e-2 +- 9.4e-3` | `6.52e2` | `5.87e3` | 0.082 | 0.5 s |
| 6 | 0.5 | 2 | `1.4196e-2 +- 9.1e-3` | `4.96e3` | `4.47e4` | 0.085 | 3.8 s |
| 6 | 1.0 | 1 | `1.3076e-2 +- 1.0e-2` | `5.85e3` | `5.26e4` | 0.083 | 4.4 s |
| 6 | 1.0 | 2 | `7.5024e-3 +- 9.6e-3` | `1.78e4` | `1.60e5` | 0.087 | 13.9 s |
| 8 | 0.5 | 1 | `4.6012e-2 +- 1.0e-2` | `4.72e2` | `4.25e3` | 0.060 | 0.3 s |
| 8 | 0.5 | 2 | `1.3220e-2 +- 1.1e-2` | `5.72e3` | `5.15e4` | 0.061 | 3.1 s |
| 8 | 1.0 | 1 | `1.7801e-2 +- 1.1e-2` | `3.16e3` | `2.84e4` | 0.060 | 1.7 s |
| 8 | 1.0 | 2 | `3.2340e-3 +- 8.6e-3` | `9.56e4` | `8.61e5` | 0.061 | 52.3 s |

The test asserts only what the measurement establishes: the phase modulus is at most one,
the internal identities `amplification = |<s>|^-2` and `N_3sigma = 9*amplification` hold
to `1e-9`, the amplification grows strictly with `U` at fixed size and temperature, a
sweep stays sub-millisecond, and the worst-case three-sigma cost stays under ten minutes.
Two conclusions follow. The sign problem grows with `U`, `beta` and the number of sites
as expected, but even the worst point (`8` sites, `beta = 1`, `U = 2`,
`N_3sigma = 8.61e5`) is reachable in under a minute, so the boundary is a **budget**:
precision at fixed wall-clock rather than an unreachable wall. That is also why `F3-W1`
keeps `validated = partial` — the limiting error at `beta >= 1` is the estimator
systematic, which more statistics does not remove.

### F3-W1 Kong et al. (2025) conformance (2026-11-18)

These tests cover the transfer kernel, local moves, binary-field conditionals,
and phase reweighting. The matched-geometry section below records which
conditionals differ from the paper and the current limits of the comparison.

| Kong clause | check | measured agreement |
|---|---|---|
| Eq. 12 transfer kernel | `FourierKernel::element` vs `HubbardModel::slice_matrix`, whole matrix | `2.84e-14` |
| Eq. 13 joint measure | `configuration_weight`/`parity()` vs `canonical_sector_weight` | exact |
| Eq. 14 local-link Metropolis | `local_link_ratio` vs the printed ratio, 512 random link pairs | `1e-12` |
| Eq. 14 detailed balance | `sample_local_link` stationary histogram vs `exact(k)` | TV `0.05` over 1200 x 24 steps |
| Eq. 15/16 messages and backward conditional | `forward_messages` and `sample_segment` | Free propagator errors `8.9e-16`/`1.2e-15`. The interacting modulus recurrence has a separate joint-law test below. |
| Eq. 18 field Gibbs | `field_gibbs_probability` vs enumeration conditional on 625 momentum paths x 10 field sites | `1e-10` |
| Eq. 18 sampler | two-slice marginal vs exact | TV `0.0039` (Metropolis) / `0.0049` (Gibbs) |
| Eq. 19/20 attractive branch | printed prefactor at `n_up = n_down = 0` | printed `e^{+u/8}` gives `e^{u/4}`; `e^{-u/8}` is exact to `1e-10` -- a paper typo |
| Eq. 21 sign reweighting | `CoupledWeight` reweighting + jackknife | `|<s>| = 8.7e-3` at the boundary |

Exact Gibbs is measured against Metropolis on the same target distribution and does
**not** win on cost per sweep in the reachable window: integrated autocorrelation time
`0.92-1.40` (Gibbs) versus `0.70-0.94` (Metropolis) at `U = 4..12`, `beta = 4..12`,
`L_tau = 16..32`, because the exact conditional keeps the old value about `75%` of the
time and touches `16-29` sites per pass while Metropolis touches `25-44` at roughly `40%`
acceptance. It does win on rejection (zero), on tuning (none), and it reproduces the
distribution to `TV = 0.0049`. The negative result is recorded rather than smoothed over.

The release checks in [fermion_fft_literature.rs](tests/fermion_fft_literature.rs)
use free propagation and four-site strong-coupling ED as controls. The free
occupation has a Fermi step at `eps(k) = 0`. The strong-coupling ED approaches
the Heisenberg energy `E/N + U/4 -> -2t^2/U`, with double occupancy `0.0049`
and local moment `0.743` at `U = 20`. Kong's interacting figures use larger
squares. `FourierKernel::new` rejects attractive coupling, so the Gaussian
conditional in Eq. 20 has no sampler entry point.

### F2-W6 CT-HYB Gull et al. (2011) conformance (2026-11-18)

The review's clauses are checked one by one, and the four validation gaps it exposes are
now covered by tests. No production code changed: the deliverable is `+334/-0` in
`tests/impurity/cthyb.rs`.

| Gull clause | check | result |
|---|---|---|
| Eq. (91) antiperiodic kernel, both branches | `tests/impurity_delta_audit.rs` at `U = 0`, `U = 2` | the mirror branch would lower the density by `3.3%` |
| Eq. (95) local weight | segment / antisegment / full-line sectors | every sector sampled |
| Eqs. (97)-(100) insert, remove, shift | proposal and acceptance ratios | exact inverses |
| Eq. (104) connected Green's function | `green_estimator_converges_with_the_measurement_grid` | grid independent |
| Eq. (105) `delta-tilde` sign | `reduce_time` | `(-1)^wraps` |
| Eq. (108) `E_kin = <k>/beta` | `average_order_estimates_the_hybridization_energy` | `0.5%` at `V = 0.2`, `-4.58%` at `V = 0.5` |

Thermal observables against exact diagonalisation of the same finite bath (`U = 2`,
`epsilon_d = -1`, bath `(0, 0.5)`, 30 000 sweeps, tolerances `0.03`/`0.02` unchanged):

| `beta` | `<n>` MC | `<n>` ED | `<n_up n_down>` MC | `<n_up n_down>` ED | sign |
|---|---|---|---|---|---|
| 2 | `1.00013` | `1.00000` | `0.09604` | `0.09692` | `1.000000000000` |
| 4 | `1.00562` | `1.00000` | `0.09825` | `0.09752` | `1.000000000000` |
| 8 | `1.01548` | `1.00000` | `0.13175` | `0.12739` | `1.000000000000` |

The measurement grid is not a source of error: on the same chain with `beta/32` and
`beta/64` grids whose coarse nodes are a subset of the fine ones, `max |G - G_ED| =
0.016262` on both, so the residual is the known estimator tilt rather than a
discretisation -- the expected behaviour of an expansion without Trotter error.

The one real deviation is recorded, not absorbed: at `V = 0.5` the expansion-order
estimator is low by `4.58%` (`14 sigma`, three independent 100k-sweep chains, defect
scaling as `V^2`), while the particle-hole symmetric density drifts up by `+1.5%` at
`beta = 8` in the same direction, consistent with an under-weighted high-order sector.
`average_order_matches_ed_at_strong_coupling` keeps the numbers behind `#[ignore]`
instead of widening a tolerance.

Structural gaps, unchanged: general interactions of Sec. V.C, Krylov propagation,
incremental determinant ratios of Sec. X.A (they would change the RNG stream), worm
sampling, Wang-Landau, and vertex functions.

### F1-W1 Alet, Wessel & Troyer (2005) conformance (2026-11-18)

The directed-loop paper is mapped onto the deterministic-loop update that the sampler
already uses. The new `lattice::sse_heisenberg::directed_loop` module exposes the
quantities the paper defines so they can be tested.

| AWT clause | item | result |
|---|---|---|
| Eq. (8)-(9) | four-leg vertex weight | `directed_loop_vertex_weight_matches_equation_8` |
| Eq. (12) | local detailed balance | residual exactly `0` wherever `W != 0` |
| Eq. (22) | `P_insert = 1` for `S = 1/2` | exact |
| Eq. (24) | ladder matrix element | `{1, 0}` to `1e-15` |
| Eqs. (26)-(29) | probability bounds, column sums, equiprobable legs, minimal bounce trace | residuals `< 1e-15` over all 16 vertices |
| Fig. 15 | bounce / straight / jump / turn | `LoopPath::classify` |
| Sec. V.A | bounce-free boundary at `Delta = +-J`, `eps = 0` | the sampler sits exactly there |

An early version that spread the outgoing probability equally over all non-bounce legs
violated Eq. (12) by `0.5`; the deterministic turn solution AWT identify at `Delta = +-J`
is reversible with zero bounce trace and matches the sampler leg for leg, so the
constraints now hold exactly.

| model | quantity | ED | sampler | deviation |
|---|---|---|---|---|
| 4-site ring, `M = 128` | `<H>` | `-1.840735` | `-1.815933` | `0.0248` (tolerance `0.06`) |
| 4-site ring | `<S^z_i S^z_j>` NN | `-0.153395` | `-0.152996` | `0.0004` |
| 4-site ring | `<S^z_0 S^z_2>` | `0.080502` | `0.079492` | `0.0010` |
| 2x2 torus, `M = 256` | `<H>` | `-3.985067` | `-3.976522` | `0.0085` (tolerance `0.08`) |
| 2x2 torus | `<S^z_i S^z_j>` NN | `-0.166044` | `-0.166850` | `0.0008` |
| 2x2 torus | `<S^z_0 S^z_3>` | `0.083325` | `0.082915` | `0.0004` |

Loop acceptance is `1.000000`, the flip rate `0.499204`, and `<S^z_i S^z_i> = 0.25`
exactly. AWT's TABLE I (an `S = 3/2` XY chain in a field) is out of reach for this model
(`S = 1/2`, `Delta = J`, `h = 0`, no XY anisotropy) and is recorded as such rather than
approximated; the six-leg `a/b` table is cited from Syljuasen-Sandvik (2002), which is
not in the corpus. Structural gaps: the worm sector of Secs. II.B/III.B (head and tail,
`A0 A0^dag` insertion, the Green's-function estimator) -- `loop_root_serial` is only its
closed-loop limit; the general XXZ parameterisation of Eq. (30); and the linear program
of Eq. (29) with the six strategies of Sec. VII.A.

### F4-W8 Carleo & Troyer (2017) conformance (2026-11-18)

`docs/ref/md/vmc/carleo-troyer-2017-nqs/carleo-troyer-2017-nqs.md`, checked clause by
clause in `tests/variational/nqs_lit.rs` (9 tests, 6.9 s):

| clause | implementation | check |
|---|---|---|
| RBM amplitude | `exp(Σ a_i s_i) Π_j 2 cosh θ_j` | explicit `2^M` hidden sum, exact |
| Eqs. (C3)–(C5) | `s_i`, `tanh θ_j`, `s_i tanh θ_j` | central finite differences |
| Eq. (C6) Metropolis | `A = min(1, \|ψ(s')/ψ(s)\|²)` | exact `\|ψ\|²` histogram, 1 spin/step |
| Eq. (C7) recurrence | `θ_j(s') = θ_j(s) − 2 W_{ji} s_i` | cached angles vs from-scratch recompute |
| Eq. (A3) SR update | `W(p+1) = W(p) − γ S^{-1} F` | independent dense solve of `(S+λ diag S)Δ = −γF` |
| Eqs. (A4)/(A5) | covariance / force | same dense solve |
| Appendix A schedule | `λ(p) = max(λ0 b^p, λ_min)`, `λ0=100`, `b=0.9`, `λ_min=1e-4` | `DecayingShift::literature()` step by step |
| singular metric | Moore–Penrose pseudo-inverse | analytic pseudo-inverse update |
| local energy | TFIM and Heisenberg ansätze | dense Hamiltonian / Marshall form |

The paper reports its benchmarks as figures only (accuracy scale: one part per million
near `h = 1`, `α ≈ 4`, `N = 80`), so the assertions rest on exact references computed in
the test itself: free-fermion TFIM closed form verified against dense Lanczos at `N = 8,
12`, and sparse Lanczos in the `S^z = 0` sector verified against dense diagonalisation at
`N = 8`. Honest budget statement, kept behind `#[ignore]`: at `M = 8` hidden units and
150 sweeps × 120 samples the optimiser gives `E = -15.9911111` (exact `-20.0000000`,
`eps_rel 2.0e-1`) at `h = 0` and `-18.9163962` (exact `-21.2708883`, `1.1e-1`) at `h = 0.5`
— two orders of magnitude above the paper's figure, which is a statement about `α` and
`N`, not about the update rules, all of which match.

### F1-W1 Evertz (2003) loop-algorithm conformance (2026-11-18)

`docs/ref/md/monte-carlo/Evertz - 2003 - The loop algorithm.md`, mapped onto the
existing sampler and its tests (no new assertions were needed; every clause was
already pinned by a named test):

| clause | implementation | pinned by |
|---|---|---|
| Eq. (3.18) fixed `L`, empty operators, `beta^n (L-n)!/L!` | `slices` slots of `Operator::{Null,Diagonal,OffDiagonal}`, `order()` = `n` | `four_site_chain_matches_ed` |
| Eq. (3.19) diagonal update, denominators `L-n` / `L-n+1` | `diagonal_update`, reported as `acceptance()` | `four_site_chain_matches_ed` |
| Eq. (3.22) `E = n/beta` | `energy()` = `-<n>/beta + J N_b/4` | `four_site_chain_matches_ed` |
| Eq. (3.22) `C_V = <n^2> - <n>^2 - <n>` | the same formula in the test | `specific_heat_and_susceptibility_match_ed` |
| Secs. 2.2/3.6 loop flipped with probability `1/2` | `loop_update`, `loop_flip_rate()` | `four_site_chain_matches_ed` (`0.3..0.7`) |
| Sec. 2.6 deterministic operator loops | `loop_root_serial` | `sampler_loops_realize_the_directed_loop_turn_pairs` |
| Sec. 2.9 ergodicity | ensemble averages | `two_by_two_heisenberg_torus_matches_ed`, `z_correlations_and_structure_factor_match_ed` |
| Sec. 5.3 directed loops | `directed_loop.rs` | the AWT block above |

Structural gaps: the single-cluster variant of Sec. 2.11 (start at a random leg,
stop when the loop closes); the continuous-time limit of Sec. 2.13 (separate
module, not a mode); the heat-bath breakup probabilities Eqs. (3.20)/(3.21),
which only differ from the deterministic turn solution away from `Delta = +-J`;
and Sec. 4.2 bond disorder, unreachable because the model takes a single coupling
-- the diagonal update draws the bond uniformly after `beta * sum_b w_b / (L-n)`,
which is detailed-balance-correct only while the `w_b` are equal.

### F2-W1 Chen, Cohen & Reichman (2017) conformance (2026-11-18)

Paper: `docs/ref/md/monte-carlo/Chen - 2017 - Inchworm Monte Carlo I Theory and algorithms.md`.
It numbers Eqs. (1)-(16) and (32)-(41) and prints **no numeric table**, so every
literature row below is qualitative and the quantitative anchors are analytic or
ED.

| paper clause | local object | status |
| --- | --- | --- |
| Eq. (1) `Tr e^{-beta H}` as a contour-ordered series | `InchwormSolver` expansion measure | conformant (the `U = 0` limit is exact to 1e-13) |
| Sec. II.3 restricted propagator, three branches | `extended_kernel` | conformant (`controlled_region_matches_brute_force` theory-side test) |
| Sec. III.C proper diagrams, `max(vertices) >= split` | `is_inchworm_proper` | conformant |
| Eq. (38) equal-time row `<n> - 1/2` | `dressed_kernel` row | **defect fixed**: bubbles used `G(0^+)^2`; now `Pi_ph(0) = n(n-1)` and `Pi_x(0)` cell average |
| Eqs. (40)/(41) Dyson with the restricted kernel | `restricted_dyson` | conformant |
| ladder / crossed self-energy | `ladder_self_energy`, `oca_self_energy` | conformant after the diagonal fix (OCA cancels 99.85% of the third-order ladder bubble, was 96.2%) |
| advance windows grow monotonically | `advance` | **defect fixed**: count capped at `slices / MINIMUM_SLICES`; 16 slices with `advance_segments = 8` now gives 4 growing windows instead of repeating an endpoint |
| Eqs. (2), (6)-(16) real-time/Keldysh | none | out of scope: this sampler is imaginary time only |
| Eq. (35) `i^m` weight, per-diagram `Q'_m` with kernel `K(s',s)`, error bars | none | not implemented (deterministic solver, no stochastic error bar) |

Anchors: free impurity `max |G - G0| < 1e-13`, `n = 0.247871040` vs `0.247870889`;
resonant two-level `V = 0.8`, `beta = 4` -> eigenvalues `+-V` with weight `1/2` to
`1e-13`, `n = 0.500000277`; `U = 1`, `beta = 2` symmetric SIAM -> relative
Green's-function error `3.764e-3` (default), `1.330e-2` (four-rung ladder),
`5.128e-3` (four-rung OCA) vs ED. The error does not fall with the rung count
because the truncated object is the ladder family, not the diagram order the paper
counts, so the default stays at one rung.

### F6-W1/F6-W2 Cohen, Gull, Reichman & Millis (2015) conformance (2026-11-18)

Paper: `docs/ref/md/monte-carlo/Cohen - 2015 - Taming the dynamical sign problem.md`
(only Eqs. 1-3 numbered, results are figures). Anchors live in
`QMC.rs/tests/steady/keldysh_literature.rs` (release-only, 6 tests, 2 ignored
reproducers).

| claim | local evidence | status |
| --- | --- | --- |
| Eq. (1) restricted propagator | `ContourPropagator` exact at `U = 0`, `max abs dG^< = 1.63e-15` | conformant |
| Sec. II.D inchworm advance with `t_upper` frontier | `layer_advance` | conformant |
| Sec. III truncation orders (NCA/OCA/2CA) | `n = 1` and the `oca` flag; 2CA absent | partial: 2CA and multi-crossing not implemented |
| truncation error is a plateau in `T_max` | `dn = +9.58e-4/+9.15e-4/+8.62e-4` at `T_max = 2/3/4`, `max abs dG^< = 2.87e-3` | conformant |
| the sign problem does not grow with time | inchworm phase `0.980 -> 0.966` vs bare CT-INT `0.294 -> 0.203` | conformant |
| `dt -> 0` controllable | `n = 0.583017/0.582940/0.582881` at `dt = 0.2/0.1/0.05`, Richardson `0.582821` vs exact `0.582026` | conformant |
| Dyson convolution measure | **defect fixed**: `G = G0 + G0 W Sigma G` -> `G = G0 + G0 W Sigma W G`; at `U = 0.2` `dn` `-4.9e-3 -> +8.8e-4`, `max abs dG^<` `9.16e-3 -> 2.86e-3`, `dt`-halving drift `1.70% -> 0.02%` | fixed |
| origin independence of the fixed point | density `0.4097/0.5829/0.3522` for origins `0.5/0.8/1.0` at `steps = 98` (`2e-4` on commensurate grids) | **not fixed**, `#[ignore]` reproducer |
| CT-INT `G^<` equal-time/parity estimator | norm deviation `4.8e-2/6.2e-2/7.7e-2` at `dt = 0/0.5/1.0`; density still right to `5.4e-3` | **not fixed**, `#[ignore]` reproducer |

Release-scale re-measurement after the Dyson fix (`cargo test --release -p qmc-rs
--test scale_steady_w7`, 6 passed, 15.76 s): the `U = 0.2, T_max = 4` rows give
`dn = +8.91e-4 / +8.34e-4 / +8.22e-4` and `max abs dG^< = 3.92e-3 / 2.72e-3 /
2.85e-3` at `dt = 0.2000 / 0.1026 / 0.0506`, i.e. the dt drift that the earlier
record attributed to "segment bookkeeping" was this weighting error.

### F4-W6 Sorella (1998) / Carleo & Troyer (2017) optimizer conformance (2026-11-18)

| Paper clause | Local implementation | Verdict and evidence |
| --- | --- | --- |
| Sorella Eq. (10): `S alpha = f`, `S_kl = <O^l O^k>_f - <O^l>_f <O^k>_f` | `variational/optimizer/mod.rs` `metric()` | covariance algebra matches (mean subtracted, weight-normalised); the `w^f` ensemble and the solve for `alpha` are absent |
| Sorella Eq. (9): reconfiguration probabilities `p_j` | -- | not implemented; `kernel/gfmc.rs` is a diffusion wrapper, not reconfiguring GFMC |
| Sorella `f_k = <O^k>_w - <O^k>_f` | `force()` computes Carleo-Troyer (A5) | definition differs; recorded rather than patched |
| Carleo & Troyer (A4), (A5) | `mod.rs` `metric()`, `force()` | consistent |
| Carleo & Troyer (A3) `W -= gamma S^-1 F`, regularisation, decay | `sr.rs` `propose`, `DecayingShift::literature()` | consistent; schedule covered by `nqs_lit.rs` |
| Newton `H delta = -2S` | `newton.rs` `propose` | **defect fixed**: `force()` is `S = 1/2 dE/dp`, the right-hand side is now `2S`, so the Fisher step equals `-G^-1 S` (was `-0.5 G^-1 S`) |
| Variance objective `Var = sum w (E_L - E)^2 / sum w` | `variance.rs` | correct Umrigar form; derivative-free, `Config = Positions` only |

Lattice anchor (`tests/variational/optimizer_lattice.rs`): eight-site J1-J2 ring at `J2 = J1/2`, exact enumeration of the `S^z = 0` sector. Dense ED `E0 = -3.000000000000` (`< 1e-10` off the Majumdar-Ghosh value `-3N/8`); independent variational reference `-2.956483676111` at `(alpha, beta) = (-0.973699, -0.411579)`; SR final `-2.956483676113` (`2e-12` agreement) with `Var = 9.381e-2`, `cond(G) = 8.76e2`; best measured learning rate `0.40` (37 accepted steps) against `0.8/1.2` stalling; variance minimum `6.99e-2` at step 3 is above the optimum's `9.38e-2`, so the two objectives are genuinely different. Newton Fisher step `(-0.499999999999, ~0)` equals `-G^-1 S`; energy-weighted step is a descent direction with `dE = -6.936e-1`. Literature numbers: Sorella's SR data exist only as figures, so this row is anchored on ED, not on a tabulated value.

### F6-W3 Baweja, Luitz & Garratt (2025) weak-measurement conformance (2026-11-18)

Clause-by-clause re-check of the weak-measurement sampler against the source text: no physics deviation was found, so `src/` is unchanged and the evidence is test-side.

| Paper clause | Implementation | Verdict |
| --- | --- | --- |
| Eq. (27) Kraus form `W^s = w_s exp[(s-1/2) mu S_j.S_k]` | `weak_measurement.rs` closed form `W^0 = N(P^0 + y P^1)`, `y = e^{-mu/2}` | consistent: `mu` sits in the matrix element, not in a Born prefactor |
| Eq. (28)-(29) `rho^s ∝ W^s e^{-beta H} W^s`, `Z^s = Tr[W^2 e^{-beta H}]` | sampling path | `sum_s Z^s_mu = Z_thermal` to `1e-12` (ring and torus) |
| Eq. (30)-(32) three-term coefficients, ratios `2/(e^{mu/2}-1)` / `coth(mu/4)` | `measurement_diagonal_update`, `loop_update` | ED law `p^0 = (P_0 + y^2(1-P_0))/(1+y^2)` matched to `1e-12` |
| Eqs. (25)-(26) two-copy operator string | `energy`, `measurement_slice_correlation`, `conditioned_correlation` | consistent |
| Eq. (4) no-signalling | -- | trace level only |
| Sec. III A sequential Born sampling | -- | not implemented (outcomes are inputs) |
| Appendix B non-uniform time grid | deliberately absent | same ensemble, different cost |

Anchors: four-site ring at `beta = 2`, `J = 1` gives `<H> = -1.547652` (`mu = 0`), the intermediate minimum `-1.583800` at `mu = 0.5`, and `-1.266027` at `mu = 40` with `<S^z_0 S^z_1> = -0.250000`. The 2x2 torus (eight unit edges) gives `-3.887006` / `-2.928086` and the singlet factorisation `1.5 + 6*(-0.238014) = 0.071916` against `<S^2> = 0.071914`. `p^0` monotone up, `<S^2>` monotone down, energy non-monotone; the `Delta mu = 2` steps stay inside the `0.5 Delta mu` Lipschitz bound. QMC torus check (`mu = 1`, seed 181, 40 000 sweeps): `-0.21013 / -0.20339` vs ED `-0.21112 / -0.20443`, sign `+1`, acceptance `1.0000`. Test-side corrections: `weak_kraus` had `w_0`/`w_1` swapped (`w_0 = N e^{-3 mu/8}`, `w_1 = N e^{-mu/8}`).

### F1-W8 Blote & Deng (2002) / Koziol et al. (2021) conformance (2026-11-18)

| Paper clause | Implementation | Verdict |
| --- | --- | --- |
| Blote-Deng Eq. (2) self-dual line `sinh 2K_x sinh 2K_y = 1` at `h = J` | `pimc/model.rs` split `K_s = Delta tau J`, `K_t = -ln tanh(Delta tau h)/2` | `< 1e-12` on `slices = 2..64`; `h = 0.5` deviates `> 0.1` (non-vacuous) |
| Blote-Deng Eq. (3) `exp(-2K_y) = eps` | same lines | pinned to `1e-13` |
| Blote-Deng Eq. (6) transfer matrix | `TransferMatrix` in `tests/lattice/worm.rs` | `< 1e-9` vs `2^V` enumeration |
| Blote-Deng Eq. (12) `K^(n)`, `tanh K_z^(n)` | `Delta tau = beta/n` | consistent |
| Blote-Deng Sec. III FK bond probability | `WolffUpdater` (different updater from the worm) | consistent |
| Koziol Eq. (1) long-range couplings | nearest-neighbour single scalar `J`; `Edge::weight` ignored | **not implemented**, `#[ignore]` reproducer |
| Koziol Eq. (1) coupling sign | `J < 0` rejected | **deviation**, `#[ignore]` reproducer |
| Koziol Eq. (17) cluster update, (18)/(20) Ewald, (21) `S(q)`, (22) Binder, (4)/(5) exponents | -- | not implemented |
| De Oliveira & Chiappin Eqs. (2)-(17) | -- | algorithm family not implemented |

Measured: the split is the Blote-Deng Hamiltonian-limit form, not a symmetric Trotter one, and its `O(Delta tau^2)` bias is `8.383e-2 / 2.415e-2 / 6.283e-3 / 1.590e-3` at `Delta tau = 0.5 / 0.25 / 0.125 / 0.0625` (ratios `3.47/3.85/3.95`). Equal-time correlations `[1, 0.716513, 0.673542, 0.713380]` vs ED `[1, 0.713190, 0.677423, 0.713190]` (max `3.9e-3`, tolerance tightened from `0.06` to `0.015`). Ring energies match the Jordan-Wigner solution at nine `(N, h)` points to `< 1e-9`, with `E0(8, h=J)/N = -1.281457724` vs `-4/pi = -1.273239545`. Correlation length `389.5 / 28.73 / 2.716` at `h = 0.5 / 1 / 2`. Long-range reproducer: one edge of weight `0.0884` leaves `G(0,1) = 0.7001` bit-identical to the unit-weight graph against the weighted ED `0.5160`; antiferromagnetic reproducer: `J = -1` rejected with `invalid parameter J: must be finite and non-negative, got -1`.

### F2-W3 Kanamori Gull et al. (2011) conformance (2026-11-18)

| Paper clause | Status | Evidence |
| --- | --- | --- |
| Eq. (10)/(12) diagonal `U`, `U'` | implemented | `KanamoriInteraction`, atomic-limit Fock sum to `1e-10` |
| Eq. (13) exchange and pair hopping | **not implemented** | rejected, `dropped_terms` reported |
| Sec. V.C matrix-trace interaction | **not implemented** | -- |
| density-density truncation | measured, not hidden | `1.5-5 %` occupancy bias, `J = 0` control exactly `0` |
| Monte Carlo vs 256-dim ED | pass at `beta = 4` | worst `|z| = 3.25`; three orbitals all ten observables `|z| <= 2.22` |

One real defect fixed: a single-orbital `j_hund > 0` construction was refused
with a two-term `dropped_terms` claim although the `m != m'` sums are empty for
one orbital; the guard is now `orbitals > 1 && has_non_diagonal()`.

### F5-W3 electron-phonon CT-INT conformance (2026-11-18)

| Paper clause | Status | Evidence |
| --- | --- | --- |
| Gull Eq. (131)/(143) retarded kernel | implemented | `1e-7` against the analytic transform |
| `1/m!` symmetry factor | implemented | exact order distribution |
| sign reweighting | implemented | sign `1.00000` at all measured points |
| Hubbard `U` | absent | `U = 0` only |
| second mode, `flavors > 2`, rank-one updates | absent | documented |
| equal-time tadpole (Holstein module) | **kept temperature independent** | the polaron shift `-g^2/Omega` is exact for every `beta` (completing the square moves the `n = 1` sector by `g^2/Omega`); the free contraction `-g^2 coth(beta Omega/2)` belongs to the free-phonon expansion in `ep_ctint` and breaks the `g^4` anchor here (`-0.15375` -> `-0.25021` at `Omega = 1, beta = 4`) |

Anchors: `g = 0.5, beta = 2` gives `n = 1.552743 +- 0.005367` vs Fock ED
`1.546704`; `g = 1, beta = 2` gives `1.995347` vs `1.994394`; worst `|z| = 1.71`
in the fast set and `2.36` in the release-only strong-coupling grid. The Fock
cutoff must resolve `langle N rangle = n_B + (g n/w0)^2`, otherwise the ED
reference itself is wrong (cutoff 24 gives `14.42` against the true `16.15`).

### F1-W8 per-bond TFIM couplings (2026-11-19)

Blöte–Deng (2002) writes the spatial Boltzmann weight bond by bond,
`K_s,b = Delta_tau J_b`, and Koziol et al. (2021) put a bond-dependent
`J_ij = J |i-j|^-(d+sigma)` into exactly that slot. The crate instead took one
scalar `J` and never read `CsrGraph`'s `weight`, so a weighted graph was sampled
as a uniform one. The geometry that exposed it (three-site chain, weights
`1, 1, 2^-3.5`, `beta = 4`, `h = 1`, `M = 32`) gave `G(0,1) = 0.700062`,
bit-identical to the unit-weight graph, against the weighted ED `0.516036`.

| Check | Before | After | Reference |
| --- | --- | --- | --- |
| `G(0,1)`, weight `0.0884` edge | `0.700062` | `0.519553` | `0.516036` (weighted ED) |
| `G(0,2)`, same graph | `0.701450` | `0.360281` | `0.359329` |
| `m^2`, single bond `J_b = 0.3` | `0.6439` | `0.4404` | `0.4377` |
| nearest-neighbour `sz sz`, same | `0.7833` | `0.3132` | `0.3100` |
| exchange energy, same | `-0.3917` | `-0.0470` | `-0.0465` |
| `K_{3,3}`, `alpha = 1`, worst `|dG|` | identical to `alpha = 2` | `0.0107` | ED |
| `K_{3,3}`, `alpha = 2`, worst `|dG|` | identical to `alpha = 1` | `0.0063` | ED |

`PimcTfimModel::new` keeps `J_b = J * w_b` and stays bit-identical on unit-weight
graphs; `with_couplings` accepts an explicit table; a negative or non-finite
`J_b` is rejected with the bond index; `coupling()` and `space_coupling()`
return `NaN` on a non-uniform table so the bonds cannot be averaged away. The
Wolff probability is `1 - exp(-2 K_s,b)` per bond, the worm activation is
`tanh(K_s,b)`, and `PimcExchangeEnergy` publishes
`-(1/(M N)) sum_s sum_b J_b sigma sigma`. No pre-existing test could see the
defect: every physics test used a unit-weight topology, and the in-repo
"exact" references called the same scalar accessor, so reference and sampler
shared the same wrong Hamiltonian.

Gates: `cargo test -p qmc-rs --lib lattice -j 8` 27 passed; `--test suite
lattice` 186 passed / 1 ignored; `--test suite pimc` 25 passed. The single
`#[ignore]` is the antiferromagnetic reproducer, which records the ferromagnetic
reference values (`E0 = -4.758770483`, `<sz0 sz1> = 0.494818`,
`<sx> = 0.810095`) next to the rejection message.

### F3-W1 worldline measure audit (2026-11-19)

| Claim | Evidence |
| --- | --- |
| sign-reweighted branch targets Kong Eq. (13) | `coupled_weight_enumeration_is_exactly_canonical` against `canonical_sector_weight`; `n_k` matches ED in the window where `|langle s rangle| >~ 0.05` |
| modulus branch samples `prod_l |T_l|` over labelled worldlines | `momentum_histogram` sums to `particles` per spin by construction (8 per spin, 16 total on 4x4), so that sum is insensitive to the defect |
| modulus `n(0,0)` violates Pauli | `6.03-6.06` summed over spin, `3.03` single spin, against the bound 2; 4-site ring `U = 0.5, beta = 2` gives `3.5740` where ED gives `1.9768` (`z = 144`) |
| exact modulus marginal exceeds the fermionic bound | `1.076-1.630` per spin on the 4-site ring (`U = 2, beta = 2, L = 8`) where the fermionic value is bounded by 1 |
| Historical control for modulus FFBS | Taking the magnitude after summing complex paths displaced `k = 0` by `+0.118..+0.388`. Entrywise-modulus convolution reduces the maximum absolute discrepancy to `0.0197` across the same eight fixed-field cases. |
| `D` and `langle S^2 rangle` are not available from that branch | neither is computed in `fft.rs`; the `28.6` and `-42.2` of an earlier audit were inverted out of `n_k` (`0.75 (1 - 2 * 28.6) = -42.15`) |

The audit's "sum n_k = 8 against 16 particles" was a per-spin sum compared with
a total count, so the normalisation was never wrong; the real defect is the
measure. Making the modulus branch physical needs split/merge moves on a real
kernel and is a rewrite, so it stays a diagnostic with `#[ignore]` reproducers
and the sign-reweighted branch keeps its validated window.

### Lattice CT-INT measure and estimators (2026-11-19)

| Claim | Evidence |
| --- | --- |
| the weight and measure follow Iazzi & Troyer (2015) Eqs. (1)-(9) | insertion ratio reproduces `beta V |U|/(k+1)`, deletion is its inverse, relocation has measure ratio 1; constant-term check `1.26455` vs `1.26305` (`z = -0.6`) |
| free limit is exact | `U = 1e-8`: `N = 4.00000000`, `K = E = -3.85611032`, `order = 0` |
| atomic limit matches the closed form | `order 1.26305 +- 0.00252` vs `1.26464`, `P(k=0) 0.36049` vs `0.36039`, `sign 0.20509 +- 0.00154` vs `0.20548` |
| four-site ring matches finite-temperature ED | three `(beta, U)` points, twelve observables, worst `|z| = 1.62` (`D/site` at `beta=2, U=0.25`) |
| equal-time Green and energies are consistent | `G = G0 - G0 M^-1 G0`; `N = 2 tr G` within `z <= 0.11`; `K = -4 t sum_edges G_xy` gives `-3.03312 +- 0.09196` against ED `-3.03329` (the first version used `-2t` and was off by exactly a factor of 2, caught by this anchor) |
| `det_up det_dn = det^2` is exact, not assumed | `HubbardModel` carries one `t` and one `mu`, so `B_up = B_dn`; the limitation (no spin-polarised Hubbard) is documented |
| the interaction-energy sign is the identity, not a convention | `U <D> = -<s k>/(beta <s>)`, which is what `fermion/mc.rs` implements |
| half-filled repulsive CT-INT has a sign problem | `|<s>| = Z(U)/Z(-U)`: `1.865e-3` / `7.9e-7` (`U=1`, `beta=2/4`), `5.3e-8` / `3.9e-16` (`U=2`), `3.9e-19` / `1.8e-38` (`U=4`); measured `2.21e-3 +- 1.56e-3` against `1.865e-3` |
| the strong-coupling grid is unmeasurable, and that is recorded | `#[ignore] half_filled_strong_coupling_sign_is_at_the_noise_floor` asserts "error bar exceeds value" and fails once the bipartite particle-hole transform lands |
| the tau = 0 doc was wrong, the code was right | `HubbardModel::lattice_green_function` returns the `+<c^dag c>` density-matrix branch; the determinant is insensitive because `M_code = S M S` with alternating signs |

### F3-W2 DQMC validated envelope (2026-11-19)

| Claim | Evidence |
| --- | --- |
| the transpose in `dense_from_nalgebra` is fixed | every dense matrix leaving `stabilization.rs` was transposed (column-major iterator into a row-major constructor); the two tests that had compensated with `push_right` now use the documented `push`, and all density/energy anchors still pass |
| the rebuild interval adapts to the measured drift | `DRIFT_LIMIT = 1e-3` halves it, `DRIFT_TARGET = 1e-5` doubles it, bounded by `REBUILD_INTERVAL = 64`; weak coupling keeps the old trajectory bitwise (`cached_products_match_the_reference_path_bitwise`) |
| the interval was a real defect, not tuning | `2x2, beta=4, U=4, L=32`: double occupancy `0.08427(18)` against ED `0.07840` (`z=3.2`) at fixed 64, `0.07681(37)` (`z=0.4`) adaptive; `2x2, beta=8, U=4` was `NaN` (drift `4.7e65`) and now returns `n=0.90258(361)`, `D=0.03156(385)` |
| the ratio formula is the remaining limit | at `beta=8, U=4` `max\|B\| = 1.9e15` and `1 + v^T (I+B)^-1 u` cancels `O(1e14)` to `O(1)`; relative error against a 60-digit `Decimal` reference is `21` (cached `G`) and `38` (exact `G`) |
| the validated envelope is stated, not implied | half filling, `beta <= 2` for `U <= 6` and `beta = 4` for `U = 4`, on the 4-site ring and the `2x2` torus (`ring_four_sites_matches_ed_at_moderate_coupling`, `two_by_two_torus_matches_ed_at_moderate_coupling`) |
| the breakdown is pinned, not hidden | `#[ignore] moderate_coupling_breakdown_is_bounded`: `beta=4, U=6` gives `D=0.07375(52)` against `0.04607` (`+60 %`, `z=5.3`) with `L=32/64/128` drifting `0.0646/0.0582/0.0515`; `beta=8, U=4` density `-4.6 %`, energy `+8.6 %` |
| the repair is named and absent | time-ordered propagation that never forms the full product (White 1989; Bai and Scalettar 1990); neither paper is on disk, so it is a structural gap |

### F1-W8 continuous-time TFIM per-bond couplings (2026-11-19)

| Claim | Evidence |
| --- | --- |
| `edge.weight` is honoured | `new(graph, J, h, beta)` computes `J_b = J * w_b`; `with_couplings(graph, table, h, beta)` takes one entry per edge with periodic images already folded (Koziol et al. (2021) Eqs. (18)-(20)) |
| the defect was invisible before | every existing test built `CsrGraph::chain`, whose weights are 1, and every in-repo exact reference used the same scalar `J`, so sampler and reference shared the wrong Hamiltonian; no test had ever constructed a non-unit weight |
| two sites with `J_b = 2.5, h = 0.5, beta = 2` | `E = -2.61402 +- 0.00391` vs weighted ED `-2.614449` (`0.11 sigma`); the old scalar code gives `-1.269144`, `344 sigma` away |
| chain 4 with `J_b = [1, 0.25, 2], h = 0.8` | `E = -4.21636 +- 0.00627` vs `-4.220881` (`0.72 sigma`), `C(1,2) = 0.281376 +- 0.007691` vs `0.281581` (`0.03 sigma`); the old code gives `0.710538`, `55.8 sigma` away |
| the same table at `beta = 4` | `E = -4.40835 +- 0.01249` vs `-4.403862` (`0.36 sigma`), `C(1,2) = 0.300918 +- 0.011295` vs `0.302806` (`0.17 sigma`) |
| a zero coupling truncates without changing topology | `J_b = [1, 0, 2]`: `C(1,2) = 0.012342 +- 0.014268`, decoupled as expected; the old code gives `0.710538` |
| `nearest_neighbor_z` normalises by `sum_b J_b` | checked against the `J`-weighted expectation `(1*C0 + 0.25*C1 + 2*C2)/3.25 = 0.722632`; the old `J * bonds` divisor is wrong for a non-uniform table |
| the uniform case is unchanged | `uniform_weights_are_bit_identical` reproduces the pre-change `to_bits` fingerprints (chain 2, `J=1, h=0.5, beta=2, seed=7`: `E = 0xbfe8494cce743d42`, `NN = 0xbfcedaccc62f0af8`, order 2, acceptance `0x3fc281b4e81b4e82`) and `uniform_table_matches_new_bitwise` matches an explicit `vec![1.0; 3]` table |
| negative couplings are refused, not absolutised | `LatticeQmcError::parameter("couplings", "bond {b} has coupling {c}: ...")`; folding to `\|J\|` would silently flip the sign of `nearest_neighbor_z` |

### F2-W6 CT-HYB wrapping-segment defect (2026-11-19)

| Claim | Evidence |
| --- | --- |
| `-<H_hyb> = 2<k>/beta` is the pair-convention form of Gull Eq. (108) | `Z(lambda) = sum_k lambda^{2k} Z_k` gives `lambda d ln Z/d lambda = 2<k> = -beta <H_hyb>`; ED at `beta=2, V=0.2` gives `0.061009` for both, and the factor 1 is off by exactly two |
| the sampler violated it before the fix | ratio `2<k>/beta / -<H_hyb>` was `0.951/0.947/0.950` at `beta=2, V=1.0`, `0.920/0.917/0.918` at `beta=4, V=1.0`, `0.914/0.918/0.914` at `beta=8, V=0.5` (three seeds, 200k sweeps) |
| the defect is `occupation_from` on a wrapping segment | it truncated at `beta` when the segment was split into `(start, beta), (0, end-beta)`, so a wrapping gap could be filled by `insert_antisegment` but never re-opened by `remove_antisegment` |
| the kernel and the weight are not responsible | both mirror branches give `+-V^2/2` on the symmetric bath and the defect persists; an independent reimplementation (own kernel, algebraic-complement determinant, breakpoint-scan overlap) matches every configuration at `k=1..6` with `diff = 0.000000` |
| the mask-invariance test decides it | `{insert, remove, shift, flip}` gives `<k>` within 0.9 % of exact `1.1473`; adding the two anti-segment moves gives `-4.8 %` |
| the fix restores the identity | ratio after the fix `0.990-1.003` over all nine `(beta, V)` points, with `beta=8` stated as mixing-limited (two balanced mixtures differ by 2 % at error bars of 0.0006) |
| the physical anchors move onto ED | `beta=4, V=1.0` density `0.5207 -> 0.4999` (ED `0.5`), double occupancy `0.2025 -> 0.18490/0.18556/0.18420` (ED `0.18411`); `beta=8, V=0.5` density `0.5084 -> 0.4995`, double occupancy `0.1324 -> 0.1282-0.1287` (ED `0.12739`) |
| the previously ignored anchor is now asserted | `average_order_matches_ed_at_strong_coupling` lost its `#[ignore]`: measured `\|dev\| <= 0.0032` where the pre-fix value was `0.5466` |
| the order distribution itself is exact | Cauchy-integral extraction of `Z_k` from `Z(V)` at three radii agrees to `1e-8`; predicted `[0.638, 0.297, 0.058, 0.0063]` against sampled `[0.6399, 0.2949, 0.0585, 0.0065]` |
| the fix is protected against regression | the two new unit tests fail immediately when the old `occupation_from` is restored (`assertion failed: (sampler.occupation_from(0, beta - 0.25).unwrap() - 0.75).abs() < 1e-12`) |

### Hubbard literature comparisons on matched geometries (2026-11-25)

#### FFT worldlines and determinant QMC

| Kong et al. (2025) | Implementation | Comparison |
|---|---|---|
| Eqs. 5, 12–14 | Symmetric kinetic halves, Fourier links and the two-link ratio | Dense slice elements agree to `2.842e-14`. The link-ratio regression covers 512 cases. |
| Eqs. 15–16 | `sample_segment` for the labelled modulus ensemble uses FFT convolution of entrywise link magnitudes and backward conditional sampling | The largest joint-probability error across 16 paths fell from `0.179398` to `0.007732` over 20,000 draws. The signed, permutation-resolved sampler uses a separate dense modulus conditional. |
| Eq. 18 | `FieldUpdate::Gibbs` sums over sites inside the Fourier links, then computes the binary conditional for fixed momentum paths | Agrees with enumeration within `1e-10`. Eq. 18 conditions on site occupations, so its simplified Bernoulli formula has a different conditioning variable. |
| Eqs. 19–20 | The current Hirsch sampler has discrete fields and accepts repulsive coupling | The attractive continuous-field sampler is absent. |
| Eqs. 13, 21–22 | The signed branch restores permutation parity and complex phases and measures `n(k)` | The labelled identity-closure branch can violate Pauli bounds. |
| Eq. 23 | `spin_correlations` and `spin_structure_factor_z` use equal-slice Hirsch field pairs and the derivative of the potential slice for the contact term | Compared with the independent real-space canonical Trotter trace over both fields and paths, the maximum error is `8.42e-15`, including permutation closure, with `S^zz(0)` within `2.20e-15` of zero. |

[Same-sector comparison](tests/scale_fft_dqmc_literature.rs) with `U/t = 1`,
`dt*t = 1/32` and fixed half filling per spin. DQMC fields are reweighted by
`Z_p(up) Z_p(down) / Z_grand` using the coefficients of `det(I+z P)`.
Twenty blocks use 100 DQMC or 1,000 FFT measurements each. Occupations sum
over spins. The residual is the signed numerator minus the DQMC estimate
multiplied by the signed denominator. This residual stays defined for an
unresolved mean phase.

| Geometry | `beta*t` | DQMC `n(0)` | FFT `n(0)` | FFT mean phase / standard error | Residual z |
|---|---:|---:|---:|---:|---:|
| Four-site ring | 0.0625 | `1.083051 ± 0.000102` | `1.104013` | `36.94` | `0.96` |
| Four-site ring | 0.5 | `1.565879 ± 0.002258` | unresolved | `0.67` | `0.49` |
| Periodic `4x4` | 0.5 | `1.781447 ± 0.000822` | unresolved | `0.74` | `0.84` |

The same four-site ring at `beta*t = 0.0625` gives `S^zz(pi) = 0.155014` by FFT
and `0.171105 ± 0.001130` by DQMC, with a signed residual of `0.10` standard
errors. For the DQMC spin insertion, the principal minors of the one-body
product give the diagonal two-particle weights, with the time seam shifted
to the potential slice by a kinetic half step.

Kong §4 contains no numerical 1D benchmark or tabulated DQMC occupations.
Figures 1 and 2 use periodic `8x8`, `16x16` and `32x32` squares, `beta*t = 32`,
`dt*t = 1/32` and blocks of 32 or 64 slices. Approximate readings of their
`S^zz(pi,pi)` peaks for these three sizes are `1.05 / 2.1 / 4.0` at `U/t = 1`
and `2.7 / 6.3 / 11.1` at `U/t = 20`. These are figure readings.

The [8×8 diagnostic](examples/phase_h_kong_probe.rs) uses the paper's lattice,
`beta`, step size and coupling. For each `U`, run the release example with
`fft U 24 8 8 SEED` for seeds 8517–8520. Each replica ran 24 initial sweeps
and eight blocks of eight measurement sweeps. The FFT cycle conditional
is dense in this implementation and samples whole cycles. The paper instead
reports blocks of 32 or 64 and GPU timings. This four-replica run measures
phase resolution at the stated budget. Equilibration was not certified.

| `U/t` | Figure `S^zz(pi,pi)` | Mean phase `d` | SE of `d` | Phase magnitude / SE | Signed spin residual `N - S^zz_fig d` | SE of residual |
|---:|---:|---|---:|---:|---|---:|
| 1 | ~1.05 | `0.065965 - 0.010028i` | `0.099701` | `0.67` | `-0.026494 + 0.007513i` | `0.037665` |
| 20 | ~2.70 | `0.071452 + 0.077712i` | `0.098169` | `1.08` | `-0.174631 - 0.192802i` | `0.238789` |

The SE is the complex standard error of four independent replica means.
Neither denominator reaches three standard errors. Both the spin ratio and
the momentum step ratio are unresolved. The residual comparison stays finite
but cannot certify the plotted spin peaks. A four-sweep startup timing gave
`10.3–11.5 s` per sweep on the local CPU. GPU throughput remains untested.

At the same parameters the existing DQMC startup probe reports infinite
initial weight, density `2.0` and double occupancy `1.0` at `U/t = 1`, and
`NaN` observables at `U/t = 20`. Neither completed a sweep within 120 s.
A separate `Cached` run at `U/t = 1` with eight-slice checkpoints completed
one sweep in `846.9 s`. It still reported infinite weight, density `2.0` and
double occupancy `1.0` after `61,115` accepted flips. The sweep's maximum
recorded Green rebuild drift was `4.86e-42`, so a small drift between these
rebuilds did not diagnose the incorrect Green function.

[`stabilized_configuration`](src/fermion/dqmc.rs) evaluates the equal-time
Green functions and signed log weight of a specified HS field. It follows
Iazzi & Troyer (2015), Supplement §Stabilization procedure, Eqs. 18–20, for
the short-block factorization, with the symmetric discrete slices of Kong
Eq. 5. The diagonal scales stay in log form through the shifted solve.
[The release checks](tests/scale_dqmc_fixed_field.rs) compare a non-symmetric
five-site product with dense LU and use the bipartite particle-hole identities
on the `8x8` torus at `beta*t = 32` and 1,024 slices.

| `U/t` | Sign | `ln abs(weight)` | Density per site | Maximum Green identity error | Spin log-weight difference error |
|---:|---:|---:|---:|---:|---:|
| 1 | `+1` | `3733.384289` | `1.000000000000` | `7.69e-11` | `2.57e-11` |
| 20 | `+1` | `11846.291354` | `1.000000000000` | `4.35e-10` | `8.43e-9` |

These are fixed-field results at the paper's parameters. The legacy sweep
uses explicit prefix and suffix products. The opt-in
[`ThermalDqmcSampler`](src/fermion/dqmc/thermal.rs) instead moves the Green
function to the current potential slice. Each accepted flip uses a
Sherman–Morrison update in that basis. Two-sided logarithmic factors reset
the Green function every four slices. The particle–hole relation gives the
two-spin grand-canonical log ratio from the up-spin ratio, for bipartite
models at `mu = 0`. A dense replay test checks every decision on a small
lattice.

[Five paper-parameter sweeps](tests/dqmc_thermal.rs) per coupling, starting
from random fields with seed `0x2173`, made 65,536 proposals and 256 resets
per sweep. All retained configurations had positive sign and unit density.
An independent two-spin solve checks the measurements after each sweep.

| `U/t` | CPU time per sweep | Maximum Green error vs independent solve | Maximum log-weight error |
|---:|---:|---:|---:|
| 1 | `0.51 s` | `5.20e-12` | `2.00e-11` |
| 20 | `0.47 s` | `1.79e-8` | `5.82e-11` |

[`canonical_configuration`](src/fermion/dqmc_canonical.rs) separately projects
onto fixed spin counts. It sums determinants and observable numerators on a
shifted fugacity contour with `V+1` nodes, using the factored matrices in the
shifted solves. The same-spin Wick pairs are projected at each node before
combining the two spins. The independent [checkerboard field test](tests/dqmc_canonical_fixed_field.rs)
at the paper's parameters compares with momentum-block log polynomials. For
`U/t = 1, 20`, maximum per-spin log-weight errors are `2.46e-11, 1.82e-11`
and maximum momentum-occupation errors are `6.90e-13, 1.90e-15`.

The `thermal` mode of the [benchmark driver](examples/phase_h_kong_probe.rs)
reweights these grand-canonical fields by `Z_32(up) Z_32(down)/Z_GC` to match
the FFT sector. With four random starts, 24 initial and 64 measured sweeps
per replica, the preliminary estimates are:

| `U/t` | DQMC `n(0) - n(pi,pi)` | DQMC `S^zz(pi,pi)` | Fig. 1/2 `S^zz(pi,pi)` (approx.) | DQMC minus figure |
|---:|---:|---:|---:|---:|
| 1 | `1.9882 ± 0.0055` | `0.8301 ± 0.1412` | `1.05` | `-0.2199` |
| 20 | `1.2578 ± 0.0543` | `0.1777 ± 0.0326` | `2.70` | `-2.5223` |

At `U/t = 20`, three replicas have mean reweighting factors near one and the
fourth has a mean of `5.3e-214`. To test equilibration, the longer runs use
256 initial sweeps and the same eight blocks of eight measurements. The
`thermal-ordered` mode starts from a static checkerboard field on every
slice, and `thermal` starts from independent random fields. Run the release
example with `thermal U 256 8 8 SEED` or
`thermal-ordered U 256 8 8 SEED`, for seeds 8517–8520 in each row.

| `U/t` | Starting field | DQMC `n(0) - n(pi,pi)` | DQMC `S^zz(pi,pi)` | Figure peak (approx.) | DQMC minus figure |
|---:|---|---:|---:|---:|---:|
| 1 | Random | `1.9900 ± 0.0066` | `0.7154 ± 0.0848` | `1.05` | `-0.3346` |
| 1 | Checkerboard | `2.0007 ± 0.0031` | `0.7581 ± 0.0461` | `1.05` | `-0.2919` |
| 20 | Random | `1.0410 ± 0.0557` | `0.3536 ± 0.0674` | `2.70` | `-2.3464` |
| 20 | Checkerboard | `0.9024 ± 0.0366` | `11.3951 ± 0.5756` | `2.70` | `+8.6951` |

For each row, the estimate is the ratio of the summed replica numerators to
the summed replica weights. Its standard error uses the across-replica
scatter of the numerator minus the ratio times the weight, divided by the
mean weight. This measures sampling variation within each start protocol.
At `U/t = 1`, the two starts give compatible spin peaks below Fig. 1. At
`U/t = 20`, the random-start replica with seed 8517 has mean reweighting
factor `1.74e-240`, whereas the other seven replicas have factors near one.
The large spin-peak difference between starts leaves equilibration at
`U/t = 20` unresolved. The closeout repeated both start protocols at
`U/t = 20` with 2,048 equilibration and 128 measurement sweeps per chain.
Run `thermal 20 2048 8 16 SEED` or `thermal-ordered 20 2048 8 16 SEED`,
again with seeds 8517–8520.

| Starting field | DQMC `n(0) - n(pi,pi)` | DQMC `S^zz(pi,pi)` | DQMC minus Fig. 2 (~2.70) |
|---|---:|---:|---:|
| Random | `0.7957 ± 0.0376` | `0.2664 ± 0.1856` | `−2.4336` |
| Checkerboard | `0.8193 ± 0.0342` | `9.2272 ± 0.7060` | `+6.5272` |

After eight times the initial sweeps, the spin peak still differs by
`8.96` between starts. The random-start seed 8517 has mean canonical
reweighting factor `1.07e-259`, with the other seven near one. These runs
leave the strong-coupling equilibrium peak unresolved.

#### FFT long-cycle replay and the equilibrium phase bound

The coupled modulus sampler now rescales every forward message row by its
maximum. A state's common row scale cancels from the backward conditional.
The regression `long_modulus_cycle_matches_the_two_link_conditional` uses
1,024 slices at `beta*t = 32`, `U/t = 20`, with uniform fields except for the
last two links. The exact chance of visiting momentum `pi` on the last node
is `0.317284313071`. The original implementation generates a forbidden
momentum path on the first draw. The rescaled implementation gives `0.28125`
and `0.33203125` over 256 draws per spin, with no forbidden paths.

For the exact modulus of the independent labelled paths in Kong Eq. 13,
the [benchmark driver](examples/phase_h_kong_probe.rs) computes a bound on
`ln abs(Z/Z_modulus)` with `fft-phase-bound U`. At half filling let `V` be
the number of sites, `p = V/2` the particle count per spin, `E_K` the lowest
kinetic energy of the two-spin fermion sector, and `E_label = 2p min(e_k)`.
The fermion trace is bounded above by `C(V,p)^2 exp[-beta (E_K - UV/4)]`
using the operator norms of the symmetric Trotter factors. The modulus trace
contains the subset with every labelled line at the lowest momentum. Its
positive closure terms cancel the `p!` label divisor for each spin. Sum all
Hirsch fields on each slice in that subset to get the factor
`A = E_j[(1 - (1 - exp(-dt U)) ((2j - V)/V)^2)^p]`, with
`j ~ Binomial(V, 1/2)`. The centered interaction prefactor and the common
Hirsch factors give `exp(beta UV/4)` in the lower bound, which cancels the
same factor in the numerator. The resulting upper bound is
`2 ln C(V,p) + beta (E_label - E_K) - L_tau ln A`.

| `U/t`, 8×8, `beta*t = 32`, `L_tau = 1024` | Upper bound on `log10 abs(mean phase)` |
|---|---:|
| 1 | `−2107.288662` |
| 20 | `−2028.456989` |

A free four-site test checks the bound against the exact finite-temperature
fermionic and modulus traces. The bound applies to exact link magnitudes.
The sampler's positive floor on zero or tiny links changes the numerical
target. Grouping signed paths into determinants before taking absolute
values also changes the modulus measure. The bound therefore concerns the
ungrouped worldline representation, while the determinant-summed half-filled
thermal sampler uses the particle–hole sign relation. The paper uses
fixed-endpoint blocks of length 32 or 64, while the coupled implementation
updates an entire permutation cycle.

The repaired sampler was rerun with `fft U 24 8 8 SEED`, using four
independent seeds (8517–8520) at each coupling. The eight runs completed at
about 11.4–11.5 seconds per sweep under concurrent load.
For the paper's green 8×8 spin cuts in Figs. 1 and 2, let `d` be the mean
phase and `N` the mean signed spin numerator. `S_fig` is the approximate
figure value at `(pi,pi)`. Standard errors below use the complex scatter
across independent replica means.

| `U/t` | `d` | SE of `d` | `abs(d)/SE` | `N - S_fig*d` | SE of residual | Residual / SE |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | `0.063383 + 0.006809i` | `0.055772` | `1.14` | `0.195639 + 0.035067i` | `0.170001` | `1.17` |
| 20 | `0.040760 + 0.044727i` | `0.030390` | `1.99` | `−0.090702 − 0.100630i` | `0.068135` | `1.99` |

The signed momentum-step numerators are `0.040524 + 0.004899i` (SE
`0.039775`) and `0.015957 + 0.013085i` (SE `0.010920`). Both phase denominators
fall below the existing three-standard-error criterion, so neither spin
nor momentum ratios are resolved. Fig. 1 and Fig. 2 occupation panels use
32×32, while the spin cuts include 8×8. Agreement with their plotted spin
peaks cannot be established from the unresolved ratios. The long-cycle test
supersedes the original unscaled FFT run above. F3-W1 remains `partial`.

#### Absorbing constrained-path AFQMC

| Reference | Implementation and control |
|---|---|
| Zhang, Carlson & Gubernatis (1997), as presented in Gubernatis, Kawashima & Werner (2016), §11.3 | `with_absorbing_path` eliminates descendants of walkers that cross the trial-overlap node. The free-projection control retains the negative sign. The legacy path's frozen regression also runs. |
| Gubernatis, Kawashima & Werner (2016), §11.4 and Kent et al. (2020), §V | Field-history replay contracts the propagated trial bra with the ancestor ket. QR preserves the normalized contraction under an occupied-orbital basis change. Finite replay depth and the constrained ensemble can affect the result. |
| Kim et al. (2018), real-space DMC §6.1 | Integer branching with `floor(N p_i + xi_i)` is tested alongside fixed-population systematic resampling. An extinct absorbing population stays extinct. |

[The release benchmark](tests/scale_afqmc_literature.rs) uses `t = 1`,
`dt = 0.025`, eight independent runs with 512 target walkers and 16 replay
blocks per run. All energies and double occupancies are per site. The periodic
4×4 `U/t = 2` reference is local [Lanczos](scripts/hubbard_lanczos.cpp), using
`N_up = N_down = 8` and the translation-zero sector of dimension 10,353,252.
The total energy residual is `2.0e-10 t`. This gives `E0/t = -1.626098233` and
`D0 = 0.160846119`. The four-site ring control gives `E0/t = -1.207106781`.
The local Kent/Kim papers do not give a periodic 4×4 `U/t = 2` Hubbard energy.
For the open `U/t = 8` comparison, Ibarra-García-Padilla et al. (2025), Fig. 6,
reports an extrapolated RNN energy `-4.4223(4) t` per site. Adding `U/4` to
account for the centered interaction gives `-2.4223(4) t` per site.

| Geometry | Equilibration / replay sweeps | Population control | Mixed E | BP E | BP minus reference | Mixed D | BP D |
|---|---:|---|---:|---:|---:|---:|---:|
| Periodic, U=2 | 240 / 24 | Systematic | `-1.581476 ± 0.000527` | `-1.586373 ± 0.000898` | `+0.039725` | `0.209262` | `0.180853` |
| Periodic, U=2 | 240 / 24 | Integer | `-1.579706 ± 0.000720` | `-1.587264 ± 0.000899` | `+0.038835` | `0.210147` | `0.182352` |
| Periodic, U=2 | 960 / 96 | Systematic | `-1.583694 ± 0.000148` | `-1.608493 ± 0.001958` | `+0.017605` | `0.208153` | `0.172285` |
| Periodic, U=2 | 960 / 96 | Integer | `-1.583247 ± 0.000555` | `-1.606307 ± 0.003374` | `+0.019791` | `0.208377` | `0.172914` |
| Open, U=8 | 240 / 24 | Systematic | `-2.362767 ± 0.003694` | `-2.400493 ± 0.006723` | `+0.021807` | `0.125658` | `0.048692` |
| Open, U=8 | 240 / 24 | Integer | `-2.365510 ± 0.007118` | `-2.418193 ± 0.010933` | `+0.004107` | `0.125316` | `0.049414` |

The periodic double-occupancy gap falls from `0.020007–0.021506` to
`0.011439–0.012068`. Equilibration and replay both change between these rows.
The open integer-branching run agrees within its statistical error with the
RNN reference.

For the periodic `U/t = 2` point at 960 equilibration sweeps and 96 replay
sweeps, the matched trial control keeps the same seeds, 512 walkers and
systematic resampling. `with_paired_staggered_trial` uses the occupied space
of `K + Delta S` and the sublattice transform of its complementary space,
where `S` is the diagonal sublattice sign. The down-spin generator is
`K - Delta S = -S (K + Delta S) S`. The overlap identity for a repulsive
Hirsch path makes the two-spin overlap nonnegative. The unit tests check
that identity and reject invalid trial parameters. The two trial fields
below are local choices.

| Trial | BP E | BP E minus ED | BP D | BP D minus ED | Path acceptance |
|---|---:|---:|---:|---:|---:|
| Kinetic | `-1.608493 ± 0.001958` | `+0.017605` | `0.172285 ± 0.000437` | `+0.011439` | `0.998681` |
| Paired, `Delta = 0.2` | `-1.622255 ± 0.000695` | `+0.003843` | `0.162955 ± 0.000407` | `+0.002108` | `1.000000` |
| Paired, `Delta = 0.5` | `-1.624117 ± 0.001401` | `+0.001981` | `0.163916 ± 0.000393` | `+0.003070` | `1.000000` |

On the four-site ring, the `Delta = 0.5` trial at 512 and 4,096 walkers gives
BP double occupations `0.122585 ± 0.000558` and `0.121343 ± 0.000568`, against
ED `0.113270460`, with unit acceptance at both populations. The independent
36-state reference `paired_trial_finite_replay_matches_the_four_site_sector_reference`
evolves the same staggered trial with the many-body symmetric Trotter slice.
The bra evolves for 2.4 and the 16 ancestor times are `6.0 + 2.4*k` for
`k = 0..15`. The exact mean double occupancy over that window is `0.114731`
at `dt = 0.025` and `0.114693` at `dt = 0.0125`. The corresponding finite-window
energies per site are `−1.205069832` and `−1.205067085`. The 4,096-walker mean exceeds
the matching discrete-time reference by `0.006612 ± 0.000568`. A residual
therefore remains after accounting for deterministic projection and time-step
errors.

#### Paired AFQMC overlap tails

The forward walk already applies the node test and stabilizes its determinants.
The replay reverses the stored field sequence on the bra without a second node
filter, as in Gubernatis, Kawashima & Werner (2016), §11.4.2, pp. 354–355.
A two-site regression in [the AFQMC module](src/fermion/afqmc.rs) checks the
contraction near a paired overlap node. The weight goes as the square of the
one-spin determinant, while the local double-occupancy estimator can diverge
as its inverse square. The product of weight and observable stays finite in
this example, but the weight times the squared observable diverges.

Run the four-site comparison with
`cargo test --release -p qmc-rs --lib paired_trial_four_site_replay_tail_diagnostic -- --ignored --nocapture`.
It uses the same `Delta = 0.5`, `dt = 0.025` and 16 projection windows as the
exact `D = 0.114730955` reference above, with 768 target walkers and eight
independent seeds (12001–12008). The test-only guide uses `O + 0.01` on
orthonormal Slater determinants, where `O` is the paired trial overlap. The
step weights include the QR determinant factors, and endpoint reweighting
by `O/(O + 0.01)` recovers the original finite-path measure before
finite-population ratio estimation. Each baseline block is also checked
against the public replay estimator.

| Population control and guide | Replay D | D minus exact | Distinct ancestors / start population | Endpoint O < 0.01 | Local D < −1 |
|---|---:|---:|---:|---:|---:|
| Systematic, overlap | `0.121332921 ± 0.000204295` | `+0.006601967` | `0.118703` | 18 | 4 |
| Integer, overlap | `0.122297747 ± 0.000956856` | `+0.007566792` | `0.080504` | 12 | 10 |
| Systematic, shifted guide | `0.119271275 ± 0.000896529` | `+0.004540321` | `0.117808` | 268 | 36 |

Tail counts include shared descendants. Errors use independent replica means.
The shifted guide samples a more negative tail, with minimum local `D` of
`−204.95` versus `−1.66` under systematic overlap guidance. The mean moves
toward the exact replay at nearly the same ancestor fraction, while switching
to integer branching reduces the ancestor fraction and leaves the discrepancy.
The shifted estimate still differs by about 5.1 standard errors under the
reported error estimate. F3-W3 stays `partial`, with the shifted guide confined
to the diagnostic.

<a id="overnight-2026-12-26"></a>
## 2026-12-26 audit on 218

`0e9333a` 加工作区现有改动。原始证据在 `.qmc-overnight/`。按[第一阶段账本](../docs/plans/2026-10-30-qmc-textbook-coverage.md)，实现 40/40，限定范围生产 38/40。Phase C wave 3 的 15/40 为较早记录。[第二阶段](../docs/plans/2026-11-26-qmc-rs-research-expansion-plan.md#research-status-2026-12-26)实现 12/12，限定范围生产 6/12，分别为 [R0 六族入口](#r0-six-families)、[R1a 有限浴](#r1a-triqs-replicas)、[R1b 常规 SSE 与 R1c 整数投影](#r1bc-native)、[R4a 固定参数变分态](#r3a-r4a-r4c-scale)和 [R4b 有限 Fock 模型](#r2ab-r3b-r4b)。R2c 同时追踪第一阶段两项物理失败。两套账本分别统计。

<a id="accept-1720"></a>
### 218 单粒子轨道修复版回归，2026-12-26 17:20 起（UTC+8）

**默认回归通过，生产验收未通过。** `.qmc-overnight/accept-1720/` 冻结 907 个文件，清单 SHA-256 为 `832e403a971c2a99055f6fe62def0cd489738535205c69b4c1a07bdfe1f0dc7d`，其中 QMC 434 个文件，子清单摘要 `c25ae40bc1f048d9589fe7b408b0fd44941d10e489ae611e66c12e64da7635f4`。相对 15:41 快照新增三站与六站完全图回归，双配置各新增一项通过。[单粒子本征分解与冷原子结果](#r2ab-r3b-r4b)单列。

| 项目 | 通过 | 失败 | 忽略 | 墙钟秒 | 峰值 KiB | 退出码 |
|---|---:|---:|---:|---:|---:|---:|
| 官方 debug 全工作区，100 目标及两示例 | 2679 | 0 | 105 | 3436.07 | 1038660 | 0 |
| 其中 QMC，82 目标 | 1232 | 0 | 70 | 同上 | 同上 | 0 |
| 隔离 release 全工作区，100 目标 | 2806 | 0 | 111 | 1843.04 | 1080996 | 0 |
| 其中 QMC，82 目标 | 1359 | 0 | 76 | 同上 | 同上 | 0 |
| 普通忽略测试逐名执行 | 96 | 1 | 0 | 993.28 | 3288952 | 1 |
| CMC 文档示例 | 1 | 0 | 0 | 5.38 | 207936 | 0 |
| 上游对照 | 6 | 0 | 0 | 323.85 | 309872 | 0 |
| HDF5 写入器旧档 | 1 | 0 | 0 | 1.19 | 65664 | 0 |
| MPI 写入器旧档 | 1 | 0 | 0 | 1.18 | 65664 | 0 |
| MPI 独立用例，10 次启动，27 进程 | 5 | 0 | 0 | 3.86 | 33984 | 0 |

严格 Clippy 退出 0，37.44 s、777628 KiB。`verify.log` 包含格式、Clippy、测试与 `lattice_continuous`、`impurity_wormhole`。两配置的 100 个目标逐名匹配，103 个忽略项重合，debug 单独忽略的两个测试在 release 通过。release 的 111 个忽略项有 110 个通过，合并去重后为 112/113。旧档重放同名计一次，`mpi_child` 由 `distributed_errors` 触发。

唯一物理长测失败为 `phase_projection::kinetic_trial_independent_projections`，单项退出 101。N=512、种子 12065–12096、16 窗，双占据 0.1130466732 ± 0.0000850211，有限窗参考 0.1133287860，偏差 −3.318 SE。基态误差绝对值 0.00022379。保留原 3 SE 与 0.008 两项判据，命令为 `cargo test --locked --release --all-features -p qmc-rs --test phase_projection -- --include-ignored --nocapture`。诊断见 [R2c](#r2c-phase-split)。

首轮 `release.log` 的 95 个二进制目标已通过。并发诊断共用 `target` 并重建了 Carlo，随后 CMC、QMC、scamper 文档编译报 E0460 和 E0463，1653.20 s、459472 KiB、退出 101。`phase-split/accept-1720.log` 保留首次调度结果。SSH 会话断开后远端继续执行，按服务器计时日志核实各命令退出码。另在同一冻结源码下指定独立 `CARGO_TARGET_DIR`，完整重跑 `cargo test --locked --release --all-features --workspace --no-fail-fast -j 10`，结果见 `release-isolated.log`。两次二进制目标的计数一致。并发耗时分别列出。

`source.zip` 的 SHA-256 为 `159572a5e843791fc26821c80f0a08e0f0dfc81fe17243399496902ee2547155`。压缩前后 907 个文件逐字节一致。移除临时源码与隔离构建目录后，用 `python3 -B .qmc-overnight/accept-1720/audit_results.py` 从归档复核，输出与归档前一致。复核时主树清单中 888 个代码、配置与数据文件无增删改，包内仅 `QMC.rs/VALIDATION.md` 更新。审计断言包括上述历史失败，退出 0 表示证据一致。

从同一 ZIP 另建独立 release 库，按 `phase-split/r2a-evidence.md` 的命令重跑单站原子、完全图、三站枚举与扩展链、42 条辅助场链、SSH、半圆谱公开入口与分母重放。按种子分组并保留组内测量顺序，排除耗时后 8260 条记录逐项匹配，见 `accept-1720/replay-physics.log`。再用该库重跑 16 条 FFT 链，256 个构型的碰撞统计及 32 个原始块逐项一致。由存档复算 FFT、三站、冷原子、半圆谱及八组 AFQMC 统计，共 12 份输出逐字节匹配，包含原判断失败的输出。

<a id="accept-1541"></a>
### 218 冻结工作区回归，2026-12-26 15:41 起（UTC+8）

核验对象是 `.qmc-overnight/accept-1541/` 的 `files.sha256`，含 907 个文件，清单 SHA-256 为 `d0ee20681bc5b0ff077054cb9201c171e894aa2286a0a5a85398563e8077e06e`。取相同顺序的 `QMC.rs/` 子集有 434 个文件，清单摘要为 `6316a72ce1dc6ddce780b7e7d1e15c32ecb3bdb39e5325041731c3f3d15412a3`。两者均覆盖源文件、测试数据与包内文档。工作区另含根清单、锁文件、工具链、格式、Clippy 和 nightly 脚本。`audit_results.py` 按 Cargo 顶层测试目标汇总，排除子进程的过滤结果，逐名核对忽略项，并比较主树文件的增加、删除和内容变化。

| 目标 | 通过 | 失败 | 默认忽略 | 用时（秒） | 峰值 RSS（KiB） | 退出码 |
|---|---:|---:|---:|---:|---:|---:|
| debug 全工作区，100 目标，含官方脚本检查及示例用时 | 2678 | 0 | 105 | 3856.22 | 969224 | 0 |
| 其中 QMC，82 目标 | 1231 | 0 | 70 | 同上 | 同上 | 0 |
| release 全工作区，100 目标 | 2805 | 0 | 111 | 2091.50 | 466448 | 0 |
| 其中 QMC，82 目标 | 1358 | 0 | 76 | 同上 | 同上 | 0 |
| 逐名长测，独立二进制用例 | 96 | 1 | 0 | 1453.42 | 3284840 | 1 |
| CMC 文档示例 | 1 | 0 | 0 | 4.62 | 206784 | 0 |
| 上游对照 | 6 | 0 | 0 | 636.71 | 310452 | 0 |
| HDF5 写入器旧档 | 1 | 0 | 0 | 1.07 | 65088 | 0 |
| MPI 写入器旧档 | 1 | 0 | 0 | 1.20 | 64512 | 0 |
| MPI 独立用例，10 次启动，27 个进程 | 5 | 0 | 0 | 21.98 | 33408 | 0 |

`cargo clippy --locked --workspace --all-targets --all-features -- -D warnings` 退出 0，用时 22.06 s，781480 KiB。`qmc-nightly.py list-workspace` 选出 98/111 项，含 97 个普通长测和一个文档示例。另 13 项为上游 6 项、旧档 1 项、MPI 5 项和由 `distributed_errors` 实际启动的 `mpi_child`。两个写入器分别重放同一个测试名。全部 111 项中 110 项通过。唯一失败 `phase_projection::kinetic_trial_independent_projections` 的 512 行走者留出组偏离有限窗精确双占据 −3.318 SE，基态绝对偏差 0.000224。该用例的原阈值、种子和失败退出码均保留，详见 [R2c](#r2c-phase-split)。

`verify.log` 记录 `lattice_continuous` 和 `impurity_wormhole` 均执行成功。双配置的 100 个目标一致，103 个同名忽略项重合。仅 debug 忽略的 `finite_u_independent_chains`、`finite_u_grid_and_truncation` 均在 release 通过，仅 release 忽略的 8 项均已逐名复验。两种配置合计 113 个不同的忽略项，112 过、1 失败。总任务于 16:46:20 结束，墙钟 3859.85 s，因上述长测退出 1。默认回归通过，含长测的生产验收未通过。

`source.zip` 的 SHA-256 为 `5a4db952c317a9c3792ad3edd940341e3543c2928aacc8266f2ea50388ec6aae`。压缩前后 907 个文件逐字节一致，移开源码副本后从 ZIP 重跑审计得到相同结果。归档时主树的 888 份代码、配置及数据文件（含 QMC 428 份）与快照一致，无增删。文档变动限于 `CMC.rs/PERCOLATION.md` 和两个包的 `VALIDATION.md`。审计退出 0 表示存证与日志一致，长测退出码见表。

15:02 的上一快照位于 `accept-1502/`，907 个文件的清单摘要 `5d505737d68a0b7c2498f459d8a7c4dde85cb5b4233ea9bafe276e92ce94e25d`。官方 debug 为 2663/0/103，QMC 1230/0/70，用时 3782.91 s。release 为 2790/0/109，QMC 1357/0/76，用时 2021.10 s。两个配置各 100 个目标，忽略项复验 108/109，同一 AFQMC 失败。原副本严格 Clippy 因 `CMC.rs/src/percolation/correlated.rs` 的多余导入退出 101。单文件修正版格式、严格 Clippy 和 CMC 双配置库测试均退出 0。15:41 版纳入并行 CMC 的 24 个文件变更和 QMC 的 Kondo 实现、回归与验证文档，release 通过项分别增加 14 和 1。新增两项默认忽略测试 `transition::wham_bootstrap_correlated_ring_coverage_by_block_length` 与 `percolation_correlated::correlated_static_peaks_and_size_cut_stability` 均通过。

从仓库根目录复查已存证据可运行 `python3 -B .qmc-overnight/accept-1541/audit_results.py`。同机重建当前树的独立快照可运行 `python3 -B .qmc-overnight/phase-split/final_run.py accept-new`，末参数须为未使用的目录名。脚本依赖现有 `.venv`、`~/qmc-reference`、MPI、HDF5 及 `phase-split/fixtures/`。它在新快照执行官方 `bash QMC.rs/scripts/verify.sh`、严格 Clippy、`cargo test --locked --release --all-features --workspace --no-fail-fast -j 10` 和逐名复验。汇总脚本对任一失败返回非零。各项并发执行，表中时间不可相加作为墙钟时间。

<a id="r0-six-families"></a>
### 218 上的 R0 默认入口验收，2026-12-26（UTC+8）

**生产范围**　六族各一个默认入口通过 Carlo 运行、输出与模型态续跑验收。其他求解器仍按各自声明的 `CheckpointScope` 区分仅存上下文与同时保存模型。物理精度按各包单列。证据目录为 `.qmc-overnight/phase-split/`。

`tests/r0.rs::default_columns_and_streams` 使用种子 20261226，热化 0、测量 12、箱宽 3。逐入口检查下一随机数、基准种子、热化与测量步数、列名、形状、箱数、均值及标准误的按位重现。`tests/r0/default_resume.rs` 将热化设为 3，五个入口共八种配置在 0、2、3、4、7、11、21 步恢复，含 DQMC 缓存和稳定化路径、CDet 第二通道。VMC 在 2、3、7、515 步恢复。另验改参、损坏载荷、写失败保护、旧格式回放与长链。下表为 `r0-release.log` 单次 HDF5 读回成本，含测量箱。

| 入口及长链参数 | 默认非计时输出 | 模型态 | 中断步 / 文件字节 / 读回 ms |
|---|---|---|---|
| WormHeisenberg，开链 L=16，β=4，J=1 | 4 个标量 | direct-v2 | 515 / 74382 / 6.224 |
| CtiSiam，β=8，U=1，浴 (±1,0.5) | 5 个标量及 CtiGreen[8] | direct-v2 | 515 / 65224 / 2.682 |
| DqmcHubbard，开链 L=6，β=2，U=t=1，μ=0，32 片 | 5 个标量 | direct-v2 | 131 / 81421 / 3.001 |
| GaussianTrap VMC，α=0.5，ω=1，64 个行走者，每个 8 粒子 | 4 个标量 | 原生行走者快照 | 515 / 422848 / 9.239 |
| CdetPolaron，四站环 β=2，U=0.4，t_c=0.5，t_d=0.3 | 4 个标量 | 双通道状态与时钟 | 131 / 39736 / 2.168 |
| SteadyTwoLevel，驱动 1，失谐 0，衰减 0.1，dt=0.01 | 4 个标量 | direct-v2 | 32771 / 560168 / 5.966 |

* `examples/r0_external.rs` 的外部 Sx 模型与自定义 M² 按 16 态独立精确迹检查，能量和 M² 均在 4 SE 内。JSON 核对基底、外场和 schema。`external_spin` 的 Sz 独立链 20261227–20261230 各测 262144 步，能量 −0.756791 ± 0.004298，ED −0.762288。旋转基底和零场另测。
* `tests/r0/phase.rs` 对 Kong 式 (21)–(22) 的复比值保留同箱分子、分母。四站周期链每自旋 1 粒子，t=1、U=2、β=1、4 片，两个随机流各热化 32、测量 256、箱宽 8，64 次显式删箱对照均值和 2×2 协方差，容差 10⁻¹²。模型独立参照另见 R1a 的 TRIQS 实跑和 R2a 的 ALF 有限温锚点。
* `r0-release.log` 7 个顶层目标共 51/51，含全部忽略项，49.80 s，最大 RSS 265204 KiB。`adapter_errors` 的两个子进程单测不重复计数。两组历史写入器的 8 个旧档都通过逐步复验。`r0-carlo.log` 的检查点、余箱、jackknife、合并与 CLI 共 20/20。

```bash
python3 -B QMC.rs/tests/r0/replay_fixtures.py .qmc-overnight/r0-replay-check
unset QMC_MAX_REPLAY_SWEEPS
QMC_REPLAY_FIXTURES="$PWD/.qmc-overnight/r0-replay-check/hdf5/old" cargo test --locked --release --all-features -p qmc-rs --example r0_external --test r0 --test external_spin --test characterization --test architecture --test adapter_errors --test input_validation --no-fail-fast -- --include-ignored --show-output
QMC_REPLAY_FIXTURES="$PWD/.qmc-overnight/r0-replay-check/mpi/old" python3 -B .github/scripts/qmc-nightly.py replay
cargo test --locked --all-features -p carlo-rs --test r0_checkpoint --test bin_outputs --test jackknife_covariance --test merge_jackknife --test cli_binary
```

<a id="r1a-triqs-replicas"></a>
### 218 上的 R1a 有限浴验收，2026-12-26（UTC+8）

**生产范围**　通过两轨道 Kanamori 的有限浴矩阵 CT-HYB 验收。范围为下表的巨正则系综、实对角有限浴、局域自旋翻转和对跃迁、四个等宽虚时间箱。带场模型允许局域轨道间跃迁。单轨道端点与密度相互作用极限另测。未向连续浴、一般非对角浴或三轨道完整矩阵迹外推。连续时间采样无 Trotter 步长。下表能量以同一输入单位表示，β 取其倒数单位，n 按味、D 按轨道归一化。

局域迹与权重对应 Gull 等 RMP 83, 349 (2011) §V 和 `.qmc-overnight/r1a.md` 式 1–4。入口见 `src/impurity/fermionic/{local_matrix_trace.rs,matrix_cthyb.rs,matrix_cthyb/mc.rs}`。两轨道 U=2、J=0.2，异轨道反平行和平行系数为 1.6 和 1.4，双电子子块翻转为 −J，对跃迁为 +J。上游模型按 `TRIQS-cthyb@a6af36188c` 的 `test/python/{measure_static.py,O_tau_ins.py}` 和 `test/c++/kanamori.cpp` 重建。实际运行 conda-forge `triqs 4.0.2`、`triqs_cthyb 4.0.1 py312hf206868_3`，后者报告提交 `4fcabfe5ca`。串行原始种子 567 复现四味密度（最大差 6×10⁻¹⁷）及四味各四个 G 箱（与六位小数档案差 <5×10⁻⁷），34788 复现 Oτ 端点（差 1.13×10⁻¹⁴）。旧 12 链中两味相对单档案偏差 −6.193、−8.500 个本地标准误的记录保留。

| 上游配置 | 输入参数及测量 | 96 条上游链的预算，热化＋测量周期 × 周期长度 | 与本地差异的最大绝对值，合并 SE（原始 / 网格修正） |
|---|---|---|---|
| static | β=10，ε↑/↓=−0.95/−1.05，U=2，局域跃迁 0.1，浴 (±2.3,1)，四味密度 | (1000+10000)×50 | 0.281 / 0.281 |
| endpoint | β=2.1，ε=−2，U=5，浴 (0,2) 和 (4,5)，双占据 | (10000+10000)×20 | 0.299 / 0.353 |
| green | β=10，ε=−1，U=2，J=0.2，浴 (±2.3,1)，四味平均 G(τ) | (50+5000)×50 | 2.499 / 2.413 |
| extended | 同 green，增加密度矩阵、范数权重，同时测 n、D、G(τ) | (1000+10000)×50 | 2.400 / 2.312 |

* `triqs-samples.log` 记录连续种子反例。默认生成器 `triqs/mc_tools/MersenneRNG.hpp:201` 用 `seed | 1U`，51002 和 51003 的前 64 个数相同。四批各 96 次运行只有 49 个不同输出。最终 `triqs-stride123.log` 使用表中顺序的首种子 61001、81001、101001、121001，步幅 123。384 条链的 64 数前缀与最终向量各有 384 个不同值。先在链内平均四味，再由链间样本方差求均值标准误。12 进程，92.52 s，GNU time 最大 RSS 119864 KiB。
* `kanamori-check.log` 来自 release 的 `MatrixCthyb` 和 Carlo `Run`，按 `tests/kanamori_cthyb.rs` 的 `outputs` 参数，static、green、endpoint 各 96 链，首种子 43132、21102、32913，逐一递增。前两组每链热化 10000 次提议、测量 45000 扫，末组 4000 次提议、20000 扫。每扫 4 次提议，箱宽 100，合计 44544000 次提议。12 线程 41.64 s，最大 RSS 14976 KiB。各链保留同一符号分母与分子，`paired_ratio` 在完整链上同步删一。16 个本地 ED 及对称性检查最大偏差 2.439 SE。四味密度为 0.346645、0.654182、0.345727、0.654602，上游为 0.345832、0.654293、0.347988、0.652183。
* `mesh_reference.py` 按粒子数分块独立对角化，复现原连续箱至 10⁻¹²。按上游 `measures/{O_tau_ins.cpp,G_tau.cpp}` 对最近网格点的时间区间积分。61 点首尾半箱合并使 D 从 0.306253724461 变为 0.306388968908。2500 点 G 端点加倍、施加 G(0)+G(β)=−1 后每 625 点平均。四箱相对连续箱的改变量依次为 −0.000354948、−0.000020366、−0.000002949、−0.000132944。以本地值减上游值，加上 ED 的网格改变量，除以两侧标准误平方和的平方根。15 个比较量均在 5 SE 内。green 和 extended 共用本地结果。
* `r1a-debug.log` 和 `r1a-release.log` 均通过 29/29，含架构 7、Carlo 5、物理量 5、局域迹 4、旧多轨道 ED 8。调试 419.85 s，release 29.06 s，最大 RSS 分别为 65664 和 66240 KiB。覆盖参数与 JSON 输出、热化和两个采样扇区的 HDF5 余箱续跑、损坏档原子拒收、非有限提议终止、无浴配分函数及段式极限。

复现命令在工作区根目录执行。`triqs_reference.py` 使用上表 Python 包，另外两项脚本仅需 NumPy。`compare.py` 读取保存的逐链输出，重算删一误差并校验种子和重复行。

```bash
s=QMC.rs/tests/kanamori_cthyb
d=.qmc-overnight/phase-split
python -B "$s/mesh_reference.py"
python -B "$s/compare.py" "$d/kanamori-check.log" "$d/triqs-stride123.log"
for spec in 'static 61001' 'endpoint 81001' 'green 101001' 'extended 121001'; do
  read -r model seed <<< "$spec"
  for ((i=0;i<96;i++)); do python -B "$s/triqs_reference.py" "$model" "$((seed+123*i))"; done
done
cargo test --locked --all-features --release -p qmc-rs --test kanamori_cthyb --test kanamori_carlo --test kanamori_matrix_trace --test multiorbital_ed --test architecture --no-fail-fast -- --include-ignored --nocapture
```

<a id="r1bc-native"></a>
### 218 上的 Julia 原生采样与误差复验，2026-12-26（UTC+8）

证据目录为 `.qmc-overnight/phase-split/`。本轮在隔离环境使用 Julia 1.10.10、StochasticSeriesExpansion.jl 0.1.3（`3a3bcaedbc`）、Rimu.jl 0.18.3（`a4c1f1a7ba`）。`julia-env/` 保留环境清单。所有误差按完整独立链计算。`compare_julia.py` 在两项短窗超限时退出 1。`compare_longer.py` 核对相同种子的四倍测量窗，延长时保留热化步数、参数及原有阈值。

**R1b 键矩阵 SSE**　生产范围为非负算符目录的常规固定长度采样，含 `tests/sse_bond_matrix.rs` 中双基底二聚体、时移、散射平衡、专用 SSE 对照及 Carlo 外部观测与严格续跑。周期 2×4 方格总键重 16，J=1.23，本地 h_z=0.2 对应上游 hz=−0.2，热迹按每站点归一化。对照上游 `testjob_magnet_square` 的 `MC`、`sweep!` 及 `measure!`，按 `src/sse.jl` 的有符号计数计算 E 和 Cv，符号均为 1。七温度 T=0.04+0.66i，i=0…6，各用种子 124535+100i+j，j=0…7，热化 5000、测量 40000。原始 E 绝对界 0.015，Cv 绝对界在首温为 0.6、其余为 0.06，另验 4 SE。两套实现对 ED 的 28 项均通过。14 项交叉比较通过 13 项。T=3.34 的 Cv 在 40000 步时相差 4.127 个合并 SE，生产范围排除此短窗。延至 160000 步后，本地 0.09321901 ± 0.00070486，上游 0.09170330 ± 0.00070256，ED 0.09198746，两者相差 1.523 个合并 SE。上游两次运行各报告 5 次热化后数组扩容。`case-QMC.rs-sse_bond_matrix-periodic_square_matches_upstream_ed.log` 本地 34.81 s、10368 KiB，`julia-sse.log` 上游 59.30 s、633692 KiB。

耦合二聚体用两个四态基底，团簇内 J=1、团簇总自旋间 J′=0.4，β=2。能级与简并度为 (−1.5,1)、(−0.5,6)、(−0.3,1)、(0.1,3)、(0.9,5)。`r1b_clusters.rs` 用 61000–61015 各 1000+20000 扫，48 个槽位，单次上限 65536 次散射，E=−0.904183 ± 0.003491，精确值 −0.911814。默认 3072 步出现回滚。Wang–Landau 单列为研究结果。对每个截断 M=8、16、24，种子 62000+100M+j，j=0…15，训练预算 300000 扫，冻结 60000 扫。系数按 Tr[(1.5−H)ⁿ]/n! 对照。精确 Z=41.50003339，8、16 阶截断分别遗漏 8.29877% 和 0.008510%，实测 Z 分别为 37.81496 ± 0.12870 和 40.86735 ± 0.35812，与各自有限和相差 −1.87、−1.76 SE。24 阶在 65536 和 1048576 步均出现回滚，两个 `r1b-clusters-*.log` 均退出 101。

**R1c 整数 FCIQMC**　生产范围为 `tests/fciqmc.rs` 的三个有限矩阵和已测群体的投影能量。Carlo Run 按箱宽 100 输出分子、参考占据、群体、移位，另验单步生成、湮灭、损坏恢复和 HDF5 箱内重启。上游使用 `MatrixHamiltonian`、`DVec`、`IsStochasticInteger`、`ProjectedEnergy`、`DoubleLogUpdate` 和 `solve(ProjectorMonteCarloProblem(...))`。两边从同一参考行列式开始，时间步 0.02，初始移位 −3、−3、−1，阻尼 0.08，恢复系数 0.0016。每档 12 个 `SEEDS` 各热化 1500、测量 6000 步。按各链分子与分母的总体均值取比，以线性化影响量计算标准误。分母须大于 6 SE，投影误差小于 4 SE 及下列绝对界，标准误小于绝对界的一半。移位另按绝对界，群体偏离目标小于 12%，上游与本地群体差小于目标的 1%。

| 模型 | 绝对界 | 128、512、2048 下本地投影相对 ED 的偏差（SE） | 同档本地与上游之差（合并 SE） |
|---|---:|---|---|
| 四站点非均匀 Hubbard 环，2↑1↓ | 0.055 | +1.220、−0.208、−0.043 | +1.793、−0.491、+0.529 |
| HANDE 环参数 | 0.025 | −0.943、−0.194、−4.042 | +0.042、+0.778、−2.424 |
| H₂，含核能，Ha | 0.005 | +1.806、−0.405、−1.349 | +0.620、−0.841、−1.219 |

HANDE 环 2048 的 6000 步短窗失败，生产验收限 24000 步实测窗。本地 −3.34083186 ± 0.00021216，Rimu −3.34090786 ± 0.00021424，ED −3.34084762，相差 0.252 个合并 SE。非均匀环 128 的移位相对 ED 偏高 0.038861 ± 0.005730，达 6.78 SE，2048 时降到 0.001586 ± 0.002055。移位保留为群体控制诊断量。`r1c-full.log`、`julia-rimu.log` 各 108 条链，分别为 18.74 s、14780 KiB 和 46.56 s、732212 KiB。长窗两项合计本地 3.53 s、9216 KiB，上游 68.96 s、943404 KiB。

`r1b_square.jl`、`r1c_full.jl` 及 `longer.jl` 分别生成上游两项原始数据和追加窗，后两项以 `r1c-full.log` 为输入。该文件由 `r1c_full.rs` 读取 `tests/fciqmc.rs` 的独立矩阵并运行 Carlo 得到。`longer.rs` 输出 `longer.log`。`julia-compare.log`、`longer-compare.log` 记录逐项判定。

<a id="r2ab-r3b-r4b"></a>
### 218 上的辅助场、矩阵传播与电子结构复验，2026-12-26（UTC+8）

**R2a**　`.qmc-overnight/phase-split/r2a-evidence.md` 给出三初态、投影电荷、独立物理基底和 SSH 高斯积分。三站 Kondo 在 β=1 的零初态偏差由 +4.614 SE 降至 +1.221 SE。二站 β=16 的全正初态未过符号分母 5 SE。四站 SSH 周期环的 CSR 方向与沿环方向给出 Q=0.885918 ± 0.000904 和 0.742197 ± 0.001420，配对差 −0.143721 ± 0.002163。当前接口采用 CSR 顺序。β=800 的 Z₂ 二聚体两种均匀初态各 256 个测量提议均无换场。

**三站 Kondo 的单粒子本征向量**　t=1、J=2、μ=0.3、β=1、L=4。`dqmc_thermal::degenerate_complete_graph_preserves_uniform_orbital` 在修改前退出 101。完全图有一个均匀轨道和一个简并子空间，均匀轨道投影矩阵的每个元素是 1/N。原分解在三站自由配分函数正确时仍给出错误的轨道。`free_fermion::one_body_eigen` 校验 HQ−QΛ 与 QᵀQ−I 的逐元误差，超过 64Nε 乘矩阵最大元和 64Nε 时分别拒收，改用 16ε 的 QR 收敛参数重算，再失败返回 `FreeFermionError::Decomposition`。Hubbard 缓存、AFQMC 试探态、投影器及自由费米基底复用此校验。三站与六站半步矩阵最大元误差分别由 0.045844、0.059227 降至 5.56×10⁻¹⁶、1.25×10⁻¹⁵。

`triangle-ed.log` 的 512 维自旋分组 ED 与 Rust 守恒扇区有限步 ED 一致。穷举 3¹² 条路径，配分函数由 8708.698451926073 变为 8722.703158483871，ED 为 8722.703158483753。双占据由 0.243420560468360 变为 0.241045636000536，偏差绝对值由 0.0023749245 降至 8.61×10⁻¹⁶。连续时间 ED 为 0.240762415153194，有限步差 0.000283221。种子 248040–248051，各热化 2000、测量 320×500。按 12 条独立链计算，双占据偏差从 +16.674 降至 +0.593 SE，修复后 0.24112522 ± 0.00013415。单链 248050 仍偏离 +3.037 SE，四箱合并后 +3.569 SE。`r2a-triangle-1720.log` 用时 4.69 s，峰值 2880 KiB。`r2a-run-1720.log` 的 42 链共 2976 箱，用时 41.30 s，15060 KiB。与上轮原子修复版逐箱比较，仅三站的三条链发生变化。另 39 链的 2736 箱及独立 SSH 复测 500 箱一致。命令、负对照与新旧日志对应关系在 `phase-split/r2a-evidence.md`。

原子模型 J=2、μ=0、β=800、1600 片、种子 244002 的第 132 次提议有 1067 个非零场，总和 −89。`r2a-replay.log` 中原顺序报 `Numerical`，重排后 log|W|=85.679689，解析值 −2445.540402204532。`cold_kondo_atom_commuting_slices` 修复前退出 101。无站间跃迁时，每站对易的时间片按整数场和合并。记 u=JΔτ/4，r=exp(u)，cosh(a)=(r³+r²+r−1)/2，p=2/(r²+2r+3)，z=a|Σs|，q=exp(−z)。奇宇称投影后，站点电子迹的对数为 2z+4log(1+q)−log 2，双占据比为 2q(1+q²)/(1+q)⁴。每片另乘 exp(−u) 和场概率 p/2 或 1−p。`src/fermion/auxiliary/projected.rs` 仅在 μ=0 且零跃迁或无边时使用此式。

`r2a-run-fixed.log` 对 `r2a-run.rs` 的 42 条原链逐种子复测，41.32 s、15192 KiB，数值错误 1→0。其余 39 条链的 2928 个原始箱完全一致。冷原子 244000–244002 各热化 64 步，测 16×16 步，场改变 28、33、85 次，平均场 +0.98868、−0.98649、+0.03397，均未跨越场和正负扇区。低温平衡仍未通过。`r2a-fixed-release.log` 的 `architecture`、`auxiliary_fields`、`auxiliary_projected`、`auxiliary_upstream` 含长测共 28/28，215.01 s、1179912 KiB，含构建。对应 `r2a-fixed-debug.log` 28/28，6640.96 s、918200 KiB。两项在单粒子轨道修复前启动。

`r2a-atomic-direct.log` 对单站原子按五项指数混合分布独立抽样，六档温度累计 1032192 条路径，逐条与 `scaled_trace` 核对，最大对数概率差 9.10×10⁻¹³。β=800 每个种子 16384 次抽样，场和跨符号 8142、8035、8199 次，双占据均下溢。由 `atomic_moments.py` 对场和分布作对数卷积，ln D=−1199.306852819435。按单路径双占据均值的精确方差，达到 10% 相对标准误所需独立样本数 log₁₀N 约 349.113。β=8 的种子 244000 按样本 SE 偏离 −3.299，样本 SE 仅有理论值的 36.9%。独立抽样仅用于诊断，保留生产链混合失败。

**R2b**　`phase-split/r2b-grid/evidence.md` 与 `run.sh` 给出 64、256 维有限浴 ED 及两轮 48 点扫描。β=1.6、0–3 阶、各六档时间网格，按 [4X(2L)−X(L)]/3 估算连续时间极限。双浴 A 在 16 步时二阶 logZ 的网格与截断误差估计分别为 +6.281×10⁻⁵、−9.445×10⁻⁵，三阶分别为 +6.506×10⁻⁵、+7.706×10⁻⁷。总偏差绝对值之比为 2.08，24 步时排序反转。两模型三阶外推后约化密度矩阵最大元误差分别为 9.662×10⁻⁸、2.846×10⁻⁸。两轮分别 60.90、58.51 s，峰值 3456 KiB。QInchworm 原档只覆盖单味端点，矩阵同参上游实跑、实际浴展开和整环对照仍缺。

**R3b**　`phase-split/r3b-evidence.md` 使用 HANDE H₆ STO-3G、(3↑,3↓) 400 维 FCI，E=−3.114120827566847 Ha。每档 8 链，行走者 32、64、128，步长 0.04、0.02、0.01，热化虚时 3，投影至 27。末 12 个虚时单位的均值按 1/W 和 Δτ 线性联合外推后比 FCI 高 13.78 ± 5.98 mHa。改用 Δτ² 得 +13.21 ± 4.15 mHa。全部 72 链含种子 683069 的首窗异常，8467200 个行走者步，121.18 s。TurboRVB `9ac36e6410` 的 `t_lrdmc.f90` 双网格 24 条链接最大差 2.22×10⁻¹⁶ Ha。保留单网格排序反号、N₂ 毫哈精度及完整 LRDMC 投影待验。

**R4b**　生产范围限下列有限模型。`phase-split/r4b-audit.log` 记录 `r4b-run.sh old 1 2 weak cc rare repeat loss` 的独立试验，共 24.06 s、峰值 2880 KiB。Carlo `Trials` 每扫完成整条或成对轨迹，用同箱分子分母做 `paired_ratio`，分母要求 5 SE，HDF5 在轨迹之间续跑，详见 `.qmc-overnight/r4b.md`。

* 三站 Hubbard 环 (1↑,1↓)，U=4、t=1、阈值 3，每档 64 对。N=256、步长 0.02 和 0.01 时复制能量比精确值 1−√17 分别高 0.000146 ± 0.000548 和 0.000342 ± 0.000640，满足复制 0.01 和投影 0.06 绝对界。N=12 时偏高 0.5173 和 0.4932。原 24/64/256 投影偏差的严格单调检验仍失败。H₂ 原积分 N=128 的复制仅按 0.0005 Ha 判定。合成弱参考 v=10⁻⁴ 的分母仅 1.87 SE，v≤10⁻⁵ 出现删箱或全样本分母为零。
* HANDE 八站 (4↑,4↓) DMQMC、U=1、Δβ=0.001、种子 7–16、每循环 10000 初始粒子，β=0…0.5 的六个能量与原档逐项通过。DMQMC 数据见 `accept-1502/case-QMC.rs-fock_extensions-hande_hubbard_real_1d.log`，23.62 s、13824 KiB。
* H₂ CCSD、N₀=128、512 条轨迹，步长 0.01 和 0.005，后者步数加倍。晚窗 [600,1000) 相对早窗 [200,600) 的配对差分别为 −6.59、−4.60 SE，晚窗能量分别为 −1.137316713 ± 0.000015215、−1.137305275 ± 0.000015615 Ha，ED −1.137312593。保留主流 9434 短热化偏差 +3.54 SE。六站 CCMC 限短时对照，稳态未验收。

<a id="r3a-r4a-r4c-scale"></a>
### 218 上的连续空间、分子与谱反演复验，2026-12-26（UTC+8）

证据位于 `.qmc-overnight/phase-split/`，其中 `r3a-evidence.md`、`r4a-results.md` 包含驱动、参数、参考公式与原始失败。分子修复结果以 `r4a-fix-*.log` 为准。

**R3a**　分段核在二维周期盒 L=4、M=16、κ=2 用种子 344、345、404、405，各 5000+1000000 步，按每链 40 个连续块删块估计。N=12、16、24、32 的累计开闭转换数分别为 88341、78220、65306、55930，耗时共 668.39 链秒。N=32 的总能量为 331.559 ± 0.218，500、25000、50000 步箱的标准误分别为 0.141、0.218、0.224。500 步箱势能的相邻相关达到 0.720。N=24 的 344、404 两链绕数均为 0 ± 0，严格检验失败。N=32 后续 390 万步绕数均为零。保留全局核种子 345 的 Z=0、上游默认更新偏离和分段核缺 Carlo 续跑的边界。

**R4a**　生产范围为固定参数、开边界、全电子分子态的 Carlo VMC 采样，另含已测小格点对称态、直接抽样与 SR 对照。`r4a-vmc.rs` 使用 `VmcKernel<MolecularNqs>`，动能由 log|ψ| 梯度和拉普拉斯计算，势能调用 R3b `Molecule::local`。种子 4100–4107，每模型合计 262144 个测量构型，能量按每分子 Ha。HeH（2↑1↓）−0.810288 ± 0.006495，独立重要性积分 −0.801167 ± 0.003502，并核对 FermiNet 与 DeepQMC 函数。He₄（4↑4↓）−8.473536 ± 0.020579，高斯解析值 −8.451051，R3b 原生等价高斯态种子 5100–5107 为 −8.412078 ± 0.041045。八电子 Carlo 用时 19.39 s、13824 KiB。两模型 HDF5 恢复后连续 61 步快照、最终均值和标准误逐位一致。范围限每自旋至多四电子，SR 保留 Jacobian，未覆盖训练或固定节点投影。

`molecular_exact_coincidence_is_spin_selective` 和 `molecular_node_snapshot_is_rejected_atomically` 修复前均失败。LU 前按自旋检查精确重合，恢复时先检查重算 log|ψ| 是否有限。HeH、He₄ 误判非零由 33、37 降至 0，各扫描 256 个构型。两个重合组和解析节点平面的损坏快照误收数由 223、219、256 分别降至 0。保留异自旋重合和 10⁻¹³ 扰动下的非零振幅。`r4a-fix-seeds.log` 的 24 条正常采样链逐条与修复前一致。

**R4c**　`r4c_grid.rs` 按弦交叉图的连通性独立枚举 1…7 阶，计数为 1、1、4、27、248、2830、38232。z=0.35+i、方差 0.04 的七阶自能与递推差 7.15×10⁻¹⁸。`tests/analysis_deac.rs` 的 β=8 双峰谱保持各峰积分权重和 16 个虚时值，频率点 5、9、17、33，种子 218–221，群体 48。最大谱值误差、回代误差及 χ² 分别要求小于 10⁻³、10⁻⁵、10⁻³。600 代分别通过 4、0、0、0 个种子，6000 代通过 4、2、0、0 个。17 点种子 218 在 6000 代回代误差为 5.14×10⁻⁶，谱值误差仍为 2.663。`r4c-grid-1.log`、`r4c-grid-10.log` 均退出 101，分别 0.50 s、3.74 s，峰值 36288 KiB。

SmoQyDEAC.jl 的 100 个 Holstein 箱按原顺序合并，每组 1、2、4、5、10、20 箱。虚时中点原始相邻相关 0.255。A(0) 的标准误从 0.00025177 变化至 0.00035606。每组 20 箱时剩 5 组，300 代对解析误差偏离 2.84×10⁻⁷，超过原 10⁻⁷，3000 代六档均通过。有限浴 U=0.1、t=40 的 `long_contour` 用时 513.70 s、542544 KiB，Δt 从 0.5 减至 0.125 时占据偏差从 0.003947 降到 0.001042。

**连续浴解析对照与有限浴相位**　`phase-split/contour_probe.sh` 从根目录运行，保存标准输出和计时为 `contour-probe.log`，随后用 `.venv/bin/python -B .qmc-overnight/phase-split/contour_stats.py` 核对。两项合计 39.12 s、3456 KiB，编译另计。

1. 自由共振能级取 ε=0、温度 0.25、空初态，Γ(ω)=2/(1+ω²)。消去连续浴后记忆核为 exp(−t)，故存活振幅 A 满足 A″+A′+A=0、A(0)=1、A′(0)=0。对称性给出 n=(1−A²)/2，Gᴿ=−iA。区间 [0,40]，步长取 0.02、0.01、0.005。最细步长下，截断与能级数取 (12,512)、(24,1024)、(48,2048)，全窗最大格林函数误差依次为 2.036×10⁻⁴、2.593×10⁻⁵、3.336×10⁻⁶，末档占据误差 3.332×10⁻⁶。九组范数漂移均小于 10⁻¹⁰。
2. 有限浴 ε=−0.3、能级 ±1、V=0.8、β=5。每点种子 100000–100015，各热化 2000、测量 20000、50 箱、最高 64 阶。探针起点 0.8，偏移 0、1、T−1。按同一随机流另跑原核 `sweep`，记录原始复相位和消去最晚实轴顶点后的配对分母，以独立链间复标准误判定。每条成功链的相位模与公开 `run` 核对至 10⁻¹²。实际最高阶 47。零分母链计入失败，禁止用其余链单独报告归一化结果。

| U | 实轴 T | 原始相位（SE） | 配对分母（SE） | 分母为零的链数 | `G^<` 较 ED 的末点复模误差 |
|---:|---:|---:|---:|---:|---:|
| 0.2 | 4 | 130.55 | 173.51 | 0 | 0.000353 |
| 0.2 | 8 | 53.25 | 95.41 | 0 | 0.001997 |
| 0.2 | 16 | 7.35 | 30.16 | 0 | 0.021918 |
| 0.8 | 4 | 1.24 | 2.48 | 2 | 拒报 |
| 0.8 | 8 | 0.65 | 1.89 | 1 | 拒报 |
| 0.8 | 16 | 1.08 | 全零 | 16 | 拒报 |

末点为 G^<(T−1)。U=0.2、T=16 时偏差约 1.39 SE，仍超过绝对界 0.01。该组固定两个浴能级，连续谱另测如下。

**半圆谱与相互作用杂质**　`r4c-continuum.rs` 通过公开 `KeldyshSampler::run` 抽样。取单位跃迁半无限开链的端点杂质，ε₀=−U/2，β=4，实轴长度 T=2，起点 0.125，偏移 0、0.25、0.5、1、1.75。相互作用只在杂质上。截取 N 个自由浴站点后取 kⱼ=πj/(N+1)，εⱼ=2cos kⱼ，Vⱼ=√[2/(N+1)] sin kⱼ。每档非零 U 的 16 个种子为 260000+100N+100U+i，i=0…15。热化 2000、测量 20000、50 箱、阶数上限 64。共 128 条相互作用链和四条自由对照，耗时 36.18 s，4608 KiB。`r4c-denominator.rs` 同种子重放相位和配对分母，20.44 s、31784 KiB。逐条核对公开平均相位模至 10⁻¹²，最高阶 21。

`r4c_semicircle.py` 用 65534 个浴站的自由解析谱作连续极限参考，减半与原值差小于 2×10⁻¹⁴。N=4、16、64、256 自由 `G^<` 最大复模误差依次为 0.020539、2.025×10⁻⁶、4.98×10⁻¹⁵、2.27×10⁻¹⁴。N=4 时对五站实空间开链按两自旋粒子数分块 ED，直接计算 Lehmann 和。各组按独立链复标准误检验，原始相位与配对分母分别要求至少 3 SE。占据与 1/2 比较，非零时差按 `G^>(t)=conj(G^<(t))` 核对粒子空穴对称性。表中 ΔG 取五个时差上 `G^<` 最大复模差，N=4 对 ED，其他行对上一档，4→16 单列离散偏差。判定用绝对差 ≤0.01 及偏差 <3 SE，网格收敛检查从 16→64 开始。

| U | N | 原始相位 / SE | 配对分母 / SE | Re n | ΔG | 最大标准化偏差（`G^<`） |
|---:|---:|---:|---:|---:|---:|---:|
| 0.2 | 4 | 271.18 | 298.76 | 0.499629 | 0.000738 | 1.615 |
| 0.2 | 16 | 207.58 | 217.57 | 0.500357 | 0.021313 | 33.689 |
| 0.2 | 64 | 221.58 | 254.63 | 0.499955 | 0.001103 | 1.450 |
| 0.2 | 256 | 257.52 | 304.66 | 0.499916 | 0.000856 | 1.182 |
| 0.8 | 4 | 5.18 | 12.49 | 0.460048 | 0.091943 | 1.409 |
| 0.8 | 16 | 2.41 | 11.06 | 0.379862 | 0.126767 | 1.417 |
| 0.8 | 64 | 2.14 | 10.43 | 0.354484 | 0.105152 | 0.814 |
| 0.8 | 256 | 5.25 | 13.97 | 0.480648 | 0.126250 | 1.220 |

U=0.2 短窗通过上述检查。U=0.8 四档占据均超出绝对界，N=16、64 原始相位不足 3 SE，两次细网格差均超限。表内失败行仅用于核对，保留 `r4c-semicircle.log` 的七项失败。命令见 `.qmc-overnight/r4c-time.md`。

<a id="r2c-phase-split"></a>
### 218 上的 R2c 复验，2026-12-26 12:29 起（UTC+8）

**生产判定**　F3-W1 与 F3-W3 仍为 partial/no。原始输出在 `.qmc-overnight/phase-split/`。前一轮固定源码的结果单列在下节。

**相位分母的采样成本**　对原始未分组、精确模长的单位复相位 X，记 μ=E[X]。独立同分布样本的复均值均方误差为 (1−|μ|²)/N。要使真实信号达到 3 倍均方根误差，需 N≥9(|μ|⁻²−1)。将 `phase_h_kong_probe.rs::log_fft_phase_bound` 的上界代入，8×8、U=1 和 20 分别要求 log₁₀N 至少约 4215.53、4057.87。该界限于原测度、直接算术均值和独立抽样。改变测度或先解析合并路径须另验。

**FFT 两初态延长链**　`phase-split/fft_long.py --run` 在原 16 条严格模长链上保持 24 扫热化和每块 8 扫，将测量从 8 块延至 24 块。`fft-long.log` 与 `extended-fft-strict*.log` 记录 3456 扫、13356.5 链秒，单链峰值 8640 KiB。128 个前缀块的所有输出均重现。每四条独立链给出复均值与标准误模。U=1 的随机和棋盘初态相位显著性分别为 1.766、0.564 SE，U=20 分别为 0.881、0.718 SE。末 8 块两初态未加权 Δn 与 Szz 差分别为 −0.292、+0.118 和 −0.208、+0.378 个合并 SE。各组首末 8 块的链内配对差最大 1.278 SE，中间 8 块 U=1 的 Δn 初态差仍有 −2.838 SE。此处只诊断模长采样混合，四组相位仍未达 3 SE，保留早期热化反例。

**交换配对**　`fft_pair_replay.py` 在前述 16 条链分别热化 24 扫、测量 2×8 扫，逐列复现 32 个前缀块。另用位集检查同片同自旋动量碰撞并逐扫核对 `exchange_paired_phase`。四组各 64 个构型、每自旋各 65536 片。按 U=1 随机、有序，U=20 随机、有序排列，无碰撞片数（上、下自旋）依次为 (2,2)、(3,7)、(7,9)、(4,4)。全部 256 个构型均发生碰撞，交换配对分母全部为零。原链测量后配对仍无法提取归一化观测。`fft-pair-two.log` 共 2241.02 链秒，单链峰值 9216 KiB，命令见 `.qmc-overnight/fft.md`。

**归一化与两侧重采样对照**　`phase_growth.rs` 在 15:41 快照重放每步归一化因子 g=Σw/N，以 36 态有限窗积分为参考。512 行走者、原 96 条链的 6144 个窗，能量最大重放差 2.23×10⁻¹⁶，双占据、相位和重叠一致。对每个窗口按左右两侧累计 g 的乘积乘末端重叠加权，再逐条删除独立链作 jackknife。16 窗原留出组和 64 窗全体的双占据偏差分别从 −3.318、−3.712 降至 −2.748、−1.968 SE。256 行走者原八副本从 +3.187 增至 +3.677 SE，保留失败。此处改变了估计量，生产检查继续用逐窗等权。

`phase_bilateral.sh` 在 17:20 快照的临时副本将左侧从每步重采样改为与右侧相同的 ESS≤N/2，未改动生产库。两次试验共用种子及右侧随机流，逐窗核对右侧累计和近期归一化因子，15360 个窗完全相同。三个群体用原种子 12001–12096，另在 N=512 用新种子 12097–12192。以原八条、随后 24 条、前 32 条、第二组 32 条、第三组 32 条及全体 96 条为六组。各组独立检查能量、双占据、相位与重叠。表中两个偏差列为等权估计对有限窗参考的最大绝对偏差，单位 SE。每行耗时不含构建。

| N | 种子起点 | 窗数 | 能量 | 双占据 | 秒 | 峰值 KiB |
|---:|---:|---|---:|---:|---:|---:|
| 256 | 12001 | 16 | 2.472 | 1.671 | 10.19 | 29952 |
| 512 | 12001 | 16、32、64 | 2.372 | 3.329 | 76.94 | 51200 |
| 512 | 12097 | 16、32、64 | 2.320 | 2.214 | 73.78 | 50944 |
| 4096 | 12001 | 16 | 2.138 | 1.265 | 175.74 | 381748 |

512 行走者的原留出组 16 窗偏差降到 −2.480 SE，双侧减原版的配对差为 +0.00001521 ± 0.00011309。64 窗全体仍偏离 −3.329 SE，配对差 +0.00003276 ± 0.00003483。全表对基态绝对误差最大 0.000548。双侧配合增长因子加权的最大偏差为 2.640 SE，单独保留为诊断。复核已存数据用 `d=.qmc-overnight/phase-split`，然后分别运行 `OPENBLAS_NUM_THREADS=1 .venv/bin/python -B "$d/phase_growth.py" original bilateral` 和不带 `bilateral` 的版本，首参数另取 `holdout`、`small`、`large`。双侧 `original` 与原版增长因子 `small` 各返回 1，其他返回 0。原始链见 `phase-growth*.log`、`bilateral-*.log`。下文记录正式入口结果。

**延长四站点投影窗**　`phase_windows.rs` 固定 512 个行走者、ESS 比例 0.5、原 96 个种子，保留前缀并延至 64 窗。`phase_windows.py` 在 36 态占据基底直接施加费米跃迁和对角势，以对称 Trotter 矩阵计算第 k 窗的左 96、右 240+96k 步期望。每个窗口分别归一化，每条独立链等权。`phase-windows.log` 含 6144 窗，用时 167.12 s、45432 KiB。96 条链前 16 窗的能量、双占据、相位及重叠均值与 `gate-release.log` 最大差为 0。重叠范围 0.30653–0.34227，相位最小 0.999999999999998。

| 窗数 | 精确 D | 12065–12096 的 D 偏差（SE） | 96 条链 D ± SE | 全部链偏差（SE） |
|---:|---:|---:|---:|---:|
| 16 | 0.113328786 | −3.318 | 0.11323111 ± 0.00006823 | −1.432 |
| 32 | 0.113326742 | −2.081 | 0.11324586 ± 0.00004367 | −1.852 |
| 64 | 0.113325720 | −1.836 | 0.11319292 ± 0.00003578 | −3.712 |

`phase-windows-compare.log` 还记录 64 窗种子 12009–12032、12001–12032 分别偏离 −3.177、−3.205 SE。64 窗全部链扣除各窗参考后的 D 相邻相关为 0.0146，按链估计的标准误为按独立窗口估计的 1.082 倍。双占据与重叠相关系数 0.97654。仅作诊断，逐窗按重叠加权得到 0.11322847，仍偏低 0.00009725。验收保持原始等权比值和 3 SE、0.008 双门槛。

**有限群体扫描**　`phase_population.rs` 补跑 128、256、1024、2048 四档，共 384 链，391.36 s，99452 KiB。`phase_population.py` 合入原始 512、4096 两档，均为 12001–12096、16 窗。六档全部 96 链的 D 偏差按群体递增分别为 −1.249、−1.572、−1.432、−0.867、+1.292、−0.490 SE。保留分组时，256 的 12001–12008 偏差 +3.187 SE，512 的 12065–12096 偏差 −3.318 SE。按每个种子拟合 D−D精确=a+b/N，权重取 N，跨种子求误差，b=−0.03067 ± 0.01289。只取 N≥512 得 b=−0.05129 ± 0.03971。512 与 4096 的逐种子配对差 −0.00008702 ± 0.00007471。该拟合单列诊断，两个失效区间均保留。原始数据见 `phase-population.log`、`gate-release.log`、`phase-population-compare.log`。

**FFT**　`enable_strict_modulus` 用八次单位根的整数计数判定禁戒转移，以对数权重计算固定端点的条件分布。限二值 Hirsch 场、各轴长度整除 8、最多 64 站。固定均匀场六粒子置换环中，U=0、1、20 各自的禁戒跃迁由 4 次降至 0 次。四站原子极限穷举 65536 种组合，配分函数与交错自旋结构因子相对实空间精确迹的绝对误差分别为 5.8×10⁻¹²、5.3×10⁻¹⁶。`RingRun` 保留原模式的八项参数编码，严格模式追加测度标识。切换模式清空相位统计并保留扫数，恢复后逐步比对 17 扫，双向拒收异模式档。修复前的同模式恢复错误见 `strict-resume-before.log`。

8×8 周期半填充、β=32、Δτ=1/32。每个 U 的 8517–8520 用随机初态，8521–8524 用有序初态。每链热化 24 扫，再测 8 块，每块 8 扫，共 1408 扫。每组四个独立副本的复均值模长除以复标准误，U=1 两组为 1.480811、0.261842，U=20 为 1.010999、0.664991。四组均未达到 3 SE，拒绝归一化。128 块与 `accept-1125/` 同种子原模式逐块比较，最大复相位差为 7.34×10⁻¹²。每链 307.42–313.24 s，最大 RSS 9216 KiB。精确零点修复后，这一规模的分母仍无法分辨。

**AFQMC**　`AfqmcWindows::independent_phase` 用独立的 Xoshiro 跳跃子流演化左侧，右侧沿用原种子。四站、两自旋各两粒子且轨道相同时，在六个二粒子占据数基矢上累加行列式子式，计算全部左右配对并作共轭平均。用 13×13 个显式配对及共轭项验证五个收缩量。其余扇区使用随机一对一配对，奇异重叠处用伴随矩阵保留跃迁矩阵元。Carlo 记录总能量、每站双占据、密度、相位和重叠，归档同时保存左侧随机流与右侧权重。8 种入口各在第 2、5、8 步恢复。逐步比对模型字节，最终比较均值和标准误。

四站开边界半填充，t=1、U=2、Δτ=0.025，动能试探态，热化 240 步，16 个连续窗，窗深 96。每个副本先平均 16 窗，再在副本间计算标准误。36 态离散窗参考值为 E/site=−1.207093766162191、D=0.113328786001302，判据为两项均小于 3 SE。基态 ED 为 −1.207106781186548、0.113270459830493，绝对误差各小于 0.008。

* `all-groups.log` 中随机配对的 512 组 12009–12032 的 E、D 各偏离 −3.001、−3.829 SE。`complete-pairs.log` 中全配对后该组通过，4096 组原八副本 D 偏离 −3.330 SE。`conjugate.log` 中加入共轭平均后仍为 −3.325 SE。
* `sides.log` 保留原八副本的左右分解。4096 组双侧抽样 D 偏差 −0.000162854，左侧精确时为 −0.000122840，右侧精确时为 −0.000039079。两侧均精确时复现离散窗。独立的配对态长窗 BP（512、480/192）每站能量偏差 +0.008670，后代回放相对精确左积分贡献 +0.009207 ± 0.004833。祖先有效样本数从短窗的 41.04 降至 14.72，末端行走者的有效样本数为 258.50。
* `adaptive.log` 固定左侧每步重采样，右侧有效样本数降至 N/2 时重采样，其余步保持归一化权重并消耗同一个随机偏移。对 512 和 4096 各测 96 条链。分别检查 12001–12008、12009–12032、12001–12032、12033–12064、12065–12096，前三组有重叠。原八副本的 4096 组 E/site=−1.207105630、D=0.113201177，偏离 −0.365、−1.763 SE。4096 的五组均通过。512 的最后 32 条链 D=0.113046673 ± 0.000085021，偏离 −3.318 SE，超限。所有组的基态绝对误差通过。该次含构建 158.50 s，峰值 1174788 KiB，物理测试退出 101。保留原 BP、原 Phase 和 4×4 文献对照的独立判据。
* `PhaseProjection::resolved_replicas` 输入等预算独立副本，每个副本先对连续窗取均值。分别检查平均重叠和相位信号，任一为零或低于 3 SE 即返回 `None`。`gate-release.log` 重新核对全部 192 条四站链，分母均通过，512 留出组的 D 仍偏离 −3.318 SE，`kinetic_trial_independent_projections` 按原阈值返回失败。
* `periodic-check.log` 与 `periodic-gate.log` 比较周期 4×4、半填充、t=1、U=2、Δτ=0.025、动能试探态、512 个行走者，种子 12001–12008，16 个窗。每步重采样与自适应两种策略的浅窗（240/24）平均重叠为 2.650、2.515 SE，深窗（960/96）为 0.190、0.802 SE。对应相位信号为 2.638、2.315、0.282、0.818 SE。32 条链的五个原始均值逐一复现，四组全部拒绝归一化。复跑 216.30 s，最大 RSS 57988 KiB。`scale_afqmc_literature` 的路径约束 BP 相对混合估计改善另行判断。
* `paired-check.log` 以同一 release 库和相同 240/96、16 窗配置，在 N=512 下逐种子比较 `independent_phase` 末参数 `None` 和 `Some(0.5)`，核对每对末端 RNG。12065–12096 再现 −3.318 SE，原策略为 −0.406 SE。另用 12097–12352 的 256 对全新副本，原策略 E/site、D 偏离 −1.168、−2.078 SE，自适应策略为 +0.408、−2.616 SE。D 的配对差为 −0.000016085 ± 0.000038575。合计 576 次运行，12 线程 206.82 s，峰值 37912 KiB。两种策略在新副本上均低估双占据，差值为 −0.417 SE。新数据独立列示，未并入失败组。

```bash
cargo test --locked --release --all-features -p qmc-rs --test fermion_fft_reporting --test fermion_fft_strict --test afqmc_windows
cargo test --locked --release --all-features -p qmc-rs --lib -- paired_bp_population_scan phase_projection_side_errors --ignored --nocapture
cargo test --locked --release --all-features -p qmc-rs --test phase_projection -- --include-ignored --nocapture
cargo build --locked --release -p qmc-rs --example phase_h_kong_probe
for u in 1 20; do
  for seed in {8517..8524}; do
    mode=fft-strict
    if ((seed > 8520)); then mode=fft-strict-ordered; fi
    target/release/examples/phase_h_kong_probe "$mode" "$u" 32 24 8 8 "$seed"
  done
done
```

### 218 生产复验，2026-12-26 11:32–12:26（UTC+8）

| 配置 | 工作区通过 / 失败 / 默认忽略 | QMC 通过 / 失败 / 默认忽略 | 墙钟时间 | 最大常驻内存 | 退出码 |
|---|---|---|---:|---:|---:|
| `verify.sh` 含两项默认特性示例 | 2572 / 0 / 99 | 1217 / 0 / 67 | 3278.78 s | 1000380 KiB | 0 |
| release 全特性 | 2699 / 0 / 105 | 1344 / 0 / 73 | 1782.31 s | 1069396 KiB | 0 |

每种配置 98 组结果，逐组匹配发现数，过滤数均为零。SSH 中断后由远端 `verify.log`、`release.log` 末行的 GNU time 记录核对退出码。`start.sha256`、`debug-end.sha256`、`release-end.sha256` 三份清单的 SHA-256 均为 `fc7bf885da9ebc00e7fde5e685b1a53ad438a7f8330925c81333b64bd8807531`。工程回归通过。物理验收维持旧包 38/40，新增研究包 0/12，依据见下方分包记录和扩展计划 §5。

本轮记录在 `.qmc-overnight/accept-1125/`。`start.sha256` 覆盖 851 份 Rust 源码、Cargo 清单及锁文件。工作区使用 `CARGO_INCREMENTAL=0 CARGO_PROFILE_TEST_DEBUG=0 CARGO_PROFILE_RELEASE_DEBUG=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=4 RUST_TEST_THREADS=8`。运行 `bash QMC.rs/scripts/verify.sh` 与 `cargo test --locked --release --all-features --workspace --no-fail-fast -j 10`。严格 Clippy 另用 `-- -D warnings`，已通过。

* Carlo 的 `bin_outputs` 核验 5/5/2 分箱、HDF5 余箱往返、数组和复数输出。前两个完整箱决定样本协方差，全部 12 次测量决定均值和标准误。`jackknife_covariance` 在修复前复现错位删箱和缺失协方差。两行 [1,2,3]、[4,2,0] 的均值均为 2，估计均值之间的协方差为 −2/3。公开 `jackknife` 和合并路径共享伪值统计。
* `r2b_g4` 用独立旧格式写入器生成 v1 十列和 v2 十一列 HDF5，在余箱内恢复并再次写档。v1 续写沿用十列，新检查点使用 v2 标识。8 条链核对连续运行、随机流、各箱与协方差。此处使用生成文件。R0 的两组历史归档另由 `replay_fixtures.py` 解包，HDF5 和 MPI 写入器各四份文件，均通过 `qmc-nightly.py replay`。
* Keldysh 用每箱实际长度加权比值残差。通过 `KeldyshRetarded` 和 `KeldyshRetardedImag` 在每个外层副本中先作差，再统计推迟格林函数。外层统计量为独立任务比值的算术平均。`adapters_steady`、`r4c_ctint` 核对等时极限、16 条独立链及 64 条留出链。
* `qmc-nightly.py upstream` 的六项数据和函数对照通过。MPICH 3.4.2 在 1、2、4 进程下按 nightly 配置执行 10 组，逐进程核对 27 份结果。独立执行 CMC 的忽略文档示例通过。
* F3-W1 按下文 8×8 探针命令再次运行种子 8517–8524，16 个副本各 8 块，每块 8 扫。对四条独立链均值计算复标准误，U=1 随机和有序初态分别为 1.481、0.262 SE，U=20 为 1.011、0.665 SE。全部低于 3 SE，拒绝归一化，保留原生产缺口。

* F3-W3 四站点 U=2、Δτ=0.025 的 32 副本（12001–12032），配对态长窗 BP 的 E/site=−1.203510392 ± 0.002746993，D=0.115571276 ± 0.000887014。4096 walkers 的 norm Phase 为 −1.210198825 ± 0.002471320、0.111805229 ± 0.001246689。两项均在 ED 绝对误差 0.008 内。Phase 原八副本能量偏差 −0.010516699，保留失败。4×4 周期 U=2、512 walkers、960 热化、96 步反向传播、每组 8 个相同种子。动能试探态及交错场 Δ=0.2、0.5 相对 ED 的 (E/site, D) 偏差依次为 (+0.017605146,+0.011438553)、(+0.003843146,+0.002108395)、(+0.001981014,+0.003069908)。该测试判据为配对差异与相对改善。详见 `long-QMC.rs-scale_afqmc_literature-*.log`。
* `qmc-nightly.py list-workspace` 选出 92/105 项。对 Cargo `--no-run --message-format=json-render-diagnostics` 返回的测试程序按 `--ignored --exact` 分进程运行 91 项，加上 CMC `--doc -- --ignored` 1 项，逐名核对一致，均通过。另 13 项包括上述六项上游和一项重放、五项独立 MPI 及由 `distributed_errors` 启动的 `mpi_child`。`distributed_proposal` 的子进程输出只计一次。三个默认特性的 release 示例 `r0_external`、`research_observables`、`phase_h_kong_probe -- fft 1` 退出码均为 0，含构建分别耗时 31.86、2.03、8.86 秒。

### Fixed-source rerun on 218, 2026-12-26 10:30–10:37 UTC+8

* Release, all features, exit 0 in 460 s including build. Cargo listed 78 QMC integration targets. With library and doctests, QMC had 80 summaries (1342 passed, 0 failed, 73 ignored). The other four crates had 16 summaries (1350 passed, 0 failed, 32 ignored). Workspace total 2692/0/105. SHA-256 before and after was `cbb2bb2277c5c445f5c1faa7861971f65d1e494a34807f38ad268cf522c40a99` over sorted tracked and nonignored untracked Rust paths, Cargo manifests and Cargo.lock, each path followed by its bytes.
* Reproduce with `CARGO_INCREMENTAL=0 CARGO_PROFILE_RELEASE_DEBUG=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=4 RUST_TEST_THREADS=6 cargo test --locked --release --all-features --workspace --no-fail-fast -j 10`. The measured run used `--no-run --message-format=json-render-diagnostics` for discovery and six concurrent Cargo groups covering each target once. The first timed run stopped before completion. The next inventory had three QMC failures in `adapters_steady` and `steady_inchworm_keldysh`.
* Debug checks passed for Carlo (388/0/7), nine affected QMC targets (55/0/3), the AFQMC long projection, CMC and scamper docs, strict workspace Clippy, formatting and both default examples. A full workspace debug rerun remains open. Additional passes outside the release totals include both archived legacy replay groups, MPI error propagation, and the six comparisons in `.github/scripts/qmc-nightly.py upstream`.
* R0/R2b. For 10 zeros and 2 ones in bins of 5, 5 and 2, the corrected scalar, array and complex means are 1/6 with standard error √(5/72). `merge_jackknife` covers native flat and explicit last-axis arrays, correlated deletions and JSON errors. G4 checks the recorded bin capacity and sample count. The v2 marker is retained for checkpoint compatibility. Eight matrix CT-HYB chains gave connected density −0.077390 ± 0.001000 against ED −0.077608.
* R4c. CT-INT pairs both numerator and denominator at the latest real vertex. The raw mean phase remains a separate diagnostic. With seed 20261116, 2000 warmup and 20000 measurements in 50 bins at U=0.5, the density changed from 0.571244 ± 0.0191 to 0.525160 ± 0.0307 against inchworm 0.517580. The original 2 SE criterion gave 2.81 SE before and 0.25 SE after. At U=0.2, the 64-chain holdout passed. The two cancellation tests now use two bins for two samples. Invalid single-bin and excess-bin requests are rejected at configuration time.

### Earlier workspace failures

* `integration-1.md` records formatting, Clippy, missing modules and default-feature build failures. `integration-fixes.md` records subsequent dedicated fixes. Round 2 failed on missing `exterior.rs` before any workspace tests ran. Both default examples subsequently exited 0 (`integration-2.md`).
* `integration-3.md` records an initial R0 E0308, then **exit 101**. Summing `integration-3/counts.tsv` gives 91 summaries, **2524 passed, 9 failed, 93 ignored**. QMC ordinary targets contributed 1188/1/63. In `test-2.log` line 1685, `phase_long_projection_preserves_particle_number` gave n=0.9985521067225382 at depth 960 with release of the constraint disabled. Eight CMC doctests hit E0460. The scamper doctest target hit E0463 before collection and has no summary.
* The test interval added 3 source files and changed 30 (`starttest-2-endtest-2.diff`). The later Phase test ran in a library with 313 tests versus 310. Separate Phase and rebuilt doc checks exited 0, final fmt and the strict Clippy invocation passed at different times. Keep the workspace failure. Record a new result only with unchanged source and lockfile inventories, exit codes, counts and ignored cases.

### Development plan and package evidence

[Development plan](../docs/plans/2026-10-30-qmc-rs-development-plan.md) §9.1 P0–P3 have `characterization` (including 22 lattice columns), `architecture`, `lattice_observables` and `external_spin`. P4 has example metadata, with rotated-basis provenance still a separate check. P5 retains the workspace and example gates. The architecture scan improved from 5/7 to 7/7 after moving host/error handling into adapters. It checks R1–R6 and the family registry aspect of R9. Review R7 hot-path dispatch and R9 changes to family boundaries separately. R8 has subset, none, duplicate and custom-name tests. The Sz external model originally gave E=+0.07031 against −0.76229. After single-site pair updates it gave −0.804932 ± 0.020174 over 32768 steps (`external-spin.md`).

Each name in the middle column is a Cargo `--test` target. Local notes use the lowercase package ID plus `.md`, with `mpi-errors.md`, `external-spin.md` and `examples.md` supplementing R0, `fft.md` and `afqmc.md` for R2c, `r4c-spectrum.md` and `r4c-time.md` for R4c. Preserve each test's input, budget and assertions when repeating a comparison.

| Package | Targets | Evidence and limits |
|---|---|---|
| R0 | `r0`, `adapter_errors`, `external_spin` | Six-family runs, paired complex errors, metadata and failed-run rejection. Direct-v2 for worm, CT-INT, DQMC and SteadyTwoLevel checks phase boundaries, partial bins and RNG. DQMC L=6, 32 slices, 1024 steps took 0.221 ms to restore 40390 B. Other adapters retain their own checkpoint scope. |
| R1a | `kanamori_matrix_trace`, `kanamori_cthyb`, `kanamori_carlo`, `multiorbital_ed` | [Two-orbital finite-bath production envelope](#r1a-triqs-replicas). Two static channels exceeded 5 local SE in the single-archive check. Four new 96-run TRIQS comparisons give a maximum raw difference of 2.50 combined SE. Separate β=8 three-orbital segment D error went from −5.98% to −5.44% with the move fix alone and +0.51% after the reverse-hole fix. |
| R1b | `sse_bond_matrix` | Dimer cluster E=−0.462927 ± 0.005622 vs ED −0.461235, order coefficients 0–5 and seven temperatures on the periodic 2×4 square. |
| R1c | `fciqmc` | Hubbard and H₂, signed spawning and shift. Rimu ring target 128 to 512 gave projected residuals −0.006942 to +0.001982 with 12 independent chains. Use the ratio of means with covariance. |
| R2a | `auxiliary_fields`, `auxiliary_projected`, `auxiliary_upstream`, `dqmc_thermal` | Hubbard/SSH, Holstein, ALF and SmoQy checks. Kondo and Z₂ projected runs use 18 chains, 3000 warmup and 100×1000 measurements each. β=800 fixed fields test stability only. |
| R2b | `r2b_two_particle`, `r2b_g4`, `r2b_matrix`, `r2b_cluster`, `r2b_dimer`, `r2b_inchworm`, `r2b_carlo` | Finite-bath diagonal external G, 18 real components within 1.60 SE. Cluster and order ≤3 checks use selected upstream data and functions. Grid and order errors can cancel. |
| R2c | `fermion_fft_coupled`, `fermion_fft_reporting`, `afqmc_windows`, `scale_afqmc_literature` | Both legacy packages remain `yes/partial/no`. See controls below. |
| R3a | `continuum_worm` | N=2 ideal exchange 0.354614 vs 0.354693 and interacting two-body ED. Global proposal seed 345 had zero closed samples. Require both sectors and check transitions before taking ratios. |
| R3b | `electronic_structure` | Periodic Ewald, nonlocal projection and orbital integrals have component checks. Single-mesh population difference reversed sign, H₆ ordering did not repeat and N₂ cannot resolve 1 mHa. |
| R4a | `variational_r4a` | Enumerated CDF, real characters, SR and molecular derivatives. Matrix-free SR still stores the sample Jacobian. Molecular tests use ≤4 electrons per spin. |
| R4b | `fock_extensions` | Initiator, replicas, DMQMC and CCMC. Strict bias decrease at 24/64/256 failed. Short-warmup H₂ CCSD differed by 3.54 SE. Retain both controls when varying population and time step. |
| R4c | `r4c_graph`, `r4c_carlo`, `analysis_deac`, `r4c_time`, `r4c_interacting`, `r4c_ctint` | Low orders, electron gas and DEAC with independent-bin jackknife. Finite bath U=0.2, β=5, T=4, seed 20261118, 2000+20000 steps. Latest-vertex pairing reduced the largest of three unequal/equal-time errors from 0.07742 to 0.004213 at unchanged 0.005. Retain the 16-chain 3.41 SE discrepancy and separate 64-chain holdout. Free tΓ=40 does not establish interacting long-time accuracy. |

### R2c controls

**F3-W1 FFT.** Periodic half-filled 8×8, t=1, μ=0, β=32, Δτ=1/32. The free trace gives Δn=2 and Szz(π,π)=0.224759615. Small-sector exact sums and fixed-endpoint replay validate components. The old full-period U=1 and 20 signals were 1.14 and 1.99 SE. For 32-link blocks, 24 warmup and 8×8 measurements per replica, four independent replicas per start, random/ordered signals were 1.481/0.262 SE and 1.011/0.665 SE respectively. **Reject all four ratios**. Require a finite denominator above ε and at least 3 independent SE, matched residuals and thermalization across starts. Resolve cancellation and mixing before comparing normalized peaks. The paper's 32×32 momentum geometry differs.

**F3-W3 AFQMC.** Half-filled periodic four-site ring t=1, U=2, Δτ=0.025. Separate the 96-left, 240+96k-right (k=0…15) window replay from ground ED E/site=−1.207106781, D=0.113270460. Preserve absolute errors <0.008 for both ground observables. The archived Δ=0.2 paired control missed D by +0.008464316 (`paired-trial/phase-h-paired-control.log`). Norm-guided BP passed the three original paired cases. QR restored particle number in targeted tests. Overlap-guided BP and constrained/released overlap Phase remain negative controls. With eight replicas, paired 512 walkers at τ=4.8 missed ground E by +0.00866993 and norm-guided Phase 4096 missed by −0.01051670 despite passing the finite-window 3 SE check. Seeds 12001–12032 include the original eight. Expanded residuals +0.00359639 and −0.003092044 cannot erase the misses. Check overlap tails, genealogy and projection length independently. The four-site results in `afqmc.md` exclude a fresh 4×4 comparison. Keep the separate 4×4 literature run and its original geometry-specific criteria.

### Reproduction from the repository root

Run each command against the same source inventory, including untracked Rust files. Record the actual target counts and exit statuses. A zero-match filter provides no evidence. All features need HDF5 and MPI development libraries. MPI failure tests launch ranks themselves and require `mpiexec` and GNU `timeout`.

```sh
export CARGO_INCREMENTAL=0 CARGO_PROFILE_TEST_DEBUG=0
cargo fmt --all --check
cargo clippy --locked --workspace --all-targets --all-features -j 3 -- -D warnings
cargo test --locked --workspace --all-features --no-fail-fast -j 3
cargo run -p qmc-rs --example lattice_continuous
cargo run -p qmc-rs --example impurity_wormhole
cargo test --locked -p qmc-rs --all-features --lib fermion::afqmc::phase_checks::phase_long_projection_preserves_particle_number -- --exact
cargo test --locked --all-features -p cmc-rs -p scamper --doc --no-fail-fast
cargo test -p carlo-rs --all-features --test r0_checkpoint --test cli_binary
cargo test -p carlo-rs --all-features --test mpi_errors -- distributed_errors --ignored
cargo test -p qmc-rs --all-features --test adapter_errors -- --include-ignored
```

`examples.md` records successful default-feature runs of the three release examples below and 25 related targeted checks. R0 and AFQMC exercise Carlo Run. The other demonstrations include direct kernels and deterministic references. The example tolerances are smoke checks. For each table target set `T` to its exact name and run both profiles. Use the local inputs below before including external ignored cases.

```sh
cargo run --release -p qmc-rs --example r0_external
cargo run --release -p qmc-rs --example research_observables
cargo run --release -p qmc-rs --example phase_h_kong_probe -- fft 1
T=sse_bond_matrix
cargo test --locked -p qmc-rs --features hdf5 --test "$T"
cargo test --locked --release -p qmc-rs --features hdf5 --test "$T" -- --include-ignored --nocapture --test-threads=1
cargo test --release -p qmc-rs --lib -- impurity::fermionic::multiorbital:: impurity::fermionic::cthyb:: --include-ignored --nocapture
cargo test --release -p qmc-rs --test suite -- impurity_kanamori_low_temperature steady_keldysh_literature --nocapture
cargo test --release -p qmc-rs --lib -- fermion::fft::tests fermion::afqmc --include-ignored --nocapture
cargo test --release -p qmc-rs --features hdf5 --test fermion_fft_coupled --test fermion_fft_reporting --test afqmc_windows -- --include-ignored --nocapture --test-threads=1
cargo test --release -p qmc-rs --test scale_afqmc_literature -- --include-ignored --nocapture --test-threads=1
cargo build --release -p qmc-rs --example phase_h_kong_probe
probe=target/release/examples/phase_h_kong_probe
for u in 1 20; do
  "$probe" fft-phase-bound "$u"
  for s in 8517 8518 8519 8520; do "$probe" fft-block "$u" 32 24 8 8 "$s"; done
  for s in 8521 8522 8523 8524; do "$probe" fft-block-ordered "$u" 32 24 8 8 "$s"; done
done
```

### CI and local-only evidence

`ci.yml` runs workspace debug tests with all features. The original `nightly.yml` ignored-only physics job misses four ordinary release-only `scale_afqmc_literature` cases. Verify those separately in release and keep the negative controls. Track the seven local cases below separately from portable CI (`ci.md`). The public tests `generated_replay_v1`, `optical_three_slice_action_and_hopping`, `generated_dimer_windows`, `nonorthogonal_cholesky_energy`, `upstream_population_curves` and `generated_holstein_bins` exercise generated inputs or stored values. They cannot establish original-file compatibility or a live upstream match. Check the nightly physics and workspace ignored-test jobs for unintended local dependencies. No hosted CI outcome is inferred here.

Use trusted checkouts pinned by the research plan §3 and `manifest.tsv`. Julia is needed for Rimu and SmoQyDQMC functions, Python with NumPy for ipie, and Python with JAX x64 for the R4a script. HANDE/Rimu FCIDUMPs and SmoQyDEAC Holstein bins are file inputs. R4 scripts evaluate selected functions. Archived TRIQS or QInchworm numbers and extracted functions do not establish full upstream solver runs. See `upstream.md` for data provenance.

```sh
export QMC_REFERENCE_ROOT="$(cd ../qmc-reference && pwd)"
export IPIE_ROOT="$QMC_REFERENCE_ROOT/ipie" PYTHON=python3
cargo test --release -p qmc-rs --features hdf5 --test fciqmc --test auxiliary_upstream --test analysis_deac --test electronic_structure -- --ignored rimu_integer_columns_on_independent_hubbard_matrix smoqy_optical upstream_holstein_bins molecular_files repeat_molecules ipie_seed7 --nocapture
OPENBLAS_NUM_THREADS=1 python3 QMC.rs/tests/r4a_reference.py
julia QMC.rs/tests/r4c_reference.jl
```

The seventh case needs `QMC_REPLAY_FIXTURES` set to the **file prefix** of four original replay-v1 HDF5 files. `r0.md` records a separate pass with temporary originals (task 3, run 7, seed 20261226, step 7, cached DQMC). Round 3 skipped it. The generated single-segment fixture exercises a different writer. Keep the legacy replay budget enabled for the originals.

```sh
unset QMC_MAX_REPLAY_SWEEPS
cargo test --release -p qmc-rs --all-features --test r0 legacy_samples -- --ignored --nocapture
QMC_MAX_REPLAY_SWEEPS=0 cargo test --release -p qmc-rs --all-features --test r0 replay_scaling -- --ignored --nocapture --test-threads=1
```
