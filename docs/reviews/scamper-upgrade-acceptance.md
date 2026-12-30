# Scamper 0.1.0-dev3 科研工作流验收

**`v0.1.0-dev3` 已发布**　[Publish #52640728523](https://github.com/UynajGI/scamper/actions/runs/52640728523) 在提交 `beddfb1a5334a4e64159fc8ecae3344cc9ee8967` 上首次执行成功（`success`），运行时间为 2026-12-29 23:53:31 至 2026-12-30 01:19:34 UTC。[验证作业](https://github.com/UynajGI/scamper/actions/runs/52640728523/job/162901574167) 通过版本、格式、Clippy、工作区测试、根包打包和 cargo-deny 检查。116 个测试结果段共 2945 通过、0 失败、126 忽略。[发布作业](https://github.com/UynajGI/scamper/actions/runs/52640728523/job/162943388748) 的 crates.io 发布和 GitHub Release 步骤均成功。

**此前两次运行**　提交 `7852c8c59bfdbe3ef6e5125cbc6707d77c0d9a98`，树 `1fe465c15c2967d71c81fe93386cf7ca2bd38f21`。[首次 Publish](https://github.com/UynajGI/scamper/actions/runs/52601969100) 在 `12c19dd` 的 Clippy 步骤失败，发布作业跳过。[修订 Publish](https://github.com/UynajGI/scamper/actions/runs/52604610704) 于 2026-12-29 20:13:53–20:59:13 UTC 运行，结论 `cancelled`。[验证作业](https://github.com/UynajGI/scamper/actions/runs/52604610704/job/162779004955) 通过版本、格式及 Clippy 检查，全工作区测试运行至 QMC 时触及作业 45 分钟上限。已结束的 100 个结果段共 2345 过、0 失败，未计中断段。根包打包、cargo-deny 和发布均跳过，无上传。

本地直接后继 `beddfb1a5334a4e64159fc8ecae3344cc9ee8967`（树 `a25f37a0022acb50c3795f374b37a3c930b58bc3`）仅将 Publish 的 `validate` 作业时限调至 360 分钟。首版本地完整检查约 207 分钟。两树各自对基线解析 YAML 比对，其他字段全部一致，原生提交钩子通过。离线包不含此工作流，复核 SHA-256 一致。本次远端验证耗时 84 分 1 秒，确认原 45 分钟超时问题已解决。

218 的首版本地候选以 `d406c067a734` 加工作区改动生成。`dev2` 是拆分、架构修复与版本切换的对照。首版 `dev3` 的 J01 四包清单 `inputs.json` 指纹为 `b3a16095d8599e05199361d98ecaee69d38f575704efe62e708309ec05640b7d`。与修复后的 `dev2` 导出目录逐文件比对，仅 `Cargo.toml`、`Cargo.lock`、Carlo 和 Scamper 的 README 不同。校准和 MPI 沿用相同实现的实测证据。本地验证不包含推送、远端 CI、发布或 StatMC.rs 开发。

下表时间均为 2026-12-29 UTC，指纹取 SHA-256 前 12 位。调度快照包含脚本，四包清单将工作区成员限定为四包，Python 单独以 wheel 校验。运行编号可用 `just test-status <ID>` 复查。专项目录相对 `target/scamper-upgrade/`，默认日志为 `run.log`。

| 证据 | 编号及指纹 | 时间 | 结论与复验入口 |
|---|---|---|---|
| B | `143855.876694`、`144005.225728`，`811f7fd7c71d` | 14:38:56–14:40:04、14:40:05–14:43:49 | 此两项 ID 补前缀 `20261229T` 和后缀 `Z`。全特性 `upgrade_b01`、`upgrade_b02` 10 过、1 忽略，长检补跑 32 万任务，峰值 10,944 KiB |
| L | `20261229T151657.947897Z`，`93a0e2f3ddfe` | 15:16:58–15:20:04 | `just test-bg long -p carlo-rs --test upgrade_c01 -p scamper --test research_e2e` 两项通过，独立复算见下文 |
| T | `20261229T154107.510127Z`，`31e23267aba1` | 15:41:08–15:50:42 | `just test-changed` 指定 `Carlo.rs/tests/upgrade_*.rs`、`CMC.rs/tests/upgrade_f02.rs`、`QMC.rs/tests/upgrade_f03.rs`、`scamper/tests/research_e2e.rs`，66 过、0 失败、3 忽略。三项分别见 B 和 L |
| M | `h02/matrix-r991sjsg`，对应 T | 15:42:35–15:43:24 | `python3 .github/scripts/test-research-mpi.py`，两种特性各 15 次独立启动，30/30 通过 |
| P | `io-31e23267aba1-crisnxt5`，wheel `03583faf5b80` | 15:49:18–15:49:25 | 安装后从外部目录验证导入来源，重放 CLI、16 份清单及两种旧档迁移 |
| X | `extensions-Bcw6aDnS`，`b9b46d783245` | 16:04:23–16:04:38 | `cargo run --locked -p scamper --example extensions --` 后接 `classical`、`quantum` 或 `sampler 新目录`。三模式通过，重复目录返回 OS 17。四包全目标全特性 Clippy 和格式通过 |
| S | `audit-DdrWi3tU`，基线 `d406c067a734` | 16:00 起 | `system.log` 中 `just test-system` 10/10。`base.log` 和 `current.log` 对同一组 src 目录执行 `just complexity`，各 61 条，去行号排序逐条相等，门禁仍失败 |

### 四包回归与 I2–I8 复验

以下测试均退出 0。`target/regression/runs/<ID>/` 保存默认和 release 的 `status.json`、`run.log`，增量使用 `target/regression/selection/runs/<ID>/`。各行按通过、失败、忽略列出，含文档测试。不同构建配置的用例有重叠。

| ID | UTC | 快照 | 复验方式 | 通过 / 失败 / 忽略 |
|---|---|---|---|---|
| `20261229T161328.513793Z` | 16:13:29–17:06:07 | `56da53e0eec4` | R3 修复后 dev2，`just test-bg fast -p carlo-rs -p cmc-rs -p qmc-rs -p scamper` 默认特性 | 2749 / 0 / 107 |
| `20261229T163656.826702Z` | 16:36:57–17:18:05 | `355460d2d536` | dev3，`just test-incremental` 实际执行工作区 benches、examples、tests 检查及全工作区 test-fast | 2818 / 0 / 110 |
| `20261229T170607.891708Z` | 17:06:08–17:59:00 | `355460d2d536` | dev3，`just test-bg release` 四包全特性 | 3003 / 0 / 129 |

增量中扣除工作区附带的非生产包 69 过、3 忽略后，dev3 默认四包为 2749 过、0 失败、107 忽略。`architecture` 和 `research_e2e` 均退出 0。release 中 Carlo、CMC、QMC、Scamper 分别通过 444、1072、1476、11 项，忽略 14、30、84、1 项。专项长检仅覆盖 B、L 和 M 所列范围。I2–I5 的定向证据与校准见 T、L、X 和下表，I6–I8 的实际安装、性能与发布前检查见后文。

### 25 项追踪

每行证据代码关联上表或下文同名专项的编号、指纹和时段。`upgrade_*` 用 `cargo test --locked -p <包名> --test <目标>` 复验，外部模式可用 `cargo test --locked -p scamper --test research_e2e` 复验。各轮有重叠，不累加测试数。

| 项目 | 证据 | 判定与核查点 |
|---|---|---|
| A01 | T、J01 | 通过。仅直接依赖 scamper，`smoke` 及锁定重放，旧 QMC 交付缺口见覆盖记录 |
| A02 | L、J01 | 通过。16 构型、64 条 CMC 链及能量换算 |
| A03 | L、J01 | 通过。64 条 SSE 链、平移及归一化负例，尾部限制见校准 |
| B01 | T、B | 通过。`upgrade_b01` 的过滤、顺序、溢出和大规模预览 |
| B02 | T、B、P | 通过。`upgrade_b02` 的 JSON、HDF5、旧档及不完整段拒绝 |
| B03 | T | 通过。`independent_scan_appends_and_reloads` 的追加、重排及冲突 |
| C01 | T、L | 通过。`upgrade_c01` 窗口、退化输入及三组 AR(1) |
| C02 | T、L | 通过。`upgrade_c02` 六例，扰动、短链对齐及常数指示量 |
| C03 | T | 通过。`upgrade_c03` 六例及 `rebin` 配对、尾箱和只读重算 |
| D01 | T、X、J01 | 通过。`models` 经典更新、守恒约束及粒子势 |
| D02 | T、X、J01 | 通过。`models` 的 8×8 对角化和五项拒绝 |
| D03 | T、X、J01 | 通过。`sampler` 4096 样本，拒绝 Flux 和续算 |
| E01 | T、J01 | 通过。`upgrade_e01` 四例和 `restart` 三个中断点 |
| E02 | T、J01 | 通过。`upgrade_e02` 六例和 `precision`。不推断重复检查的覆盖率 |
| E03 | T、J01 | 通过。`diagnostics` 嵌套平均、祖先与分母拒绝。约束偏差专项仍开放 |
| F01 | T | 通过。`upgrade_f01` 六例和 `free_energy`，仅正权、连通组内可比 |
| F02 | T | 通过。`upgrade_f02` 五例和 `scaling` 的多交点、奇异协方差、二维表 |
| F03 | T | 通过。`upgrade_f03` 四例和 `quantum_analysis` 的重加权、残差和外推 |
| G01 | P | 通过。两个环境各 9 个读取测试，依赖分支见下文 |
| G02 | P | 通过。两个环境各 2 个进程测试，覆盖中断、重放、错误和拒绝覆盖 |
| H01 | T | `upgrade_h01` 四例与 `batch` 本地通过。真实 Slurm 待验 |
| H02 | T、M | 通过。串行、Rayon、MPI 恢复、冲突和失败传播 |
| H03 | H03 | 18 组实测及超限复验完成，未确认持续回退。Metropolis 9 组未达精度，通信未单独计时 |
| J01 | J01、P | 本地通过。首版四组特性 32/32，修订包空缓存重建通过，矩阵见下文 |
| J02 | S、X、P、J01 | 修订版 Clippy 通过，Publish 见本页首段。主仓复杂度门禁未过，拼写待验 |

[工作流和历史问题](scamper-research-coverage.md) · [旧数据迁移与拒绝条件](scamper-upgrade-compatibility.md) · [外部消费者](../../scamper/tests/research/main.rs) · [命令行示例](../../scamper/README.md)

## Rust 独立使用记录

`cargo test --locked -p scamper --test research_e2e -- --nocapture` 创建隔离工程，直接依赖只有 `scamper`。`smoke` 对照枚举。`scan` 将每侧 24 个任务按温度和链数扩展为 32、40 个，核对重排、冲突与离线读取。`models`、`sampler` 使用自定义经典更新、量子键估计器和二态采样器，检查声明范围外的测量及恢复请求。`restart` 在热化第 4 扫、总第 17 扫以及第 22 扫后的未发布写入处恢复，逐次核对随机流、计数、32 个生产样本与控制器记录。`diagnostics` 区分无序实现与热重复、复权分母与祖先数。`rebin` 验证配对分箱、派生统计、原档只读和单独写出。`precision` 用实际测量驱动控制器。

可复算对照见 `upgrade_f01`、`upgrade_f02`、`upgrade_f03` 和 `free_energy`、`scaling`、`quantum_analysis` 模式。BAR 和 MBAR 限正权样本，断开的分量之间不报告自由能差。二维 Ising 测量表另用小晶格枚举核对。虚时间残差、SSE 展开阶数重加权和有限时间片外推各自保留物理定义。恢复接口限支持确定性重放的单流、每个生产 sweep 一个标量。重放成本随前缀长度增长。

## 校准

四站周期链取 J=1、β=0.5、h=0，共 16 个构型，精确总能量 −2.145374415963298。两侧分别以 122901 和 122902 为基种子，各 64 条独立链，每链热化 2,048 扫、测量 16,384 扫。原始长检为 `target/regression/runs/20261229T151657.947897Z/run.log`。SE 取 64 个链均值的样本标准差除以 8。

| 求解器 | 总能量 | SE | 绝对偏差 / SE | 分裂 R̂ | 折叠 R̂ | 主体 ESS | 尾部 ESS |
|---|---:|---:|---:|---:|---:|---:|---|
| CMC | −2.144687653 | 0.002064277 | 0.333 | 1.00001414 | 1.00001414 | 756715.924 | 746669.030 |
| SSE | −2.142740250 | 0.004946945 | 0.532 | 1.00004316 | 1.00001262 | 574103.119 | 上分位指示变量为常数 |

CMC 减 SSE 得 −0.001947403，合成标准误 0.005360364。无丢链和截断。两个估计均在 3 SE 内，SE 小于 0.02，两个 R̂ 都低于 1.01，主体 ESS 超过 400。尾部退化以 `ConstantIndicator` 记录。

`target/scamper-upgrade/calibration-31e23267aba1/` 保存外部重放代码 `replay.rs`、小端有符号 16 位能量序列 `energy.i16`、`check.py` 和 `independent.json`。重放时直接从 SSE 展开阶数算能量。独立统计使用 NumPy 各离散值的出现次数、并列平均秩和标准库正态分位数，分链去均值后零填充做 FFT，以初始正序列和单调序列求 ESS。128 个链均值和两个链间 SE 在绝对容差 `1e-12` 内一致，分裂及折叠 R̂ 的绝对差均小于 `1e-12`，主体 ESS 最大绝对差小于 `0.000041`。CMC 的 3 种能量中位数为 −4，折叠保留原秩次序。SSE 有 17 种能量，95% 分位数等于最大值 4，指示变量恒为 1。

AR(1) 各组 64 条平稳序列，每条 32,768 点，基种子 122921。统计低效因子 g 的 5%、50%、95% 分位数依次为

| 系数 | 理论 g | g 分位数 | ESS 中位数 | 中位相对误差 |
|---|---:|---|---:|---:|
| 0 | 1 | 0.9830、1.0109、1.0392 | 32415.14 | 1.0886% |
| 0.5 | 3 | 2.8994、3.0378、3.2457 | 10786.79 | 1.2597% |
| 0.9 | 19 | 17.5321、19.0419、20.7665 | 1720.84 | 0.2204% |

精度停止对照用 `upgrade_e02 repeated_checks_against_independent_fixed_budgets`，基种子 122941。固定组 32 批各 512 次，均值 1.5021428792。自适应组在第 3、4、5、6 次检查分别停止 4、21、6、1 批，对应 192、256、320、384 个样本，均值 1.4982919692。停止分布用于检查规则执行。重复检查下的区间覆盖率尚未校准。

## 运行证据

以下目录相对 `target/scamper-upgrade/`。`target/regression/selection/runs/` 存放定向与增量检查，`target/regression/runs/` 存放四包回归和长检。每次回归以 `status.json` 和 `run.log` 为准。各次快照有重叠，测试数分别列示。

| 检查 | 证据与结论 |
|---|---|
| 静态检查 | Rust 1.100.0，四包全特性全目标 Clippy `-D warnings`、`cargo fmt --all --check`、`git diff --check` 通过。调度器 `just test-system` 10 项通过 |
| 复杂度 | `just complexity` 返回 1。用 Lizard 1.24.1 按相同参数在原始提交和当前源码各检出 61 条警告，忽略行号后文件、函数和指标逐条一致。未调整阈值 |
| Slurm | `upgrade_h01` 和 `batch` 在本地多进程核对数组分片、冲突和失败重试。仅生成预览，集群实际提交、排队及资源记账待验证 |
| MPI | `h02/matrix-q73tcaf5` 的聚合输出发生交错，旧计数器漏记一项。改为每进程写独立日志。`h02/matrix-9l5d8qo3` 和重构后 `h02/matrix-r991sjsg` 各通过全部 30 次启动。MPI 与 MPI 加 HDF5 各覆盖 1、2、4 个进程，分开运行前缀、改变进程数拒绝、续算、写入冲突和失败传播 |
| Python | P 的 `python -S` 标准库环境通过 11、失败 0、跳过 0，耗时 0.540 s。`test_hdf5` 及 `test_conversions` 验证缺库时的 ImportError。全依赖通过 11、失败 0、跳过 0，耗时 1.434 s，实读 HDF5 并执行三种转换。NumPy 2.6.0、Pandas 3.1.2、xarray 2026.12.0、h5py 3.16.0 |
| 安装 | J01 的 `inputs.json`、`run.log`、各特性目录的 `metadata.json` 与 `debug.jsonl` 记录来源和运行。带校准的轮次另有 `release.jsonl` |

### 故障与复测时间线

- 15:36:49–16:13:27，旧默认四包 `20261229T153648.982096Z`（`49cf261dcc92`）2748 过、1 失败、107 忽略。唯一失败为 `architecture::shared_leaves_do_not_depend_on_families`。16:09 在当前树执行 `cargo test --locked -p qmc-rs --test architecture shared_leaves_do_not_depend_on_families` 复现，见 S 的 `r3-before.log`。原定向 T 仅选择升级用例，未包含架构测试。
- 15:59，`h03/bench-f_3_ypn2/build.log` 显示两侧共用缓存，第二侧只用 0.37 秒，两份二进制均为 `7b19b9b85612`。该轮仅构建，弃作对照。隔离两侧目标目录，16:19 进一步按每次运行隔离目标和中间产物目录。保留对照快照和二进制。
- 16:03，`extensions-dYhkZXbH/run.log`（`ab9ff96d82c3`）在 `custom_sampler.rs` 的导入换行处未通过格式检查。仅修正排版，X 通过。
- 16:10:16–16:12:20，R3 修复 `56da53e0eec4`。`analysis::weights` 原来直接从 `fermion` 导入 `Constraint` 和 `C64`。把两个类型和原运算移到共享层，旧路径再导出，未修改架构规则或数值阈值。S 的 `r3-after.log` 中 `architecture` 7/7，通过 `cargo test --locked -p qmc-rs --lib -- analysis::weights:: fermion::fft:: fermion::afqmc::` 43 项、忽略 11、过滤 276，四包 Clippy 和格式通过。`r3-complexity.log` 仍为同一批 61 条告警。
- 16:21，切换 dev3 后下游锁仍指向 dev2，`cargo metadata --offline --locked --manifest-path .github/tests/qmc-consumer/Cargo.toml --format-version 1` 拒绝更新。仅同步两个路径包版本。跨目标元数据解析另缺 `r-efi 7.2.0`，本机加 `--filter-platform x86_64-unknown-linux-gnu`。保留 `dev3-Esh792du/consumer-lock.log`、`consumer.log` 和 `consumer-linux.log`。

### H03 性能复验

拆分前 `verify-jbjj0is2` 与拆分后 `verify-1lsri44c` 使用相同 `scamper/benches/research.rs`（`c9184a237f5e`）。`h03/bench-sig14l2j` 用 rustc 1.101.0，核 52–55，二进制 `63a159e5e9ce`、`56d0f60d1788`。固定四站 Ising、基种子 122903、八链各预热 2048 扫、采样 16384 扫，步长 1，JSON 箱宽 16。每批先丢弃第 0 轮，再对 HeatBath 和 Metropolis、Summary/Bins/Series、1/2/4 工作者的 18 组交替各测五轮。`rounds-*.log` 逐项列出 180 条记录和最小值、中位数、最大值，`summary-*.json` 保存中位数与比值。工作线程时间重叠，通信未单独计时。

- 16:10:52 首测，HeatBath 的 Bins/1、Series/1 耗时分别增加 12.3%、11.2%，Bins/2 峰值增加 11.3%。16:12:59 复测，原三项均未再越线，四工作者另有四组越线，最多为 Metropolis Summary/4 增加 24.1%。
- 16:17:27–16:22:27，`h03/control-WGzQJyvi` 固定两份原二进制换至 37–40 核。`forward.log` 先测基线，`reverse.log` 先测候选，反向记录按 `control.log` 对调标签。HeatBath Series/4 两次分别慢 23.0% 和 15.2%。四批合并后每侧每组 20 项，耗时中位数比 0.893–1.037，峰值比 0.965–1.022。该组采集阶段比值 1.144，包含线程启动、抽样和汇合。汇总不抵消单批超限。
- 每批仅 HeatBath 的 9 组达到固定目标，绝对误差 0.000233，链间 SE 0.009293。Metropolis 的 9 组绝对误差 0.026745，SE 0.009752，超过绝对误差 0.02 的限制，保留 `target_cost_s=unmet`，不能将实际耗时解释为达标成本。两侧每组均值、误差、主体 ESS 和逐链字段逐项相同。

**正式复测**　`h03/bench-kvhyshzr`，16:19–16:53:02，Rust 1.100.0，核 32–35。复跑时在仓库根执行 `RUSTUP_TOOLCHAIN=1.100.0 CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS=4 nice -n 15 taskset -c 32-35 python3 .github/scripts/bench-research.py target/scamper-upgrade/j01/verify-jbjj0is2/packaged-source --candidate target/scamper-upgrade/j01/verify-xsr3lsdp/packaged-source`。驱动仍为 `c9184a237f5e`，候选含 R3 修复。`build.log` 中两个独立二进制分别为 `7b19b9b85612`、`f25ba4892dba`。`rounds-0.log`、`rounds-1.log` 和 16:58:39–17:00:34 原二进制追加的 `rounds-2.log` 共 540 条有效原始记录。下表列出所有曾超出 1.10 的指标，数值为候选中位数除以基线中位数。

| 组与指标 | 首测 | 复测 | 追加 |
|---|---:|---:|---:|
| HeatBath Series/1 耗时 | 1.140 | 0.812 | 0.961 |
| HeatBath Summary/2 峰值 | 1.137 | 1.022 | 0.997 |
| HeatBath Summary/4 耗时 | 1.128 | 0.883 | 1.016 |
| Metropolis Bins/4 耗时 | 1.143 | 0.856 | 0.970 |
| Metropolis Series/2 峰值 | 0.889 | 1.193 | 1.023 |
| Metropolis Summary/2 峰值 | 1.005 | 1.002 | 1.135 |
| HeatBath Series/2 峰值 | 1.060 | 0.975 | 1.137 |
| HeatBath Bins/4 耗时 | 0.932 | 0.780 | 1.108 |

17:07:48–17:08:06 的 `focus.log` 对最后三组使用 `H03_CHILD` 原索引、预热一次再交替五轮，比值依次为 0.925、1.167、1.000。Bins/4 耗时变化主要在采集阶段（1.151 降至 1.007）。Series/2 峰值再次超限，`memory.log` 反向先跑候选，峰值中位数 24248 对 24244 KiB，同一候选自身跨度 21216–25340 KiB。仅作诊断的 `MALLOC_ARENA_MAX=1` 正反向分别测得 23040 对 23092、22976 对 23028 KiB，差距均小于 0.3%。`control-WGzQJyvi/same.log` 同二进制自比也在该组出现耗时增加 15.8%、峰值增加 15.7%。结果支持多线程分配及主机波动影响峰值，未确认持续的源码回退。保留原超限结果，单内存区对照不计入门槛。

### J01 打包与安装

| 目录（`j01/` 下） | 导出指纹 | 时段 | 实际范围 |
|---|---|---|---|
| `verify-b042wv2k` | `1d86f16e51d1` | 15:24:27–15:40:17 | 首轮四组通过，基准驱动与后两轮不同 |
| `verify-jbjj0is2` | `20c2386c24b1` | 15:38:07–16:01:50 | 拆分前，四组各 9 个模式通过 |
| `verify-1lsri44c` | `d8f686686458` | 15:41:07–16:10:31 | 拆分后，对应 T，四组含校准，保留 H03 对照 |
| `verify-d_w2ayuq` | `7b989e97e092` | 16:05:01–16:10:01 | 加入 X。四组各 8 个模式通过，`extensions/run.log` 另按 README 复制 7 个文件在独立工程跑通三模式。此包早于架构修复 |
| `verify-xsr3lsdp` | `e065c1670c95` | 16:16:42–16:22:08 | R3 修复后的 dev2，每组 8 个模式通过。`portable-WQ3SD3MW` 另以空缓存从 `c1ed6967cce3` 解包运行三模式，Python 读回 1 段，两套环境各 11 过 |
| `verify-qoib9gmw` | `b3a16095d859` | 16:20:57–16:32:45 | 首版 dev3，每组 8 个模式通过，32/32。消费者锁 `6789eaaeaf9b`，四个 `.crate` 与首版便携包内归档逐一同哈希 |
| `verify-2bt216n1` | `3d5dc07f400b` | 20:16:10–20:19:30 | 修订版 dev3，Rust 1.100.0，`verify_packages.py --skip-calibrate`。默认、HDF5、MPI、组合各 8/8，消费者锁 `6789eaaeaf9b`，四个 `.crate` 与修订包逐字节相同。校准沿用 L |

**dev3 离线安装**　分发包为 `dist/scamper-research-0.1.0-dev3-126169a47aa0.tar.gz`，SHA-256 `126169a47aa04913ff0723b11a629225bf853f144573ca1fac6a7cbb99a4dd23`。仓库根以 `python3 -B .github/scripts/bundle_research.py` 生成含 vendor 的独立工程。安装时在全新目录解压，进入 `scamper-research-0.1.0-dev3`。准备 Rust 1.100.0 和 Python 3.10+，可选特性另需 MPI、HDF5 开发库。

```bash
sha256sum -c SHA256SUMS
cargo run --locked --offline -- classical
cargo run --locked --offline -- quantum
cargo run --locked --offline -- sampler two-level
cargo build --locked --offline -p scamper-research-cli --bin research
python3 -m venv .venv
.venv/bin/python -m pip install --no-index python/*.whl
.venv/bin/python -c "from scamper_io import read_archive; print(len(read_archive('two-level/custom-sampler-raw')))"
```

修订包 `portable4-NhCdRqQ9/run.log`（20:14:58–20:16:09 UTC）用 Rust 1.100.0 和空 `CARGO_HOME` 通过全部 7 项校验、三种示例、CLI 构建和 wheel 读回（1 段）。`example.log` 记录 README 的 16 份清单。`wheel.log`（20:16:20–20:16:24）验证新 wheel `76d1b28a2c20` 的安装路径，标准库与全依赖各 11 过、0 失败、0 跳过，分别耗时 0.824 s 和 2.596 s。新旧 wheel 内 7 个文件逐一相同。

首版包 `82e5f99ff96e` 的 `portable3-3sRhZwpV/run.log`（16:24:34–16:32:10）使用空 `CARGO_HOME`，7 项校验全过。三模式分别核对 16 个状态、8×8 矩阵和 4096 个采样点。Python 返回 1 段。以同一包的 `README.md` 中 `Job` 示例调用内置 CLI，生成 16 个 `0.manifest.json`。重复运行请另选新目录。随包 wheel `2705185864ae` 在独立安装目录复验，标准库 11 过、0 失败、0 跳过（7.608 s），全依赖 11 过、0 失败、0 跳过（5.808 s）。

默认、HDF5、MPI、HDF5 + MPI 各自核查 `legacy`、`package`、`smoke`、`models`、`sampler`、`restart`、`precision`、`diagnostics`。`--skip-calibrate` 仅省略 `calibrate`。在仓库根执行 `RUSTUP_TOOLCHAIN=1.100.0 CARGO_NET_OFFLINE=true python3 -B .github/scripts/verify_packages.py` 可重建带校准的完整矩阵。需要已缓存的 Cargo 依赖和本机 HDF5、MPI 开发库。脚本隔离四包成员，离线 `cargo package`，解包核对版本和路径，按 `metadata.json` 及实际编译产物确认四个来源。

独立复用时将同轮 `local/` 和 `consumer/` 放入空目录，或按 `run.log` 校验四个 `.crate` 的 SHA-256，再以 `tar -xzf` 分别解入 `local/`。保留消费者的 `[workspace]`、唯一直接依赖 `scamper = "=0.1.0-dev3"` 和四个 `[patch.crates-io]` 相对路径。进入 `consumer/` 执行 `cargo build --locked --offline`，在新空目录用生成的 `j01-consumer` 运行 `smoke`。其他组合在构建时加 `--features hdf5`、`--features mpi` 或 `--features hdf5,mpi`。每个写入模式使用新的空目录。回退时切回原消费者、锁文件和原档，另存新档及失败日志。

工作区和继承的消费者锁经 `carlo-rs → tracing 0.1.44` 选用 `pin-project-lite 0.2.17`。本机索引已标记撤回，打包告警，已有锁仍可离线重放。`audit-DdrWi3tU/fresh.log` 在 16:02–16:04:58 以 `verify-1lsri44c` 的解包目录另建无锁消费者，`cargo generate-lockfile --offline` 选择 `tracing 0.1.45` 与 `pin-project-lite 0.2.19`，`cargo check --offline --locked --all-features` 通过。该检查只证明本机缓存可重新解析和编译。项目锁未改，发布前仍需审查依赖升级。

Python 从 `io-31e23267aba1-crisnxt5/wheels/` 取 `scamper_io-0.1.0.dev2-py3-none-any.whl`，SHA-256 `03583faf5b80ef26485537b3d8eb362b686e6a70725696736e7139e9833ec6c8`。新环境执行 `python -m pip install --no-index --no-deps <wheel>`。JSON 可直接读，可选转换和 HDF5 另装上述依赖。运行任务前 `cargo build --locked -p scamper --bin research`，将 `SCAMPER_RESEARCH_BIN` 指向产物绝对路径。复验脚本 `io-env/bin/python verify_io_31e23267aba1.py` 应从仓库根以两者完整相对路径执行，复用 `g01-31e23267aba1` 夹具，另建运行目录。

### dev3 发布前本地检查

以下日志均在 `dev3-Esh792du/`。主仓库与隔离公开目录分别取证。主仓库测试快照 `355460d2d536` 不含 `.github/tests/`，另按下游锁指纹核验。

- `static.log`（16:20:34–16:24:10，`d136af04fc41`）确认四个生产包均为 `0.1.0-dev3`。全工作区 `cargo fmt --all --check`、`cargo clippy --locked --workspace --all-features --all-targets -- -D warnings` 和 `just doc-check` 返回 0。文档仍有 Carlo 10、CMC 14、QMC 58 条警告。`just typos` 因本机无 typos 返回 127。`just publish-dry` 因 28 个未提交文件返回 101，干净快照补验见下。`deny.log`（16:21:05–16:21:09）中 `cargo deny --offline --locked --all-features check advisories licenses` 通过并报告撤回告警，公告仅限本地缓存。`system.log` 16:21:47 通过 10/10。
- `consumer-linux.log`（16:22:03–16:36:26，锁 `0ab7d53d5986`）在 `.github/tests/qmc-consumer` 运行 `cargo test --locked --offline`，默认 3 过，`--features hdf5` 4 过，`--features mpi` 4 过，`--features mpi,hdf5` 5 过，均 0 失败、0 忽略。公开基线没有此独立测试目录。
- `public.log`（16:25:03 起）以 `dev3-public` 的 HEAD `1962bbde8ff3` 加暂存改动验证，`git ls-files -s | sha256sum` 为 `18f53e07e120`，根锁 `77bc81d88729`。公开工程保留 `MCMC.rs`，无本机 `test-fast` 配置。`version.log` 确认四包版本符合 `v0.1.0-dev3`。暂存差异检查、Linux 锁定元数据、格式、离线公告与许可、全工作区全特性全目标 Clippy `-D warnings` 通过。`dry.log`（16:25:26）用 `git checkout-index` 导出干净的 `staged/`，逐目录比对四包和 Python 后执行 `cargo package -p carlo-rs --no-verify`，111 个文件，归档 `7bd6072718cc` 与便携包一致。
- `20261229T155044.060140Z`（15:50:44–16:36:55，`31e23267aba1`）旧增量工作区检查通过，测试 2817 过、1 失败、110 忽略，失败同 R3。`audit-DdrWi3tU/incremental-retest.log` 记录等待锁释放和 `just test-incremental` 重提。

### 首版对照与修订记录

首版 `dev3-public` 提交 `12c19dd68292955ae1cc37f9fb76bafcb4553c17`，树 `7aad7c5aee3ef6e33b6f88e0a6243202958aab2d`，工作区干净。提交前后索引清单均为 `18f53e07e120`。19:52 UTC 复核 §8.1、主仓指纹 `355460d2d536`、下游锁、便携包及四包与 Python 目录，未发现需重打包的变化。

- `dev3-Esh792du/public.log` 在 16:25:03–19:52:01 完成公开工作区检查。`cargo test --locked --all-features --workspace --no-fail-fast` 含 `MCMC.rs`，116 个测试结果段共 2945 过、0 失败、126 忽略，退出 0。QMC 的 `suite` 为 540 过、17 忽略。该次 debug 与主仓四包 release 的范围不同。
- `dev3-Esh792du/clean-dry.log` 于 17:38:55 在干净提交上直接复跑 `cargo package -p carlo-rs --no-verify` 成功，112 个文件，归档 `a5f3b7da31ff`。相较 `dry.log` 仅多 `.cargo_vcs_info.json`，其余 111 个文件内容相同。其余三个包的本地消费见 J01。注册表依赖解析须待各前置版本发布后验证。
- 主仓 `just complexity` 的 61 条原有告警仍阻止该门禁通过，`just typos` 缺工具。两项未列入公开候选 `publish.yml`。公开锁的 `pin-project-lite` 撤回告警仍在，离线审计不能覆盖最新公告。本轮远端仅跟踪指定标签的 Publish，其他 CI、nightly 和真实 Slurm 未验。

首次 Publish 于 20:00:35 UTC 以 Clippy 101 结束。`dev3-clippy` 修复 `MCMC.rs/src/tempering.rs` 零尝试分支、QMC 键矩阵采样器的 `map_or` 及稳定化测试模块位置。数字工具链名 `1.101.0` 未注册，使用本机 `stable`（rustc 1.101.0，`4fe83d837`），关闭自动安装。20:07:13 UTC 通过原生 fmt、check、Clippy 和提交格式钩子，typos 缺失按原规则跳过。

四包清单 `3d5dc07f400b` 的 1020 项输入与首版相比仅上述两项 QMC 源文件变化。除四包工程专用的根 `Cargo.toml` 和 `Cargo.lock`，其余 1018 项均与公开修订提交一致。QMC 归档 `b47b6c192d02` 的 478 个文件与解包目录逐一相同。`MCMC.rs` 未随四包分发。

CMC 的 C04、C05、C07 和 QMC 的 FFT 相位抵消、AFQMC 约束偏差保留原专项条件。历史 QMC 完整库验收 `verified=false`，各项记录见覆盖表。