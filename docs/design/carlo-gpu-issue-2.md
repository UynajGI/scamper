# Carlo 的可选 GPU 执行层

本提案基于 [Scamper v0.1.0-dev3](https://github.com/UynajGI/scamper/releases/tag/v0.1.0-dev3)，对应 [GPU 设计议题 #2](https://github.com/UynajGI/scamper/issues/2) 与 [#1 的批量调度讨论](https://github.com/UynajGI/scamper/issues/1)。下文的设备接口和 Cargo 特性均为拟议设计。

建议保留 Rayon 和 MPI 的任务调度方式，在 Carlo 中引入独立的设备执行层。首版通过默认关闭的 `gpu-wgpu` 特性引入 `wgpu`。先用 [CMC 静态渗流](https://github.com/UynajGI/scamper/issues/3) 的点渗流和键渗流样本计算两组顶点之间的跨越概率。每个样本只返回一位结果，CPU 可以对同一占据构型独立求解。先确定哪类图和批量能缩短端到端耗时，再扩展到其他观测量。

## 接口分工

[Backend](../../Carlo.rs/src/backend/mod.rs) 在主机上分配独立任务。`spawn_tasks` 接收能访问宿主内存及可变随机数生成器的 Rust 闭包。GPU 需要预先确定的数据布局、内核和启动尺寸。保留现有 `Backend`、`MonteCarlo`、`Scheduler::try_run_parallel` 及其随机流，给 [Scheduler](../../Carlo.rs/src/scheduler.rs) 增加独立的批量入口。现有链式采样代码无需修改。

| 组件 | 职责 | 生命周期 |
|---|---|---|
| Carlo 调度器 | 切分样本区间，按需分配任务，维护完成记录，按逻辑顺序交付结果 | 一次运行 |
| Carlo 设备执行层 | 枚举和选择适配器，管理设备、队列、缓冲区和编译缓存，返回执行记录与错误 | 每进程按设备共享 |
| CMC 渗流实现 | 校验图与观测量，生成占据掩码，提供 WGSL、CPU 算法和结果解码 | 图与查询固定时复用 |
| Carlo 测量与归档 | 按样本接收观测，沿用现有分箱、误差和归档语义 | 参数点、链及副本分别维护 |

### Rust 接口草案

以下类型仅表示边界。`Batch` 表示带任务标识的半开样本区间。`Ticket` 是已提交操作的句柄。`Report` 记录实际设备和计时。调用方可以在等待首个结果之前提交后续批次。

```rust
pub trait BatchWorkload {
    type Input;
    type Output;
    type Error;

    fn prepare(&self, batch: &Batch) -> Result<Self::Input, Self::Error>;
    fn cpu(&self, input: &Self::Input) -> Result<Self::Output, Self::Error>;
    fn record(&self, batch: &Batch, output: Self::Output, sink: &mut SampleSink)
        -> Result<(), Self::Error>;
}

pub trait KernelExecutor {
    type Buffer;
    type Kernel;
    type Ticket;

    fn capabilities(&self) -> &Capabilities;
    fn allocate(&self, desc: BufferDesc) -> Result<Self::Buffer, DeviceError>;
    fn compile(&self, spec: KernelSpec<'_>) -> Result<Self::Kernel, DeviceError>;
    fn submit(&self, commands: CommandList<'_, Self::Kernel, Self::Buffer>)
        -> Result<Self::Ticket, DeviceError>;
    fn finish(&self, ticket: Self::Ticket) -> Result<Readback, DeviceError>;
}

pub enum Progress<T, O> {
    Pending(T),
    Complete(O),
}

pub trait DeviceWorkload<D: KernelExecutor>: BatchWorkload {
    type Prepared;
    type Pending;

    fn bind(&self, device: &D) -> Result<Self::Prepared, DeviceError>;
    fn enqueue(&self, device: &D, state: &Self::Prepared, input: &Self::Input)
        -> Result<(Self::Pending, D::Ticket), DeviceError>;
    fn advance(&self, device: &D, state: &Self::Prepared, pending: Self::Pending,
               result: Readback)
        -> Result<Progress<(Self::Pending, D::Ticket), Self::Output>, DeviceError>;
}
```

`KernelSpec` 声明源语言、程序、入口和绑定布局。首版仅接受 WGSL。`CommandList` 支持上传、按三维工作组数分派、清零和回读。`Prepared` 只保存可共享的图、查询和编译结果，`Pending` 独占当前批次的可写缓冲区、样本区间和迭代位置。每次 `finish` 返回含输出长度和 `Report` 的 `Readback`。`advance` 根据回读结果决定继续迭代或交付最终数据。每批可以经历多次提交，只有 `Complete` 才能送入归档。队列确认最后一次使用结束后再归还缓冲区，即使调用者已经取消等待也要遵循此规则。

CPU 批量入口只要求 `BatchWorkload`。启用设备入口时增加 `DeviceWorkload` 约束。`SampleSink` 接收按逻辑编号排列的样本，设备句柄和 WGSL 类型不进入测量接口。首版将命令构造器作为 Carlo 和 CMC 之间的实验接口，保留通用的批量入口。第二个模型接入后再确定命令接口的稳定范围。

### 特性与选择

| Cargo 特性 | 可用路径 |
|---|---|
| 默认 | 现有 CPU 接口和 CPU 批量入口，无图形驱动要求 |
| `gpu-wgpu` | `scamper` 转发到 `cmc-rs`、`carlo-rs`。CMC 提供 WGSL，Carlo 持有可选 `wgpu` 依赖 |
| `mpi` | 现有 CPU 任务分配 |
| `mpi,gpu-wgpu` | 两者可同时编译。首版仅支持单机明确指定设备归属的运行。未指定映射的多进程 GPU 请求返回配置错误 |

运行时策略为 `Cpu`、`PreferGpu`、`RequireGpu`，现有入口继续走 CPU。只有显式选择 `PreferGpu` 才允许按规定回退。缓存以进程内设备选择条件、适配器标识和所需能力为键。无可用设备的结果也缓存。设备丢失或调用方要求重新枚举时失效。多线程共用一个设备队列及有上限的在途请求数。软件适配器单列为 `software`，未知适配器单列为 `unknown`，均不满足 `RequireGpu`。

| 错误 | 处理 |
|---|---|
| `NoAdapter`、`UnsupportedCapability`、`UnsupportedWorkload` | 选择设备前处理。允许时按原样本编号转 CPU，写明原因 |
| `InvalidInput`、`InvalidDispatch`、`CompileFailed`、`InvalidReadback` | 保留批次、入口、尺寸和诊断，停止提交该类任务。拒绝用回退掩盖模型或程序错误 |
| `OutOfMemory` | 先降低并发和批内分片大小。保持逻辑区间，达到最小分片后再按策略报错或转 CPU |
| `DeviceLost`、`Timeout` | 丢弃所有未提交到结果档案的部分输出，失效相应设备资源，有限次重新初始化或按策略重算 |

按实际适配器检查缓冲区总大小、单个存储绑定大小、绑定数、工作组数和工作组维度。字节偏移、对齐和索引使用带溢出检查的运算。`usize` 转 `u32` 必须检查范围。若整张图无法表示，返回能力错误。首版保留 `unsafe_code = "deny"`。CUDA 的独立特性与底层外部函数接口另行设计。

## 独立样本与续跑

1. [GridTask](../../Carlo.rs/src/job/grid.rs) 给出参数点、链、副本与基础种子。批量路径为每个绝对样本号 `s` 使用 `task.stream_key().with_phase(RngPhase::Measurement).with_substream(s)` 派生 CPU 随机流。样本数超出编号范围时拒绝请求。保留原有连续链的 RNG 语义，独立样本使用单独标记的流版本。
2. 用固定逻辑区间 `[start, end)` 表示一个批次。CPU 工作线程从同一个有界队列动态领取，设备只接收已经分配的区间。设备可以继续拆分单批，分片与重试次数均不进入种子。相同图和查询共用只读上传数据。不同参数点轮流获得提交机会，限制单个参数点占用的在途批次数。
3. 完成标识包括运行配置标识、任务、链、副本和样本区间。配置标识覆盖拓扑及边序、边界、分布、种子、流版本和观测定义。先写入包含标识、计数、结果和校验信息的独立文件，再通过同一文件系统内的原子发布使整个批次可见。每个逻辑区间最多采用一个结果。重试返回相同内容时去重，内容冲突时停止合并。
4. 重启时从已提交批次重建完成区间，核对重叠和缺口，仅调度缺失部分。允许改变物理分片和设备并发度。读取器按绝对样本号重建数据，批次乱序到达不会改变分箱边界。首版无需保存显存、队列句柄或中间可达集合。
5. [Context](../../Carlo.rs/src/context.rs) 每个样本接收一个 `0` 或 `1`，按原有时序推进测量。最终结果沿用 `Measurements` 与 `Results`。批次是调度单位，标准误的统计单位仍是独立样本。若采用提前停止，决策只读取连续完成前缀，防止耗时短的样本先进入估计。

## CMC 首个内核

CPU 参考路径沿用 [静态渗流模型](../../CMC.rs/src/percolation/carlo.rs) 和 [边界查询](../../CMC.rs/src/percolation/query/boundary.rs)。首版只处理一个边界查询。选择最大簇、簇矩、绕行数或多个相关观测时，保留整组 CPU 计算，避免为不同观测重采样。`ComponentSummary::raw_second_moment` 使用 `u128`，若后续加入 GPU 归约，需单独规定宽整数求和与溢出语义。

### 数据布局

图使用 [CSR 邻接表](../../CMC.rs/src/lattice/graph.rs)。固定的偏移量、邻居、边编号和边界集合一次上传。每个 `u32` 的同一位在所有顶点与边上对应同一个样本。对 `B` 个独立样本取 `W = ceil(B / 32)`，尾字用有效位掩码清零，整除时掩码为全一。连续存放 `[顶点或边编号][字编号]`。

- 点渗流上传每个顶点的开放掩码 `A[v]`，边掩码 `E[e]` 取有效位集。
- 键渗流上传每条无向边的开放掩码 `E[e]`，顶点掩码 `A[v]` 取有效位集。CSR 两个方向共用同一个边编号。平行边保留独立编号。
- 顶点数 `V`、无向边数 `M`。每批动态输入分别为 `4VW` 或 `4MW` 字节，两份可达集合共 `8VW` 字节。每个查询的最终回传为 `4W` 字节，收敛标志、对齐和队列开销另计。

例如 256 × 256 的开边界方格一次处理 1,024 个点渗流样本，上传 8 MiB 位图，两份可达集合占 16 MiB，跨越结果为 128 字节。传输量由输入主导。若采样和上传占据主要时间，下一步优先评估按样本编号在设备上生成掩码。

### 可达性传播

令 `S` 和 `T` 为起点、终点集合。下式对每个字独立计算。初始时 `S` 中顶点的 `R₀[v] = A[v]`，其余为零。每一轮从旧缓冲区读取，向新缓冲区写入。

```text
R_next[v] = R[v] | (A[v] & OR_{(u,e) in adj(v)} (R[u] & E[e]))
answer    = valid & OR_{v in T} R[v]
```

每轮增加一条边的可达范围。第零轮就检查交集中的开放点，空集合直接给出全零。自环不会新增可达位。对非空图，任意简单路最多有 `V - 1` 条边。每轮采用独立分派形成跨工作组的同步边界，避免用工作组内屏障假设整张图已同步。若连续多轮合并提交，收敛标志必须对应最后一轮，或保守地多算一组。只有全部有效位已命中、传播无变化或已达简单路上界时才可结束。提前耗尽时间预算的批次保持未完成状态。

### 计算成本与算法选择

传播 `D` 轮的全图扫描需要 `O(W D (V + M))` 次基本操作。长链上 `D` 可达 `V - 1`。对上面的方格，如果所有顶点开放，左边界的可达性至少经过 255 轮才能到达右边界。逐轮扫描整个图时，仅读取每个顶点自己的旧值并写回新值就涉及 `255 × 16 MiB = 4,080 MiB` 的逻辑访问量，另有邻居和掩码读取。缓存命中会改变实际显存流量。128 字节的最终回传只说明输出小，选型时还要计入图内传播的成本。

建议先保留三条路径，分别为已有的 CPU 连通分量、CPU 位并行和 GPU 位并行。三者使用同一组占据构型。用端到端样本吞吐量决定是否推荐 GPU，再根据耗时分布确定优化方向。

| 主要开销 | 下一步 | 需要保持的语义 |
|---|---|---|
| CPU 采样和上传 | 双缓冲重叠生成、上传与计算，必要时评估设备端采样 | 样本编号由主机调度器指定 |
| 跨工作组同步和传播轮数 | 在规则方格上分块，工作组在块内传播，再按轮交换边界上新增的可达位。任意图继续使用 CSR 路径 | 块边界交换至全局收敛，不能把块内收敛当作全图结果 |
| 少量样本拖慢整批 | 按字记录未决样本。已命中或已收敛的字退出后续分派，仅在节省的读取量大于压缩成本时重排 | 压缩时保留原始字编号及位序，结果按原编号还原 |
| 同时请求最大簇和簇矩 | 独立设计并行连通分量与宽整数归约 | 一次占据生成供所有观测共享，保持配对关系 |

一个 `u32` 固定容纳 32 个样本。调度器按可用内存和任务长尾选择批次大小，设备执行器按适配器限制选择工作组尺寸，两者独立调整。

## 观测与阶段安排

每次尝试保留 `task_id`、`chain`、`replica`、`start`、`end`、`attempt`、请求策略、实际执行器、适配器类型、驱动、图规模、上传与回读字节、传播轮数、回退原因和完成状态。时间统一用纳秒，区分 `prepare`、`queue_wait`、`upload`、`kernel`、`download`、`reduce`、`persist` 和 `wall`。GPU 时间戳可用时记录设备计时及时间戳周期。缺少相应能力时设备计时留空，单列主机提交到完成的等待时间。重叠执行的阶段不可直接相加。冷启动与稳态分别记录，按图、批量和实际执行器报告已提交样本数每秒、批次耗时 p50/p95/p99 及重试成本。混合运行单列 CPU、硬件 GPU、软件适配器的样本数。

| 阶段 | 交付与决策依据 |
|---|---|
| 1 | 独立样本批量入口、动态领取、完成记录、CPU 参考实现及 CPU 位并行路径。明确区分现有连续流与按样本派生的随机流 |
| 2 | 可选 `gpu-wgpu`、缓冲池、实际设备记录、点与键渗流跨越内核。固定占据输入时逐样本的跨越位必须完全相同，覆盖尾字、重叠边界、空集、自环和平行边 |
| 3 | 按图尺寸、开放概率、批量和设备比较端到端耗时及长尾。对独立随机流另用多种子统计对照，种子数经 `SCUTTLE_ZSCORE_SEEDS` 调整。退化概率按确定结果处理。没有稳定收益的区间继续推荐 CPU |
| 4 | 根据计时决定优先优化输入生成、主机传输或连通性。引入设备随机数前固定计数器到样本、顶点或边及抽取序号的映射，记录实现版本和概率阈值的离散化规则 |

多节点 GPU、通用链检查点、CUDA 专用优化、量子蒙特卡洛、量子硬件及 Wolff、Swendsen–Wang、worm 更新独立规划。

相关接口见 [wgpu 设备限制](https://docs.rs/wgpu/latest/wgpu/struct.Limits.html)、[查询集与回读](https://docs.rs/wgpu/latest/wgpu/struct.QuerySet.html) 和 [WGSL 同步语义](https://www.w3.org/TR/WGSL/#synchronization-builtin-functions)。
