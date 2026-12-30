# Scamper 升级兼容性（J01）

本文列出读取条件、迁移例程和版本边界。dev3 四种特性组合的独立安装、恢复及 Python 回读结果见[交付验收记录](scamper-upgrade-acceptance.md)。

## 四包旧入口与特性

[工作区](../../Cargo.toml)四个生产包版本均为 `0.1.0-dev4`。`cuda` 和 `gpu-wgpu` 是新增的可选特性，未纳入 dev3 验收。下表限定到列出的公开入口，不承诺任意旧代码或二进制兼容。

| 包 | 可继续使用的 Rust 入口 | 默认特性与转发 |
|---|---|---|
| [carlo-rs](../../Carlo.rs/src/lib.rs) | `carlo_rs::{MonteCarlo, Context, TaskMaker, Run, RunConfig, Scheduler, Results}` | 默认空，`hdf5`、`mpi` 独立可选 |
| [cmc-rs](../../CMC.rs/src/lib.rs) | `cmc_rs::{ClassicalMC, IsingModel, HeatBathCore}` | 默认 `hypergraph`，两项均转发 Carlo |
| [qmc-rs](../../QMC.rs/src/lattice/mod.rs) | `qmc_rs::lattice::sse::SseTfim`，也可从 `lattice` 导入 | 默认空，两项均转发 Carlo |
| [scamper](../../scamper/src/lib.rs) | `scamper::{carlo_rs, cmc_rs, qmc_rs}`，三包也可直接依赖 | 自身默认空，保留 CMC 默认特性，两项均转发三包。未重导出 `statmc-rs` |

## 旧结果迁移

先保存旧程序、锁文件、输入、原始归档和最后有效检查点。**旧档只读，迁移到新目录，回读一致后再切换引用。**

[旧结果读取器](../../Carlo.rs/src/output/archive.rs) `read_legacy(path, Format::Json)` 接受含 `observables` 对象且无顶层 `major` 的旧布局，启用 `hdf5` 后可用 `Format::Hdf5` 读取旧结果组。旧 JSON 即使写了 `major: 1` 也拒绝。校验已知估计量和数组形状，拒绝 `mean: null` 等坏值。`metadata.version` 是生产者信息，不能据此选择清单版本。

[Results](../../Carlo.rs/src/results.rs) 的 `from_json` / `to_json` 适合元数据完整的旧公开 JSON。缺少 `array_observables`、`complex_observables` 或 `metadata.attributes` 时对应集合为空。整块 `metadata` 缺失会触发当前版本和时间等默认值，部分必需字段缺失则可能解析失败。要保留缺失语义，使用 `read_legacy`，单位、归一化、流标识和来源不明时保持未知。

在仓库根运行下例，把 `results-old.json` 换成旧文件路径。旧 HDF5 需安装 `h5py`。例程仅导出读取器识别的结果到独立 JSON，保留原件以备复查 HDF5 扩展字段。目标已存在时停止。

```bash
PYTHONPATH=python python3 - results-old.json migrated <<'PY'
import json, sys
from pathlib import Path
from scamper_io import read_legacy

src, dest = map(Path, sys.argv[1:])
old = read_legacy(src)
dest.mkdir(exist_ok=False)
out = dest / 'results.json'
with out.open('x', encoding='utf-8') as f:
    json.dump(old, f, ensure_ascii=False, allow_nan=False, indent=2)
if read_legacy(out) != old:
    raise SystemExit('回读不一致，继续使用原档')
print(out)
PY
```

[legacy.rs](../../scamper/tests/research/legacy.rs) 的 `0.1.0-dev1` 例子可核对 `Energy` 的均值、标准误、自相关时间、箱数 `(-2.5, 0.25, 1.5, 8)`、基种子 42 和测量扫数 32。箱数不能还原箱值、逐次样本或协方差，不能据此补算序列诊断或续算。

## 分段归档与恢复边界

| 对象 | 可读或可恢复条件 | 缺失、冲突与保留路径 |
|---|---|---|
| [B02 归档](../../Carlo.rs/src/output/archive.rs) | `archive::read` 读目录清单 `major = 1`。有原始凭据时，用 `Segment::new(stream, start..end, results)` 记录任务、链、副本、基种子和非空测量区间，核对参数、版本、热化边界，逐量填写单位和归一化。向新目录 `archive::append` 后回读 | 仅摘要用 `Summary`，`Bins` 需箱宽和覆盖全区间的实际计数，`Series` 需逐次样本。来源不足保留旧布局，勿把构造器写入的当前 Carlo 版本当旧生产版本。未知主版本、校验和错误、维度不符、同流区间重叠或定义冲突均拒绝 |
| [ContextCheckpoint](../../Carlo.rs/src/context.rs) | 旧记录缺 `phase` 时默认 `Initialization`，更新计数和事件时间缺省为零。`Context::restore_from_checkpoint(old, rng, binsize)` 在已热化或扫数达到阈值时进入测量，否则正扫数为热化、零为初始化。阈值 4 时可核对 0、2、4、9 | 调用方另供对应 RNG 状态，测量容器重新创建。仅有计数或初始种子无法恢复模型、部分箱和随机流进度，保留原求解器检查点 |
| [精度状态](../../Carlo.rs/src/diagnostics/precision.rs) | `State::save` / `State::restore` 使用 JSON `version = 1`，配置须相同，复放各链样本核对检查历史与停止原因 | 拒绝版本或配置变化、热化越界、链数或长度异常、历史不一致。仅 `Reason::User` 可用 `resume_user` 重开并清除外部停止信号。模型、Context 和 RNG 另行恢复 |
| [E01 会话](../../Carlo.rs/src/job/resume.rs) | `inspect` 核查已发布代，`Session::open` 要求检查点 `version = 1`、Carlo 包版本完全相同、模型类型及 `Spec` 兼容。核对前代、校验和、测量区间和数据段，再重放比较样本、计数与 RNG | 热化期无测量段，测量期需对应的 B02 `Series` 段。缺段、损坏、求解器 `schema` 改变或重放分歧均拒绝。`controller` 是字节载荷，精度状态仍需单独校验。旧 Context、结果或单独 B02 目录不能直接续写 |

E01 无已提交代用 `Retry`，同目标未完成用 `Resume`，完成后增大目标用 `Extend`。`AppendChain` 需要新链无记录、父链目标相同且种子不同。失败时保留现场，用旧程序和独立备份中的最后有效代恢复，缺少完整状态则另起新链，勿改版本号或拼接样本。

## Python 与验证范围

[scamper-io](../../python/pyproject.toml) `0.1.0.dev4` 要求 Python ≥3.10。[读取器](../../python/scamper_io/reader.py) 的 JSON 路径仅需标准库，`read_archive` 读 B02 目录，`read_analysis` 读分析版本 1。可选组 `hdf5`、`array`、`table`、`xarray` 分别引入 h5py、NumPy、NumPy+pandas、NumPy+xarray。缺依赖在调用时抛 `ImportError`，无保留样本时数组转换抛 `ReaderError`。[jobs.Job](../../python/scamper_io/jobs.py) 需另供 `research` 可执行文件、输入和输出根目录，按 `validate → run/start → status → resume → results` 核查中断恢复。状态表示已验证边界，结果路径交给 `read_archive`。

- [research_e2e](../../scamper/tests/research_e2e.rs) 使用源码路径。J01 另需四包同一候选的临时本地依赖源，断开源码路径后离线消费，分别记录默认、`hdf5`、`mpi`、`hdf5,mpi` 的安装和运行日志，另核查 Python 基础环境与各可选组。
- 在独立空目录运行外部消费者的 `legacy` 和 [package](../../scamper/tests/research/package.rs) 模式。后者覆盖 I0 四站 CMC 与 SSE 构造、I3 序列 ESS 和常数拒绝、I4 经典链热化 8 扫后提交 16 次测量并续至 32，逐步比较样本、RNG、原检查点字节并拒绝变更后的 `schema`。分段损坏和格式边界另见 [upgrade_b02](../../Carlo.rs/tests/upgrade_b02.rs)，Python 例程见 [reader](../../python/tests/test_reader.py) 和 [jobs](../../python/tests/test_jobs.py)。
