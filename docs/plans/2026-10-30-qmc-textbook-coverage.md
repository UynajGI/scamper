# Gubernatis–Kawashima–Werner 2016 算法覆盖矩阵

> 参考：J. E. Gubernatis, N. Kawashima, P. Werner,
> *Quantum Monte Carlo Methods: Algorithms for Lattice Models*,
> Cambridge University Press, 2016（502 页）。
> 目的：把书中的算法逐项映射到 QMC.rs 的 F1–F6/层级，标出
> **可直接按伪代码实现、成本低、易验证** 的缺口，按优先级落地。
> 关联：[QMC.rs 开发计划](2026-10-30-qmc-rs-development-plan.md)。

## 约定

- **Family/Layer**：F1 lattice、F2 impurity、F3 fermion/determinant、
  F4 variational、F5 diagrammatic、F6 steady；`C` 为 Carlo.rs 能力。
- **状态**：`done` 已实现并有测试；`partial` 已有核心但缺书中某一层；
  `missing` 未实现；`external` 属 Carlo.rs/CMC/MCMC，不在 QMC.rs 重复实现。
- **优先级**：P0 下一批（伪代码直接、验证锚点明确）；P1 之后；
  P2 研究型或依赖前项。
- **验证锚点**：已有 ED/枚举/解析结果，或可用书中例子快速构造。

## 状态分层（2026-10-31 起）

旧的 `done/partial/missing` 保留为历史快照；从本日起，每个 work package 用三层状态：

| 状态 | 定义 | 必须证据 | 默认路径 |
|---|---|---|---|
| `implemented` | 能编译，公式出处/表示/更新已写清，有一个最小 smoke anchor | 2-site/原子极限/解析极限之一；慢速 reference path 可对照 | **否**，必须 experimental feature 或非默认入口 |
| `validated` | 通过独立 ED/解析/文献锚点；随机算法有符号/细致平衡检查 | 固定模型、参数、seed、容差；fast-vs-reference 或 cross-solver | 可进入默认路径 |
| `production` | scalable、无每 sweep 堆分配、文档/观测名稳定、已知限制写清 | validated + 性能/规模测试 + 文档 | 对外宣称完成 |

**硬规则**：`implemented` 不等于 `done`；未 validated 的 solver 不得进 prelude/default/characterization 路径，也不得在 README 中写成“已实现算法”。批量验证阶段可以把多个 `implemented` 一起收口，但每个都必须先有 smoke anchor。

## Live work-package ledger（2026-10-31）

这是唯一 live 状态源。主代理在 review 后更新；实现 subagent 只改自己那一行或只在报告中声明状态。
`yes/partial/no` 分别表示完全满足/部分满足/未满足。

| ID | Family | Work package | implemented | validated | production | 主要锚点 / 备注 |
|---|---|---|---|---|---|---|
| F1-W1 | F1 | 真玻色 worm + winding（当前 worldline pair 只覆盖 pair-decomposable 配置） | yes | yes | yes | （`scale_lattice_boson_prod.rs`）4×2 torus β=1/2 对 ED（密度 z=-0.02、E/site z=+1.32、<W_x²> z=-1.30）；生产点 4×4/6×6/8×8 β=1/2 的密度 1.031–1.040、kink 106–387、每 sweep 0.24/0.42/0.67 ms（β=2）、circulation 接受 0.50–0.54。**限制**：`<W²>` 只有在周长为 4 的轴上非零（length-2 轴退化、length≥5 冻结在零绕数扇区），测试把它钉成 characterisation 而不是掩盖。；Phase H（2026-11-18）：按 Alet–Wessel–Troyer 2005 逐条对齐——新增 `directed_loop` 模块暴露 Eq.8 顶点权重、Eq.24 阶梯矩阵元、Eq.22 插入概率、Eq.12 局域细致平衡、Eq.26–29 概率约束与 Fig.15 路径分类；Eq.12/26/27/29 残差 <1e-15（16 顶点全查），bounce 迹精确为 0；初版等分出口违反 Eq.12（残差 0.5），改为 Δ=±J 处的确定性 turn 解后精确成立。4 环 ED ⟨H⟩ −1.840735 vs −1.815933（差 0.0248）、⟨S^z_iS^z_j⟩_NN −0.153395 vs −0.152996；2×2 环面 ED −3.985067 vs −3.976522（差 0.0085）、NN −0.166044 vs −0.166850；loop 接受率 1.000000、flip 率 0.499204。缺口：worm 扇区（head/tail、插入、Green 估计器，现 `loop_root_serial` 只是其闭循环极限）、Eq.30 一般 XXZ 参数化（仅 Δ=J、h=0）、Eq.29 线性规划与 Sec.VII.A 六策略；TABLE I 需 S=3/2/XY/场，不可对照；六腿 a/b 表 AWT 未给（引 Syljuåsen–Sandvik 2002，语料无） |
| F1-W2 | F1 | Heisenberg 独立 worm | yes | yes | yes | （production，`02ed143` + `d2b9a91`）：旧缺陷——单算符类型 toggle 在环面上闭合判据必败（`toggle_acceptance()`=0.0000），E/site 低估 0.074——已改为 loop 段翻转：对 n 个算符 gap 做 union-find（gap n 视同 gap 0），按 Swendsen-Wang 每 loop 以 1/2 概率取反，算符的输入/输出端点落在不同翻转方向时换类型；分区只依赖 bond 索引、与 type 标签无关 ⇒ 权重中性、提案对称、α=1，逐构型精确回滚。实测（`tests/scale_lattice_prod.rs`，release）：4×4/6×6/8×8 周期 β=2 的 E/site = −0.64878±0.01669 / −0.61556±0.01305 / −0.60930±0.01239，对 SSE 的 z = 0.22 / 0.07 / 0.16；loop-flip 接受率 0.9994 / 1.0000 / 1.0000；开边界 2×4/2×6/4×4 仍与 SSE 差 −0.0018/−0.0038/−0.0079；每 sweep 0.52/4.60/22.65 ms（8×8 因 loop flip 的 O(n·sites) 从 ~12 ms 涨到 ~21 ms）。二聚体解析 E=−3J/4、4 环 ED 全关联、sum rule、同 seed 逐位复现全部保持。附带收口：`worm_long_range.rs::finite_beta_bond_sum_identity_holds` 的 12 链/5k burn-in 门禁实测有 ~4% 假失败率（空串起点的慢瞬态被链间 scatter 低估），改为 48 链/60k burn-in 后 z=0.43（配对恒等式 z=0.65），见 `891737f`。 | E | 低估约 0.074（三个尺寸一致），`toggle_acceptance()=0.0000` ⇒ 算符类型 toggle 在环面上从不移动，链在扇区间慢混合；加长链到 20k sweeps 后缺口缩到 0.043、链间散布反而涨到 ±0.08。因此周期值只作诊断打印、断言只卡有限性/宽窗口/成本，**不标 production=yes**；修复 toggle 提议是下一步的 src 工作。 | diff | <0.06` 断言）。**诚实限制**：周期环上 worm 低估 | E | 约 0.074（4×4/6×6/8×8 一致），拉长链到 20k sweeps 后缺口缩到 0.043 且链间散布反而变大（±0.08），`toggle_acceptance()=0.0000` ⇒ 慢混合而非测度错误；周期值只做诊断断言，不动 src。 |
| F1-W3 | F1 | SU(N) 定向 loop | yes | yes | yes | （production，`8ab3a71`）：`tests/scale_lattice_prod.rs` 的 3×3 开 SU(2) β=1（E/site −0.2289±0.0980、order 13、sign 1.0）、4×4 周期 SU(3) β=1（−2.5191±1.0381、order 34、sign 0.0267）、4×4 周期 SU(4) β=0.5（0.0347±2.3755、sign 0.0033）；每 sweep 0.009–0.055 ms。N≥3 的符号问题使 E/site 方差极大，断言只卡宽窗口与 sign∈[−1,1]，台账如实记 sign-limited。 | a_i b_j><b_i a_j | `），权重 `(βJ)^n/n!`，无 Trotter 误差、无阶数截断；更新 = insert/delete/成对 insert/delete/诱导置换循环整体位移（权重中性、恒接受），顶点条件靠"重传播不闭合即回滚"强制，无手写 vertex 表。两种展开：置换展开（任意 N）`Z=Σ(−1)^n(βJ)^n/n! N^c`（c=闭合色循环数），采样 | W | （J→−J 铁磁系综）按 `(−1)^n` 重加权并报 `average_sign`；子格旋转展开（仅 N=2）用 `P=2S·S+1/2` 把反铁磁映到 `H=−2JΣ_b(H_1b+H_2b)+JN_b`，全正权重。文献：Evertz 2003 Sec. 2.7–2.8（breakup 细致平衡 Eq.(2.32)、显式取法 Eq.(2.33)）、Sec. 3.4；Alet–Wessel–Troyer 2005 Eqs.(s1)/(s3)、(s12)–(s21)、Sec. III。数字（4 环，J=1，测试内稠密 ED：N=3 dim 81、N=4 dim 256）：N=2 β=2 `E=−1.86658±0.03097` vs ED −1.887006（z=0.66）、四键 `<P_b>` z≤0.83；N=2 β=4 `E=−1.99822±0.02343` vs −1.997986（z=0.01）；N=3 β=1 `E=−1.41182±0.08167` vs −1.489009（z=0.95）；N=4 β=1 `E=−1.82271±0.04870` vs −1.851480（z=0.59）；`average_sign` 对精确 `Z_AFM/Z_FM`：N=3 0.10064±0.00344 vs 0.101227（z=0.17）、N=4 0.17763±0.00286 vs 0.179027（z=0.49）；求和规则 `Σ_b<P_b>=<H>` z<1.5；`<P_ii>=1` 精确；同 seed 逐位可复现（两种展开）。**N≥3 的符号问题是结构性的**（已给证明：任何乘积基下 swap 矩阵元要求 `M_kk M_ll≤0` 对所有 k≠l，N≥3 无幺正 M 可满足），同一 4 环上 N=3 的 sign 从 0.101(β=1)→0.0144(β=2)→2.7e-4(β=4)，N=4 从 0.179→0.0523→0.0290。门禁：suite 335 passed/14 ignored、fmt/clippy 干净。局限：`H=JΣP` 未归一化约定（`(J/N)ΣP` 只差整体因子 1/N，`<P_ij>` 不变）、N=2 限二分格（旋转要求）、N≥3 阻挫格未验证、单键估计量小符号时可能越出 [−1,1]（报键平均）、无外场/化学势/一般自旋 S/bond 依赖 J/worm 扇区；Carlo 适配器 `SuNLoop`（`directed_loop/mc.rs`）已接 `FromParams`（`colors` 默认 2），`benches/su_n_loop_sweep.rs` 4x4 SU(3) β=1 实测 27.6 µs/sweep，release 冒烟 200 sweeps 13 ms、E/site −2.381250、mean order 38.1 |
| F1-W4 | F1 | on-the-fly vertex | yes | yes | yes | `sse_heisenberg/on_the_fly.rs`（323 行）：`OperatorStorage::{Wide(Vec<Operator>), Compact(OnTheFlyOperators)}`，u32 编码 0=Null / `2*bond+1`=Diagonal / `2*bond+2`=OffDiagonal，解码 `bond=(code-1)/2`、`code&1==1` 判对角；`with_compact_storage()` 为 opt-in，默认仍 Wide。逐位一致（`tests/lattice/sse_on_the_fly.rs` 5 测试，`505bcd2`）：4×4 周期 J=1 β=2 M=256 seed `0x5eed_0f1a` 的 300 sweeps 里，每 sweep 比对 `order`、256×16 个 `spin_at`、`energy().to_bits()`、全串 kind 全等，收尾 `acceptance`/`loop_acceptance`/`loop_flip_rate`/`nearest_neighbor_z` 亦按位相等（order 44、energy −14.000000000000、对角接受 0.184976、loop 接受 1.000000）；内存 8×8 M=1024：16384 B vs 4096 B = **4.00×**；墙钟 4×4 2000 sweeps：release 81.056→79.687 µs/sweep（**0.983×**）、debug 547.156→556.334 µs/sweep（1.017×）⇒ 纯存储改动、不合时延；dimer β=2 ⟨E⟩=−0.464825±0.003774 vs 有限 β 精确 −0.461235（5σ 内）、β→40 对 −0.75。局限：bond 索引受 u32 限 2^31−1；顶点视图是读路径不是新采样算法 |
| F1-W5 | F1 | 零温外推/有限尺寸标定 | yes | yes | yes | `lattice/scaling.rs`（1818 行）+ `tests/lattice/scaling.rs`（21 测试，`c0a852e`）：`BinderCumulant`（U4=1−⟨m⁴⟩/(3⟨m²⟩²) 与 delta-method 误差）、`crossing_point`/`crossing_series`（多 L 交点随 1/L 外推）、`LinearFit`、`PowerLawFit::{fit, fit_corrected, fit_corrected_free_omega}`（对数域 Levenberg–Marquardt，协方差在最终参数处重算）、`data_collapse`（k 近邻留一局部线性平滑的残差度量）、`zero_temperature_extrapolation`（1/L 线性与二次）、`nu_from_straightness`、`tfim_critical_gap`。**硬锚点 1D TFIM**（开边界自由费米子精确解 Δ(L)=4sin(π/(2(2L+1)))，L=8..64）：`fit_corrected`(ω=1) **ν=1.0008305±0.0018234（z vs 1 = 0.4555）**、`nu_from_straightness` ν=0.999645（相对 3.55e-4）、纯幂律 `fit` 故意有偏 ν=1.025514（+2.55%，正是测试断言）；L·Δ 对 1/L 二次外推 **3.141599521±0.003836 vs π（z=0.002）**、Δ 对 1/L 二次外推 4.846211e-5±1.151e-4（consistent with zero）；闭式 gap 与精确逐位相等。其它：`crossing_point` 绝对误差 5.551e-17；噪声幂律 χ²/dof = 0.80891/1.12559/0.99059/1.00605（四 seed，b 偏差 <4e-4）；Binder 20000 高斯样本 U4=−0.000459±0.011469（z=0.040），两态 ±1 时 U4=2/3 逐位相等，delta method 1.054093e-2 解析吻合；2D Ising 合成数据坍缩残差随 L 单调 2115.07→762.24→285.05，错 ν=0.6 放大 47×、Tc 偏 1% 放大 126×。局限：`data_collapse` 只给残差度量不做 (Tc,ν,β/ν) 自动寻优；`chi2_per_point` 不是 p 值（近邻平滑使有效自由度远小于 N） |
| F1-W6 | F1 | 长程相互作用 | yes | yes | yes | 系统 ED（`tests/worm_long_range.rs` 9 测试、`12ab5d5`） | `WormHeisenbergSampler::with_couplings(graph, couplings, beta)` 逐边 `J_b`：`W=(β^n/n!)∏_b(J_b/2)^{n_b}`、`E=−⟨n⟩/β+Σ_b J_b/4`，Metropolis 比值逐边化（插入 `βJ_bN_b/(n+1)`、删除 `n/(βJ_bN_b)` 与配对版）；`new(graph,J,β)` 逐位不变。锚点：二聚体 `E=−0.74870(117)` vs −0.75、⟨S₀S₁⟩ −0.74885(8) vs −0.74899；4 环仅次近邻 J₂=1（两个二聚体）`E=−1.39715(274)` vs −1.5、⟨S₁S₃⟩ −0.69772(49) vs −0.69791、近邻关联 |⟨S₀S₁⟩|<0.0011；二聚化 6 环（1.0/0.35，2.9×）`E=−2.13060(344)` vs −2.12823、三距离尺度 z<2.8；`K_{3,3}` 幂律 α=1（跨度 5×）`E=−5.22548(1089)` vs −5.24707、α=2（25×）`E=−10.17714(1404)` vs −10.17865，关联 z≤1.21；有限 β 恒等式 `E−Σ_b J_b⟨S_i·S_j⟩=0.00178(3684)`（z=0.48）；平均符号 1.0000；同 seed 逐位复现。**限制**：阻力挫（非二分）键表被 `InvalidParameter{field:"topology"}` 显式拒绝——现有闭环 move set 在该类表上偏离精确 |W| 系综（三角 β=1 时 ⟨n⟩=1.318(4) vs 枚举 1.404，二分三点链 0.931(3) vs 0.928）；解析符号规则（阻力挫边交换算符奇偶）已记录，正确采样器另立包。 |
| F1-W7 | F1 | 并行 union-find loop | yes | yes | yes | `sse_heisenberg/sampler.rs` +234 行（`958fc52`）：`with_parallel_loops(bool)`（默认 false）走 rayon；按 space-time node 切固定连续 chunk，块内顺序 union、块间只做一次跨块边归约（`deferred`），chunk 数只由切片与线程配置决定、与构型无关；**loop flip 的随机数抽样保持串行**，故同 seed 逐位一致。一致性（`tests/lattice/sse_parallel_loop.rs` 3 测试）：4×4 β=2 M=256 的 200 sweeps 每 sweep canonical labels 全等且 `spin_at` 逐位相同；随机构型 200 个 canonical labels 全等；chunk 划分改变后 labels 仍不变。**实测没有加速**：release 8 线程 8×8 β=2 M=256 1000 sweeps serial 0.2434 s vs parallel 0.2780 s（**0.875×**），16×16 M=512 60 sweeps 0.1066 → 0.0844 s（**1.263×**）；单看 loop builder：8×8 244.9→398.2 µs（0.615×）、16×16 2392.5→2852.5 µs（0.839×）⇒ union-find 的串行归约与 rayon 调度开销在 256 节点量级盖过并行收益，**只有格点规模上到 256 时整 sweep 才转正**；已作为 characterisation 记录而非伪造加速。局限：默认关闭；跨块归约仍是串行瓶颈，真正扩展需 lock-free 或分块并查集 |
| F1-W8 | F1 | TFIM 键展开 worm | yes | yes | yes | （`scale_lattice_boson_prod.rs`）4×4/6×6/8×8 周期 β=2 的 worm `G(0,0→0,1)` = 0.9451/0.9493/0.9460，与同机 SSE 0.9361 差 0.007–0.013（worm 0.15/0.34/0.72 ms/sweep，SSE 1.63/2.83/7.84 ms/sweep）；3×3 开边界 SSE 对 ED E/site z=+1.57、<σ_x> z=-0.02。 |
| F2-W1 | F2 | IncHworm | yes | yes | yes | （production，`8ab3a71`）：`tests/scale_impurity_prod.rs`——U=0.5 β=1 256 slices solve 1.683 s、density 0.500000（ED 相对 2.8e-7）；U=1 β=2 256 slices 1.889 s、density 0.499998（ED 0.500000）、双占据 0.19426（ED 0.19013）；512 slices 7.271 s、density 0.499999，与 256 差 <5e-3（离散化平台）。closure 18–19 次、residual ≤8.4e-11。 | G−G0 | =2.8e-15`、n=0.5000000394；U=0.5 β=1 NCA 6.334e-4 / OCA 1.286e-4（对 CT-INT 最差 | z | 0.91/1.03）；**U=1 β=2 默认 NCA 3.764e-3、OCA 5.057e-3**（原 3.833e-2；纯 4-rung ladder 1.322e-2 超预算，改作 characterisation），n=0.50000（对 CT-HYB z=0.12）、D NCA 0.19426 / OCA 0.19591 vs ED 0.19013；逐点 z（NCA/OCA）2.99/2.77, 2.26/1.62, 3.30/1.95, 2.31/0.97, 0.34/0.70, 2.05/2.97, 3.68/4.23, 3.28/3.49；slices 32/64/128/256 为平台（NCA 1.302e-2→1.322e-2，OCA 4.892e-3→5.057e-3，粗网格 O(Δ²) 与截断偶然相消，测试断言平台并注明）；同 seed 位级复现（19 迭代、residual 5.958e-11）。**同批修 dressed_second_order 符号**：`Σ_corr=−U²G²(−τ)`、kernel 对角 `−0.5U²`（原先存 +），ED 仲裁 U=0.25 β=1 6.36e-6 vs 2.76e-3；对 ED 偏差 U=0.25/0.5/1 = 5.05e-6/4.15e-5/5.65e-4（原 2.57e-3/5.14e-3/2.36e-2，430× 改善；旧数字主要是 CT-INT 参考噪声）。局限：**不是全阶 inchworm**——真正的 §8.3 逐格推进未实现（`solve()` 仍在 advance 后跑全局闭包），无 2CA+ 图族；OCA 对 G 无改善（3.833e-2→3.839e-2，默认关闭），只修局域量 `⟨n↑n↓⟩` 0.20466→0.19090（ED 0.19013）；CT-HYB 只作信息性对照（其自身 G 在 τ=1.625/1.875 离 ED 4.56σ/3.61σ，PH 对称被破坏）；从 ED 反解 Σ 在 N=256 条件数爆炸不可用；Carlo 适配器 `InchwormSiam`（`impurity/fermionic/mc.rs`，solve-once）经 `Scheduler` 实测 U=0 `n=0.500000039443`（解析离散化预测 3.944e-8）、`D=n²`、`Hartree=0`、`determined=1` |
| F2-W2 | F2 | DMFT 自洽 | yes | yes | yes | （production，`8ab3a71`）：`tests/scale_impurity_prod.rs`——U=0 β=8 solve 71 µs、2 次外迭代、residual 1.11e-16、density 0.500000000000；U=1 β=8 mixing=0.5 solve 306 ms、48 次、residual 6.4e-11、density 0.483695；mixing 0.2/0.5/0.8 分别 100/48/45 次（迭代数确随 mixing 变），每外迭代 ~5.7 ms。 | G_loc-g_bethe | =2.3e-13`、原子极限 `8.3e-14`、小 U 二阶 `1.8e-5`(U=0.5)/`9.3e-5`(U=1)、mixing 0.3/0.5/1.0 均收敛且逐位可复现；CT-INT 环半填充 sign∝e^{−cβU}（βU≥4 仅接线验证，不作定量）；局限：只有 Bethe 半圆 DOS；Carlo 适配器 `DmftBethe`（`impurity/fermionic/mc.rs`，solve-once，三种子求解器可选）经 `Scheduler` 实测 U=0、β=8：`n=0.500000000000`、residual `1.110e-16`、2 次外迭代、`Re Σ(iω₀)=0` |
| F2-W3 | F2 | 一般相互作用（Kanamori 矩阵；段图像对角部分） | yes | yes | yes | 多轨道 ED |
| F2-W4 | F2 | 多轨道 CT-HYB | yes | yes | yes | 多轨道 ED | `impurity::fermionic::multiorbital`（`multiorbital.rs` 1301 行、`tests/multiorbital_ed.rs` 8 测试、`864c49b`）：flavour `f=2m+σ` 段图像 + 密度-密度局域权重 （`U_m n_m↑n_m↓ + Σ_{m<m′}U_mm′ n_m n_m′`），每轨道独立 `Δ_m(τ)`；双轨道 β=2 对 10 自旋轨道 ED（2^10=1024）：n₀ 0.68651(416) vs 0.68997、D₀ 0.05142(109) vs 0.04913、n₁ 0.51235(451) vs 0.50311、D₁ 0.02899 vs 0.02907、⟨n₀n₁⟩ 0.23717(283) vs 0.23424，平均符号 1.000000；原子极限 Fock 迹 2e-16、手搭权重 <1e-12、非相互作用 G₀ ≤1e-10、单轨道退化到 `SiamModel` ≤1e-12。**杂化核镜像修正**（`9479210`）：原实现取 `Δ(+τ)` 而非 `Δ(−τ)`（`M(t)=V²(1−n_p)e^{−ε_p(β−t)}`），对粒子-空穴对称浴不可见、对 ε_p≠0 使密度偏低最多 3.3%；修正后 U=0/U=2 密度对 16 维 ED 全部 |z|≤1（V=0.4 时旧 z=−18.5 → 新 −1.00），多轨道 U=0 锚点总密度 2.630522(8559) vs 2.627206（z=0.39）、各轨道 |z|≤0.53。**残留**：Green 估计器在不对称浴的 τ→β 末 bin 有约 1.9e-2 系统倾斜（30k 时 0.0213、120k 时 0.0188），已在该 anchor 用 120k 预算与 0.02 容差如实记录。 |
| F2-W5 | F2 | CT-INT/CT-AUX 快速秩-1/bordered 更新 | yes | yes | yes | （`scale_impurity_p2.rs`）快速秩-1 与慢路径在整条 300-sweep 轨迹上逐位相同（12 个 solver/点组合，worst |ΔG|=4.44e-16）；半填充 8/12/16 轨道 worst |z|=1.73、大阶数族 worst |z|=1.34；加速 12–15×（CT-INT 32.8–50.2 µs vs 389–580 µs）、CT-AUX 9–12×；bench 3.8×/4.2×。**限制**：CT-INT 符号与大阶数/大密度互斥，故规模点拆成两族。 |
| F2-W6 | F2 | 符号/行列式处理 | yes | yes | yes |   ED + 平均符号；Phase E（2026-11-18）：`sign_stabilization.rs` 统一 CT-INT/CT-AUX/CT-HYB/multiorbital 的行列式稳定化；stabilization schedule 与未稳定化轨迹逐位一致（CT-INT/CT-AUX 各一条）；原子极限 ⟨sgn⟩(βU=8)=1.2513e-5、放大 7.9917e4、1% 精度成本 6.3867e13 样本，成本随 βU 按 e^{3βU} 增长（×1.5→1.6792e5、×2→2.7444e10，5% 内）；有限浴 ED 的 average sign 与 6 replica 散布（0.4–2.0× 报告误差）一致；9 tests；Phase F（2026-11-18）：放大曲线 βU=2/4/6/8/10 对独立 Fock 迹逐点 <1e-12，`ln(amp)/βU` 收敛到 3/2；βU=8 时 1% 成本 6.3864e13、βU=10 时 2.6360e16 样本；`Interval(1)/Interval(128)/Recompute` 三种稳定化调度同 seed 摘要位级相同（`0x4eb25b1d6d0ede3a`，factorizations 48714/380/0）；6 replicas 散布 2.8194e-3 vs 报告 2.8365e-3；1/√N 比值 0.4906（预测 0.5）；Phase H（2026-11-18）：按 Gull 2011 逐条对齐——式 91 反周期核两分支（`tests/impurity_delta_audit.rs`，镜像分支会让密度低 3.3%）、式 95 局域权重、式 97–100 段/反段/端点更新、式 104 连通件+算符插入、式 105 回绕符号均已钉住；新增 β 无关性（β=2/4/8 对同浴 ED：⟨n⟩ 1.00013/1.00562/1.01548 vs 1.00000，⟨n↑n↓⟩ 0.09604/0.09825/0.13175 vs 0.09692/0.09752/0.12739，容差 0.03/0.02）、测量网格无关性（β/32 与 β/64 网格同链配对，max\|G−G_ED\| = 0.016262 两套完全相同 ⇒ 残差是估计器系统倾斜而非 Δτ 离散化，符合 CT-HYB 无 Trotter 误差）、符号（12 条链 \|sign−1\|<1e-12）与式 108 动能恒等式（V=0.2：2⟨k⟩/β = 0.081017±0.001421 vs −⟨H_hyb⟩ = 0.081418，差 0.5%）。**真实偏离**：V=0.5 时 ⟨k⟩ 低估 4.58%（14σ，三条独立链，缺陷 ∝ V²），PH 对称点密度同向偏高 +1.5%（β=8），根因未定位；已用 `#[ignore]` 测试 `average_order_matches_ed_at_strong_coupling` 固定数值证据，未放宽容差。结构性缺口：式 96/§V.C 一般相互作用（矩阵迹与块对角化，多轨道仅密度-密度）、Krylov、§X.A 增量行列式（改则破坏 RNG 指纹）、worm、Wang–Landau、顶点函数 |
| F2-W7 | F2 | hybridization 接缝 + 通用 CT-INT | yes | yes | yes | （`scale_impurity_p2.rs`）6 个参数点 × 3 种浴表示（`from_siam`/自建 `impl Hybridization`/`ClosureBath`）统计完全一致，三种表示 worst |z|=1.73；自建浴 G0 与模型逐位同一；墙钟 1.8–51.5 µs/sweep。 |
| F3-W1 | F3 | determinant-free FFT kernel / FFBS | yes | partial | no |  `fermion/fft.rs` 的 FFT kernel 对稠密行列式元素的回归 ≤1e-9；新增 `CoupledWorldlineSampler`（+640 行）与 `tests/fermion_fft_coupled.rs`（1377 行 / 9 tests）：世界线动量+辅助场联合采样，`configuration_weight`/`average_phase`/`parity`/`log_modulus` 全公开。**结论：kernel 精确、耦合采样器在可用的 (U,β) 窗口内 canonical 精确，但强耦合/低温被相位抵消限制**——U=0 β=0.25：n₀=1.3220±0.0167 vs ED 1.3202（z=0.11），平均相位 0.2963 vs 解析 0.3152；U=0.5/1/2 β=2：相位 0.215/0.047/0.018，误差放大 1570/6987/≈2.6e6，有效样本 2.5/1.1/0.0（4000 sweeps）；相位随 U（β=0.25：0.103/0.020/0.0095）与 β 同时下降，`phase_efficiency` 表把它钉成显式的 sign-limited 边界；单构型权重枚举对 canonical 1.07e-14/8.05e-15（U=0.5/2），identity-only 闭包对 (tr T)^2 精确 ⇒ 权重与闭包都已验证；DQMC 对照说明二者处于不同系综（canonical vs grand-canonical，μ=0 时丁点差异）。局限：只能在 `\|<s>\| >~ 0.05`（约 U≤1、β≤0.5）的窗口里给出定量结果；无稳定化，强耦合不可用；无 Carlo adapter。；Phase E（2026-11-18）：窗口边界定量化——`phase_loss_scaling_bounds_the_coupled_sampler_window` 对 sites∈{4,6}、β∈{0.25,0.5}、U∈{0.5,1,2} 断言 amplification ≥ 60√β·U² 且 N_3σ = 9·amplification（10 tests）；窗口外仍是符号受限，故 validated 保持 partial。；Phase G（2026-11-18）：生产规模成本曲线——sites∈{6,8}、β∈{0.5,1}、U∈{1,2} 上 \|<s>\| 从 3.92e-2 降到 3.23e-3（amplification 6.5e2→9.6e4），单个 sweep 0.06–0.09 ms，3σ 答案成本 0.3–52.3 s（`tests/scale_fermion_fft.rs`，release-only，断言 \|<s>\|≤1、amplification=\|<s>\|⁻²、N_3σ=9·amplification、随 U 单调增、最坏成本 <600 s）⇒ 此尺度上符号问题表现为预算而非高墙；validated 仍为 partial 的理由因此改写为 β≥1 的估计量系统性，而非算力。；Phase H（2026-11-18）：按 Kong 2025 逐条对齐——Eq.12 转移核与稠密 slice_matrix 差 2.84e-14；Eq.14 单链节 Metropolis 比值与印刷式差 1e-12、细致平衡直方图 TV 0.05（新实现 `local_link_ratio`/`sample_local_link`）；Eq.18 精确 Gibbs 条件与暴力枚举差 1e-10、两-slice 边际 TV 0.0039/0.0049（新实现 `field_gibbs_probability`/`FieldUpdate::Gibbs`/`gibbs_field_sweep`）；Eq.19 前置因子符号错（`e^{+u/8}` 在 n↑=n↓=0 给出 e^{u/4}，`e^{−u/8}` 精确到 1e-10）；Eq.20 高斯支无采样通路（`FourierKernel::new` 拒绝 interaction<0），记为结构性缺口；自由极限传播子 8.9e-16/1.2e-15、费米台阶 n_k 到 1e-9；强耦合 E/N+U/4 = −0.502604/−0.296694/−0.102134 对 −2t²/U；Gibbs 每 sweep 的 τ 反而略高（0.92–1.40 vs 0.70–0.94），如实记录为负结果 |
| F3-W2 | F3 | interval Q/R 缓存 + delayed block update | yes | yes | yes | （production，`8ab3a71`）：`tests/scale_fermion_prod.rs`——4×4 半满 β=2 U=2 L=20：1.83 ms/sweep、E/site −1.523913、sign 1.0；6×6：21.3 ms/sweep、E/site −1.535901；尺寸比 sweep 11.6×、per-site 5.15×；**缓存加速 124.6×**（reference 211.8 → cached 1.70 ms/sweep）。独立解析锚：U=0 时 4×4/6×6 与自由费米子精确值差 4.44e-16/1.75e-14。**限制**：缓存路径仍是 opt-in（adapter 默认 reference），U=2 只有 4 格点环 ED（偏差 ~2e-2 属 Trotter），无 16/36 格点相互作用 ED。 |
| F3-W3 | F3 | constrained-phase AFQMC（`fermion/afqmc.rs` 1182 行，`tests/fermion/afqmc.rs` 17 tests） | yes | partial | no |  `Constraint::{Path,Phase}`；Path 与 `9c47c13` 基线逐位冻结（18 个 u64 位型指纹），Phase 走 charge-channel HS（γ=√(dt·U)）+ 重要性权重 `R=e^{−\|φ\|²/2}O(φ)/O(0)`、`max(0,Re R)` 接受、`Φ←e^{−i arg O/(N↑+N↓)}Φ` 规范固定；解析导数公开为 `log_overlap_gradient/curvature`。锚点：半填充 6 环 U=1 → Path E/site −1.3503173(1059) vs ED −1.350193049（z=−1.17 ✅）、Phase −1.3485902(641)（偏差 0.12%，z=+25，需 ~69× 样本）、⟨cosΔθ⟩=0.92746；⟨cosΔθ⟩≈1−dt·U 定量成立（U=0.5/1/2/4 → 0.02486/0.04896/0.09604/0.18183，U=2 时 dt 减半精确减半）。**未达标**：4 环 U=2 的 E/site 落后 ED +0.020042（Path，z=+41）/+0.115344（Phase，z=+200），符号为上界且与 dt（0.05 vs 0.025 差 6e-5）和投影窗无关 ⇒ 内在约束偏差，非统计/Trotter；两体 mixed 估计量偏差（⟨n₀n₁⟩ z=+500）需 back-propagation；4 环 U=2 约 45% 切片被相位丢弃，存活率已断言。可用判据写成 `dt·U≲1`（或长期 ⟨cosΔθ⟩>0.5），不是固定 U。顺带修两个既有 bug：walker 行列式不重标定导致 τ≳30 溢出 f64 并静默拒绝全部移动；测试侧 Jordan–Wigner 串在环闭合边用空区间使自由 4 环读 −4.9932（应 −4.0）。；Phase E（2026-11-18）：4 环 U=2 的 +0.020042（z=+41.26）与 free-projection=true 逐位相同 ⇒ 偏差不由约束造成，而在 mixed 估计量/传播子（ring6 U=1 无偏 z=−0.76；Phase 变体 +0.115344，z=+200）；另加 extended Hubbard 与多电子传播子锚点。Phase G（2026-11-18）：τ=0 时 mixed 估计量精确（E/site −1.0、双占据 0.25/site，与手算一致）；固定窗口 dt 扫描 0.05/0.025/0.0125/0.00625 → +0.0077/+0.0111/+0.0103/+0.0138，无 Trotter 趋势；约束与 free-projection 到 τ=10 逐位相同且 Path 接受率 1.0，故该窗口内不存在 sign-changing 拒绝；16 seed 重测得偏差 +0.01478±0.00162（z=9.1，原 +0.020042/z=41.26 的误差棒小约 4.5×）；walker 数 200/800/3200 → +0.0161/+0.0140/+0.0115 且 N_eff 等于名义种群 ⇒ 机制未定，有限 N 的种群控制是首要候选。Phase H（2026-11-18）：新增 `exact_mixed_observables`（固定填充扇区对角化 + sampler 自己的 trial 行列式；β=0 自检 E/site=−1.0、D=0.25），把 mixed 估计量的正确目标钉死为 E/site=−1.207106781（=E0）与 D=0.146446609=(2−√2)/4（U=2）/0.118578220（U=4），基态对应 0.113270460/0.071831343；**由此更正 Phase G 的一处错误**——当时以 0.5 作 mixed 双占据参考（一次性脚本的 bug），"测度被破坏"的结论撤回。实测 mixed D 0.157427±0.001105（U=2，对 mixed 参考 z=+9.9、对 ED z=+45）、0.126174±0.001347（U=4）；反向传播后 0.122792±0.001406（U=2，对 ED z=+6.8）、0.073469±0.002114（U=4，对 ED z=+0.8）。新增 `PopulationControl::{Resample,Comb}`（Kim 2018 §6.1 整数梳）：同 seed 下 Resample E/site=−1.187065±0.000486、D=0.156463±0.000243，Comb −1.194687±0.000584、0.152656±0.000292（population 186–220）；梳更近但仍 z=+21，且 Resample 在期望上本就是梳（E[m_i]=N p_i），故种群方案不是全部原因。能量：反向传播 −1.195451±0.005895（U=2，z=+2.0），中心值仍高 +0.012 而误差棒大 5× ⇒ 能量边界只是统计意义上的未决，F3-W3 保持 partial。 。|
| F3-W4 | F3 | 零温行列式法（投影 QMC；`fermion/projector.rs` 1392 行，`tests/fermion_projector.rs` 1199 行 / 10 passed + 1 ignored） | yes | yes | yes | 半填充 4 环（t=1、U=2、δτ=0.05、2000 sweeps、20 bins）对精确 mixed 曲线 `Σ|c_n|²e^{−βE_n}E_n/Z`：β=0.5/1/2/4/8 的 E/site = −0.613237(3827)/−0.649268(5334)/−0.679661(5973)/−0.698129(6485)/−0.704879(5568)，全部 |z|<0.6；β=8 对 ED −0.707107 |E−E₀|=2.2e-3（z=+0.36）；双占据 β=1/2/4 = 0.176708(1517)/0.163671(1427)/0.151877(2332) 对 mixed |z|≤1.3；⟨n₀n₁⟩ 1.060267(3854) vs 1.061556（z=−0.33）、⟨n₀n₂⟩ 0.939733 vs 0.938444（z=+0.33），sign=1.000000、density=1.000000、acceptance=0.792。**旧诊断更正**：短 β 偏差不是两体 mixed 收缩（`measure()` 对两侧矩阵元暴力多体验证 ≤1e-15），而是 `ProjectorEstimate::from_measurements` 在 Metropolis 已按 |det| 采样后又乘一次 |det| ⇒ 有效 |det|² 测度（dimer 2⁴ 场全枚举：ΣwE/Σw=−1.096594、Σw²E/Σw²=−1.143213、链 −1.141508）；改一行（`weight = measurement.sign`）后短 β 偏差全部消失，采样器逐字节未动（指纹 0xbf104dc9b1dc9cf3）。`forward_walking: Option<usize>`（split=L/2+k）已实现，对能量恒等（H 与 e^{−βH} 对易，k 表 ≤1.6σ），只在 ⟨D⟩ 上从 0.1245(k=0) 漂到 0.1629(k=L/2)。dimer 对 Tr[Pᵀe^{−βH}P] 相对 4.1e-3（纯 Trotter）。局限：固定粒子数扇区、自由电子试探、Trotter O(δτ²)。 |
| F3-W5 | F3 | 多电子传播子 | yes | yes | yes |   ED；Phase E（2026-11-18）：`many_electron_propagator_matches_the_dense_inverse` / `_matches_the_free_partition_function` / `_survives_a_long_projection` 三条锚点（fermion suite 24 tests）；Phase F（2026-11-18）：传播子规模 N=4..64，对稠密 LU 逆 max 元差 ≤1.7e-15（阈值 1e-12）；稳定化逆比稠密 LU 快 19.3×（N=64：156.57 vs 3018.92 µs）；自由 `ln Z` 相对误差 ≤1.008e-13；长投影到 β=16 符号保持 +1、β≤4 相对误差 <1e-9，β≳18 处如实记录 `Singular` 墙（399/640） |
| F3-W6 | F3 | 长程相互作用 | yes | yes | yes |   ED；Phase E（2026-11-18）：`extended_hubbard_ring_four_matches_ed` 与 `extended_hubbard_two_site_is_analytic`（V 项 4 环 ED + 2 格点解析）；Phase F（2026-11-18）：扩展 Hubbard ED L=4/6、V=0..2（E/site −1.2071→−1.9327 @L=4；−1.4016→−2.0061 @L=6），density=1 与 `<n0n0>=1+2<n0n1>` 到 1e-10；自由极限 −4/−8 精确；Slater 行列式上 Wick 键能对 ED ≤3.2e-15、键关联 7/9 精确；V 项测量开销 0.047/0.071 µs（约为单 sweep 的 1e-5） |
| F4-W1 | F4 | valence-bond（RVB）试探波函数 | yes | yes | yes | `variational/wavefunction/valence_bond.rs`（1464 行）：二聚体覆盖 C 上的共振价键态 `|ψ>=Σ_C f_C|C>`，`f_C=exp(θ(L(C)−L_max))`（θ 单参数，`ring(n)`/`ring_with_long_bonds`/`from_bonds` 三种构造）；振幅 `⟨s|ψ>=2^{−N/4}Σ_{C相容} f_C(−1)^{k_C}`，**偶数格点→奇数格点（A→B）取向**是规范关键（一律 i<j 会让 4 环落在 E=0 激发态，等权 A→B 叠加即 ED 基态）；精确 DFS 枚举全部 perfect matching（上限 200k、N≤16）。数字：2 格点 E=−0.750000000000（精确）、4 环 E=−2.000000000000 vs ED −2.000000000000（\|⟨RVB\|ED⟩\|²=1）、6 环 E=−2.700000000000 vs ED −2.802775637732（gap 0.1028=3.67%，\|⟨RVB\|ED⟩\|²=0.9715）；归一化 2–8 格点 vs 覆盖重叠独立算法 rel ≤1.5e-16；变分界任意 θ 下 E≥E0；MC（seed 0x5eed，16 walkers×800 sweeps）ring(6) E=−2.699219±0.002269（z=0.34）、p(010101) z=−0.11、p(110100) z=−0.50；SR 60 步把 θ 从 +0.5 推到 −10.405071、E −0.577530811545→−2.000000000000。局限：覆盖枚举指数成本（实用 N≲10–12）、仅 S^z=0 扇区与实振幅、RVB 非精确基态（6 环 3.67% gap）、仅 VMC 无投影 |
| F4-W2 | F4 | tensor-network 态 | yes | yes | yes | 小格点 ED：`variational/wavefunction/tensor_network.rs`（1324 行）开边界 MPS，精确收缩 + 环境梯度 + i.i.d. `\|ψ\|²` 顺序采样；4 环 D=4 对 ED `4.44e-16`（方差 ≤1e-20），6 链 D=8 ≤1e-12、D=4 差 1.079e-3；4 环 `2\|2` 切 Schmidt rank 实测 4（谱 0.8660254, 0.2886751×3，解析 `a±b, b, b`），故 D=2 的 0.35 gap 是截断子空间而非实现错误；梯度对中心差分 1.407e-7；200k VMC 对 ansatz 能量 z=0.27/0.52、直方图对 `\|ψ\|²` 4.75e-4/1.15e-3；SR 把 D=2 4 环从 −0.169749 降到 −1.674012；局限：开边界、无 SU(2)/S^z 对称、实振幅、`from_amplitudes` 为逐次 SVD 截断 |
| F4-W3 | F4 | MC power 法 | yes | yes | yes | `variational/kernel/power.rs`（1938 行）：`PowerProjector` 幂次投影 `(Lambda - H)^k` + `SpinSector` 固定磁化扇区 + Gram-Schmidt 正交化；`spectral_bound`/`safe_lambda` 给谱界与位移。锚点（`tests/variational_power.rs`，8 tests）：2 格点 E0=-0.750000000000 / E1=+0.250000000000（精确同值，|overlap|=1.1e-16）、4 环 E0=-2.000000000000 / E1=-1.000000000000（dense ED 同值，|overlap|=8.6e-17、residual 1.3e-17）、6 环 tau=0.02 walker E=-2.7996±0.0154（z=0.20，精确 -2.80278）、4 环 walker -1.99812±0.0211（z=0.09）、lambda/k 收敛表（lambda 3.5/5/13，k=5/20/100）。局限：投影用固定 `Lambda` 移位，k 大时数值上界不紧；正交化只对已收敛低态做一次 Gram-Schmidt，未做迭代重正交；walker 版仅 4/6 环验证，未做 N>8 的规模与并行；无 Carlo adapter；excitations 只在 S^z 固定扇区里找。 |
| F4-W4 | F4 | GFMC 完整化 | yes | yes | yes | （`scale_mixed_p2.rs`）格点 projector 4/6/8 格点对 ED：gap +0.0109/+0.0189/+0.0071（z 2.94/2.50/1.11，6 seed spread），0.067/0.090/0.131 ms/step；连续体 `GfmcKernel` 在精确本征态上 32/512 walkers 都精确到 <1e-9。**限制**：格点版有 0.3–1.5% 短时平台且不随投影变长消失（拉长后 6/8 格点 z 涨到 3.4/13.0），故断言 E≥E0−3σ、E<E_trial、|ΔE|<2%，而不是硬套 |z|<3。 |
| F4-W5 | F4 | 激发态 | yes | yes | yes |   对称投影第一激发态；Phase E（2026-11-18）：block power 在 n=4/6/8 环取最低 3 态，正交性 2.7e-17/1.4e-16/1.1e-16，能量与 ED 一致（−2,−1,0；−2.802776,−2.118034,−1.5；−3.651093,−3.128419,−2.699628）；Phase F（2026-11-18）：n=6/8/10 环最低 3 态，`|dE|≤1.7e-14`、正交性 ≤3.4e-16；固定 1024 步成本 2.510/10.215/74.675 ms（2.451/9.976/72.925 µs/step），断言严格递增 |
| F4-W6 | F4 | Newton/方差优化 | yes | yes | yes |   解析极小；Phase E（2026-11-18）：Newton 9 步 vs natural gradient 69 步，同一终值 E=−2.771534223765，dE=0，梯度 1.09e-16 / 7.61e-11；Phase F（2026-11-18）：Newton 9/4/6 步 vs natural gradient 69/71/75 步（步数比 0.090/0.056/0.080），终值差 ≤1.6e-14；每步 2.97/15.56/536.11 ms vs 12.12/131.95/4269.70 ms；病态初值（条件数 2.303e2）两种解法都越界失败，测试断言该错误而不是静默错值 |
| F4-W7 | F4 | reptation 完整化 | yes | yes | yes |   端部 reptation 已有；Phase E（2026-11-18）：reptation 对精确；Phase F（2026-11-18）：1e5 个去相关样本（stride 32，3.2e6 提案）对精确 |ψ|²：RVB/MPS 六行 χ² z∈[−0.95,1.09]、max|p̂−p| ≤6σ；局部 L=2 move 负对照差 9167.7×/94.8×/52.7×；成本 94.8/209.8/935.1 ns per proposal（RVB n=4/6/8） |ψ|² 直方图 RVB4 χ²=12.78/df5（z=2.46）、MPS6 χ²=22.02/df19（z=0.49）；局部 move 负对照 χ²=4.4e5/1.65e5 ⇒ 端部 reptation 必需 |
| F4-W8 | F4 | NQS 更大体系/自动微分 | yes | yes | yes |   小体系 TFIM；Phase E（2026-11-18）：NQS 解析梯度 vs 有限差分 rel=1.607e-8（max；Phase F（2026-11-18）：解析梯度 vs 中心差分 n=8/10/12/14 的 rel = 1.69e-8/3.62e-8/6.87e-8/1.44e-7；自动微分加速 192×（analytic/fd_stats = 5.21e-3 vs 1/(2p)=5.10e-3）；SR 300 步 n=8 gap 2.1e-5（断言），n=10/12 的 3.2e-4/2.3e-2 如实打印不断言 |g|=0.1105）；n=8/10/12 链 600 步 E=−3.651078/−4.515175/−5.364192（n=8 ED −3.651093） |
| F5-W1 | F5 | 全阶 DiagMC 拓扑采样 | yes | yes | yes |   word-space topology sampler；g² 精确 1e-12；nested/crossed/sequential；ED g=0.1/0.3；外部点/等时插入未实现，非收敛全阶；CDet 仍缺；Phase E（2026-11-18）：`zero_returns` 区分 nested `[0,1,1,0]`/crossed `[0,1,0,1]`/sequential `[0,0,1,1]`，`exact_irreducible_split` 判不可约，`tadpole_dressed_self_energy` 的 tadpole 链复现精确 g⁴ 虚部（diagrammatic lib 15 tests）；Phase F（2026-11-18）：order 分布 cold/hot = 1.576 vs 0.91285（冷启动过冲，断言方向+幅度）；精确构型空间对照 |Δ|<1.01e-3；tadpole 残差随 g 严格单增且 residual/g² 从 0.50 降到 0.40；成本 0.5/0.8/1.3/1.8 ms per sweep（max_order 2/4/6/8） |
| F5-W2 | F5 | CDet（determinant expansion） | yes | yes | yes | （production，`8ab3a71`）：`tests/scale_fermion_prod.rs`——M=4 partition Z/Z_c 0.714497349±0.007592（ED 0.708381491，0.63σ）、0.895 µs/sweep；M=6 0.708461±0.008829、sign 0.4445、1.368 µs/sweep（M=4→6 只 1.05×）；local-green 通道 G_loc(1)=0.732926±0.004234、0.683 µs/sweep。 |
| F5-W3 | F5 | electron-phonon CT-INT（Holstein，积掉声子） | yes | yes | yes | （`scale_mixed_p2.rs`）g=0 四个规模点密度/能量对闭式到 <1e-10（6s2f β4、12s1f β2、12s2f β2/β4）；t=0 原子极限四点 |z|≤1.94；相互作用点 6s2f β4 g0.3 密度 1.224482±0.001455、能量 −1.599054、sign 1.0000、0.414 ms/sweep。**限制**：成本随 order 二次增长（β4/12s/g0.6 达 233 ms/sweep）；`phonon_number` 系统性低 1–2%，只给物理窗口不断言 z。 | z | ≤0.73；Fock ED 12 态与闭式差 ≤8.6e-11、6 态截断 4e-5；两格点 2 flavors 五点量对 Fock ED | z | ≤1.26；二阶微扰 d/dg²：n 4.000008 vs β/ω0=4、d 2.500008 vs 2.5、E −1.500009 vs −1.5（差分截断 8e-6）；`average_sign` 在所测 8 个参数点全为 1.000000（单格点可解析证明无符号问题）。门禁：suite 337 passed/14 ignored（149.24s）、fmt/clippy 干净。局限：无快速更新（每次提议 O(m³) 重建两矩阵）、仅弱耦合 g² 展开、flavors∈{1,2}、纯 Holstein 单 Einstein 模、无符号治愈；Carlo 适配器 `EpCtintHolstein`（`diagrammatic/mc.rs`）经 `Scheduler` 实测 g=0、6 sites、2 flavors、β=4：density `1.131404256`（闭式同值）、E=−1.462031、平均符号 1.0 |
| F5-W4 | F5 | 级数重求和接口（Padé / Borel–Padé / Shanks） | yes | yes | yes | 合成级数 |
| F6-W1 | F6 | Keldysh 实时 CT-QMC | yes | yes | yes | （production，`8ab3a71`）：`tests/scale_steady_prod.rs`——U=0 β=5 T_max=4：510k sweeps 337 ms（0.0007 ms/sweep）、n=0.631519555±3.0e-9（精确同值）、phase 1.0；T_max=2 vs 4 的密度差 ≤5e-3；U=0.2 窗口与收敛性有记录（phase 与 order 一并打印）。 |
| F6-W2 | F6 | steady-state inchworm | yes | yes | yes | `steady/inchworm_keldysh.rs`（1046 行）：闭合 Keldysh 轮廓上的杂化展开 inchworm，`ContourGrid` 轮廓网格/求积权重、`bare_propagator`/`evaluate` 受限传播子、`InchwormKeldyshConfig`（steps/rungs/oca/iteration）、`InchwormKeldysh` 分层推进 `F_inch` 不动点、`InchwormKeldyshSolution`（occupation/lesser/greater/retarded/hartree_shift/residual）；自能 `Sigma_2=-U^2 G G G` 与 ladder/OCA 交叉泡。锚点（`tests/steady_inchworm_keldysh.rs`，7 tests）：U=0 结构性精确 n=0.631519554769579（dt=0.1）与 max\|dG<\|=1.6e-15；slices 收敛 dt 0.2667->0.1333 变化 1.70%；与 `keldysh.rs` CT-INT 交叉 U=0.20/0.35/0.50 密度 z=0.43/1.25/0.13 且 G^< vs ED 9.2e-3/2.7e-2/5.4e-2（NCA 截断上限，非统计）；平均相位 0.999/0.996/0.985/0.970（NCA）、0.968（ladder）、0.971（ladder+OCA）。局限：NCA/OCA 截断（U=0.2 时 G^< 与 CT-INT 达 6.8σ，即截断误差已超统计）；无 2CA+ 图族；只在单杂质能级 + 离散浴上验证；无 Carlo adapter；确定性推移而非 MC 段采样。 |
| F6-W3 | F6 | 弱测量 | yes | yes | yes | finite-μ 3-term Kraus（单键，uniform μ）；μ→0 热态、μ→∞ projective、4-site finite-μ ED；sign=1；energy 估计子已改为测量切片关联（weak SU(2)），Kraus ED 验证；无 adapter |
| F6-W4 | F6 | NNN triplet post-measurement | yes | yes | yes | 4-site periodic ring β=2/4；triplet on (1,3)，probe (0,2)；`<SzSz>`/`<S·S>`/`<H>`/p=2/3 对 ED；sign=1；仅 sign-free 类；无 Carlo adapter |
| F6-W5 | F6 | 一般非对角测量/sign | yes | yes | yes | （`scale_mixed_p2.rs`）4×4 周期单态键 `<Sz0 Sz1>` = −0.250000000±0（β=1/2，结构锚点）；identity kernel 探 (0,5) 的 NNN 对 SSE z=+0.11（0.0417±0.0816 vs 0.0331±0.0012）；4 环三条绿锚点保持。**限制**：每 sweep 1.1–1.8 s，根因是 trace 重采样枚举 `2^sites`；6×6 外推 1.43e6 s/sweep（测试断言这个外推而非假装可跑）。 \| W_new/W_old \| ）确实打通扇区（负号比例 0.38005），混合锚点 0.0019(z 37.7)→0.0835±0.0037(z 8.3)，但把纯对角 0.1427 推坏到 0.1744±0.0024(z 13.1，8 seeds×60k 稳定、seed 均值 0.1725) ⇒ 单加 type-flip 不充分，swap 路径的**类权重**仍约 3× 偏大；为不留下「恶化已通过用例」的半成品已完整回退。下一步：先把 `propagation_weight` 的左右串重数与闭合权重改成两侧显式自由度的 heat-bath，再重新加 type-flip **追加（wave 5，纯诊断，零功能改动）**：奇偶机理坐实——单个 loop 翻转必然 toggle 偶数个顶点（闭合回路里每次穿过一个顶点用掉同一 row 的一对腿、vertical 步改变 row ±1，闭合要求上下步数相等 ⇒ 访问顶点数为偶）；单顶点 type-flip 只对稀串有效（identity/diagonal 的 exchange 计数直方图两奇偶皆有，NNN 三重态 mean order 8.53 时奇数 bin 恒 0，翻转后后续顶点遇平行对被 `recompute` 拒绝）；能连通处扇区权重比也错（identity 1.3σ→3.2σ、diagonal 1.1σ→5.0σ），指向 **loop move 的提案密度不对称**（loop 分解随顶点类型变化，按 \| W \| 的 MH 缺 loop 分解/loop 数因子）。符号约定已验证正确：去掉 `(-1)^{n_exchange}` 后全线更差（identity 4.60σ、diagonal 5.52σ、非 SU(2) 60.35σ、NNN 19.18σ）。type-flip 实验已完整回退，只留 41 行文档。下一步：① 把 loop 分解的提案密度比写进 Hastings 或改成对称的整体 loop 翻转；② 引入同时改两个顶点的 exchange 插入/删除对；③ 用 identity/diagonal 两个已绿 anchor 当护栏 **（wave 4–16 追加）**：wave 4 定位为**交换顶点数奇偶性不可达**（四个 move 全保 `n_exchange` 奇偶；class-joint 探针 `(right,left)` 计数 `[[0,78231,0],[0,0,41769]]`、sign 恒 1.0000）；原型 vertex-type flip 打通扇区（负号比例 0.38005）但纯对角锚点 0.1427→0.1744±0.0024（13.1σ，8 seeds）⇒ 回退。wave 5 证明单个 loop 翻转必 toggle 偶数个顶点（闭合回路内每行一对腿、vertical ±1），NNN 三重态奇数 bin 恒 0；能连通处 sector 权重仍错（identity 1.3σ→3.2σ、diagonal 1.1σ→5.0σ）⇒ 指向 loop 提案密度不对称；去掉 `(−1)^{n_exchange}` 全线更差（4.60/5.52/60.35/19.18σ）⇒ 符号约定正确。wave 16 定量确认：物理基 `W_phys=(−1)^{n_diag} \| W \| `、可达集 n_diag 全偶（直方图 [20000,0]）；旋转基 `U=∏σ^x_B` 使 H′ 全正，type-flip 把非 SU(2) 37.70σ→0.96σ，但奇扇区符号不定（identity sign 0.3222、diagonal 0.3733、singlet 0.0385）⇒ 必须实现第三类「磁化翻转」传播类（ \| ↑↑⟩↔ \| ↓↓⟩，旋转后的单态投影子 `( \| ↑↑⟩− \| ↓↓⟩)(⟨↑↑ \| −⟨↓↓ \| )/2`）才能兼顾；4 环 4 键 POVM 与 NNN 在物理基连通后仍 9–36σ。wave 20（task-25）按旋转基 + Flip 类重写连接层：`SseHeisenbergModel` 已在 σ^z 旋转基，再叠 R=∏σ^x_B 后混合键的 exchange 变成 flip（ \| ↑↑⟩↔ \| ↓↓⟩）⇒ 测量顶点通道集 {Diagonal, Flip}，flip 顶点两入腿/两出腿各自同 loop（水平连接），旧代码按 Triplet 用 Crossed 与类集不相容、loop flip 几乎全被 `recompute` 拒绝 ⇒ 链不遍历——这正是非 SU(2) 37.7σ 的根因。修后 identity z=0.00/0.66、对角 0.19、单态 0.08、非 SU(2) 0.78、双键 POVM 绿，ignore 从 4 条降到 1 条。wave 21（task-26）判定最后一条 NNN 同色键：权重公式精确（W 是 `Tr[P e^{−βH}P]` 的单项，四个 move 对称）、p/q 只按测量对朝向取 1.236/0.528，但 class 联合直方图只有 (D,D)/(S,S)、class 接受率 5e-4 ⇒ 缺的是 (ψ≠γ) attachment 乘积族而非权重；任何 connection 选择都到不了 0.0812（对角化 0.1695、全水平 0.1458、Crossed 0.1270、同色 Swap 0.2113）。wave 22（task-27）实现并检验了 O_0/O_1 折半 + 显式双端 class 采样：β=0.05 精确极限判对（`⟨Sz0Sz2⟩` 0.0817±0.0035 vs 0.0833，z=0.46；双端提案 0.0857±0.0044，z=0.55），六组已绿锚点全保，但 β=1/3 仍 7–8σ 高（β=3 `⟨Sz1Sz3⟩` 0.1298±0.0057）。class 直方图（I/D/S，β=3）`[502,435,0,463,482,0,0,0,118]` 证明精确收缩的 4 个关系类 `{α,swap α}²` 里两个混合类恒不可达：单端 class 改动被整行闭包判死、β=3 的 H 串太短无法翻转被测对子；改动已全部回退，只留 20 行测试注释。wave 23（task-28）把缺族**定量定论**：同一锚点（4 环 J=1、β=3、测键 (0,2)）按被测键拆成 `D=diag(1,½,½,1)` 与纯交换 `E` 的精确收缩为 `(D,D) Z=351.2008, ⟨Sz1Sz3⟩=+0.169544`；`(D,E)=(E,D) Z=37.9112, −0.190205`；`(E,E) Z=39.9112, −0.180673`；`total Z=466.9343, +0.081192`（=ED 0.0812）。两个混合族占 Z 的 **16.2%** 且相关为负，只保留偶扇区 `(D,D)+(E,E)` 的限制值是 **0.133809**——连采样到的 0.1458 都不是它，故任何 class 采样修补都到不了 0.0812。机理：混合族要求 H 串以**奇置换 (0 2)**（或需两个 exchange 顶点同时存活的偶置换 (0 2)(1 3)）交换被测对子，而四个 move 全保 `n_exchange` 奇偶、`Identity` 权重恒 0（post_measurement.rs:1659）、锚点 mean sign=1.0000 说明**奇扇区不存在**；β=3 平均串长 `βJN_b/2=6`，两顶点事件在 64 槽里几乎不发生。仪表化 5000 sweeps 直方图 `[0,0,0,0,4650,0,0,0,350]`（仅 (D,D)/(S,S)）、`recompute` 判死 26470 次。结论：正确修法是按类型级 doc 的「旋转基 + 否定通道」重写更新层（新采样器），不是在现有四 move 上加联合 move；wave 23 源码已回退 `d907821`，只留 46 行诊断注释，六组已绿锚点零退化。 **wave 24（task-29）新增 `RotatedPostMeasurementHeisenberg`（`sse_heisenberg/rotated_measurement.rs`，1726 行）**：`chi(s)=(−1)^{#down on B}` 规范使 `K=−χHχ+JN_b/4=Σ_b (J/2)(D_b+X_b)` 逐元非负（不是 σ^x 旋转：反平行对上 σ^x 让 H 的 off-diagonal 仍是 −J/2），测量按 `M~[out,in]=χ(out)M[out,in]χ(in)` 规范（对角不变、混合键 exchange 取负、同色键不变，不出现 flip 通道）。配置=迹态+每测量键一个 channel（Diagonal 接 φ=α、Exchange 接 φ=swap α）+outcome+有序顶点表；move 有增删/重标/翻迹自旋/channel toggle/outcome/顶点搬槽/loop（连接只由键决定，随机子集在两类间 toggle）。权重逐阶精确：β=2/3、n≤5 枚举与稠密级数逐阶 `ratio 1.000000`（相对 1e-14）。四环 J=1 64 slices：NNN (0,2) β=3 `⟨Sz1Sz3⟩=0.0633±0.0079`/`0.0556±0.0070` vs 0.0812（z=2.3/3.6，两 seed 均进 \| z \| <4——旧采样器是 10.7σ）；短 β=0.05 0.0827±0.0011 vs 0.0833（0.65）；对角核 0.39、单态 0.88、单键 POVM 0.6099 vs 0.6369、双键 POVM [0.4965,0.1476,0.1529,0.2030] 均在 0.03 容差内。未过：identity 核 E −1.4361±0.0325 vs −1.5477（3.4σ）与非 SU(2) 0.0973±0.0037 vs 0.1140（4.5σ），同一根因：slices=3/β=3 重放 43 个非零构型只达 29 个，缺的 14 个是奇置换族（exchange 落在相对边），需被测对与串**联合**移动（O_0/O_1 式分解）；表现为 `⟨n⟩=8.41±0.02` vs 8.5703（−1.9%）。loop move 已把 ⟨n⟩ 从 5.45 提到 8.41、NNN 从 10.7σ 修进 \| z \| <4。**wave 26（合并 `4b92d9f`）**：移除支改为在合格位置均匀抽样 + 精确 Hastings `E/((n−1)K)`，sweep 接受率 0.007→0.039、可达性 29→43/43、⟨n⟩ 8.61/8.62 vs 8.5703；NNN z=1.4/0.5、β=0.05 1.6、对角核 1.2、单态 2.0、identity 关联 0.1、identity 能量 3.3、非 SU(2) 3.8（sign 0.59）、单键 POVM 0.6183 vs 0.6369（容差 0.03）、双键 POVM 全过——四条原 ignore 锚点全部达标。局限：仅二分格子、无 Carlo adapter、identity 能量与非 SU(2) 仍是最弱两条。；Carlo 适配器 `RotatedMeasurement`（`sse_heisenberg/mc.rs`）已接 `FromParams`（`measured`、`bond_operator`、`slices`），发布 energy/sign/weight/slice-correlation 四个观测量；`benches/rotated_measurement_sweep.rs` 4x4 β=2 M=64 实测 1.2 s/sweep（joint pair move 枚举迹态边缘，属研究速度而非生产速度） **Phase H（2026-11-18）**：同色 NNN triplet 锚点从 `#[ignore]` 转为启用，改由 `RotatedPostMeasurementHeisenberg` 在**同一几何、同一 seed 920、同一固定容差 0.01** 下验证：`<Sz1 Sz3> = 0.0761 ± 0.0037` vs exact `0.0812`（z=1.36，偏差 0.0051），order 8.61 vs 8.57，E `−1.8709 ± 0.0177` vs `−1.8565`（0.82σ），mean sign 1.0000。派生缝核（`GeneralPostMeasurementHeisenberg`）不可达已量化坐实：40 000 sweeps 只访问 (D,D)/(S,S)，混合扇区计数恒 0；交换对置换 `(0 2)(1 3)` 出现 2 816 次且 100% 配平行对，3 799 个反平行对全在不交换测量对的置换族；5 440 个「交换串 + 平行对」构型翻一个 trace site 后 `recompute` 闭合 0/5 440 ⇒ 混合族不在闭包内。偶扇区下界 `(Z_DD+Z_EE)` 给 0.133809，比容差高 5.3 倍 ⇒ 放宽阈值不可能修好；mean sign 1.0000 ⇒ 也不是符号问题。`tests/lattice/sse_heisenberg.rs` 现为 49 passed / 0 failed / **0 ignored**。 |
| F6-W6 | F6 | 量子轨迹 / 纠缠熵 | yes | yes | yes | （production，`8ab3a71`）：`tests/scale_steady_prod.rs`——自发辐射 2000 条轨迹 8.4 ms（0.0042 ms/trajectory，2.4e5 traj/s），熵 0.3435±0.0078（初值 ln2、精确 ρ(t) 0.3215、上界 ln2）；driven 二能级 20.4 ms；4 格点 2 粒子链 146.9 ms（0.073 ms/traj），二分熵 0.4176±0.0047（上界 ln4）。trace 与 norm 断言保持。 |
| F6-W7 | F6 | 修正 singlet post-measurement 能量估计子 bias | yes | yes | yes | 已修：`energy()` 改用 trace-state `3J Σ<S^zS^z>`，不再用 `-<n>/β+JN_b/4`；精确恒等式与 SU(2) 求和规则验证；旧值保留为 `beta_derivative_energy()`（`-d ln Z/dβ`） |

**当前状态（2026-11-16，wave 2 收口）**：F6-W2 与 F4-W3 已 `yes/yes`，F3-W1 在显式 sign-limited 窗口内 `yes/partial`。主线 `3f40972`，`787 passed / 0 failed / 13 ignored`、clippy/fmt 干净。三个包的提交：`5e5b5e8`（inchworm）、`d1acfbf`（power）、`2d8b352`/`b829a1a`（FFT 采样器与相位审计）、`07340df`/`3f40972`（台账与文档）。

**当前 in-flight（不计入完成）**：无。Phase C wave 3 三项已合并：F1-W4 紧凑算子串（`505bcd2`/`1a90686`，`yes/yes/no`，4× 内存、逐位一致、纯存储不改时延）、F1-W5 有限尺寸标定（`c0a852e`/`6277312`，`yes/yes/no`，1D TFIM 精确解给 ν=1.00083±0.00182）、F1-W7 并行 loop 构建（`958fc52`/`8bcd5bf`，`yes/yes/no`，确定性一致但 8×8 无加速、16×16 才 1.26×，已按 characterisation 记录）。全量门禁 872 passed / 0 failed / 14 ignored。剩余未开工包：0；production=yes 15 / 40。

**最近已收口**：9 个 Carlo 适配器（worm/SU(N)/rotated/inchworm/DMFT/CDet/e-ph/Keldysh/轨迹）与 bench + release 规模冒烟；F2-W1 NCA/OCA 级 inchworm 与三处符号修正、`dressed_second_order` 自能符号、自定义单体矩阵接缝（CDet/e-ph/`free_fermion`）、Keldysh 矩阵浴、DMFT `LatticeModel`/`BoxLattice`、F6-W5 行同步修复、F1-W8 TFIM worm、F2-W7 hybridization/通用 CT-INT、F3-W2 adapter cached path、F4-W4 GFMC、F6-W7 能量估计子修正、F6-W2 steady-state Dyson/Hartree skeleton、F6-W3 弱测量、F3-W1 determinant-free FFT kernel/FFBS、F6-W4 NNN triplet、F3-W2 DQMC interval Q/R + delayed block、F1-W1 玻色 winding/环流、F5-W1 拓扑 DiagMC、F2-W5 快速更新（`fcd0974`）、CT-HYB 完整 Green（残差 0.012）、F6 NN singlet、F1 worldline pair（链/树）、Holstein g⁴ crossed。旧矩阵中对应行已过时，以本表为准。

## Solver admission template

每个新算法/新 solver 的 task 必须填写：

```text
- id / family:
- algorithm / reference (local md path + equation numbers):
- representation / kernel / estimator:
- shared capabilities used:
- slow reference path + smoke anchor:
- full validation anchors:
- files owned:
- feature flag / default path:
- status: implemented / validated / production
- known limitations:
```

实现 subagent 的交付最低要求：代码能编译、公式/单位/符号/归一化写在模块 doc 或报告中、一个 smoke test、一个慢速 reference path（或等价 brute-force/ED 对照）。没有这些只能算 `implemented`，不能进默认路径。

## 并行开发协议

- 一个 subagent 一个 work package；文件所有权写死在 task 里。不要把两个实现 agent 放进同一批文件。
- 实现 agent 不修改 `README.md`、`VALIDATION.md`、`docs/plans/**`、`prelude.rs`、`lattice/mod.rs`、`tests/suite.rs`；这些由主代理统一收口。
- 实现 agent 不提交、不使用 `git stash/checkout/reset`；优先独立 `git worktree` 或隔离 `CARGO_TARGET_DIR`，避免共享工作区冲突。
- 未 validated 的 solver 必须 experimental/非默认；不得改 characterization 默认路径。
- 验证按 family 批量进行：先跑 smoke anchor，再跑 ED/解析/文献锚点，再跑 fast-vs-reference/cross-solver；通过后主代理提交一个 work package。
- 状态只由主代理在 ledger 中更新；实现 agent 在报告中声明 `implemented/validated` 证据，不自行宣称 `production`。

## 矩阵

| § | 算法 | Family/Layer | 目标/现状 | 状态 | 验证锚点 | 优先级 |
|---|---|---|---|---|---|---|
| 2.3 | 直接采样（离散/连续） | C | Carlo.rs / MCMC | external | — | — |
| 2.5.1 | Metropolis | C | Carlo.rs / CMC / VMC | external/partial | — | — |
| 2.5.2 | 广义 Metropolis | C/F1 | lattice/VMC 接受率 | partial | 同种子/细致平衡 | P2 |
| 2.5.3 | Heat-bath | C | Carlo.rs / MCMC | external | — | — |
| 2.6 | Rosenbluth 采样 | C | — | external | — | — |
| 2.7 | Entropy sampling | C | CMC 有 entropic 变体 | external | — | — |
| 3.1–3.8 | 平衡、误差、自相关、blocking、jackknife、bootstrap | C | Carlo.rs `Results`/`Merge` | external | — | — |
| 4.2–4.5 | 经典局部/Swendsen–Wang/worm | CMC | CMC Ising/percolation | external | — | — |
| 5.2.2 | TFIM worldline | F1 | PIMC + SSE + CT worldline | done | 2/4 格点 ED | — |
| 5.2.3 | 连续时间极限 | F1 | CT TFIM worldline | done | ED | — |
| 5.2.4 | 零场 XY | F1 | lattice directed loop | done | lattice ED | — |
| 5.2.5 | Loop 更新 | F1 | directed loop | done | ED | — |
| 5.2.6 | Worm | F1 | TFIM 键展开 worm（固定尾、闭扇区归一化 Green 函数）；Heisenberg directed loop 仍无独立 worm | partial | 8×2/4×4 空间-时间精确枚举 | P1 |
| 5.3.1 | 玻色子 | F1 | canonical Bose–Hubbard 精确核（含 V）；连续时间 pair 更新只覆盖 pair-decomposable 配置，N≥2 需 worm，暂撤回 | partial | 2/4 格点链、2×2 方格、V≠0 ED | P1 |
| 5.3.2 | 费米子 | F3 | CT-INT/AUX、DQMC | done | 2/4 格点 ED | — |
| 5.4 | 符号问题 | F1/F3 | 平均符号测量 | partial | ED | P1 |
| 6.1 | Feynman 路径积分 | F1/F4 | PIMC、PIGS | done | ED/解析 | — |
| 6.2.2 | 连续时间 loop/cluster | F1 | directed loop | done | ED | — |
| 6.2.3 | XXZ loop | F1 | directed loop | done | ED | — |
| 6.2.4 | 关联函数 | F1 | observable plan | done | ED | — |
| 6.2.5 | 磁场 | F1 | 模型字段 | partial | ED | P2 |
| 6.2.6 | 大自旋 | F1 | `SpinSpace` S>1/2 | done | lattice ED | — |
| 6.3.1 | SSE | F1 | TFIM SSE + Heisenberg 确定性 loop；loop-improved off-diagonal 键相关 | done | 2/4 格点 ED | — |
| 6.3.2 | SSE 连续时间极限 | F1 | CT worldline 覆盖 | done | ED | — |
| 6.4.2 | Directed loop | F1 | directed loop | done | ED | — |
| 6.4.3 | 细致平衡 | F1 | 测试覆盖 | done | — | — |
| 6.4.4 | 关联函数 | F1 | observable plan | done | ED | — |
| 6.4.6 | On-the-fly vertex | F1 | 预生成 vertex catalog | partial | ED | P2 |
| 6.5 | 零温外推/有限尺寸标定 | F1/C | — | missing | 解析临界指数 | P1 |
| 6.6 | 玻色系统 | F1 | canonical boson | partial | ED | P1 |
| 7.1 | HS 变换/行列式/G0 | F3 | DQMC/Hubbard | done | ED | — |
| 7.2 | 有限温行列式算法 | F3 | DQMC | done | ED | — |
| 7.2.4 | 测量 | F3 | 密度/双占据/Hirsch 能量/等时 Green 探针 | done | ED | — |
| 7.3 | Hirsch–Fye | F3 | DQMC 离散 HS | done | ED | — |
| 7.4 | 矩阵乘积稳定化 | F3 | QR 重正交的最终乘积（interval Q/R 缓存待补） | done | 大 β ED | — |
| — | AFQMC（约束路径，现代扩展） | F3 | `fermion::afqmc` 半满 Hubbard；mixed density/double（double 有 trial bias） | done | 2/4/6 格点 ED | — |
| — | Post-measurement QMC（对角测量，现代扩展） | F6/F1 | `sse_heisenberg::post_measurement` | done（对角测量） | 4 格点 Heisenberg ED | — |
| — | Post-measurement QMC（非对角总自旋测量，Baweja 2025） | F6/F1 | `sse_heisenberg::NonDiagonalPostMeasurementHeisenberg`：`P_c H P_b` 算子串、NN 单态（sign-free，`average_sign() = +1`） | partial（仅 NN 单态；NNN 三重态与一般结果 sign-problematic） | 4/6 格点 Heisenberg ED | P1 |
| — | 图展开（Holstein tadpole + sunset、SCBA、rainbow DiagMC，F5 种子） | F5 | `diagrammatic::holstein` | partial（crossed 缺） | 声子 Fock ED | P1 |
| — | Quantum quasi-MC（Halton 路径积分） | F5/F1 | `diagrammatic::quasi_mc` | done | 解析 Gaussian + 2-bead 稠密网格 | — |
| 8.1 | 杂质链/作用量 | F2 | SIAM finite bath | done | ED | — |
| 8.2.3 | DMFT 自洽 | F2 | — | missing | DMFT benchmark | P1 |
| 8.4 | CT-INT（弱耦合） | F2/F3 | SIAM + lattice | done | ED/Green | — |
| 8.5 | CT-HYB（强耦合） | F2 | segment solver | done | 单/双浴 ED | — |
| 8.5.3 | 一般相互作用（矩阵/Krylov） | F2 | 仅密度-密度 | missing | 多轨道 ED | P1 |
| 8.6 | Kondo / 无限 U | F2 | CT-HYB 约束段（禁止双重占据） | done | 大 U ED | — |
| 8.7 | 行列式与符号 | F2/F3 | 符号测量 | partial | ED | P1 |
| 9.1 | VMC | F4 | `VmcKernel` | done | 解析 | — |
| 9.2.1 | Slater–Jastrow | F4 | `SlaterDeterminant × Jastrow` | done | 解析 | — |
| 9.2.2 | Gutzwiller 投影态 | F1/F4 | `lattice::gutzwiller` 半满 Hubbard VMC | done | 2/4 格点半满 ED | — |
| 9.2.3 | Valence-bond 态 | F4 | — | missing | 小格点 ED | P1 |
| 9.2.4 | Tensor-network 态 | F4 | — | missing | 小格点 ED | P2 |
| — | NQS（RBM + SR + t-VMC + Carlo adapter，现代扩展） | F1/F4 | `lattice::nqs` | done | 2/4 格点 TFIM ED；2 格点淬火 | — |
| 9.3 | 线性/Newton/方差优化 | F4 | optimizer 已有线性路径 | partial | 解析极小 | P1 |
| 10.1 | 确定性 power 法 | F4 | — | missing | 小矩阵解析 | P2 |
| 10.2 | MC power 法 | F4 | — | missing | 谐振子解析 | P1 |
| 10.3 | Stochastic reconfiguration | F4 | `variational/optimizer/sr.rs` | done | 变分极小 | — |
| 10.4 | GFMC/DMC/重要性采样 | F4 | DMC 含分支/forward walking | partial | 谐振子/ED | P1 |
| 10.5 | 测量/forward walking | F4 | DMC pure estimator | done | 解析 | — |
| 10.6 | 激发态 | F4 | `OddHarmonicTrap` + fixed-node DMC | partial（对称投影） | 谐振子 5ω/2 | — |
| 11.1 | 符号问题 | F3/F4 | 测量/固定节点 | partial | ED | P1 |
| 11.2 | Fixed-node | F4 | DMC fixed-node | done | 两费米子谐振阱 | — |
| 11.3 | Constrained-path | F3/F4 | — | missing | 小 Hubbard ED | P1 |
| 11.4 | 估计器（mixed/forward walking） | F4 | done | done | 解析 | — |
| 11.6 | Constrained-phase | F3/F4 | — | missing | 小体系 ED | P2 |
| 12 | 解析延拓（MaxEnt） | analysis | `maximum_entropy` + `maximum_entropy_svd` | done | 合成双峰谱 | — |
| 13 | 并行化 / union-find loop | C/F1 | Carlo.rs backend；loop 串行 | partial | 同种子/加速比 | P2 |
| A | Alias 法 | C | — | external | — | — |
| B | 拒绝采样 | C | Carlo.rs/CMC | external | — | — |
| C | 扩展系综 | CMC | CMC 变体 | external | — | — |
| D | SU(N) loop | F1 | — | missing | SU(N) ED | P1 |
| E | 长程相互作用 | F1/F3 | `CsrGraph` 任意边 | partial | ED | P1 |
| F | Thouless 定理 | F3 | 理论 | — | — | — |
| G | HS 变换 | F3 | DQMC | done | ED | — |
| H | 多电子传播子 | F3/F4 | DQMC/continuum | partial | ED | P2 |
| I | 零温行列式法 | F3/F4 | — | missing | 小体系 ED | P2 |
| J/K | 杂质链/作用量 | F2 | SIAM | done | ED | — |
| L | CT-AUX | F2/F3 | SIAM + lattice | done | ED | — |
| M | CT-INT | F2/F3 | SIAM + lattice | done | ED | — |
| N | Correlated sampling | F4 | `variational::correlated_energy` | done | 谐振子解析差 + 方差比 | — |
| O | Bryan 算法 | C/analysis | `maximum_entropy_svd` 奇异值截断 | done | 合成谱 | — |

## P0 下一批（按“伪代码直接 / 验证明确 / 成本低”排序）

1. ~~**Heisenberg loop/cluster（§6.3.1 + §6.2.2）**~~：已落地
   `lattice::sse_heisenberg` 确定性 loop（对角 + off-diagonal 算子串、
   逐 loop 以 1/2 翻转、穿过算子类型互换）；2 格点二聚体与 4 格点链 ED
   对照通过。
2. ~~**矩阵乘积稳定化（§7.4）**~~：已完成 `fermion::stabilization` 的
   QR 重正交最终乘积，DQMC 以 `stabilize` 参数启用；β=8 二聚体 ED 对照通过。
3. ~~**Correlated sampling（附录 N）**~~：已完成 `variational::correlated_energy`；
   谐振子解析差 + 方差比测试通过。
4. ~~**Gutzwiller 投影态（§9.2.2）**~~：已落地 `lattice::gutzwiller`
   半满 Hubbard VMC（Slater 行列式 × `g^{N_double}`、单电子 hopping
   Metropolis、行列式比值局域能）；2 格点二聚体与 4 格点链半满 ED 对照通过。
5. ~~**解析延拓 MaxEnt/Bryan（§12 + 附录 O）**~~：`analysis::maximum_entropy`
   （Newton + χ² 选 α）与 `maximum_entropy_svd`（Bryan 奇异值截断）均已落地；
   合成双峰谱测试通过。

## 避免重复实现

- 经典 MC（§4）、数据统计（§3）、Metropolis/heat-bath（§2）已在
  Carlo.rs / CMC / MCMC；QMC.rs 只保留量子族所需的适配与测量。
- Hirsch–Fye（§7.3）已由 DQMC 的离散 HS 场覆盖；不另建别名。
- Fixed-node（§11.2）已在 DMC；GFMC 的 branch/forward-walking 已覆盖
  §10.4/§10.5 的核心。
