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
| F1-W1 | F1 | 真玻色 worm + winding（当前 worldline pair 只覆盖 pair-decomposable 配置） | yes | yes | no | 2×2 torus ED、4×2/2×4 `<W_x²>/<W_y²>` vs twisted ED、4×4 winding 矩；局限：length-2 轴退化、plaquette circulation 遍历性经验性、head/tail 仍 scaffold、spinless |
| F1-W2 | F1 | Heisenberg 独立 worm | yes | yes | partial | `lattice/worm/heisenberg.rs`：亚晶格旋转后的正权重连续时间 SSE 算符串 + worm/插入-删除/类型翻转/回翻/双 exchange 配对；估计量改为“每构型内 gap 平均再对构型平均”（旧 per-gap 累计等价于 (n+1) 加权，曾把关联拉向 Néel 37%，已定位并修正）；4 格点环 β=2/4 全关联矩阵 4 链最差 `z=1.15`/`0.89`、dimer `0.89`/`0.50`、求和规则 `1.47`/`1.11`、能量对 ED、同 seed 逐位复现；局限：二部+最近邻+J>0，误差由自相关主导（须报多链标准误），未做 spin-flip 单位接受率更新；Carlo 适配器 `WormHeisenberg`（`lattice/worm/mc.rs`）已接 `FromParams`（图参数、`beta`、`J`、`correlation`），`benches/worm_heisenberg_sweep.rs` 6x6 β=2 实测 461 µs/sweep，release 规模冒烟 500 sweeps 192 ms、E/site −0.638889 |
| F1-W3 | F1 | SU(N) 定向 loop | yes | yes | partial | `lattice/directed_loop/su_n.rs`（1074 行）：连续时间算子列表表示 `H=JΣ_<ij>P_ij`（`P_ij=Σ_{a,b}|a_i b_j><b_i a_j|`），权重 `(βJ)^n/n!`，无 Trotter 误差、无阶数截断；更新 = insert/delete/成对 insert/delete/诱导置换循环整体位移（权重中性、恒接受），顶点条件靠"重传播不闭合即回滚"强制，无手写 vertex 表。两种展开：置换展开（任意 N）`Z=Σ(−1)^n(βJ)^n/n! N^c`（c=闭合色循环数），采样 |W|（J→−J 铁磁系综）按 `(−1)^n` 重加权并报 `average_sign`；子格旋转展开（仅 N=2）用 `P=2S·S+1/2` 把反铁磁映到 `H=−2JΣ_b(H_1b+H_2b)+JN_b`，全正权重。文献：Evertz 2003 Sec. 2.7–2.8（breakup 细致平衡 Eq.(2.32)、显式取法 Eq.(2.33)）、Sec. 3.4；Alet–Wessel–Troyer 2005 Eqs.(s1)/(s3)、(s12)–(s21)、Sec. III。数字（4 环，J=1，测试内稠密 ED：N=3 dim 81、N=4 dim 256）：N=2 β=2 `E=−1.86658±0.03097` vs ED −1.887006（z=0.66）、四键 `<P_b>` z≤0.83；N=2 β=4 `E=−1.99822±0.02343` vs −1.997986（z=0.01）；N=3 β=1 `E=−1.41182±0.08167` vs −1.489009（z=0.95）；N=4 β=1 `E=−1.82271±0.04870` vs −1.851480（z=0.59）；`average_sign` 对精确 `Z_AFM/Z_FM`：N=3 0.10064±0.00344 vs 0.101227（z=0.17）、N=4 0.17763±0.00286 vs 0.179027（z=0.49）；求和规则 `Σ_b<P_b>=<H>` z<1.5；`<P_ii>=1` 精确；同 seed 逐位可复现（两种展开）。**N≥3 的符号问题是结构性的**（已给证明：任何乘积基下 swap 矩阵元要求 `M_kk M_ll≤0` 对所有 k≠l，N≥3 无幺正 M 可满足），同一 4 环上 N=3 的 sign 从 0.101(β=1)→0.0144(β=2)→2.7e-4(β=4)，N=4 从 0.179→0.0523→0.0290。门禁：suite 335 passed/14 ignored、fmt/clippy 干净。局限：`H=JΣP` 未归一化约定（`(J/N)ΣP` 只差整体因子 1/N，`<P_ij>` 不变）、N=2 限二分格（旋转要求）、N≥3 阻挫格未验证、单键估计量小符号时可能越出 [−1,1]（报键平均）、无外场/化学势/一般自旋 S/bond 依赖 J/worm 扇区；Carlo 适配器 `SuNLoop`（`directed_loop/mc.rs`）已接 `FromParams`（`colors` 默认 2），`benches/su_n_loop_sweep.rs` 4x4 SU(3) β=1 实测 27.6 µs/sweep，release 冒烟 200 sweeps 13 ms、E/site −2.381250、mean order 38.1 |
| F1-W4 | F1 | on-the-fly vertex | no | no | no | 大 S/大 cutoff 的 ED 或精确枚举 |
| F1-W5 | F1 | 零温外推/有限尺寸标定 | no | no | no | 解析临界指数 |
| F1-W6 | F1 | 长程相互作用 | yes | yes | no | 系统 ED（`tests/worm_long_range.rs` 9 测试、`12ab5d5`） | `WormHeisenbergSampler::with_couplings(graph, couplings, beta)` 逐边 `J_b`：`W=(β^n/n!)∏_b(J_b/2)^{n_b}`、`E=−⟨n⟩/β+Σ_b J_b/4`，Metropolis 比值逐边化（插入 `βJ_bN_b/(n+1)`、删除 `n/(βJ_bN_b)` 与配对版）；`new(graph,J,β)` 逐位不变。锚点：二聚体 `E=−0.74870(117)` vs −0.75、⟨S₀S₁⟩ −0.74885(8) vs −0.74899；4 环仅次近邻 J₂=1（两个二聚体）`E=−1.39715(274)` vs −1.5、⟨S₁S₃⟩ −0.69772(49) vs −0.69791、近邻关联 |⟨S₀S₁⟩|<0.0011；二聚化 6 环（1.0/0.35，2.9×）`E=−2.13060(344)` vs −2.12823、三距离尺度 z<2.8；`K_{3,3}` 幂律 α=1（跨度 5×）`E=−5.22548(1089)` vs −5.24707、α=2（25×）`E=−10.17714(1404)` vs −10.17865，关联 z≤1.21；有限 β 恒等式 `E−Σ_b J_b⟨S_i·S_j⟩=0.00178(3684)`（z=0.48）；平均符号 1.0000；同 seed 逐位复现。**限制**：阻力挫（非二分）键表被 `InvalidParameter{field:"topology"}` 显式拒绝——现有闭环 move set 在该类表上偏离精确 |W| 系综（三角 β=1 时 ⟨n⟩=1.318(4) vs 枚举 1.404，二分三点链 0.931(3) vs 0.928）；解析符号规则（阻力挫边交换算符奇偶）已记录，正确采样器另立包。 |
| F1-W7 | F1 | 并行 union-find loop | no | no | no | 同种子/加速比 |
| F1-W8 | F1 | TFIM 键展开 worm | yes | yes | no | 固定尾、闭扇区归一化 Green 函数；8×2/4×4 空间-时间精确枚举；adapter `WormTfim`；Heisenberg worm 仍见 F1-W2 |
| F2-W1 | F2 | IncHworm | yes | yes | partial | `impurity/fermionic/inchworm.rs`（1428 行）**NCA 级虚时 inchworm（非全阶）**：杂化精确求和进 G0（`bath.green_function`）⇒ U=0 结构性精确；自能 `Σ⁽²⁾(τ)=U²G(τ)²G(β−τ)=−U²G(τ)²G(−τ)`（Gull 2011 §V.A Eqs.(90)(91)(93)(95)），每加一 rung 卷积粒子-空穴泡 `Π=G(τ)G(−τ)`（ring/ladder），Eq.(39) 三分支受限核 `extended_kernel`、§5 proper 判据 `is_inchworm_proper`（union-find）、§8.3 分层 `advance()`；默认 `max_rungs=1`（NCA）、`oca=false`。**修掉三处真错误**：(1) 自能总符号反（存 +U²G²G(−τ)，物理是 −U²G²G(β−τ)）；(2) `restricted_dyson` 少左侧 G0（解 `G=G0+Δ²G0*(Σ*G)` 而非 `G=G0+Δ²(Σ*G)`，Δ≈0.0078 把关联压掉 1/Δ、正好盖住符号错）；(3) 双占据符号反，改为 `D=n²+Δ·ΣᵢΣ_c(−τᵢ)G(τᵢ)/U`。数字（SIAM，`ε_d=−U/2`，浴 `[(−0.5,0.6),(0.5,0.6)]`，参考=同有限浴 64 态 ED）：U=0 `max|G−G0|=2.8e-15`、n=0.5000000394；U=0.5 β=1 NCA 6.334e-4 / OCA 1.286e-4（对 CT-INT 最差 |z| 0.91/1.03）；**U=1 β=2 默认 NCA 3.764e-3、OCA 5.057e-3**（原 3.833e-2；纯 4-rung ladder 1.322e-2 超预算，改作 characterisation），n=0.50000（对 CT-HYB z=0.12）、D NCA 0.19426 / OCA 0.19591 vs ED 0.19013；逐点 z（NCA/OCA）2.99/2.77, 2.26/1.62, 3.30/1.95, 2.31/0.97, 0.34/0.70, 2.05/2.97, 3.68/4.23, 3.28/3.49；slices 32/64/128/256 为平台（NCA 1.302e-2→1.322e-2，OCA 4.892e-3→5.057e-3，粗网格 O(Δ²) 与截断偶然相消，测试断言平台并注明）；同 seed 位级复现（19 迭代、residual 5.958e-11）。**同批修 dressed_second_order 符号**：`Σ_corr=−U²G²(−τ)`、kernel 对角 `−0.5U²`（原先存 +），ED 仲裁 U=0.25 β=1 6.36e-6 vs 2.76e-3；对 ED 偏差 U=0.25/0.5/1 = 5.05e-6/4.15e-5/5.65e-4（原 2.57e-3/5.14e-3/2.36e-2，430× 改善；旧数字主要是 CT-INT 参考噪声）。局限：**不是全阶 inchworm**——真正的 §8.3 逐格推进未实现（`solve()` 仍在 advance 后跑全局闭包），无 2CA+ 图族；OCA 对 G 无改善（3.833e-2→3.839e-2，默认关闭），只修局域量 `⟨n↑n↓⟩` 0.20466→0.19090（ED 0.19013）；CT-HYB 只作信息性对照（其自身 G 在 τ=1.625/1.875 离 ED 4.56σ/3.61σ，PH 对称被破坏）；从 ED 反解 Σ 在 N=256 条件数爆炸不可用；Carlo 适配器 `InchwormSiam`（`impurity/fermionic/mc.rs`，solve-once）经 `Scheduler` 实测 U=0 `n=0.500000039443`（解析离散化预测 3.944e-8）、`D=n²`、`Hartree=0`、`determined=1` |
| F2-W2 | F2 | DMFT 自洽 | yes | yes | partial | `impurity/fermionic/dmft.rs`：`BetheLattice`（半圆 DOS + 无相消 Hilbert 变换）、`MatsubaraGrid`/`TabulatedGreen`（impl `Hybridization`）、`ImpuritySolver` trait、`SecondOrderSolver`/`HubbardAtomSolver`/`CtiDmftSolver`；U=0 `|G_loc-g_bethe|=2.3e-13`、原子极限 `8.3e-14`、小 U 二阶 `1.8e-5`(U=0.5)/`9.3e-5`(U=1)、mixing 0.3/0.5/1.0 均收敛且逐位可复现；CT-INT 环半填充 sign∝e^{−cβU}（βU≥4 仅接线验证，不作定量）；局限：只有 Bethe 半圆 DOS；Carlo 适配器 `DmftBethe`（`impurity/fermionic/mc.rs`，solve-once，三种子求解器可选）经 `Scheduler` 实测 U=0、β=8：`n=0.500000000000`、residual `1.110e-16`、2 次外迭代、`Re Σ(iω₀)=0` |
| F2-W3 | F2 | 一般相互作用（矩阵/Krylov） | no | no | no | 多轨道 ED |
| F2-W4 | F2 | 多轨道 CT-HYB | yes | yes | no | 多轨道 ED | `impurity::fermionic::multiorbital`（`multiorbital.rs` 1301 行、`tests/multiorbital_ed.rs` 8 测试、`864c49b`）：flavour `f=2m+σ` 段图像 + 密度-密度局域权重 （`U_m n_m↑n_m↓ + Σ_{m<m′}U_mm′ n_m n_m′`），每轨道独立 `Δ_m(τ)`；双轨道 β=2 对 10 自旋轨道 ED（2^10=1024）：n₀ 0.68651(416) vs 0.68997、D₀ 0.05142(109) vs 0.04913、n₁ 0.51235(451) vs 0.50311、D₁ 0.02899 vs 0.02907、⟨n₀n₁⟩ 0.23717(283) vs 0.23424，平均符号 1.000000；原子极限 Fock 迹 2e-16、手搭权重 <1e-12、非相互作用 G₀ ≤1e-10、单轨道退化到 `SiamModel` ≤1e-12。**杂化核镜像修正**（`9479210`）：原实现取 `Δ(+τ)` 而非 `Δ(−τ)`（`M(t)=V²(1−n_p)e^{−ε_p(β−t)}`），对粒子-空穴对称浴不可见、对 ε_p≠0 使密度偏低最多 3.3%；修正后 U=0/U=2 密度对 16 维 ED 全部 |z|≤1（V=0.4 时旧 z=−18.5 → 新 −1.00），多轨道 U=0 锚点总密度 2.630522(8559) vs 2.627206（z=0.39）、各轨道 |z|≤0.53。**残留**：Green 估计器在不对称浴的 τ→β 末 bin 有约 1.9e-2 系统倾斜（30k 时 0.0213、120k 时 0.0188），已在该 anchor 用 120k 预算与 0.02 容差如实记录。 |
| F2-W5 | F2 | CT-INT/CT-AUX 快速秩-1/bordered 更新 | yes | yes | partial | committed `fcd0974`; fast-vs-reference 决策位级一致；7.2×/10×；docs/大规模基准待补 |
| F2-W6 | F2 | 符号/行列式处理 | partial | partial | no | ED + 平均符号 |
| F2-W7 | F2 | hybridization 接缝 + 通用 CT-INT | yes | yes | no | `CtiGeneral<H: Hybridization>` + `ClosureBath`；离散浴复现 `CtiSampler`、闭包浴/离散 Lorentzian/原子极限/弱耦合 ED；无 DMFT 自洽环、无 adapter |
| F3-W1 | F3 | determinant-free FFT kernel / FFBS | yes | partial | no | `fermion/fft.rs` 的 FFT kernel 对稠密行列式元素的回归 ≤1e-9；新增 `CoupledWorldlineSampler`（+640 行）与 `tests/fermion_fft_coupled.rs`（1377 行 / 9 tests）：世界线动量+辅助场联合采样，`configuration_weight`/`average_phase`/`parity`/`log_modulus` 全公开。**结论：kernel 精确、耦合采样器在可用的 (U,β) 窗口内 canonical 精确，但强耦合/低温被相位抵消限制**——U=0 β=0.25：n₀=1.3220±0.0167 vs ED 1.3202（z=0.11），平均相位 0.2963 vs 解析 0.3152；U=0.5/1/2 β=2：相位 0.215/0.047/0.018，误差放大 1570/6987/≈2.6e6，有效样本 2.5/1.1/0.0（4000 sweeps）；相位随 U（β=0.25：0.103/0.020/0.0095）与 β 同时下降，`phase_efficiency` 表把它钉成显式的 sign-limited 边界；单构型权重枚举对 canonical 1.07e-14/8.05e-15（U=0.5/2），identity-only 闭包对 (tr T)^2 精确 ⇒ 权重与闭包都已验证；DQMC 对照说明二者处于不同系综（canonical vs grand-canonical，μ=0 时丁点差异）。局限：只能在 `|<s>|>~0.05`（约 U≤1、β≤0.5）的窗口里给出定量结果；无稳定化，强耦合不可用；无 Carlo adapter。 |
| F3-W2 | F3 | interval Q/R 缓存 + delayed block update | yes | yes | partial | DQMC cached path：interval suffix checkpoints + rolling prefix + delayed block flips；stabilize=false 与 reference 位级一致；cached 4-site ED；release 55.6×/149.5×；adapter 默认 reference，显式 `update_path=cached` 可启用（位级/ED 对照），4×4 β=4 drift 为既有问题 |
| F3-W3 | F3 | constrained-phase AFQMC | no | no | no | 小体系 ED |
| F3-W4 | F3 | 零温行列式法 | no | no | no | 小体系 ED |
| F3-W5 | F3 | 多电子传播子 | partial | partial | no | ED |
| F3-W6 | F3 | 长程相互作用 | partial | partial | no | ED |
| F4-W1 | F4 | valence-bond（RVB）试探波函数 | yes | yes | no | `variational/wavefunction/valence_bond.rs`（1464 行）：二聚体覆盖 C 上的共振价键态 `|ψ>=Σ_C f_C|C>`，`f_C=exp(θ(L(C)−L_max))`（θ 单参数，`ring(n)`/`ring_with_long_bonds`/`from_bonds` 三种构造）；振幅 `⟨s|ψ>=2^{−N/4}Σ_{C相容} f_C(−1)^{k_C}`，**偶数格点→奇数格点（A→B）取向**是规范关键（一律 i<j 会让 4 环落在 E=0 激发态，等权 A→B 叠加即 ED 基态）；精确 DFS 枚举全部 perfect matching（上限 200k、N≤16）。数字：2 格点 E=−0.750000000000（精确）、4 环 E=−2.000000000000 vs ED −2.000000000000（\|⟨RVB\|ED⟩\|²=1）、6 环 E=−2.700000000000 vs ED −2.802775637732（gap 0.1028=3.67%，\|⟨RVB\|ED⟩\|²=0.9715）；归一化 2–8 格点 vs 覆盖重叠独立算法 rel ≤1.5e-16；变分界任意 θ 下 E≥E0；MC（seed 0x5eed，16 walkers×800 sweeps）ring(6) E=−2.699219±0.002269（z=0.34）、p(010101) z=−0.11、p(110100) z=−0.50；SR 60 步把 θ 从 +0.5 推到 −10.405071、E −0.577530811545→−2.000000000000。局限：覆盖枚举指数成本（实用 N≲10–12）、仅 S^z=0 扇区与实振幅、RVB 非精确基态（6 环 3.67% gap）、仅 VMC 无投影 |
| F4-W2 | F4 | tensor-network 态 | yes | yes | no | 小格点 ED：`variational/wavefunction/tensor_network.rs`（1324 行）开边界 MPS，精确收缩 + 环境梯度 + i.i.d. `\|ψ\|²` 顺序采样；4 环 D=4 对 ED `4.44e-16`（方差 ≤1e-20），6 链 D=8 ≤1e-12、D=4 差 1.079e-3；4 环 `2\|2` 切 Schmidt rank 实测 4（谱 0.8660254, 0.2886751×3，解析 `a±b, b, b`），故 D=2 的 0.35 gap 是截断子空间而非实现错误；梯度对中心差分 1.407e-7；200k VMC 对 ansatz 能量 z=0.27/0.52、直方图对 `\|ψ\|²` 4.75e-4/1.15e-3；SR 把 D=2 4 环从 −0.169749 降到 −1.674012；局限：开边界、无 SU(2)/S^z 对称、实振幅、`from_amplitudes` 为逐次 SVD 截断 |
| F4-W3 | F4 | MC power 法 | yes | yes | no | `variational/kernel/power.rs`（1938 行）：`PowerProjector` 幂次投影 `(Lambda - H)^k` + `SpinSector` 固定磁化扇区 + Gram-Schmidt 正交化；`spectral_bound`/`safe_lambda` 给谱界与位移。锚点（`tests/variational_power.rs`，8 tests）：2 格点 E0=-0.750000000000 / E1=+0.250000000000（精确同值，|overlap|=1.1e-16）、4 环 E0=-2.000000000000 / E1=-1.000000000000（dense ED 同值，|overlap|=8.6e-17、residual 1.3e-17）、6 环 tau=0.02 walker E=-2.7996±0.0154（z=0.20，精确 -2.80278）、4 环 walker -1.99812±0.0211（z=0.09）、lambda/k 收敛表（lambda 3.5/5/13，k=5/20/100）。局限：投影用固定 `Lambda` 移位，k 大时数值上界不紧；正交化只对已收敛低态做一次 Gram-Schmidt，未做迭代重正交；walker 版仅 4/6 环验证，未做 N>8 的规模与并行；无 Carlo adapter；excitations 只在 S^z 固定扇区里找。 |
| F4-W4 | F4 | GFMC 完整化 | yes | yes | no | `GfmcKernel` 调度器入口复用已实现的 DMC 分支/种群/forward-walking 内核；精确本征态下 mixed/pure 估计量均为 E0；无独立 GFMC 核/更大体系基准 |
| F4-W5 | F4 | 激发态 | partial | partial | no | 对称投影第一激发态 |
| F4-W6 | F4 | Newton/方差优化 | partial | partial | no | 解析极小 |
| F4-W7 | F4 | reptation 完整化 | partial | partial | no | 端部 reptation 已有 |
| F4-W8 | F4 | NQS 更大体系/自动微分 | partial | partial | no | 小体系 TFIM |
| F5-W1 | F5 | 全阶 DiagMC 拓扑采样 | yes | partial | no | word-space topology sampler；g² 精确 1e-12；nested/crossed/sequential；ED g=0.1/0.3；外部点/等时插入未实现，非收敛全阶；CDet 仍缺 |
| F5-W2 | F5 | CDet（determinant expansion） | yes | yes | partial | `diagrammatic/cdet.rs`（1415 行）：单杂质 Fermi polaron 于 M 格点环，n 阶权重 `w_n=(−U)^n det M·(杂质世界线因子)`，`det M` 用 Wick 一次求和全部浴气泡/交换；确定性求和在有序单纯形上做"非降 slab 多重集 + 精确 cell 体积 h^n/Πc_j! + 质心"二阶求积；M=1 闭式锚点 `orders[n]` vs `(−U)^n f β^n/n!` <2e-8、G 四点 ≤2.5e-7；**M=4 有限浴 ED 主锚点** `Z_1/(Z_cZ_d)` 四阶 0.709193477 vs ED 0.708381491（gap 5.4e-3→8.1e-4），G 最差 7.649e-4；MC（seed 0x5eed_1234）partition 0.712120126±0.005936572（0.63σ）、LocalGreen τ=1（1.1σ）；⟨sgn⟩ 0.456200±0.005968（=0.708/1.552）；局限：单杂质、有限无相互作用浴、接触瞬时势、渐近 U 展开（max_order 8、slices≤64）、仅虚时；Carlo 适配器 `CdetPolaron`（`diagrammatic/mc.rs`，按 chunk 驱动）经 `Scheduler` 实测 M=4：`Z/Z_c=0.704820(6198)` vs ED `0.708381491`（容差 0.02 内），平均符号 0.4461 |
| F5-W3 | F5 | electron-phonon CT-INT（Holstein，积掉声子） | yes | yes | partial | `diagrammatic/ep_ctint.rs`（1177 行）：`H=-tΣ_<ij>f(c†c+h.c.)+εΣn+ω0Σb†b+gΣ(b†+b)n`，先积掉声子得推迟核 `D(τ)=g²cosh[(τ−β/2)ω0]/sinh(βω0/2)`（=Gull 2011 Eq.131 取 W=πg²δ(ω−ω0)）；展开 `Z/Z0=Σ_m (1/m!)∏∫_{0<τ<τ<β}D(τ−τ)·detM↑detM↓`，`sgn=sgn detM↑·sgn detM↓`（Assaad–Lang Eqs.143–148 的密度-密度顶点结构）。**否决了在 (b†+b)n 顶点上直接展开**：对时间排序的 X 串取玻色迹得到 Hafnian 型配对和，无法复用行列式机制。数字：g=0 时 6 sites/2 flavors 密度 1.131404255723 与能量 −1.462030825391 均到 **<1e-12**（空构型权重精确、非抽样误差）；单格点 polaron 与闭式 `Z/Z_ph=Σ_n C(2,n)e^{−β(nε−g²n²/ω0)}` 在 (g,ω0,β)=(0.1,1,4)/(0.3,1,4)/(0.3,0.5,6) 三组下 n/d/E/N_ph 全部 |z|≤0.73；Fock ED 12 态与闭式差 ≤8.6e-11、6 态截断 4e-5；两格点 2 flavors 五点量对 Fock ED |z|≤1.26；二阶微扰 d/dg²：n 4.000008 vs β/ω0=4、d 2.500008 vs 2.5、E −1.500009 vs −1.5（差分截断 8e-6）；`average_sign` 在所测 8 个参数点全为 1.000000（单格点可解析证明无符号问题）。门禁：suite 337 passed/14 ignored（149.24s）、fmt/clippy 干净。局限：无快速更新（每次提议 O(m³) 重建两矩阵）、仅弱耦合 g² 展开、flavors∈{1,2}、纯 Holstein 单 Einstein 模、无符号治愈；Carlo 适配器 `EpCtintHolstein`（`diagrammatic/mc.rs`）经 `Scheduler` 实测 g=0、6 sites、2 flavors、β=4：density `1.131404256`（闭式同值）、E=−1.462031、平均符号 1.0 |
| F5-W4 | F5 | 级数重求和接口 | no | no | no | 合成级数 |
| F6-W1 | F6 | Keldysh 实时 CT-QMC | yes | yes | partial | `steady/keldysh.rs`：闭合 Keldysh 轮廓（前/后支 + Matsubara 尾，雅可比 `+1/−1/−i`）上的弱耦合 CT-INT，`w(C)=(1/k!)∏(−iU·J)·det²`；已修关键 bug：`sweep` 固定 move 顺序把扫描边界锁在“删除后”扇区（`P1/P0` 实测偏离 6.07×/1.96×，方向相反），改为每个 move 均匀抽 {插入,删除,平移} 后回到精确值；U=0 逐点 `<1e-9`、U=0.05 `n=0.61941` vs ED `0.61880`（0.4σ）、U=0.2 `0.58599` vs `0.58203`（0.6σ）、轮廓长度不敏感（Δn=3.4e-4，G^< 逐点 ≤1.6e-3）；局限：离散浴无真正稳态、U=0.2 长时差 G^< 实部仍偏低（−0.3411 vs −0.2729）、无自能/解析续推、相位窗口 U≲0.2；Carlo 适配器 `KeldyshRealTime`（`steady/mc.rs`，solve-once）经 `Scheduler` 实测 U=0：`n=0.631519555`（精确）、相位 1.000000000、order 0，五点 `G^<` 实部/虚部均与 ED 一致，重复 sweep 位级相同 |
| F6-W2 | F6 | steady-state inchworm | yes | yes | no | `steady/inchworm_keldysh.rs`（1046 行）：闭合 Keldysh 轮廓上的杂化展开 inchworm，`ContourGrid` 轮廓网格/求积权重、`bare_propagator`/`evaluate` 受限传播子、`InchwormKeldyshConfig`（steps/rungs/oca/iteration）、`InchwormKeldysh` 分层推进 `F_inch` 不动点、`InchwormKeldyshSolution`（occupation/lesser/greater/retarded/hartree_shift/residual）；自能 `Sigma_2=-U^2 G G G` 与 ladder/OCA 交叉泡。锚点（`tests/steady_inchworm_keldysh.rs`，7 tests）：U=0 结构性精确 n=0.631519554769579（dt=0.1）与 max\|dG<\|=1.6e-15；slices 收敛 dt 0.2667->0.1333 变化 1.70%；与 `keldysh.rs` CT-INT 交叉 U=0.20/0.35/0.50 密度 z=0.43/1.25/0.13 且 G^< vs ED 9.2e-3/2.7e-2/5.4e-2（NCA 截断上限，非统计）；平均相位 0.999/0.996/0.985/0.970（NCA）、0.968（ladder）、0.971（ladder+OCA）。局限：NCA/OCA 截断（U=0.2 时 G^< 与 CT-INT 达 6.8σ，即截断误差已超统计）；无 2CA+ 图族；只在单杂质能级 + 离散浴上验证；无 Carlo adapter；确定性推移而非 MC 段采样。 |
| F6-W3 | F6 | 弱测量 | yes | yes | no | finite-μ 3-term Kraus（单键，uniform μ）；μ→0 热态、μ→∞ projective、4-site finite-μ ED；sign=1；energy 估计子已改为测量切片关联（weak SU(2)），Kraus ED 验证；无 adapter |
| F6-W4 | F6 | NNN triplet post-measurement | yes | yes | no | 4-site periodic ring β=2/4；triplet on (1,3)，probe (0,2)；`<SzSz>`/`<S·S>`/`<H>`/p=2/3 对 ED；sign=1；仅 sign-free 类；无 Carlo adapter |
| F6-W5 | F6 | 一般非对角测量/sign | yes | yes | partial | `sse_heisenberg/post_measurement.rs` 的 `BondOperator` + `GeneralPostMeasurementHeisenberg`：任意键列表、任意 4×4 实对称 S^z 守恒键算符、符号重加权 `Σsign·A/Σsign`、重叠键显式拒绝（重叠键无良定义后测量系综，已论证）。**本轮修掉缺陷 1**：`recompute()` 把右串/H 串传播进 `check` 却从不写回 `spins`，而 `diagonal_update` 与所有估计量读 `spins` ⇒ 用陈旧行插入 Diagonal 顶点、产生不闭合构型（seed 99：identity 核 59/500 快照 recompute 失败、392/500 快照两行不一致/25466 行；修后均为 0）。**现在通过的锚点**（4 环 β=2、64 slices、测键 (0,1)、5k burn-in + 200k samples/20 blocks）：identity 核 `E=−1.5757±0.0191` vs −1.5477（1.5σ）、`⟨S^z_0S^z_1⟩=−0.1340±0.0040` vs −0.1290（1.3σ）；纯对角核 `[1,.5,.5,.25]` `−0.0392±0.0076` vs −0.0479（1.1σ）；单态 −0.2500 精确；迹边际对 ED ≤0.0031（identity 0.0012 / 纯对角 0.0031 / 纯 exchange 0.0026）；逐构型权重与手算 `M(β,α)M(α,ψ)` 在 200000/200000 个构型上一致。**缺陷 2（已定位未修）**：对角+exchange 混合核的平稳分布偏——权重公式与 ED 参考均已验证，错在 class/loop 更新在长 H 弦上把 exchange 路径过采样约 3×（`up-dn→dn-up` 0.1638 vs 0.0549，swap 份额 0.3269 vs 0.1098；`(d+2e)²` 签名预测压制比 2.09 vs 实测 2.24）；β=0.02/0.2/2 的最差偏差 0.0011/0.0037/0.0673，非 family 效应（singlet 0.0987、triplet-crossed 0.0640 都错，纯对角/纯 exchange 通过）。4 条 `#[ignore]` 保留并写入新数字：单键 POVM `P([0])=0.6069` vs 0.6369（sign 0.6703）；非 SU(2) `0.0019±0.0030` vs 0.1140（38σ）；NNN 三重态 `0.1270±0.0050` vs 0.0812（9.1σ）；双键 POVM `P([0,0])=0.4883` vs 0.4879（sign 0.4280）但 `⟨S^z_0S^z_1⟩=−0.1251±0.0034` vs 单支 −0.2500。下一步：把 class 更新改成两侧显式自由度 + 完整闭合权重（仿 `NonDiagonalPostMeasurementHeisenberg`）  **追加（wave 4，纯诊断）**：缺陷 2 的根因锁定为**交换顶点数奇偶性不可达**——四个既有 move 全部保 `n_exchange` 奇偶：`diagonal_update` 只插删 Diagonal 顶点；loop move 只有两端落在不同 loop 时才把顶点翻成 exchange；class/outcome 不碰 H 串；trace-state move 除「被测对恰好相等」外都被 `recompute` 判无效。class-joint 探针（4 环 β=2、120k 样本、seed 311）：`(right,left)` 联合计数 `[[0,78231,0],[0,0,41769]]`（`right==left` 恒成立）、负号构型比例 0.00000、mean sign 1.00000。这解释了「纯对角 e=0 与纯 exchange d=0 精确、混合错」：两扇区权重不同（`d·e` vs `d·d`），缺一扇区即系统偏差。原型 `hamiltonian_type_update`（均匀选已填充顶点做 Diagonal↔Exchange、MH 用 |W_new/W_old|）确实打通扇区（负号比例 0.38005），混合锚点 0.0019(z 37.7)→0.0835±0.0037(z 8.3)，但把纯对角 0.1427 推坏到 0.1744±0.0024(z 13.1，8 seeds×60k 稳定、seed 均值 0.1725) ⇒ 单加 type-flip 不充分，swap 路径的**类权重**仍约 3× 偏大；为不留下「恶化已通过用例」的半成品已完整回退。下一步：先把 `propagation_weight` 的左右串重数与闭合权重改成两侧显式自由度的 heat-bath，再重新加 type-flip **追加（wave 5，纯诊断，零功能改动）**：奇偶机理坐实——单个 loop 翻转必然 toggle 偶数个顶点（闭合回路里每次穿过一个顶点用掉同一 row 的一对腿、vertical 步改变 row ±1，闭合要求上下步数相等 ⇒ 访问顶点数为偶）；单顶点 type-flip 只对稀串有效（identity/diagonal 的 exchange 计数直方图两奇偶皆有，NNN 三重态 mean order 8.53 时奇数 bin 恒 0，翻转后后续顶点遇平行对被 `recompute` 拒绝）；能连通处扇区权重比也错（identity 1.3σ→3.2σ、diagonal 1.1σ→5.0σ），指向 **loop move 的提案密度不对称**（loop 分解随顶点类型变化，按 |W| 的 MH 缺 loop 分解/loop 数因子）。符号约定已验证正确：去掉 `(-1)^{n_exchange}` 后全线更差（identity 4.60σ、diagonal 5.52σ、非 SU(2) 60.35σ、NNN 19.18σ）。type-flip 实验已完整回退，只留 41 行文档。下一步：① 把 loop 分解的提案密度比写进 Hastings 或改成对称的整体 loop 翻转；② 引入同时改两个顶点的 exchange 插入/删除对；③ 用 identity/diagonal 两个已绿 anchor 当护栏 **（wave 4–16 追加）**：wave 4 定位为**交换顶点数奇偶性不可达**（四个 move 全保 `n_exchange` 奇偶；class-joint 探针 `(right,left)` 计数 `[[0,78231,0],[0,0,41769]]`、sign 恒 1.0000）；原型 vertex-type flip 打通扇区（负号比例 0.38005）但纯对角锚点 0.1427→0.1744±0.0024（13.1σ，8 seeds）⇒ 回退。wave 5 证明单个 loop 翻转必 toggle 偶数个顶点（闭合回路内每行一对腿、vertical ±1），NNN 三重态奇数 bin 恒 0；能连通处 sector 权重仍错（identity 1.3σ→3.2σ、diagonal 1.1σ→5.0σ）⇒ 指向 loop 提案密度不对称；去掉 `(−1)^{n_exchange}` 全线更差（4.60/5.52/60.35/19.18σ）⇒ 符号约定正确。wave 16 定量确认：物理基 `W_phys=(−1)^{n_diag}|W|`、可达集 n_diag 全偶（直方图 [20000,0]）；旋转基 `U=∏σ^x_B` 使 H′ 全正，type-flip 把非 SU(2) 37.70σ→0.96σ，但奇扇区符号不定（identity sign 0.3222、diagonal 0.3733、singlet 0.0385）⇒ 必须实现第三类「磁化翻转」传播类（|↑↑⟩↔|↓↓⟩，旋转后的单态投影子 `(|↑↑⟩−|↓↓⟩)(⟨↑↑|−⟨↓↓|)/2`）才能兼顾；4 环 4 键 POVM 与 NNN 在物理基连通后仍 9–36σ。wave 20（task-25）按旋转基 + Flip 类重写连接层：`SseHeisenbergModel` 已在 σ^z 旋转基，再叠 R=∏σ^x_B 后混合键的 exchange 变成 flip（|↑↑⟩↔|↓↓⟩）⇒ 测量顶点通道集 {Diagonal, Flip}，flip 顶点两入腿/两出腿各自同 loop（水平连接），旧代码按 Triplet 用 Crossed 与类集不相容、loop flip 几乎全被 `recompute` 拒绝 ⇒ 链不遍历——这正是非 SU(2) 37.7σ 的根因。修后 identity z=0.00/0.66、对角 0.19、单态 0.08、非 SU(2) 0.78、双键 POVM 绿，ignore 从 4 条降到 1 条。wave 21（task-26）判定最后一条 NNN 同色键：权重公式精确（W 是 `Tr[P e^{−βH}P]` 的单项，四个 move 对称）、p/q 只按测量对朝向取 1.236/0.528，但 class 联合直方图只有 (D,D)/(S,S)、class 接受率 5e-4 ⇒ 缺的是 (ψ≠γ) attachment 乘积族而非权重；任何 connection 选择都到不了 0.0812（对角化 0.1695、全水平 0.1458、Crossed 0.1270、同色 Swap 0.2113）。wave 22（task-27）实现并检验了 O_0/O_1 折半 + 显式双端 class 采样：β=0.05 精确极限判对（`⟨Sz0Sz2⟩` 0.0817±0.0035 vs 0.0833，z=0.46；双端提案 0.0857±0.0044，z=0.55），六组已绿锚点全保，但 β=1/3 仍 7–8σ 高（β=3 `⟨Sz1Sz3⟩` 0.1298±0.0057）。class 直方图（I/D/S，β=3）`[502,435,0,463,482,0,0,0,118]` 证明精确收缩的 4 个关系类 `{α,swap α}²` 里两个混合类恒不可达：单端 class 改动被整行闭包判死、β=3 的 H 串太短无法翻转被测对子；改动已全部回退，只留 20 行测试注释。wave 23（task-28）把缺族**定量定论**：同一锚点（4 环 J=1、β=3、测键 (0,2)）按被测键拆成 `D=diag(1,½,½,1)` 与纯交换 `E` 的精确收缩为 `(D,D) Z=351.2008, ⟨Sz1Sz3⟩=+0.169544`；`(D,E)=(E,D) Z=37.9112, −0.190205`；`(E,E) Z=39.9112, −0.180673`；`total Z=466.9343, +0.081192`（=ED 0.0812）。两个混合族占 Z 的 **16.2%** 且相关为负，只保留偶扇区 `(D,D)+(E,E)` 的限制值是 **0.133809**——连采样到的 0.1458 都不是它，故任何 class 采样修补都到不了 0.0812。机理：混合族要求 H 串以**奇置换 (0 2)**（或需两个 exchange 顶点同时存活的偶置换 (0 2)(1 3)）交换被测对子，而四个 move 全保 `n_exchange` 奇偶、`Identity` 权重恒 0（post_measurement.rs:1659）、锚点 mean sign=1.0000 说明**奇扇区不存在**；β=3 平均串长 `βJN_b/2=6`，两顶点事件在 64 槽里几乎不发生。仪表化 5000 sweeps 直方图 `[0,0,0,0,4650,0,0,0,350]`（仅 (D,D)/(S,S)）、`recompute` 判死 26470 次。结论：正确修法是按类型级 doc 的「旋转基 + 否定通道」重写更新层（新采样器），不是在现有四 move 上加联合 move；wave 23 源码已回退 `d907821`，只留 46 行诊断注释，六组已绿锚点零退化。 **wave 24（task-29）新增 `RotatedPostMeasurementHeisenberg`（`sse_heisenberg/rotated_measurement.rs`，1726 行）**：`chi(s)=(−1)^{#down on B}` 规范使 `K=−χHχ+JN_b/4=Σ_b (J/2)(D_b+X_b)` 逐元非负（不是 σ^x 旋转：反平行对上 σ^x 让 H 的 off-diagonal 仍是 −J/2），测量按 `M~[out,in]=χ(out)M[out,in]χ(in)` 规范（对角不变、混合键 exchange 取负、同色键不变，不出现 flip 通道）。配置=迹态+每测量键一个 channel（Diagonal 接 φ=α、Exchange 接 φ=swap α）+outcome+有序顶点表；move 有增删/重标/翻迹自旋/channel toggle/outcome/顶点搬槽/loop（连接只由键决定，随机子集在两类间 toggle）。权重逐阶精确：β=2/3、n≤5 枚举与稠密级数逐阶 `ratio 1.000000`（相对 1e-14）。四环 J=1 64 slices：NNN (0,2) β=3 `⟨Sz1Sz3⟩=0.0633±0.0079`/`0.0556±0.0070` vs 0.0812（z=2.3/3.6，两 seed 均进 |z|<4——旧采样器是 10.7σ）；短 β=0.05 0.0827±0.0011 vs 0.0833（0.65）；对角核 0.39、单态 0.88、单键 POVM 0.6099 vs 0.6369、双键 POVM [0.4965,0.1476,0.1529,0.2030] 均在 0.03 容差内。未过：identity 核 E −1.4361±0.0325 vs −1.5477（3.4σ）与非 SU(2) 0.0973±0.0037 vs 0.1140（4.5σ），同一根因：slices=3/β=3 重放 43 个非零构型只达 29 个，缺的 14 个是奇置换族（exchange 落在相对边），需被测对与串**联合**移动（O_0/O_1 式分解）；表现为 `⟨n⟩=8.41±0.02` vs 8.5703（−1.9%）。loop move 已把 ⟨n⟩ 从 5.45 提到 8.41、NNN 从 10.7σ 修进 |z|<4。**wave 26（合并 `4b92d9f`）**：移除支改为在合格位置均匀抽样 + 精确 Hastings `E/((n−1)K)`，sweep 接受率 0.007→0.039、可达性 29→43/43、⟨n⟩ 8.61/8.62 vs 8.5703；NNN z=1.4/0.5、β=0.05 1.6、对角核 1.2、单态 2.0、identity 关联 0.1、identity 能量 3.3、非 SU(2) 3.8（sign 0.59）、单键 POVM 0.6183 vs 0.6369（容差 0.03）、双键 POVM 全过——四条原 ignore 锚点全部达标。局限：仅二分格子、无 Carlo adapter、identity 能量与非 SU(2) 仍是最弱两条。；Carlo 适配器 `RotatedMeasurement`（`sse_heisenberg/mc.rs`）已接 `FromParams`（`measured`、`bond_operator`、`slices`），发布 energy/sign/weight/slice-correlation 四个观测量；`benches/rotated_measurement_sweep.rs` 4x4 β=2 M=64 实测 1.2 s/sweep（joint pair move 枚举迹态边缘，属研究速度而非生产速度） |
| F6-W6 | F6 | 量子轨迹 / 纠缠熵 | yes | yes | partial | `steady/trajectory.rs`（918 行）：Lindblad `dρ/dt=-i[H,ρ]+Σ_k(L_kρL_k†−½{L_k†L_k,ρ})` 的解缠采样；`H_eff=H−(i/2)ΣL†L`，无跳跃分支 `e^{−iH_eff dt}`、存活概率 `s=‖e^{−iH_eff dt}ψ‖²`、跳跃分支按 `‖L_kψ‖²` 加权；两种跳跃定位 `EndOfStep`/`Midpoint`，校验 `dt·‖ΣL†L‖₂≤0.5`（谱范数 SVD，Frobenius 会高估 ~2×）。**偏差阶如实降级**：一步映射误差 `[7.889e-3,2.225e-3,5.927e-4,1.530e-4,3.889e-5]`（Midpoint，dt=0.4→0.025，阶 1.83–1.98）⇒ 局部二阶但跳跃时刻钉在中点带来 `O(dt)` 态误差、该分支概率 `O(dt)` ⇒ 每步 `O(dt²)`、**全局一阶**；实测偏置 dt=0.4/0.2/0.1 比值 4.00（阶 1.00），EndOfStep 阶 0.93 且常数大 8 倍。数字（稠密 16×16 与 64×64 Liouvillian + 独立 RK4 交叉验证）：自发辐射 t=1/2/4 的基态布居与 ⟨σz⟩ 全部 abs≤4.3e-4、z≤1.27（精确参考对 `e^{−γt}` 到 1e-12）；驱动阻尼二能级 ⟨σx/σy/σz⟩、n_e abs≤7.6e-4、z≤2.15；3 格点 2 粒子自由费米链 8 个量 abs≤7.2e-4、z≤1.74，平均 ρ 的 `‖ρ−ρ_exact‖_F/‖·‖ = 1.766e-3`；二阶关联 `⟨σz(t)σz(0)⟩` 0.2462562 vs 0.2455595（z=1.03）；熵：Bell/singlet `S_vN=ln2`（<1e-12）、乘积态 0、ρ=I/4 时 S=2ln2；纯态极限 16 seeds 全 jumps=0、S<1e-12、`max‖ψ−e^{−iHt}ψ0‖=3.22e-15`；4 格点 2 粒子二分熵三切法 E[S(ψ)]=0.4166/0.4731/0.2864 且 `S(ρ_avg)≤E[S(ψ)]`（凹性）通过。门禁：suite 339 passed/16 ignored、fmt/clippy 干净。局限：稠密 n~16、无通用费米符号机制（占据基已含 JW 符号）、**不声明稳态极限**（系综收敛到所选初态的 master equation 解，家族稳态参考仍是 Erpenbeck–Gull–Cohen 2023 的 Keldysh inchworm）、dt 全局一阶；Carlo 适配器 `LindbladTrajectory`（`steady/mc.rs`）已接 `FromParams`（三个内置模型 + typed 任意 `LindbladModel`），冻结系综实测熵 `ln 2`、norm 1、populations 0.5、jump rate 0 |
| F6-W7 | F6 | 修正 singlet post-measurement 能量估计子 bias | yes | yes | no | 已修：`energy()` 改用 trace-state `3J Σ<S^zS^z>`，不再用 `-<n>/β+JN_b/4`；精确恒等式与 SU(2) 求和规则验证；旧值保留为 `beta_derivative_energy()`（`-d ln Z/dβ`） |

**当前状态（2026-11-16，wave 2 收口）**：F6-W2 与 F4-W3 已 `yes/yes`，F3-W1 在显式 sign-limited 窗口内 `yes/partial`。主线 `3f40972`，`787 passed / 0 failed / 13 ignored`、clippy/fmt 干净。三个包的提交：`5e5b5e8`（inchworm）、`d1acfbf`（power）、`2d8b352`/`b829a1a`（FFT 采样器与相位审计）、`07340df`/`3f40972`（台账与文档）。

**当前 in-flight（不计入完成）**：无。wave 3 的两个包已合并：F2-W1 虚时 inchworm 的 NCA 级实现（`e2b4f99`，`implemented=yes/validated=partial`）、F6-W5 一般非对角测量的行同步修复（`276120b`，`implemented=yes/validated=partial`）；同批修正 `dressed_second_order` 的 Hartree 因子（`ed12c5c`）。wave 2 的五个包：F1-W3 SU(N) 定向 loop（`779aedb`）、F4-W1 RVB（`ead25d7`）、F5-W3 电子-声子 CT-INT（`dbdba2f`）、F6-W6 量子轨迹/纠缠熵（`e553108`）、F6-W5 首轮（`778d912`）。更早：F2-W2（`47383ff`）、F2-W1 截断版（`50b5215`）、F1-W2、F6-W1（`f9124ca`）、F5-W2（`5a12479`）。基线 `56c6aed`。wave 4–5 之后的新增：wave-19 模型接缝（Keldysh `from_matrices` 矩阵浴 + DMFT `LatticeModel`/`BoxLattice`，`90ff232`）、wave-17b inchworm 收尾与 `dressed_second_order` 自能符号修正（`7d756fc`）、wave-18 CDet/e-ph 自定义单体矩阵 + `capabilities::free_fermion`（`ce5e7e8`）、wave-16 奇偶扇区诊断（`5d96e9c`）、规格笔记（`2102355`）。wave 20–24：旋转基连接层（`ab3a9d3`）、task-26/27/28 的奇偶与四族定量诊断（`c483d87`/`22a5eb2`/`d907821`/`3f8b7b3`）、旋转基规范采样器 `RotatedPostMeasurementHeisenberg`（`bae14d8`，1726 行，八条锚点中六条过、NNN 进 |z|<4）。当前主线门禁：`cargo test -p qmc-rs --all-features` → **758 passed / 0 failed / 13 ignored（EXIT=0）**、clippy `-D warnings` EXIT=0、fmt 干净（`/tmp/gateE.*`，suite 329.4s）。wave-B（Phase B wave 1，2026-11-15）：杂化核镜像修正（`9479210`，CT-HYB/多轨道密度对 ED 由 z=−18.5 塌到 |z|≤1）、F4-W2 MPS 试探态（`e6d09c7`，`tensor_network.rs` 1324 行，4 环 D=4 对 ED 4.44e-16、梯度 1.407e-7、SR −1.674012、Schmidt rank 4 解析）、F2-W4 多轨道 CT-HYB（`864c49b`）、F1-W6 逐边耦合长程 worm（`12ab5d5`，`heisenberg.rs` 1189 行、9 条 ED 锚点、阻力挫表显式拒绝）；wave-A（Carlo 适配器，2026-11-15）：9 个新 solver 各自加了薄 `MonteCarlo + FromParams` 适配层——`WormHeisenberg`/`SuNLoop`/`RotatedMeasurement`（`cc7914d`）、`InchwormSiam`/`DmftBethe`（`264831e`）、`CdetPolaron`/`EpCtintHolstein`（`18b6795`）、`KeldyshRealTime`/`LindbladTrajectory`（分支 `wt/w30-steady`）；prelude 增 9 个出口、`tests/adapters_{lattice,impurity,diagrammatic,steady}.rs` 四个独立 target、5 个 criterion bench（`673be20`）、release-only 规模冒烟 `tests/scale_smoke.rs`；门禁 **726 passed / 0 failed / 13 ignored（EXIT=0，suite 241.05s）**、clippy/fmt EXIT=0。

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
