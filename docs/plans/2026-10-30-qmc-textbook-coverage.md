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
| 5.2.6 | Worm | F1 | directed loop（无独立 worm 测量） | partial | ED/Green 函数 | P1 |
| 5.3.1 | 玻色子 | F1 | canonical Bose–Hubbard 精确核；连续时间 pair 更新只覆盖 pair-decomposable 配置，N≥2 需 worm，暂撤回 | partial | 2/4 格点 ED | P1 |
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
