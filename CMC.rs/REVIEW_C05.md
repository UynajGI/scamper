# C05 双盒 Gibbs 的盒身份、尺寸误差与 LJTS 共存参考

## R24 单盒结构对照

[本项目实测](VALIDATION.md#round-24-staged-insertion-and-host-structure)在体积 146.71875、宿主数 140 的窗口发现，即使两条链都超过 32 次阶段往返，粒子构型仍有差异。按相同耦合阶段匹配，校正偏置组两批的最大归一化结构因子相差 0.3605，加入局部更新后相差 0.3013。宿主数 100 的对照组均小于 0.003。每帧只统计宿主，十二条复演链与原始输出逐字节一致。该结果来自固定体积的单盒插入实验，R16 连续体积双盒的液相偏差仍待解释。

## 对 R16 的判断

**冻结的液相尺寸预测在 N=189 未通过复核。仅数反转不能检验这个预测，也不能定位偏差。** 同势原文能核到独立的体相共存参考和 Gibbs 相图。此次未核到直接量化三维 LJTS、2.5σ、近饱和小液盒中密度随尺寸非单调误差的原文。最接近的周期边界证据 [5] 实测的是压缩单相液体，文中对共存密度的叙述引用其参考文献 41，该引文未独立核得，不把它计作原文证据。不能据此给 N=189 指定修正量、误差符号或振荡周期。

`VALIDATION.md` 第 650–667、702–712 行。R15 在 189、243 的液相均值分别为 0.657128(167)、0.656308(127)。六尺寸液相线性 1/N 拟合 χ²=39.115，4 自由度，删去 152、637 分别移动 2.628、2.237 SE。保留原 p≥0.05、移动≤2 SE 和原混合要求。R16 固定 T*=0.91、总 N=189，两组各 16 条链，交叉两种初始方向和密度。下表 p 包含冻结预测 0.656042 ± 0.000117 的不确定度。

|试插数|液相均值 ± 链间 SE|减预测|液相双侧 p|局部反转|
|---|---|---|---|---|
|4|0.657061 ± 0.000126|+0.001019|2.94×10⁻⁹|0|
|1|0.656983 ± 0.000280|+0.000941|0.00191|0|

两均值相距 0.253 合并 SE，共享同一预测，不能把两个 p 当独立证据相乘。四试插气相 p=0.0303 也保留。`examples/gibbs_confirmation.py` 复建训练拟合，`examples/gibbs_intermediate.py` 对应 R15。`examples/gibbs_lj.rs:94,187–189` 两组都调 `src/particle/gibbs.rs` 的 `attempt_biased_transfer` 和 `attempt_volume_exchange`，仅候选数改变。由此削弱了多候选特有错误的解释，共用路径仍需核查。`src/particle/potential.rs:220` 在截断内减 u(rc)，`src/particle/cell.rs` 管周期位移。比较时须排除未平移截断、力平移和全尾修正。立方最小像要求 L≥5σ，即每盒 V≥125σ³。满足几何限制仍可有周期像导致的结构偏差。

## 参考与可辨识性

[15] 原表 1 的 T*=0.91 行给出 p*=0.0336(3)、ρ液*=0.6556(3)、ρ气*=0.0483(8)。均匀体相 Grand Equilibrium，液相 1372 个分子，误差来自分块和传播。该行与 R16 的有限双盒排序均值及四尺寸预测是三个不同量，不能互换。[7] 式 3、图 2 的同势 Tc*=1.085±0.005，0.91 约为 0.84 Tc。临界区双峰重叠研究无法提供这里的自发反转率。低温高密度插入困难和整个盒换相是不同问题。

令 D=ρ₀−ρ₁，F=max(ρ₀,ρ₁)。相同哈密顿量和对称体积域下，交换两盒保测度，D 变号而 F 不变。所以平衡时 E(F|D>0)=E(F|D<0)，平局另计。若链恰好采到一侧正确条件分布且平局可忽略，零反转也能给出正确排序均值。反过来，每步随机重标可产生大量变号而 F 完全不变。`gibbs.rs::randomized_boxes` 只改变观察顺序。R11 的 304074 次冷槽变号都伴随 walker 更替，不能记为同 walker 连续冷步反转。集体交换、升温返回与普通局部链分别报告。对称性既不证明扇区内已平衡，也不豁免原有局部混合门槛。

## 单盒配分函数独立检验

[第十八轮](VALIDATION.md#round-18-paired-thresholds-and-equilibrium-checks)完成 N=8 的双盒分布重建及 N=189 的跨体积抽查。N=8 的 7,168 个窗口全部双向连通，32 点网格下两项排序密度与直接采样分别相差 +0.77 和 −0.21 个合并标准误。高密度盒边长从 8 点到 16 点变化 3.02 个标准误，从 16 点到 32 点变化 0.75 个标准误。N=189 的 256 个抽查窗口中，11 个缺少双向穿越，无法据此拼接完整分布。下列方案中 N=189 的完整重建及相邻尺寸检验仍待完成。

[第二十二轮](VALIDATION.md#round-22-input-checks-and-volume-quadrature)用 R16 的 32 条连续体积轨迹检查了 R19 尚未通过的 6 个窗口。共 6,291,456 帧，落在目标体积单元且粒子数达到相应下限的帧数为零，截断概率仍需独立误差界。R18 的 8 条短历史逐帧条件积分给出 16、32、64 点中点求积的液相密度偏移 +0.002212、+0.000241、−0.00000785，分别为 +2.66、+1.17、−0.19 个标准误。后续单盒重建应保留网格加密对照。原 R16 连续体积数据的液相偏差仍待解释。

用单盒巨正则粒子数直方图重建**同一有限双盒**目标，避免直接拿无限体相值判 N=189。依据 [1,6,13] 的分布思路，以下变体积积分是本报告推导。

1. 固定 T*=0.91、V=N/0.2、N=189，另以 152、243 作邻点。对 v∈[125,V−125] 取对称求积点，独立实现立方周期距离和 LJTS 能量，用分窗巨正则 MC 得同一活度 z 下 P_v(n)，n=0…N。窗口重叠拼接，保留空盒概率，必要时在对数域计算。
2. 单盒正则配分函数含 n!，故 Q_v(n)=P_v(n)/[P_v(0) zⁿ]。每个 (v,n) 权重为求积权重乘 Q_v(n)Q_{V−v}(N−n)。总活度因子消去，**不可省去随体积变化的两个空盒归一化因子**。若改用 log[v/(V−v)] 网格，再乘 v(V−v)/V。先用理想气体 Q_v(n)∝vⁿ/n! 对照 `tests/physics/gibbs.rs` 的条件二项积分。
3. 对 max(n/v,(N−n)/(V−v))、min 和液盒边长分布归一求和。整批独立窗口重复重建，网格加密检查积分漂移，保留跨尺寸协方差。分别报告与 R16 两组及冻结预测的差和联合不确定度。若独立结果也重现局部高点，支持有限系综效应，尚不能单独归因于周期像。若只在原链出现，优先审查体积接受、边界和扇区内慢模。空盒权重或窗口拼接不稳定则结果不确定。该检验不改发布标准。

## 检索与证据表

2026-12-27 定向检索。Sciverse `search` 每式 10 条，部分 `agentic` 扩至 20，`search_metadata` 补查主题及 DOI，`read_content` 核正文。网页补检未纳入。代表性实际检索式如下。

- `Gibbs ensemble identity switch boxes finite size`、`Gibbs ensemble boxes switch identities at low temperatures density distributions interchange phases`
- `oscillatory system size dependence periodic boundary conditions Lennard Jones liquid thermodynamic properties small systems`、`systematic errors simulation near the vapor liquid coexistence line LJTS fluid system size pressure`
- `finite size effects truncated shifted Lennard Jones vapor liquid coexistence`、`truncated and shifted Lennard Jones fluid vapour liquid equilibrium 2.5`、`finite size effects Lennard Jones truncated shifted fluid`

按 DOI 小写去重，预印本与期刊合并，排除无关输运、固液和同名异题。纳入 18 篇，正文段落 5，摘要 13，其中 [13] 正文请求 403。无仅凭题名纳入项。正文标记只指列出的段落，摘要项未用正文推断。未取得的 [5] 所引 41 另列为缺口。不同论文不保证底层数据独立。末列为 Sciverse doc_id，偏移为提取文本近似字符位置。

|号及级别|标题与 DOI|定位、用途和边界|doc_id|
|---|---|---|---|
|1 摘要|Finite-size critical behavior in the Gibbs ensemble · 10.1103/physreve.55.2315|摘要首两句，Gibbs 与巨正则密度分布关系，临界标度|`4a1b5643e2521730ee3227fe93b7172941594e4b0c9818d8231cc208d155cbd0`|
|2 摘要|Finite-size effects and approach to criticality in Gibbs ensemble simulations · 10.1080/00268979300102701|摘要开头，二维和三维对称方阱混合物流液分相，临界温度偏高|`03250e564c91e42705449cd9e5cda65ea4554c99848811ed4c21cfb136046332`|
|3 摘要|Finite size effects for the simulation of phase coexistence in the Gibbs ensemble near the critical point · 10.1063/1.462557|摘要前半，二维格气固定体积受限 Gibbs，峰位不同于排序均值|`8c31b3ec63716dd2d5bf0b9802383bb2053a706068113fae34d3d0eda0d60229`|
|4 正文|Computer simulations of vapor–liquid phase equilibria of n-alkanes · 10.1063/1.469563|约 9815、18965，双盒总量约束、链分子构型偏置交换，不给单原子换盒率|`c24e82642a5d81a3f49a81393919ad7def1b1421c3eaf821c4347f0089b92b22`|
|5 正文|Influence of the Periodic Boundary Conditions on the Fluid Structure and on the Thermodynamic Properties Computed from the Molecular Simulations · 10.2516/ogst/2012037|引言约 9485–11800、结论，尺寸振荡综述，建议比较轴、面对角和体对角的方向 RDF|`0f88cd46c44ac719b296a25ddd09e58db4b4f40d15e059eba15412131ae919f5`|
|6 摘要|Critical-point and coexistence-curve properties of the Lennard-Jones fluid: A finite-size scaling study · 10.1103/physreve.52.602|摘要前三句，巨正则密度能量联合分布和重加权，未据摘要认定同势|`dd653bf7fd2db99b666b399f974ee446204d91291c23a5ebf109627da2ca81f3`|
|7 正文|Phase diagrams of Lennard-Jones fluids · 10.1063/1.462271|式 2、3 和图 2，区分截断与截断平移，同势 Gibbs|`d26695068d409a9af45194fb1ace8d4fc74c6ee90e45f5bda41c6e132c1a0d3e`|
|8 摘要|Equation of state for the Lennard-Jones truncated and shifted fluid with a cut-off radius of 2.5 σ based on perturbation theory and its applications to interfacial thermodynamics · 10.1080/00268976.2018.1447153|摘要前三句，同势 PeTS 硬球参考微扰 EOS，适合体相交叉检查|`94c5ca63749499da1c679e65e9b9e0fea05acab299215ae21dc8b972c3a5287f`|
|9 摘要|Vapor−Liquid Interface of the Lennard-Jones Truncated and Shifted Fluid: Comparison of Molecular Simulation, Density Gradient Theory, and Density Functional Theory · 10.1021/acs.jpcc.8b06332|摘要开头，同势界面 MD、DGT、DFT，界面分层不等于尺寸振荡|`87f0e0b1a54aac52706d82e1d39d810ef0f2906350af3f29a0149194f744efbb`|
|10 摘要|Dispersion truncation affects the phase behavior of bulk and confined fluids: Coexistence, adsorption, and criticality · 10.1063/1.5085431|摘要前三句，体相与限域色散截断的影响，不能直接套长程校正|`a6ea494c3ea255901f937cc9f94eae005f4d614d02ab7a08e0ae3f19e25dc71b`|
|11 摘要|Generalization of the Wang-Landau method for off-lattice simulations · 10.1103/physreve.66.056703|摘要前半，连续空间态密度方法，提供独立采样路线|`8b4817ed506f4b5d5652c3889c76fa61f9bd42594f588bfa060a7a83f0445390`|
|12 摘要|Equation of State for the Lennard-Jones Truncated and Shifted Model Fluid · 10.1007/s10765-014-1764-4|摘要前两句，2.5σ、706 状态点，Helmholtz EOS，不能替代有限盒数据|`0d2bfb6e0fbcce0635a3c158f4726f0efbdeaf53c86843e85d35c48d1351fc1a`|
|13 摘要|Histogram reweighting and finite-size scaling study of the Lennard–Jones fluids · 10.1016/s0378-3812(01)00534-9|摘要前三句，多种截断处理和低于临界的多直方图法，未核具体半径表|`5d576739a08a7e6300c1a94c1f530b470cab7e5770a363efa21690110bb35401`|
|14 摘要|Molecular simulation of phase coexistence: Finite-size effects and determination of critical parameters for two- and three-dimensional Lennard-Jones fluids · 10.1007/bf01458815|摘要开头，控制线尺度的近临界 Gibbs，不能直接移植误差|`213101e5f53135b55e5a2ba257ec77f38c58889de965c0b7ffdeda2ac6abcae8`|
|15 正文|Comprehensive study of the vapour–liquid coexistence of the truncated and shifted Lennard–Jones fluid including planar and spherical interface properties · 10.1080/00268970600556774|Grand Equilibrium 方法段、表 1 第 0.91 行，采用无界面数据|`37c841d7413734cfac461553ab0ba5350169008470daf74737b7f9f6809803d6`|
|16 摘要|Direct determination of phase coexistence properties of fluids by Monte Carlo simulation in a new ensemble · 10.1080/00268978700101491|摘要开头，两区域及三类操作的原始方法|`d68259c2c0d851caabe24db4d0512c544c95ceb9188ae5916d1fa1ec83a75829`|
|17 正文|Nematic–isotropic transition in polydisperse systems of infinitely thin hard platelets · 10.1063/1.478558|图 1 前约 10865，弱转变时盒换身份，合并密度直方图。硬片体系仅作标签例证|`7b74dfb60fb2ae7f6960efbdef75640fe319c1cf1f3433a40a241853dd21aaa4`|
|18 摘要|Effects of periodic boundary conditions on equilibrium properties of computer simulated fluids. II. Application to simple liquids · 10.1063/1.441277|摘要前两句，液氩近三相点密度的二体相关各向异性，非本势定量参考|`0dcfc20940607b31c3a2e6ef3dcc00f99f1c8699a07e525266cf5ba296dc909d`|
