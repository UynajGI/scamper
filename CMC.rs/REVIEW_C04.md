# C04｜二维长程关联占据渗流的边缘标度

## 先行判定

二维普通渗流取 ν_SR=4/3，因而 a=3/2 正好使 aν_SR=2。按扩展 Harris 判据，尺度 L 内占比涨落的典型量级 L^(−a/2) 与短程临界窗 L^(−1/ν_SR) 都为 L^(−3/4)。这里估计的是大体系内的子块，不能直接套到强制固定占比的整张格子。等幂只说明一阶幂计数无法区分，既不能推出对数的指数，也不能推出 R16 的 ω=0.5。建议保持该项为诊断。

`VALIDATION.md:128` 记录的静态复核固定 ν=4/3，L=32、64、128、256，每尺寸 128 个实现，57 个概率点，200 次 bootstrap。全尺寸及去掉 32 后的 p_c 分别为 0.5378031 ± 0.0073484 和 0.5459056 ± 0.0112194，位移 0.0081025。它检验了截断敏感性，没有测定 ν 或修正指数。`:66` 的小尺寸 bootstrap 修复是另一项误差核验。

## 直接证据与可复核定位

下列行号取仓库 `docs/ref/md/` 下归档文本，按文件名前缀定位。文件名和转换器页眉存在误标，作者、标题以正文首页为准。

3. **正文** J. Zierenberg 等，*Percolation thresholds and fractal dimensions for square and cubic lattices with long-range correlated defects*，arXiv:1708.02296（2017），[10.1103/PhysRevE.96.062125](https://doi.org/10.1103/PhysRevE.96.062125)（2017，Sciverse doc_id `e7577aee47c53321cae890209e278c68847d6c678cc4e3800d162917e43955f1`，与预印本号匹配，归档页眉卷号有误）。`Pruessner_2018_correlated_thresholds.md:8–11` 列出六位作者，未列 Pruessner。预印本与期刊只计一次。

- §III，式 (14)、图 3，行 443–532。统一高斯尾概率映射保留样本间占比波动。逐张排序固定数量会压低宏观尺度相关，强相关、小系统尤甚。作者预期影响随尺寸增大减弱。图 3 不能直接定量给出 a=1.5 的峰位偏差。
- §IV，行 558–574，水平绕接首次发生时取每张场的最大连续阈值 θ_c，再按式 (15) 求 ⟨p(θ_c)⟩。这与把平均阈值代回尾概率、取某个分位数或取易感率峰都不同。
- §IV A，表 I，行 590–621。L≥64，a=1.5 固定 ν=4/3，欧氏 p_c=0.54299(1)、χ²/dof=3.5，曼哈顿 0.519991(8)、4.0。行 657–672 明说交界附近可能有额外修正，原句末尾为 “possibly of logarithmic nature”。**已有发表的对数猜测，未在此给出对数形式、指数或 ω=1/2。** 换度量就改变阈值，不能跨模型转用数值。

4. **正文** K. J. Schrenk 等，*Percolation with long-range correlated disorder*，[10.1103/PhysRevE.88.052102](https://doi.org/10.1103/PhysRevE.88.052102)。`Schrenk_2013*` 行 142–163、180–207，式 (1)–(2) 及注 33。a=−2H，目标对应 H=−3/4。作者将等号归入指数不变侧，交代了 ν_H=−1/H 的猜想性质。三角格及直接谱构造限制阈值可比性。
5. **正文** M. E. J. Newman & R. M. Ziff，*Efficient Monte Carlo Algorithm and High-Precision Results for Percolation*，[10.1103/PhysRevLett.85.4104](https://doi.org/10.1103/PhysRevLett.85.4104)。`NewmanZiff_2000*` 行 56–67、220–246，式 (1)。独立点的固定数结果用二项权重混合；关联场一般不满足该分布，不能直接复用权重。

## 基础文献（第 3 条引文 [16–17]，均未取独立全文）

第 1 条另核 Sciverse 摘要片段，doc_id `5d0ed8353ff77de50535b296469dcfdfe865a75e352ce0ad96321ede0aed71a4`。

1. A. Weinrib, *Long-range correlated percolation*, DOI [10.1103/PhysRevB.29.387](https://doi.org/10.1103/PhysRevB.29.387)，Phys. Rev. B **29**, 387 (1984)。问题定位为占据相关性下的稳定性判据。将相关侧 ν=2/a 外推到等号仍只得到 4/3，不能据此外推次领项。
2. A. Weinrib & B. I. Halperin, *Critical phenomena in systems with long-range-correlated quenched disorder*, DOI [10.1103/PhysRevB.27.413](https://doi.org/10.1103/PhysRevB.27.413)，Phys. Rev. B **27**, 413 (1983)。一般冻结无序的 RG 背景，应用到 q=1 时需另核固定点和可观测量。

## 补充文献表

6–9 为 Sciverse 摘要或摘要片段，均未取全文。10–15 仅核第 3 条参考文献元数据，方括号为其文末编号，DOI 按卷页给出，未逐条解析。后者用于追溯方法，不承担边缘指数论证。

|编号|题名与 DOI|定位与适用范围|
|---|---|---|
|6|Marinov, Long Range Correlated Percolation, 10.48550/arXiv.cond-mat/0611533|摘要开头，未返回 doc_id，paper:10001869997117。围绕 d=6、a=4 双展开，二维等号远离展开点。|
|7|Ziff, Correction-to-scaling exponent for two-dimensional percolation, 10.1103/PhysRevE.83.020107|摘要首句，doc_id 611cf2a12960b4a1d33ad2a3cf9cf45301ed702ee5a97fd6e79bee7a2e950922。普通渗流环域推论 ω=DΩ≤3/2，不能用来指定本题的 1/2。|
|8|Chatelain, Hyperscaling violation in the 2D 8-state Potts model with long-range correlated disorder, 10.1209/0295-5075/102/66007|摘要首段，doc_id 30118a0f4da1ee17afd2cfb6d826f685be4e422f1af7e1251a1b0b84cbfa470a。q=8 的无序软化。|
|9|Chatelain, Griffiths phase and critical behavior of the two-dimensional Potts models with long-range correlated disorder, 10.1103/PhysRevE.89.032105|摘要首句，doc_id 07569e7d71978ca8c5763f921653020144534ae5a8b3218ad24e0fb6addff640。q=2,4,8,16，未含 1。|
|10|Harris, Effect of random defects on the critical behaviour of Ising models, 10.1088/0022-3719/7/9/009|[18] 短程判据源头|
|11|Prudnikov 等, Field-theory approach to critical behavior of systems with long-range-correlated defects, 10.1103/PhysRevB.62.8777|[20] 关联缺陷场论|
|12|Prakash 等, Structural and dynamical properties of long-range correlated percolation, 10.1103/PhysRevA.46.R1724|[22] 关联渗流结构|
|13|Makse 等, Modeling urban growth patterns with correlated percolation, 10.1103/PhysRevE.58.7054|[23] 应用模型|
|14|Makse 等, Method for generating long-range correlations for large systems, 10.1103/PhysRevE.53.5445|[28] 滤波生成方法|
|15|Ballesteros & Parisi, Site-diluted three-dimensional Ising model with long-range correlated disorder, 10.1103/PhysRevB.60.12912|[29] 三维稀释 Ising 对照|

## 近期 Potts 研究和边界

16. **摘要片段，未取全文** Chippari 等，*Long-range quenched bond disorder in the bidimensional Potts model*，DOI 10.1088/1742-5468/acc72a，Sciverse doc_id 649d84b06274161c756c480fb26498045d2958e4aff80bcb7ecb6aa993f6864e。摘要前三句明确有 q=1,2,3 的热与序参量指数，采用辅助自旋产生幂律相关的双峰键无序。q=1 是最近的对照，但该摘要未确认 a=1.5 处的修正律。局域键强度之间有远程相关与直接连接远距离节点是两类模型。即使同属渗流，也不能移植高斯点占据的阈值和修正振幅。
17. **摘要片段，未取全文** *Two-dimensional Ising and Potts model with long-range bond disorder: A renormalization group approach*，DOI 10.21468/SciPostPhys.15.4.135，doc_id d0de7288bd65c0247e55e87f477abfab8158b2010fa464acaf31721122735c40。摘要首句限定 q≥2。直接代 q=1 缺乏这里所需的论证。
18. **摘要，未取全文** *Magnetic exponent for the long-range bond-disordered Potts model*，DOI 10.1103/PhysRevE.110.064154，期刊记录未返回 doc_id，同作预印本 arXiv:2407.13456 的 doc_id 为 2085642f940db2feccae3b1701a95e6406be66b750b526be3cab8ee815ce8754。摘要中段讨论自旋标度维数的微扰修正，不能等同于伪临界点的有限尺寸修正幂。
19. **摘要片段，未取全文** *Phase Diagram and Critical Behaviour of the Two-Dimensional Potts Model with Long-Range Quenched Disorder*，10.48550/arXiv.2608.29710，未返回 doc_id。摘要首两句为 q=3,8 和 FK 簇绕接，作方法对照。

## 代码、零模与拟合

- `src/percolation/correlated.rs:47–68,76–82` 使用周期最小像和 C(r)=(1+r²)^(−a/2)，负谱截零后按总体方差归一。k=0 属自共轭模，按实高斯抽样。负谱截零并未删除直流分量。全体物理边激活，点按固定高斯分位阈值占据。按场值排序加速扫描并不必然固定占比，关键是横坐标用高斯尾概率还是样本秩。
- 由该变换约定推得场均值 X₀/N 的方差为 S₀/(Nv)，其中 v 是截断后平均谱。二维 S₀ 量级 L^(2−a)，v 为常数量级时均值标准差约 L^(−3/4)。这一随机平移与临界窗同阶。保持其余谱不变删除零模会从场协方差各项减去同一常量 S₀/(Nv)，再标准化还会改变振幅。排序对整体平移不敏感，固定阈值敏感。去均值仍不保证过阈点数固定。这是代码推导，未测量数值偏差。
- `PERCOLATION.md:116` 的 C2 峰位取 N Var(S_max/N)，与第 3 条的平均绕接阈值不同。`VALIDATION.md:532–542,588–598` 中联合宽度和九分位的修正幂支持区间均触及扫描边界。R16 同文件 “Percolation predictions” 及 `examples/perc_prediction.py` 采用 pᵢ(L)=p_c+AᵢL^(−1/ν)+BᵢL^(−1/ν−0.5)。2000 次重抽下双向损失 47.503→10.568、76.798→20.818。加入已看过的 2048、4096 两尺寸时 Δχ² 从 15.315 降至 2.378，但两个下截断的 ν 支持仍达到 6。预测改善不能确立唯一修正机制。
- 若边缘耦合满足 dg/d ln L=−b g² 且 b,g>0，可有 g≈1/(b ln L)。这是说明为何应区分逆对数、乘性对数和幂修正的条件推演，未确定该模型的 b 或热场耦合。现有证据支持保留诊断，不能宣称已经排除对数或证明 ω=0.5。

## 检索范围

本地原文关键词 `Harris|logarithmic|wrapping|canonical|0.542`，并追查第 3 条引文。Sciverse 检索式为 “Long-range correlated percolation two dimensions q=1”、“correction to scaling exponent two dimensional percolation”、“Long-range correlated disorder in the 2D Potts model”，以及 2022 年起 “Two-dimensional Potts model with long-range correlated disorder”、“long-range disorder correlated percolation”。合并预印本与正式版。排除以长距离连边概率或非局域相互作用替代局域占据相关的结果。检索范围以以上可复核材料为限。

## 与第十七轮数据的对照

在相同高斯阈值与网格下，a=1.25、1.50、1.75 的 L≥32 联合 χ²/dof 分别为 8.845、3.604、3.255。小尺寸偏差横跨边界。两批 a=1.5 数据的事后诊断采用附加项 BᵢL^(−1/ν)/ln L，仅检验一种可能的函数形式。两方向预测损失为 10.266 和 20.513，接近固定幂修正的 10.568 和 20.818。L≥128 的 ν 区间仍触及 6。论文第 3 条与项目在绕接、边界和阈值统计上有差别，后续对照需保持场样本配对，分别测量这些定义的影响。详见 [第十七轮复算](VALIDATION.md#round-17-literature-checks-and-independent-controls)。
