# C07 三维 ±J Edwards–Anderson 模型的交点与数据适用性

## 已核实的仓库结论

**保留严格验收失败。** `VALIDATION.md` 第 640、692、719 行分别记录了轮次 11 重放、后续分析和队列比较。轮次 11 在两个窗口中分别只有 437、447 次联合唯一交点（各 2,000 次，要求各至少 1,900 次）。L=8 减 10 的两项差值在八个温度点全为正。β=1.2 时 Binder 差 0.005926 ± 0.008132，ξ/L 差 0.004188 ± 0.022843。端点误差容许反号，观测曲线本身没有反号。不能据此排除热力学极限的相变。

第 692 行的分析给出 L=6、8 的 Binder 与 ξ/L 交点 β 分别为 0.764202、0.787381，L=8、10 仍均无交点。第 719 行的 p=0.06039 检验两批无序样本是否相容，不能代替交点或热化检验。

第 640 行对每尺寸 128 个匹配无序样本估计，热噪声占两项差值总方差的 0.588% 和 0.537%。固定均值时，完全去掉这部分噪声，标准误降幅均小于 0.30%。两轮预热不同，差分也看不到共同偏差。轮次 11 仍有一名 walker 未完成往返。重复热种子不能增加独立无序数。

## 倍尺寸历史核查

逐行读取 `target/cmc-1226-r*/**/ea-[345]-*.jsonl`，只计 `kind=sample`，按轮次和尺寸分别去重 `disorder_seed`。`target` 为符号链接。表中三个运行参数依次为预热、块数、块长。

|配对|小尺寸来源|记录数 / 不同无序种子|β 点数及运行参数|可比性|
|---|---|---|---|---|
|3–6|r3，218–225|16 / 8|13，512、32、128|仅能量与 q²|
|4–8|r3，218–225|16 / 8|13，512、32、128|同上|
|5–10|r4，70500–70515|32 / 16|25，4096、32、512|同上|
|5–10|r17，1750000–1750127|128 / 128|25，8192、32、512|有 q²、q⁴、S(kmin)，可配 r11 的 512 个 L=10 样本|

前三行温度记录没有重叠直方图，不能从 q² 均值恢复 q⁴，也不能从零动量量恢复空间低模。`examples/spin_glass_audit.py` 的 `parse_rows` 要求完整字段。不能把重放副本算作新样本，也不能把缺失矩补零。

`examples/spin_glass_quotient.py` 的 `load` 和 `target/cmc-1226-r17/ea-quotient.json` 已提供真实的 5–10 辅助比较。两个窗口 β∈[0.7,1.2]、[0.5,1.2] 的结果一致。Binder 点根 1.114241，唯一根 1337/2000，无根 663 次。ξ/L 点根 0.969333，唯一根 1949/2000，无根 51 次。两者同时唯一仅 1337 次。**该例有 Binder 点根，不能引用为小尺寸点估计无根的例证。** 它展示了即使尺寸比为 2，两种量的交点稳定性也可明显不同。

轮次 11 原比较的尺寸比分别为 4/3 和 5/4。`VALIDATION.md` 第 440–450 行中，6–8 的点根为 0.772046、0.803498，8–10 的 Binder 唯一根仅 459、459 次，ξ/L 为 805、807 次。第 692 行采用每尺寸 128 个匹配无序加 512 个独立无序分层合并，配对均值对应联合 297、305 次，不能与轮次 11 混报。

## 文献与适用范围

复核检索式（供复现，原始请求日志未完整恢复）为 `"three-dimensional" AND "Ising spin glass" AND (Binder OR crossing OR quotient)`、`"Edwards-Anderson" AND (bimodal OR ±J) AND "periodic boundary"`、`"parallel tempering" AND (thermalization OR "slow modes" OR Janus)`。补检使用 `Binder ratio crossings three dimensional Ising spin glass bimodal corrections scaling small sizes`、`Janus thermalization parallel tempering three-dimensional Ising spin glasses equilibrium low-temperature` 和 `parallel tempering thermalization temperature chaos slow modes spin glasses three dimensions`，按 DOI 去重并回查对应段落。共 17 条记录。前两条沿用 VALIDATION.md 第 726–727 行核验层级。正文、摘要和仅取得题录的记录分别标注。

|题名及 DOI|Sciverse doc_id|证据定位|
|---|---|---|
|Ballesteros 等，Critical behavior of the three-dimensional Ising spin glass [10.1103/PhysRevB.62.14237](https://doi.org/10.1103/PhysRevB.62.14237)|5440c1d562c695fc1545e3efbd4340394ecdd34bb3ae4f7ce2cb38bf7e0a448b|仓库引正文式 17–19，ξ/L 商法和标度修正，螺旋边界|
|Baity-Jesi 等，Critical parameters of the three-dimensional Ising spin glass [10.1103/PhysRevB.88.224416](https://doi.org/10.1103/PhysRevB.88.224416)|d4b5cb01a5f6fdae0caccd676155c253cc308670b6f0f67abad58b51a7895ad7|仓库引摘要，最大 L=40，含主导修正，Tc=1.1019(29)|
|Universal Finite-Size Scaling Functions in the 3D Ising Spin Glass [10.1103/physrevlett.82.5128](https://doi.org/10.1103/physrevlett.82.5128)|62ffac7fac91a4687cfefd94f22e190b91ae5a4fe35051690758f3b15a9b68e2|元数据|
|universality in three-dimensional ising spin glasses: a monte carlo study [10.1103/physrevb.73.224432](https://doi.org/10.1103/physrevb.73.224432)|f9669c3c039c122337573bc682195a17b7b194c1b9d1c7b3b4f6722670774e71|正文表 III、第 IV 节、图 7–10 讨论及式 23，详见下节|
|Efficient Cluster Algorithm for Spin Glasses in Any Space Dimension [10.1103/physrevlett.115.077201](https://doi.org/10.1103/physrevlett.115.077201)|dd16c29bde2d121117e7829ce4f57e2eabe9e254e220ae09e014d8d304941716|元数据|
|spin glasses, the quantum annealing, colloidal glasses and crystals: exploring complex free-energy landscapes [10.48550/arxiv.1309.2269](https://doi.org/10.48550/arxiv.1309.2269)|c18a75de419d22e5287d2ba972284557c4f80aca4d89e6209d667c2ef5308ff1|元数据|
|Cluster approximation for Ising spin glasses [10.1051/jp4:1998609](https://doi.org/10.1051/jp4:1998609)|bc9e82a47d512994de748c507556670b2f0f56a172df4e5646f885d4329e698b|元数据|
|Dynamic variational study of chaos: spin glasses in three dimensions [10.1088/1742-5468/aaa387](https://doi.org/10.1088/1742-5468/aaa387)|730c4ee16e9050b24cccbacc95cfc325623e831a1cf03820a180365ac57a967e|摘要首两句，以变分法估计平行回火的积分相关时间和指数相关时间下界|
|Ordering temperature and critical exponents of the binomial Ising spin glass in dimension 3 [10.1103/PhysRevB.65.184409](https://doi.org/10.1103/PhysRevB.65.184409)|24bba393fa869d803b91080f03df97651a7c3d9afa604ebc53d21fd0258a6ca4|正文图 1、2 讨论，Binder 交点温度可随尺寸非单调变化|
|The Bimodal Ising Spin Glass in dimension three: Corrections to scaling [arXiv 0903.5026](https://doi.org/10.48550/arXiv.0903.5026)|c91719b693fecfb1884de0bbbfe0e6d286f5141c134c246ee39cce478bd86cb9|摘要，L 至 48 的非单调修正|
|Phase structure of the three-dimensional Edwards-Anderson spin glass [10.1103/PhysRevB.58.14852](https://doi.org/10.1103/PhysRevB.58.14852)|18367d4eee6ae12a00ff83816780a304c17246606ab30e2bf876544de8cbc1ef|正文式 13 后，讨论多尺寸 Binder 曲线缺少共同交点。高斯键，异于本项目双峰键|
|Critical behavior of the three-dimensional bond-diluted Ising spin glass: Finite-size scaling functions and universality [10.1103/PhysRevB.73.224431](https://doi.org/10.1103/PhysRevB.73.224431)|b85dda47664d6ce28d2b95e1e8c3cbabf3e93ba4039377cc811964496f5a6b4f|摘要，45% 键占据下使用团簇方法，模型稀释程度不同|
|Monte Carlo simulations of spin glasses at low temperatures [10.1103/PhysRevB.63.184422](https://doi.org/10.1103/PhysRevB.63.184422)|03c160ba3955552c2e0cd38b716d483d9714bfd5c2b7789e232647092aacbabd|正文第 II 节，能量与链路重叠的平衡检验需要核对键分布|
|Parallel tempering and 3D spin glass models [10.1088/1742-6596/487/1/012010](https://doi.org/10.1088/1742-6596/487/1/012010)|7381ca263a5bd457119013afdffeb0bcc3bb9df2da686256f934c3499441df4f|正文预热与测量段，分别计回火步数，含各向异性模型|
|Temperature and Disorder Chaos in Three-Dimensional Ising Spin Glasses [10.1103/PhysRevLett.98.017201](https://doi.org/10.1103/PhysRevLett.98.017201)|e32a4340dbec3d146ff30b81df9565cd4957cf6d3bb71304c2a4dff92fe27536|正文结论前，混沌参数分布可有罕见样本贡献|
|Dynamic critical behavior in Ising spin glasses [10.1103/PhysRevB.72.184429](https://doi.org/10.1103/PhysRevB.72.184429)|47751501617d4cf66c5b661d44de1a0ebe13ce96b4a7bb9a48dd77ae1bac0046|摘要，三维与四维多种键分布的临界动力学，动态指数不直接给出静态交点|
|Ising Spin Glasses and Renormalization Group Theory: the Binder cumulant [arXiv 1602.03549](https://doi.org/10.48550/arXiv.1602.03549)|9cadc5663f7b38e312cfa964fc9ea38752c76f29269f3290cb82ee1459ddc5fb|摘要，热力学极限区间的归一化 Binder 量与关联长度|

### 与双峰耦合原始数据的对照

Katzgraber、Körner 和 Young 在 [双峰耦合研究](https://doi.org/10.1103/PhysRevB.73.224432) 表 III 给出的独立无序数为 L=6 时 40,000，L=8 时 30,000，L=12 时 15,807。表中没有 L=10。当前第十一轮每尺寸 512，L=8 对应论文预算的 1.71%。不同模拟的单步成本和热化长度须分别比较。论文对双峰分布逐次加倍模拟时间，要求末三次各观测量在误差范围内相符。第 IV 节按尺寸重抽完整无序样本，保留温度间相关性。

论文双峰分布小节图 7–10 及式 23 附近给出 ξ/L 拟合的 Tc=1.120(4)、ν=2.39(5)，Binder 拟合给出 Tc=1.088(6)、ν=2.79(11)。作者指出低温侧 ξ/L 曲线分开得更明显。两种观测量应分别报告。R17 的两项唯一率相差 30.60 个百分点，与该统计现象方向相符。R17 只覆盖一对尺寸，原四项联合检验保留。

### 证据边界与可执行检验

1. Janus 的温度换算为 βc≈0.9075（单位耦合），落在两个窗口中。极限估计没有规定每对小尺寸的 Binder 必有根。摘要不能核实各尺寸样本数、逐样本热化长度或可下载历史。未恢复到直接证明相同周期边界、相同尺寸及窗口下 Binder 无根的原文图表。当前无根证据来自仓库，不能归因于文献已经证明的有限尺寸效应。
2. 对每个无量纲量分别记录两端差值、最小绝对差与相邻变号区间。按尺寸独立重抽整条无序曲线，两对共用同一批 L=8 抽样，先平均矩再作比值。分报零根、单根、多根、未定义及四项同时唯一。条件分位区间重叠不改变失败判定。商法在 ξ/L 相等处计算 χ=L³〈q²〉 的比值，单对有效指数不能作极限外推。
3. 对难热化样本先查逐 walker 往返尾部，再查温度索引慢模式和重叠量分块漂移。若保存逐时序，可比较温度索引的多个函数及 q² 的积分自相关时间，按最慢者检查预热和测量跨度。仅凭累计交换率和往返计数无法恢复慢模式。保留零往返者，配对热历史只作偏差诊断。短链扩大无序数的反例见 VALIDATION.md 第 316、353 行。
4. 仅将 5–10 作为辅助检验。3–6、4–8 须先找到同定义的完整矩和低模记录才能分析。未运行新采样，未更改验收窗口、门槛或索引。
