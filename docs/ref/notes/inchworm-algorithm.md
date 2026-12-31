# Inchworm QMC —— 可直接照抄的实现规格

> 目标读者：实现 agent。每条规则后面标注来源（论文 + 章节 / 公式号）。
> 所有"我们推断"的地方都显式标注 **[推断]**，不要当成原文。
> 主要来源：
> - **[51]** Cohen, Gull, Reichman, Millis, PRL 115, 266802 (2015), arXiv:1510.03534
> - **[78]** Antipov, Dong, Kleinhenz, Cohen, Gull, PRB 95, 085144 (2017), arXiv:1610.09549
> - **[79]** Chen, Cohen, Reichman, JCP 146, 054105 (2017), arXiv:1610.09566
> - **[80]** Chen, Cohen, Reichman, JCP 146, 054106 (2017), arXiv:1610.09402
> - **Erpenbeck, Gull, Cohen, PRL 130, 186301 (2023)**, arXiv:2207.07547（稳态版；其 Supplemental Material [83] 未能获取）

---

## 1. 被求解的对象：restricted propagator（受限传播子）

杂质模型 `H = H_I + H_B + H_IB`（[79] Eq. 1；Erpenbeck 正文 H = H_I + H_B + H_IB）。

**定义**（Erpenbeck PRL 正文，Eq. 1 之上两段）：

```
Φ^β_α(t, t') = Tr_B { ρ_B ⟨α| e^{i H t} |β⟩ ⟨β| e^{-i H t'} |α⟩ }
```

- `α` = 杂质初始条件（initial condition），`β` = 末态，`Tr_B` 对 bath 自由度求迹，`ρ_B` = 初始 bath 密度矩阵。
- 这个量叫"受限"（restricted）是因为：**只保留两个时刻之间（沿 Keldysh 等值线）的相互作用顶点**。区间外的顶点被排斥掉，剩下的算符被吸收进"受限于该区间"的传播子里。
- 图示约定（[79] §III.C，Eq. 33 之后）：细实线 = 裸传播子 `G^(0)`，粗实线（thick segment）= 完整（已重求和）的受限传播子 `G`。

**两个退化情形**（[79] §III.C 紧接着 Eq. 37/38）：
- 两个时刻在同一支且相同：`G(s_f, s_f) = 1`，平凡，可解析赋值 —— 这是整个算法的初始数据。
- 两个时刻分别落在 `+`/`-` 两支且时间相同：`G_αβ(s_f^-, s_f^+)` 退化为观测量在初态 `|β⟩⟨α|` 下的期望值（[79] Eq. 38）。实现时这条决定了"零时长"的对角元怎么填。

**时间轴的记账方式**（[79] Eq. 7）：把两条支上的时间统一编号为等值线时间
`s_i = t^+_{n-i+1} (i ≤ n)`，`s_i = t^-_{i-n} (n < i ≤ m)`，`m = n + n'`，
并按等值线因果性排序 `s_1 < … < s_m`。**实现时就用 (contour-time, branch) 二元组定位，不要试图把它压成一个实数**。

---

## 2. 展开与裸图级数（bare / 未 inchworm 的基线）

- 对 `H_IB`（hybridization）做展开（Erpenbeck 正文："We calculate the restricted propagators using an expansion in the impurity-bath hybridization H_IB"）。
- 单张图的权重形式（[79] Eq. 35，Eq. 41，Eq. 48）：

```
𝒢_αβ(s) = (-1)^n i^m · 𝒰'_αβ(s) · 𝓛(s)
```

`𝒰'` = system 部分（一串 `σ_z` / 跃迁算符在 `H_s` 下的传播），`𝓛` = bath 影响泛函（对应一组 pairings `q ∈ Q_m`）。`n` = `-` 支上的顶点数，`m` = 总顶点数。

- 裸 MC 的目标量（[79] Eq. 34）：

```
G_αβ(s_f, s_i) = ∫_{s ∈ [s_i, s_f]} ds 𝒢_αβ(s)
```

记号 `s ∈ [s_i,s_f]` 的意思是：**该构型中出现的所有顶点时间都被限制在区间 [s_i,s_f] 内**。

- 裸求和会遭遇 dynamical sign problem（Erpenbeck 正文；[79] §II.3）。inchworm 就是为绕开它。

---

## 3. F_inch：inchworm 映射的精确定义

**定义**（Erpenbeck PRL Eq. 1，原文照录）：

```
F_inch : { Φ^β_α(τ, τ') | τ ≤ t_1, τ' ≤ t_2 }  →  Φ^β_α(t, t'),   t_1 ≤ t, t_2 ≤ t'
```

即：**输入**是两条时间轴上各自不超过 `t_1` / `t_2` 的全部已知受限传播子；**输出**是两条时间都（略微）变长的那个传播子。这是"用短时信息造长时信息"的映射。

**推进方式**（Erpenbeck 正文，引用 [51]）：
> "The iQMC method uses the map F_inch to propagate the restricted propagator forward in time, **sequentially increasing each of t and t' in a set of small steps** until both are sufficiently large."

→ 两个时间轴各自按小步长推进；实用上把它们都放在同一套网格上，一次推一格（见 §8 的调度）。

**稳态特化**（Erpenbeck 正文）：若 `Φ^β_α(t,t') = Φ^β(t-t')`，需要
(i) 与 `α` 无关；(ii) 对 `t,t' → t+Δt, t'+Δt` 不变（等价于只依赖 `t-t'`）。
于是 inchworm 不动点条件为（Erpenbeck Eq. 2）：

```
F_inch : { Φ^β(t - t') }  →  Φ^β(t - t')
```

自洽性只存在于 inchworm 里，裸展开没有这一条（Erpenbeck 正文明确对比）。**这条对实现非常重要：稳态版不需要"从初态演化"，只需要迭代一个 `t-t'` 的函数。**

---

## 4. 核心装置：extended propagator（"横杠"传播子 Ḡ）

来源：[79] §III.C，Eq. (39)–(41)。**这是整个 inchworm 步骤里唯一需要新写的代码。**

设 split 时间 `s_↑`。已知所有 `s_i < s_j, s_k < s_↑` 的完整受限传播子。定义

```
        ⎧ G^(0)(s_k, s_j)                      if s_j, s_k  > s_↑      (全在 split 之上 → 裸)
Ḡ(s_k,s_j) = ⎨ G(s_k, s_j)                        if s_j, s_k  < s_↑      (全在 split 之下 → 精确)
        ⎩ G^(0)(s_k, s_↑) · G(s_↑, s_j)        if s_j < s_↑ < s_k      (跨 split    → 上裸下精)
```

（[79] Eq. 39，原文即这三行。）

于是完整传播子写成（[79] Eq. 40/41）：

```
G(s_f, s_i) = ∫_{s ∈ [s_i, s_f]} ds  Ḡ_αβ(s)

Ḡ_αβ(s) = Ḡ(s_f, s_m) ··· Ḡ(s_2, s_1) Ḡ(s_1, s_i)  ×  Σ_{q ∈ Q'_m} 𝓛_q(s)
```

其中 `Q'_m ⊆ Q_m` 是 **只含 inchworm-proper pairings** 的子集（[79] 原文："summation is only carried out over Q'_m ⊆ Q_m, a subset of the pairings including only inchworm proper pairings"）。

**实现要点**：与裸 (Eq. 35) 相比，**只有 system 传播子串被换成 Ḡ，bath 影响泛函 𝓛_q 一个字都不改**。所以实现上就是：借同样的 `𝓛` 计算核，把内部的 `G^(0)` 全部替换成查表得到的 `Ḡ`。

---

## 5. Inchworm proper：图该怎么判定

**定义（原文照录，[79] §III.C）**：

1. "we first define **two pairs to be connected** if their interaction lines, which are drawn between the members of each pair, **cross each other**."
2. "As connectedness is clearly an equivalence relation, any pairing can be partitioned into disjoint sets of connected pairs, called **'clusters'**."
3. "A pairing or diagram is **inchworm proper if this procedure does not generate a cluster with all of its vertices contained in [s_i, s_↑]**."
4. 等价判据："**If and only if every cluster includes at least one line with an endpoint in [s_↑, s_f]** is the diagram inchworm proper."

**判定的算法化（可直接写成函数）**：

```
is_inchworm_proper(vertices, hybridization_lines, s_i, s_up, s_f):
    # 1. 并查集：两条线"交叉"则 union
    for (a,b) in lines:
        for (c,d) in lines:
            if crosses(a,b,c,d): union((a,b),(c,d))
    # 2. 对每个 cluster 检查是否有线的端点落在 [s_up, s_f]
    for cluster in clusters:
        if not any(vertex.time >= s_up and vertex.time <= s_f
                   for line in cluster for vertex in line):
            return False        # 该 cluster 完全埋在 [s_i, s_up] 里 → improp
    return True
```

**对杂质（hybridization）展开的具体化**：cluster 就是 hybridization 线的连通分量（Boag–Gull–Cohen, PRB 98, 115152 (2018)，原文："In the most basic Inchworm expansion, one extends a known propagator over (t_i, t_↑) into (t_i, t_f) with t_f > t_↑. **We set vertices in the interval (t_↑, t_f) to be improper, and all other vertices to be proper.**"；同文把判据推广为 k-connected：*a diagram is k-connected if each of its connected components contains at least one of the k special (improper) vertices; 1-connected = connected = proper*）。

**正确性论证（[79] §III.C 原文）**：
> "It is straightforward to prove that any diagram in the bare expansion is accounted for **once and only once** within the inchworm scheme; and that an inchworm diagram does not generate any spurious diagrams not included in the bare scheme; therefore, it is **formally exact**."

→ 写测试时就按这两条：**完备性**（裸图不重不漏）+ **无幻影图**。

**原始三分类（[51] Fig. 1c / 正文，操作性版本）**：设 `G` 在 `t_↑` 之前的全部 `(t₁,t₂)` 已知，则
- **(1)** 无相互作用，或全部顶点在 `t_↑` 之前 → 已知传播到 `t_↑`，再裸传播到 `t_f`；
- **(2)** 有顶点在 `t_↑` 之后，但**没有相互作用线跨越 `t_↑`** → 已知的 `G(t_↑,t_i)` × 在 `[t_↑,t_f]` 上的普通微扰；
- **(3)** 有相互作用线跨越 `t_↑` → 把"任何未连接到穿过 `t_↑` 的线的相互作用线"吸收进精确传播子。
[51] 原文："By summing these three classes of diagrams (1,2,3) we count all possible diagrams **exactly once**, producing a formally exact solution."
这跟 §5 的 cluster 判据是同一件事的两种说法（(1)(2) 是 proper，(3) 里被吸收的那部分对应 knowingly 已知的下半截）。

**`t_↑` 是自由参数**（[51]）：`t_↑ → t_i` 退回裸展开；`t_↑ → t_f` 采样的图更少但需要更长的精确传播子。**实现时取 `t_↑ = 当前已知的最远时间`（即网格上前一格），这是最优平衡点。**

---

## 6. 截断层级：NCA / OCA 如何嵌进来

**关键事实（[78] §II.B，原文照录）**：
> "In the limit `Δt → 0`, at most one hybridization event will occur between `t_split` and `t_1`. In this limit, the method simplifies to the well-known semianalytic '`N`-crossing' approximations when inchworm diagrams are restricted to low orders. At truncation to order `n = 1`, NCA results are obtained. Truncation to order `n = 2` yields the OCA, the two-crossing approximation (2CA) is generated for order `n = 3` etc."

**同样的结论在 [51] 的写法**：inchworm QMC 截断到 `n` 阶，在 `Δt→0` 极限下等价于"自能截断到同阶"的**自洽 skeleton 展开**；**order 1 = NCA diagrams，order 2 = OCA，order 3 = two-crossing**（[51] 讨论 Fig. 3 处明确给出）。

**Erpenbeck 正文的表述**：
> "The noncrossing approximation (NCA) and one-crossing approximation (OCA) represent the **lowest and next-to-lowest order truncation** of the inchworm hybridization expansion [66,86–91]."

**阶数的操作定义 [推断，但与上述三条互相自洽]**：`n` = **一张保留图中 hybridization 收缩（线）数目的上限**；`n-1` = 交叉数。NCA: 1 条线（0 交叉）；OCA: 2 条线（1 交叉）；2CA: 3 条线（2 交叉）。
→ 实现上就是一个整数参数 `max_lines`，在 sampling 时丢弃超过它的图。

**为什么必须截断（[78] §II.B）**：
- 裸 CT-QMC 里同阶所有图可由 Wick 定理合成一个 `k×k` 行列式，多项式代价；
- **inchworm / bold 里，每一阶有 factorial 张图必须逐个显式求和**（"in bold and inchworm Monte Carlo a factorial number of diagrams must be explicitly summed over at each order"），枚举代价迅速不可行，把求和改成随机采样又会显著放大 sign problem；
- 因此**截断在预设最大阶，然后看随阶收敛**。[78] 实际用 5–7 阶。

**收敛性的实验事实**（Erpenbeck 正文）：超越 OCA 后，propagator 在 4 阶稳定，GF 在 6 阶稳定（"including higher orders does not alter the results within the Monte Carlo error"）。

---

## 7. 稳态自洽循环（若做 Erpenbeck 那套）

1. 取一个**低阶微扰结果**作为 `Φ^β(t-t')` 的初始猜测（Erpenbeck 正文："we used a low-order perturbative result"）。
2. 对每个 `|t-t'| ≤ t_cutoff`，用 `F_inch` 生成新值，迭代到"最后两次结果在容差内不可区分"。
3. 收敛通常 **100–200 次迭代**（Erpenbeck 正文）；开销对 coherence time 和杂质 Hilbert 空间维数**线性**（Erpenbeck 正文；对比时域 inchworm 的二次）。
4. 只存 `|t-t'| ≤ t_cutoff` 的那一条（Toeplitz）带，而不是整个三角矩阵 —— 这是稳态版相对时域版省代价的根源。

---

## 8. 推进调度（两个时间轴 / 网格 / 每步用哪些已知量）

### 8.1 网格与存储

- 把 Keldysh 等值线（backward / equilibrium / forward 三支，或 [79] 的 folded `+/-` 两支）离散成 `N+1` 个等距切片，间距 `Δt`，编号 `k = 0..N`（[78] §II.B）。
- 需要存的量：`G[k][j] = G(jΔt, kΔt)`，`0 ≤ j ≤ k ≤ N` —— **一个上三角矩阵**（[78] Fig. 3 的"矩阵"就是它）。
- 主对角线 `G[k][k] = 1`，解析填入（§1）。

### 8.2 冷启动：裸短时块

```
for k in 0..N:
    for n in 1..n0:                  # n0 取"足以做光滑插值"的小整数，n0=1 是最小值
        if k+n <= N:
            G[k+n][k] = bare_dQMC(k, k+n)     # 裸展开，短时很便宜
```
共 `N·n0` 个传播子（[78] §II.B："There are `Nn` such propagators"）。

### 8.3 主循环：逐层推进

```
for n in n0 .. N-1:
    # 本层要算的是所有 (k, k+n+1) 对 —— 层内互相独立，可并行
    for k in 0 .. N-(n+1):
        t2      = kΔt                 # 起始时间（"下"轴）
        t1      = (k+n+1)Δt           # 目标时间（"上"轴）
        t_split = (k+n)Δt             # 即 s_↑：当前已知的最远时间
        G[k+n+1][k] = inchworm_step(t2, t1, t_split)
```

（`t_2 / t_1 / t_split` 的取法逐字对应 [78] §II.B："where `t_2` is `kΔt`, `t_1` is `(k+n+1)Δt`, and `t_split` is set to `(k+n)Δt`"。）

**`inchworm_step` 内部用到的已知量**（这就是"每步用哪些已知量"的答案）：

```
inchworm_step(t2, t1, t_split):
    # (a) 构造 Ḡ：只需查表，不需要新算
    #     - 两个端点都 < t_split  → 用已有的 G（精确）
    #     - 两个端点都 > t_split  → 用 G^(0)（解析）
    #     - 跨越 t_split          → G^(0)(u, t_split) * G(t_split, l)
    #     严格按 §4 的 Eq.(39) 三分支
    # (b) MC 采样构型：顶点时间限制在 [t2, t1]，丢弃非 inchworm-proper 的 (§5)
    # (c) 每张图的权重 = (-1)^n i^m · 𝒰'(Ḡ 串起来的 system 部分) · 𝓛_q(bath，与裸版完全相同)
    # (d) 用 |contribution| 作为采样权重 w，观测量 = contribution / w
    # (e) 归一化：见 §8.5
```

**层内顺序无所谓**（[78] §II.B 原文）："at any given step all the computations corresponding to cells which can currently be evaluated … can be evaluated simultaneously and independently"，"each cell is a regular QMC simulation, the work it entails can also be trivially split between any number of compute nodes"。但**层与层之间必须同步**，所以"it is not 'embarrassingly parallel'"。

### 8.4 终止

`n` 推到 `N-1` 后，`G[N][0]` 即为 `(0, NΔt)` 上的完整受限传播子。[78] 原文："until the propagator from time 0 to time `NΔt` is generated"。

### 8.5 归一化（必须做，别忘）

MC 只给概率比，不给绝对值；需要**拿一个已知参考去定标**（[78] §II.C）。麻烦在于低阶图权重被强烈压低（[78] Fig. 5：`Γ=1, U=4, ε_d=-2, D=5, T=1, V=4` 时近零阶图几乎不被采到），直接定标方差爆炸。
[78] 的解法：**Wang–Landau**，在展开阶上做平坦直方图。
若做稳态版（§7），归一化问题被自洽性部分吸收，但仍需一个锚点（如 `Φ^β(0)`）。

### 8.6 误差控制

- `Δt → 0` 外推：每一步对任意 `Δt` 都是**精确的**，前提是所有中间传播子精确已知；实践中这些传播子是前几步产物并**在 `Δt` 网格上插值**得到，大 `Δt` 处会与"传播子变化尺度 ~ Δt"处冲突，必须外推（[78] §II.B 原文）。
- 截断阶外推：5–7 阶（[78]）。
- 时间无关的误差平台：[51] 指出反复复用早期传播子**不会**放大误差，误差随时间是平台而非指数增长；sign problem 也不随时间变差。这是 inchworm 相对裸展开的核心优势，也是验收标准。

---

## 9. 观测量：从 Φ 到格林函数

Erpenbeck 正文（引用 [66,78] 的既有技术）：

```
G^r_σσ'(Δt) = -i θ(Δt) ⟨ d_σ(Δt) d†_σ'(0) + d†_σ'(0) d_σ(Δt) ⟩
A_σσ'(ε)    = - Im{ G^r_σσ'(ε) }        # 谱函数 = 推迟 GF 的傅里叶变换的虚部
```

注意这里退迟 GF 是 `d` 与 `d†` 的**对称组合**，实现时别只写一半。

---

## 10. 验收测试（按这个顺序做）

1. **NCA/OCA 复现**（最硬的回归测试）：把 `max_lines` 设成 1 / 2，结果必须与独立实现的 NCA / OCA 自能方程在误差棒内一致（[78] Fig. 4 就是这么验的）。
2. **`Δt → 0` 一致性**：同一参数下 `Δt` 减半，结果应收敛。
3. **共振能级模型（U = ε₀ = 0）**：解析可解，`Φ` 与 GF 都能对到精确解（Erpenbeck 正文的第一个 benchmark；参数 `T = Γ`，`ω_c = 1.5Γ`，`Γ(ε)=Γ/[(1+e^{η((ε-μ)-ω_c)})(1+e^{-η((ε-μ)+ω_c)})]`）。
4. **Friedel 求和规则**：Kondo 区应满足 `Im[G^r(0)] = -1/Γ`（Erpenbeck 正文，参数 `Δ = 11.476Γ`，`U = -2ε₀ = 8Γ`，`T = 10⁻⁸Γ`，半椭圆 `Γ(ε) = (Γ/Δ)√(Δ²-ε²)`）。
5. **图级完备性**：对小 `N`、小阶数做暴力枚举，检查每个裸图恰被 inchworm 计入一次（§5 的正确性论证）。

---

## 11. 最小可用实现路线（建议）

1. 先只做 **NCA（max_lines = 1）** 的时域 inchworm：这套里 `F_inch` 退化成"把 `Ḡ` 塞进 NCA 自能"，代码量最小，能立刻验证 Eq. (39) 的三分支写对没写对。
2. 加 **OCA（max_lines = 2）**：验证 cluster 判据（因为 OCA 恰好是第一个出现"交叉"的阶，proper/improp 的区分在这里第一次真正起作用）。
3. 再放开 `max_lines`，加 proper 判定。
4. 最后做稳态自洽（§7）或长时 `N`（§8）。

---

## 12. 缺口：没拿到的原始材料

**[83] Erpenbeck 的 Supplemental Material —— 没拿到。** 尝试过：
- arXiv:2207.07547 的 ar5iv HTML：正文到 Conclusion + Acknowledgments + References 就结束，**没有 appendix**；
- OSTI（osti.gov/servlets/purl/2422031）与 APS 的免费副本：都只有正文；
- 多家搜索：没有找到 SM 的独立 PDF。

SM 里本应包含的是：`F_inch` 的逐项推导、**稳态情形的图示表示**、自洽循环的一个显式例子、以及数值 scaling 的讨论。因此本文档里 §3/§4/§5 全部取自 [51]/[78]/[79]（Erpenbeck 正文明确说："The construction of the iQMC map `F_inch`, the associated diagrammatic representation, and the notion of inchworm proper diagrams **remain identical** to the time-dependent iQMC scheme [51,78,79]"）。稳态特化（Eq. 2 的不动点）来自 Erpenbeck 正文本身。

**结论：实现所需的全部规则都在本文档里；SM 只影响"推导过程更漂亮"，不影响可照抄性。**
