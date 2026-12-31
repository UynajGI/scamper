# Loop / directed-loop 更新的接受概率 —— 可直接照抄的规格

> 目标读者：实现 agent。每条规则标注来源（论文 + 章节 / 公式号）。
> 未在原文中出现的推论一律标 **[推断]**。
> 来源：
> - **Evertz, Adv. Phys. 52, 1 (2003)**, "The loop algorithm"（本地 md：`Evertz - 2003 - The loop algorithm.md`，1869 行）
> - **Alet, Wessel, Troyer, PRB 71, 045108 (2005)**, "Generalized directed loop method for quantum Monte Carlo simulations"（本地 md：`Alet Wessel Troyer - 2005 - …md`，609 行）

---

## 0. 一句话结论（先看这个）

- **loop / 簇算法**：接受概率不是 Metropolis 比值，而是 **关于 `A_global` 的热浴概率**（Evertz Eq. 2.24）；`A_global` 是"权重里无法按 plaquette 分解的那部分"。当 `A_global ≡ const`（**这是应该努力达到的情形**）时每个簇以 **1/2** 翻转（多簇）或 **1** 翻转（单簇变体）。
- **directed loop / worm**：**接受概率恒为 1**，没有任何 Metropolis 因子；正确性全部由局部散射概率满足局域细致平衡式（Alet Eq. 12 / 14）以及插入概率满足 Eq. 21 来保证。
- **顶点类型不同**时：`A_global` 按**配置**（而不是按类型）取值，簇的构造用**该顶点的** `w^{ij}_t`，接受概率公式形式不变、只是 `A_global` 的数变了 —— 见 §7，这是本文档最容易被写错的地方。

---

## 1. 两步更新的结构（Evertz §2.2 / §2.6）

loop 算法是**两步**的，代码结构必须照这个分成两段：

**第一步：分解（breakup）**　把每个 plaquette（顶点）按概率 `p` 挑一个"分解" `G_p`，即把该顶点的权重拆成一族正的、可操作的分量。
**第二步：建簇 + 翻转**　由这些局部选择构造出 loop / cluster，然后**整簇**翻转。

Evertz §2.6 把实现步骤写成三条（原文照录的步骤名）：
1. **breakup** 每个 shaded plaquette，概率 `p = w^{ij}/W(i)`（见 §5）；
2. **cluster identification** —— 共享一个"冻结顶点" `G^{ii}` 的两条 loop 属于同一个 cluster。"in general the most time consuming task"；
3. **flip** 每个 cluster，一个接一个，用 **关于 `A_global` 的热浴概率**。

翻转动作本身 = 把该 cluster 上所有格点的 `S^z_{il}` 变号（Evertz §2.6）。

> 实现提示：第一步与第二步之间不要做物理判断，只做"选择"；所有物理权重在第一步就已经全部取完。第二步只允许出现 `A_global`。

---

## 2. 权重分解：`A_global` 从哪来

Evertz Eq. (2.18)：

```
W(S) = A_global(S) × W^plaq(S) = A_global(S) × ∏_p W_p(S_p)
```

原文紧接着："To cover the general case, we have split off a **global weight factor `A_global`**. **This split is not unique.**"

Evertz Eq. (2.19)（每 plaquette 的 Kandel–Domany 分解）：

```
Σ_{G_p} W_p(S_p, G_p) = W_p(S_p),      W_p(S_p, G_p) ≥ 0
```

于是扩展构型空间 `(S, G)` 上的权重为 Eq. (2.21)：

```
W(S, G) = A_global(S) × ∏_p W_p(S_p, G_p)
```

**分解概率** Eq. (2.22)：

```
p(S_p → (S_p, G_p)) = W_p(S_p, G_p) / W_p(S_p)
```

**`A_global` 的物理含义**：`W(S)` 里**不能写成 per-plaquette 乘积**的剩余部分。典型例子：整体约束（固定总磁化、粒子数）、拓扑项、或者你为了把权重凑成局域形式而人为提出来的因子。它**可以依赖整个构型**，这一点在 §7 里是核心。

---

## 3. 让判决"消失"的不变性条件

Evertz Eq. (2.23)：要求

```
W^plaq(S, G) = W^plaq(S', G)
```

对**每一个被允许的、`W^plaq(S',G) ≠ 0` 的自旋更新**都成立。"Then it cancels in eq. (2.16)" —— 即 Metropolis 比值里分子分母的 `W^plaq` 一模一样，直接约掉。

配合 Eq. (2.25)/(2.26)（`W^plaq(S,G) = Δ(S,G) V(G)`，`W(S,G) = Δ(S,G) V(G) A_global(S)`），这条不变性被落实成**逐 plaquette 的等式** Eq. (2.27)：

```
W_p(S_p, G_p) = W_p(S'_p, G_p)
```

以及（全 plaquette 四自旋同时翻转时）Eq. (2.28)：

```
W_p(S_p) = W_p(S̄_p)
```

---

## 4. 接受概率：主公式

在 §3 的不变性下，`W^plaq` 约掉，只剩下 `A_global`。Evertz Eq. (2.24)：

```
                        A_global(S')
p_flip(S → S') = ─────────────────────────────────────────────
                  A_global(S) + Σ_{S'≠S, W(S',G)≠0} A_global(S')
```

**这是热浴形式，不是 Metropolis 形式。** 分母是对"当前分解 `G` 下所有可能到达的构型"求和。

**关键设计目标** Eq. (2.29) 原文：

> "**Choose `A_global` such that `W_p(S_p) = W_p(S̄_p)`.** … Such an `A_global` always exists. It is not unique. **The ideal case is `A_global = const`**, since then for each cluster `p_flip ≡ 1/2` can be chosen."

→ **实现目标：通过重定义局域权重，把 `A_global` 归一成常数。** 归一化后的收益是：每个簇独立地以 1/2 翻转，不需要每次重算 `A_global`，也不需要知道邻居构型的集合。

**逐簇版本**（实际代码里用的就是这个）：对单个簇 `c`，翻转后构型记为 `S^c`，

```
p_c = A_global(S^c) / ( A_global(S) + A_global(S^c) )
```

`A_global ≡ const` 时 `p_c = 1/2`。
> **[推断，但与 (2.24) 一致]** 逐簇独立地做二态热浴，等价于 (2.24) 在其邻居集合上的限制；因为簇之间不重叠、翻转只影响本簇，`W^plaq` 的约掉对每个簇单独成立。原文在 §2.6 也是这么描述的（"flip each cluster separately, one after the other"）。

---

## 5. 分解权重 `w^{ij}`：一族常数，怎么解

Evertz Eq. (2.30)/(2.31)：对每一个跃迁 `i ↔ j` 定义一个分解 `G^{ij} ≡ G^{ji}`（"breakup allowing exactly that transition"），并令

```
W_p(S_p, G^{ij}) = w^{ij}   if S_p = i^± 或 j^±
                 = 0        otherwise
```

`w^{ij} = w^{ji}` 是与构型无关的常数。

约束 Eq. (2.32)：

```
Σ_j w^{ij} = W(i),     w^{ij} ≥ 0
```

原文明说这是**欠定**的："3 equations for 6 unknowns in the six-vertex case, and 4 equations for 10 unknowns in the eight-vertex case."

**一个显式解** Eq. (2.33)：设 `W(k)` 是 n 个权重的**最小值**，

```
w^{ij} = W(k) / n        (i ≠ j)
w^{ii} = W(i) − Σ_{j≠i} w^{ij}
```

**消去对角元** Eq. (2.34)/(2.35)：要消掉 `w^{jj}`（`j > 1`），做

```
w'^{j,j}   = 0
w'^{j,j-1} = w'^{j-1,j} = w^{j-1,j} + w^{jj}
w'^{j-1,j-1} = w^{j-1,j-1} − w^{jj}
```

迭代下去，**最多只剩一个对角元 `w'^{ll}`**（`l` = 最大权重的下标）。

**为什么要消对角元**（原文设计规则）：

> "for an efficient algorithm, one should keep the loops as independent as possible. Thus we should **minimize the weights `w^{ii}` which cause loops to be glued together**."

`G^{ii}` 是"冻结"分解 —— 它让两条 loop 粘成一个 cluster。粘得越多，簇越大、翻转的关联越长，但有效更新反而变少。

---

## 6. 三种变体的接受概率对照

| 变体 | 构造方式 | 接受概率 |
|---|---|---|
| 多簇，`A_global ≡ const` | 全图分解 → 找全部簇 | 每簇 **1/2**（Evertz §2.6） |
| 多簇，`A_global ≠ const` | 同上 | 每簇热浴 `A(S^c)/(A(S)+A(S^c))`（Eq. 2.24） |
| 单簇（Wolf），`A_global ≡ const` | 随机取一个格点，只建它所在的簇 | **1**（Evertz §2.11） |
| 单簇，`A_global ≠ const` | 同上 | 同样热浴，`p_flip` 只需对这一个簇算 |
| directed loop / worm | 沿顶点行走 | **1**（Alet Eq. 19–21） |

**单簇变体 Evertz §2.11 原文**：

> "Pick a site `(i_0, l_0)` at random, and construct only the cluster which includes that site … At each plaquette at which a frozen breakup `G^{ii}` is chosen, the current loop is glued to the other loop traversing this plaquette."
> "Flip the complete cluster with probability `p_flip` satisfying detailed balance with respect to `A_global` … **Note that when `A_global = const`, we can choose `p_flip = 1` instead of 1/2.**"

→ **单簇变体不是"1/2 减半"，是 1。** 这是最容易写错的一处：单簇只构造一个簇，它被选中的概率已经隐含了 1/(簇的数目) 的因子，所以翻转可以恒接受。
代价：单簇的 **improved estimator 归一化不同**（Evertz Eq. 2.57），若代码里有 improved estimator，切变体时必须一起改。

**单簇的优点**（Evertz §2.11）：代价 ∝ 簇长度，dynamical exponent 更小。
**多簇仍更优的场合**：并行/向量化机器、meron 方法、四点函数、连续时间极限。

---

## 7. 顶点类型不同时，接受率怎么写（本题的核心）

### 7.1 问题

真实模型里顶点不是同一种：杂质顶点（hybridization，`W_t` 与 `Δ(τ)` 有关）、相互作用顶点（`U`）、hopping 顶点、外场顶点……它们的 `W_t(s)`、可用的跃迁 `i ↔ j`、甚至局域态集合都可能不同。于是 `W_p` 变成 `W_{p, t(p)}`。

### 7.2 规则：按类型分解，按配置汇总

**(a) 每种类型独立解 Eq. (2.32)。** 对类型 `t`，用自己的 `W_t(i)` 解出 `{w^{ij}_t}`（§5 的方法，含对角元消去）。**不要**在不同类型之间共用一张 `w` 表。

**(b) 每种类型独立满足不变性 Eq. (2.27)/(2.28)。** 即对每个类型 `t` 和每个它的 plaquette 状态：

```
W_{t}(S_p, G_p) = W_{t}(S'_p, G_p)          (2.27 的类型版)
W_{t}(S_p)      = W_{t}(S̄_p)               (2.28 的类型版)
```

**(c) `A_global` 是"整个构型"的函数，不是"类型"的函数。** 由 Eq. (2.18) 的分解直接得到：

```
A_global(S) = W(S) / ∏_{p} W_{t(p)}(S_p)
```

**(d) 接受概率公式形式完全不变：**

```
p_c = A_global(S^c) / ( A_global(S) + A_global(S^c) )
```

其中 `S^c` = 只翻转簇 `c` 后的构型，`A_global` 按 (c) 用**该构型里每个顶点各自的类型权重**重新算。

**(e) 若能归一成常数就归一。** 由 Eq. (2.29)，只要对每个类型都能把 `W_t` 重标度成翻转对称的（`W_t(s) = W_t(flip s)` 在差一个 per-plaquette 因子的意义下），就能让 `A_global ≡ 1`，于是回到"每簇 1/2 / 单簇 1"。**这是应该追求的目标；做不到时才用 (d) 的通用式。**

### 7.3 写错的典型症状

- **症状 A**：不同类型共用一张 `w^{ij}` 表 → Eq. (2.27) 逐类型不成立 → `W^plaq(S,G) ≠ W^plaq(S',G)` → **在 (2.16) 里约不掉**，DB 悄悄破掉。表现是"看起来能跑、能量也对，但某个关联函数有偏"。
- **症状 B**：把 `A_global` 当成"每种类型一个常数" → 当构型里两种类型的数量比变化时，`A_global` 的比值算错，接受率偏。
- **症状 C**：单簇变体里仍用 1/2 → 更新慢一倍，且**实际上 DB 仍然成立**（1/2 是合法的但非最优子集？）——**[推断]** 不，单簇里 1/2 只有在"簇按 1/(簇数) 概率被选中"时才是对的；若实现里是"随机选格点 → 必然构造该簇"，则正确值是 1。**照 §6 的表取 1。**
- **症状 D**：改了 `Δ(τ)` / `U` / 外场后忘了重算 `w^{ij}` 与 `A_global` → 权重变了但分解没变，DB 破。

### 7.4 directed loop 为什么天然没有这个问题

Alet 的散射概率**本来就带类型**：`P_{b_i}(Σ_i, T_{i-1}→T_i, l_i→l_i')` 的下标就是**键类型 `b_i`**（Alet §II.B）。局域细致平衡 Eq. (12) 是**逐顶点**写的：

```
W(b_i, Σ_i) · P_{b_i}(Σ_i, T_{i-1}→T_i, l_i→l_i')
  = W(b_i, Σ̄_i) · P_{b_i}(Σ̄_i, T_i^†→T_{i-1}^†, l_i'→l_i)
```

所以"顶点类型不同"在 worm 框架里**只是多解几组 (12)**，全局接受概率**仍然是 1**（见 §8 的证明）。代价是：没有簇、没有 improved estimator、worm 可以自交叠（Evertz §5.3）。

**选型建议**：模型里顶点类型多且异质（杂质 + 相互作用 + 外场）→ 用 directed loop，省掉 `A_global` 的全部记账；顶点同质且需要 improved estimator → 用 loop/cluster。

---

## 8. Directed loop：接受概率恒为 1 的完整推导链

### 8.1 worm 的构造（Alet §II.B）

- 在随机位置插入一对算符 `A_0` 与 `A_0^†`。**尾巴固定，头行走。**
- 方向约定 Eq. (11)：**正方向** `T_0 = A_0^†`；**负方向** `T_0 = A_0`。
- 归一化 Eq. (10)：`T̃(s) = T(s) / ‖T(s)‖`。
- 头进入顶点 `V_1` 的腿 `l_1`（态 `s_1`），从腿 `l_1'` 出去；出去时方向可翻转、算符可共轭 `A → A^†`（有守恒律时：方向不变 ⇒ 算符不变；方向翻转 ⇒ 算符取共轭）。
- 回到插入点闭合：`T_N = T_0` ⇒ **normal loop**；`T_N = T_0^†` ⇒ **bounce loop**。
- **实现选择（Alet §III.C.3）**：头一回到插入点就**立刻闭合**。"we always close a worm when the worm head returns to the insertion point"。另一种方案是让它按概率继续走，但那需要修改插入概率；不要混用。

### 8.2 局域细致平衡（Alet Eq. 12 / 13 / 14）

- worm 权重 `f(T, s) ≡ ⟨T̃(s)|T|s⟩`。
- **厄米性** Eq. (13)：`f(T^†, T̃(s)) = f(T, s)`。
- Eq. (12) 是 Syljuäsen–Sandvik 的局域 DB（见 §7.4 引文）。
- **广义方程** Eq. (14)：

```
f(T_{i-1}, s_i) · W(b_i, Σ_i) · P_{b_i}(Σ_i, T_{i-1}→T_i, l_i→l_i')
  = f(T_i^†, T̃_i(s_i')) · W(b_i, Σ̄_i) · P_{b_i}(Σ̄_i, T_i^†→T_{i-1}^†, l_i'→l_i)
```

`f ≡ 1` 时退化为 Eq. (12)。
**热浴解**：`P ∝ W(b_i, Σ̄_i)`，即**走过之后**的顶点权重。
（另有"最小化 bounce"的解也满足 (12)，但它是**方向依赖**的。）

### 8.3 证明链（Alet §III.B）

```
P^w  = P_init · P_insert(T_0, s_1) · ∏_i P_{b_i}(…)                          (15)
P^{w̄} = P_init · P_insert(T_N^†, T̃_N(s_N')) · ∏_i P_{b_i}(Σ̄_i, T_i^†→T_{i-1}^†, l_i'→l_i)   (16)
```

取比值 (17)，代入 (14) 得 (18)；`f` 因子**成对抵消**（利用 `s_i' = s_{i+1}` 与 (13)，且闭合处无论 normal 还是 bounce 都有 `f(T_N^†, T̃_N(s_N')) = f(T_0, s_1)`），于是

```
P^w / P^{w̄} = [ P_insert(T_0, s_1) / P_insert(T_N^†, T̃_N(s_N')) ] · ∏_i W(b_i, Σ_i) / W(b_i, Σ̄_i)     (19)
```

**细致平衡成立 ⟺** Eq. (20)/(21)：

```
P_insert(T_0, s_1) = P_insert(T_0^†, T̃_0(s_1))        (21)
```

原文解释："the probability to insert (at the same place) an antiworm that will undo exactly what a worm just did must be equal to the probability used to insert this original worm."

→ **只要 (21) 成立，`P^w/P^{w̄}` 与 Metropolis 比精确相等，接受概率就是 1。** 不要写 `p = min(1, ratio)` —— 没有 ratio 需要比。

### 8.4 插入概率的实现检查单

1. `P_insert` 只看 `(T_0, s_1)`，必须**满足 (21)** 的对称性 —— 即"插入 `A_0` 在两腿 `(l, l')` 上"与"插入 `A_0^†` 在 `(l', l)` 上"概率相等。
2. 尾巴固定不动，所有测量都相对尾巴做（Alet §III.C.4）。
3. 闭合时的 `T_N` 决定 normal / bounce，**两者都要被 (19) 覆盖** —— 证明里已经覆盖，实现上不要对 bounce 单独打折。

### 8.5 Green 函数测量（Alet §III.C.4）

广义 directed-loop 方案里，测得的值恰为

```
⟨ T̃_0(s_0) | T_0 | s_0 ⟩²
```

原文："independent of `T` and `s`, and involves only the value of the matrix element … from the static worm tail" —— 只依赖尾巴上的矩阵元，**不需要在行走过程中反复求矩阵元**，这是 generalized 方案相对早期 worm 的实现优势。

---

## 9. 实现检查单（按顺序自测）

1. **单顶点归一化**：对每个顶点类型 `t`，`Σ_j w^{ij}_t = W_t(i)` 逐 `i` 成立（Eq. 2.32）。
2. **分解概率归一**：`Σ_{G_p} p(S_p → (S_p,G_p)) = 1`（Eq. 2.22 + 2.19）。
3. **翻转对称性**：`W_{t}(S_p) = W_{t}(S̄_p)` 逐类型逐状态成立（Eq. 2.28）；不成立就说明 `A_global` 没提干净。
4. **`A_global` 恒等**：小系统暴力枚举，验证 `A_global(S) = W(S)/∏_p W_p(S_p)` 与代码里算的一致。
5. **DB 数值测试**：小系统枚举所有构型，验证 `P(S→S')W(S) = P(S'→S)W(S')`（含分解 `G` 的固定）。
6. **接受率统计**：`A_global ≡ const` 时多簇应测得 ≈ 0.5/簇、单簇 ≈ 1.0；偏差 → 回查 §7.3。
7. **ergodicity**（Evertz §2.9）：`w^{ij} = δ_{ij}W(i)`（只有冻结）会**破坏各态历经**；阻挫 AF / 非二分晶格上只用"水平"分解也不各态历经（奇数跳数的 loop 造不出来），必须让 `0 < w^{13} < b`，此时 `w^{23} = b − w^{13}`、`w^{22} = 2w^{13}`。

---

## 10. 与 QMC.rs 的对接要点

- 若现有代码是 **SSE / worldline + 局域 Metropolis**：先只加"分解 + 簇翻转"两步，`A_global` 一开始可以就取 1（如果你的权重本身能写成 per-vertex 乘积），这样接受率直接是 1/2，改动最小。
- 若现有代码有**多种顶点类型**（杂质/相互作用/hopping）：先做 §7.2 的 (a)(b)，把每类型的 `{w^{ij}_t}` 单独解出来并存成表；`A_global` 用 (c) 的通用式，**不要**假设它是常数。
- 若追求**统一的接受逻辑**、且不需要 improved estimator：直接上 directed loop，§8 的链路保证接受率 1，且顶点异质性被 Eq. (12) 的 `b_i` 下标天然吸收。
- 无论哪条路线，§9 的 1–5 必须在接入主循环之前全部通过。
