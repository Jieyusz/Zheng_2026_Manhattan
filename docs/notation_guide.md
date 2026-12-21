# Manhattan Maze — Notation and Symbol Guide

A standalone reference for the mathematical notation used in the Manhattan Maze manuscript
(`main.tex`). It collects every equation and defines every symbol, with units. Intended for
readers, coauthors, and reviewers; it is self-contained and does not require the code.

## Conventions

- **Equation numbers** follow `main.tex` as compiled: `article` class, one continuous counter,
  every display equation numbered, all of them in Methods (Eqs. 1–27). Six carry `\label`s:
  `eq:ratio` (Eq. 8), `eq:transition` (15), `eq:solution` (17), `eq:bottleneck_null` (23),
  `eq:endo_maskA` (24), `eq:endo_maskD` (25). If an equation is added or removed in
  `main.tex`, renumber this guide.
- **Traverse index $b$** is a positive integer with $b=1$ the first completed traverse.
- **Tile coordinates** are 0-based, $(x, y, z)$ with $x,y \in [0,10]$ and $z \in \{0,1\}$
  ($z=0$ horizontal layer, $z=1$ vertical layer).
- **Corridor indices** run 0–21 (0–10 horizontal, 11–21 vertical).
- **Matrix index convention: row = destination, column = source.** $A_{li}=1$ means a step
  $i \to l$ is possible; $T_{i,j}$ and $N_{i,j}$ count $c_j \to c_i$ transitions; $S$, $C$ and
  $M$ are column-stochastic (each column is "from").
- **Indices are local to each equation.** In the learning-curve models (Eqs. 1–2) $a$ is the
  animal and $b$ the traverse. In the similarity matrices (Eqs. 11–14) $r, r'$ index outbound
  traverses and $s, s'$ homebound traverses; $s$ also serves as the session index in the
  relative-magnitude estimates (Eqs. 4–5). The bottleneck corridor is $c_\star$ and the gateway
  corridor $c_{\mathrm{G}}$ (subscripts $\star$ and $\mathrm{G}$ in $R_{\mathrm{G}\to\star}$),
  distinct from the traverse index $b$.
- **Units** are seconds throughout (never frames or minutes).

---

## 1. Equation Inventory

### Learning-curve models (`sec:exponential`)

**Eq. 1 — Traverse-duration learning curve** (population-level exponential decay of traverse
duration over successive traverses, with per-traverse animal residuals):

$$D_{a,b} = D_{\infty} + \left(D_0 - D_{\infty}\right)\exp\left[-\delta(b-1)\right] + \xi^D_{a,b}$$

**Eq. 2 — Turn-error-rate learning curve** (same form for turn error rate):

$$E_{a,b} = E_{\infty} + \left(E_0 - E_{\infty}\right)\exp\left[-\epsilon(b-1)\right] + \xi^E_{a,b}$$

Fit independently per condition by nonlinear least squares to the pooled traverse-level
observations; parameter uncertainty is estimated by an animal-level cluster bootstrap. Bounds
and initial values are listed in the glossary below.

### Effect-size (relative-magnitude) estimates (`sec:compare`)

**Eq. 3 — Parameter ratio per bootstrap replicate** (fold-change of a fitted parameter
$\theta$ between conditions 1 and 2):

$$R_\theta^{(\ell)} = \frac{\theta_1^{(\ell)}}{\theta_2^{(\ell)}}$$

**Eq. 4 — Day 2 / Day 1 parameter ratio** (per Day 2 session $s$, mask $m$, replicate $\ell$):

$$R_{\theta,s,m}^{(\ell)} = \frac{\theta_{\mathrm{Day~2},s,m}^{(\ell)}}{\theta_{\mathrm{Day~1}}^{(\ell)}}$$

**Eq. 5 — Median Day 2 ratio** (across sessions/masks within a replicate):

$$R_{\theta,\mathrm{median}}^{(\ell)} = \mathrm{median}_{s,m}\left(R_{\theta,s,m}^{(\ell)}\right)$$

**Eq. 6 — Data-anchored late performance** (fitted curve evaluated at $b_{\mathrm{late}}$;
reported as $D_{\mathrm{late}}$ / $E_{\mathrm{late}}$, used instead of the weakly-identified
asymptotes; $k$ denotes the corresponding rate, $\delta$ for $D$ and $\epsilon$ for $E$):

$$X_{\mathrm{late}} = X_\infty + (X_0 - X_\infty)\exp\!\left[-k\,(b_{\mathrm{late}} - 1)\right]$$

$b_{\mathrm{late}}$ is defined in the text (no equation number): the latest traverse number
observed in every session being compared, i.e. $\min_s b_{\max}^{(s)}$ with $b_{\max}^{(s)}$
the last observed traverse of session $s$. Rate draws within a fractional tolerance $10^{-3}$
of either fit bound are excluded from ratios; $D_0$, $E_0$ are used directly. Full method and
current values: `docs/ratio_ci_method.md`.

The memory readouts of the same section are not equations: the **change in performance**
across a break is the mean of the first 10 post-break traverses minus the mean of the last
10 pre-break traverses; **relative performance** is the mean of a later session's first 10
traverses divided by the same mouse's Day 1 baseline (glossary §3).

### Directional transitions in Mask D (`sec:similarity`)

**Eq. 7 — Journey-level transition counts** (total corridor $c_j\to c_i$ transitions across all
bouts $q$ in a journey; the row is the destination and the column is the source):

$$N_{i,j} = \sum_q T^{(q)}_{i,j}$$

**Eq. 8 — Choice ratio** (`eq:ratio`; from the gateway corridor $c_{\mathrm{G}}$ to a possible
next corridor $c_j$, as the fraction of exits from $c_{\mathrm{G}}$ that enter $c_j$):

$$R_{\mathrm{G}\to j} = \frac{N_{j,\mathrm{G}}}{\displaystyle\sum_{k \in \mathcal{N}^{+}(\mathrm{G})} N_{k,\mathrm{G}}}$$

The **bottleneck choice ratio** is $R_{\mathrm{G}\to\star}$ ($j = c_\star$), written
$n_\star / n_{\mathrm{G}}$ per journey in `sec:bottleneck_null`. Its chance level is **not**
$1/|\mathcal{N}^{+}(c_{\mathrm{G}})| = 0.2$ but the walker expectation
$\bar{R}_{\mathrm{G}\to\star}(\tfrac12)$ of Eq. 23 (0.30 outbound, 0.32 homebound).

### Traverse similarity in Mask D (`sec:jaccard`)

**Eq. 9 — Adjusted Jaccard similarity** between two traverses' directed corridor-transition
sets, minus the 3 transitions guaranteed by the Mask D bottlenecks:

$$J\!\left(T^{(p)},T^{(q)}\right) =
\frac{
\displaystyle\sum_{i,j} \mathbb{I}\!\left(T^{(p)}_{i,j} > 0 \;\mathrm{and}\; T^{(q)}_{i,j} > 0\right) - 3
}{
\displaystyle\sum_{i,j} \mathbb{I}\!\left(T^{(p)}_{i,j} > 0 \;\mathrm{or}\; T^{(q)}_{i,j} > 0\right) - 3
}$$

$J=0$ means two traverses shared only the obligatory transitions; $J=1$ means identical directed
transition sets. The $-3$ correction is specific to Mask D (three guaranteed transitions).

**Eq. 10 — Similarity matrix types** for a session with $m$ outbound and $n$ homebound traverses:

$$J_{\mathrm{O,O}} \in \mathbb{R}^{m \times m}, \qquad J_{\mathrm{H,H}} \in \mathbb{R}^{n \times n}, \qquad J_{\mathrm{O,H'}} \in \mathbb{R}^{m \times n}$$

**Eq. 11 — Outbound self-similarity entry** ($T^{(\mathrm{O}_r)}$ is the $r$-th outbound traverse):

$$J_{\mathrm{O,O}}(r,r') = J\!\left(T^{(\mathrm{O}_r)},T^{(\mathrm{O}_{r'})}\right)$$

**Eq. 12 — Homebound self-similarity entry** ($T^{(\mathrm{H}_s)}$ is the $s$-th homebound traverse):

$$J_{\mathrm{H,H}}(s,s') = J\!\left(T^{(\mathrm{H}_s)},T^{(\mathrm{H}_{s'})}\right)$$

**Eq. 13 — Reversed homebound transition matrix** (transpose, to compare in the outbound
direction):

$$T^{(\mathrm{H'}_s)}_{i,j} = T^{(\mathrm{H}_s)}_{j,i}$$

**Eq. 14 — Outbound–homebound cross-similarity entry:**

$$J_{\mathrm{O,H'}}(r,s) = J\!\left(T^{(\mathrm{O}_r)},T^{(\mathrm{H'}_s)}\right)$$

The route-similarity chance line (0.36) is a simulated memoryless-walker value, not an
equation (`random_walk.simulate_traverse_similarity`).

### First-order Markov walker (`sec:walker`)

Non-learning baseline (implemented in `manhattan_maze/random_walk.py`; reference values below
and in `tab:walker`, and in `docs/data_contracts.md` §13).

**Eq. 15 — Transition rule** (`eq:transition`) — forward bias $\beta \in (0,1]$; the state is a
directed edge $(j \to i)$ ("at node $i$, arrived from $j$"); move to a neighbour $l$ of $i$
($A_{li}=1$):

$$
S_{(i\to l),\,(j\to i)} \propto
\begin{cases} \beta, & l \neq j \ (\text{forward}),\\ 1-\beta, & l = j \ (\text{reversal}), \end{cases}
$$

normalised over the neighbours of $i$ (forced reversal at a dead end). Collected over all
directed edges, $S$ is column-stochastic.

**Eq. 16 — First-passage recurrence** — edge-states indexed $u, v$; goal node $e$ made
absorbing (every state stepping into $e$):

$$
\tau_u = \begin{cases} 0, & u \text{ enters } e,\\ 1 + \sum_v S_{vu}\,\tau_v, & \text{otherwise.} \end{cases}
$$

**Eq. 17 — Fundamental-matrix solution** (`eq:solution`) — over the transient states,
$\boldsymbol\tau' = (\mathbf I - S'^\top)^{-1}\mathbf 1$, with fundamental matrix
$\mathbf F = (\mathbf I - S'^\top)^{-1}$. The completion time $\bar\tau(\beta)$ averages
$\boldsymbol\tau'$ over the edges **leaving** the start node (the walker's possible first
moves) and adds 1 for that first step.

**Memoryless special case** (unnumbered; $\beta = 1/2$) — the chain reduces to a walk over nodes
with $S_{ij} = A_{ij}/\sum_k A_{kj}$.

**Eq. 18 — Reversal probability** at an interior node of degree $g=\sum_l A_{li}$:

$$p_{\mathrm{rev}}(\beta,g) = \frac{1-\beta}{(1-\beta)+(g-1)\beta},$$

which decreases monotonically from the memoryless value $1/g$ to $0$ at $\beta=1$.

**Eq. 19 — Empirical forward bias** — writing $c(t)$ for the corridor occupied at the $t$-th
corridor decision, a decision is a reversal when $c(t+1)=c(t-1)$. Over $N_{\mathrm{dec}}$
decisions with $N_{\mathrm{rev}}$ reversals and $g(t)=\deg(c(t))$, $\hat\beta$ matches the model's
expected reversals to the observed count:

$$\sum_{t=1}^{N_{\mathrm{dec}}} p_{\mathrm{rev}}(\hat\beta,g(t))=N_{\mathrm{rev}},$$

a single monotone root-find. On the linear track ($g=2$) this collapses to
$\hat\beta = 1-N_{\mathrm{rev}}/N_{\mathrm{dec}}$; at degree-$>2$ junctions (Mask D) the
degree-general form is used. (Implementation detail, not in `main.tex`: the trajectory is
run-length-collapsed and the start and end corridors are excluded.) Because $p_{\mathrm{rev}}$ is
monotone in $\beta$, $\hat\beta$ is always defined and needs no goal, so it applies to
reward-free sorties and to Mask D.

**Corridor errors and error rate** (unnumbered, in text) — the corridor graph is bipartite, so
every step changes the goal distance by one and $\bar\tau(\beta) = 2\mathcal{E}(\beta) + L$, with
$\mathcal{E}$ the expected corridor errors and $L$ the shortest-path length in holes. The
per-walk **corridor error rate** is $\rho = e/\tau = \tfrac12(1 - L/\tau)$ — errors over steps
of that one walk, the quantity measured for each animal. Its expectation over walks is

$$\langle\rho\rangle(\beta) = \tfrac12\bigl(1 - L\,E[1/\tau]\bigr), \qquad
E[1/\tau] = \int_0^1 \mathbf{s}^{\top}(\mathbf I - xQ)^{-1}\mathbf r\,dx,$$

with $Q$ the transient part of the transition matrix, $\mathbf s$ the start distribution and
$\mathbf r$ the one-step absorption probabilities (`random_walk.expected_error_rate`). Because
$E[1/\tau] \ge 1/\bar\tau$, $\langle\rho\rangle$ lies below $\mathcal{E}/\bar\tau$. The ratio of
expectations $\mathcal{E}/\bar\tau$ (0.44 / 0.49 / 0.47) was the null before 2026-11-27 and is
superseded: it weights each walk by its length (Jensen gap). ($\mathcal{E}$ is the raw count,
$\rho$ its per-step rate; neither uses the turn-error symbol $E$.) The same reasoning applies at
tile resolution, where the null is near 0.5 for every mask (A/B/C 0.492, D 0.495).

Reference values (corridor graph; `tab:walker` reports the first outbound traverse):

| | $\bar\tau(\tfrac12)$ | $\bar\tau(1)$ | $\mathcal{E}(\tfrac12)$ | $\mathcal{E}(1)$ | $\langle\rho\rangle(\tfrac12)$ | $\langle\rho\rangle(1)$ |
|---|---|---|---|---|---|---|
| P₁₀ (Mask A), Home → Out | 81 | 9 | 36 | 0 | 0.40 | 0 |
| Mask D, Home → Out | 166.75 | 92.59 | 80.88 | 43.79 | 0.47 | 0.44 |
| Mask D, Out → Home | 104.5 | — | — | — | — | — |

Mice, first outbound traverse (`tab:walker`, mean ± SE): Mask A $\hat{\mathcal{E}} = 6.80 \pm 1.03$,
$\hat\rho = 0.26 \pm 0.02$, $\hat\beta = 0.62 \pm 0.03$ (25 mice); Mask D $21.83 \pm 7.07$,
$0.39 \pm 0.05$, $0.62 \pm 0.09$ (6 mice).

### Bottleneck choice ratio of the walker (`sec:bottleneck_null`)

Expected per-journey bottleneck choice ratio $\bar R_{\mathrm{G}\to\star}(\beta)$ for the walker
of Eq. 15 at the gateway $c_{\mathrm{G}}$ (degree $g = 5$). A journey is a sequence of arrivals at
the gateway: first arrival from neighbour $j$ with probability $p^{\mathrm{first}}_j$; from an
exit to $k$ the walker returns from $j'$ with probability $p^{\mathrm{ret}}_{j'k}$ or reaches the
goal with probability $p^{\mathrm{goal}}_k$ ($=0$ for $k \neq \star$;
$\sum_{j'} p^{\mathrm{ret}}_{j'k} + p^{\mathrm{goal}}_k = 1$). These three are absorption
probabilities from a fundamental matrix built like $\mathbf F$ (Eq. 17) with gateway-arrival and
goal-arrival states absorbing.

**Eq. 20 — Exit probabilities on one arrival from $j$:**

$$C_{kj} = \begin{cases} \dfrac{\beta}{(1-\beta)+(g-1)\beta}, & k \neq j \ (\text{forward}),\\[6pt]
\dfrac{1-\beta}{(1-\beta)+(g-1)\beta}, & k = j \ (\text{reversal}). \end{cases}$$

**Eq. 21 — Return matrix** ($g \times g$; bottleneck part $(M_\star)_{j'j} = p^{\mathrm{ret}}_{j'\star}C_{\star j}$):

$$M_{j'j} = \sum_k p^{\mathrm{ret}}_{j'k}\,C_{kj}$$

**Eq. 22 — Distribution of the number of gateway exits** $n_{\mathrm{G}} = \nu$:

$$\pi_\nu = p^{\mathrm{goal}}_\star\, \mathbf{c}_\star^{\top} M^{\,\nu-1}\, \mathbf{p}_{\mathrm{first}}, \qquad \nu = 1, 2, \dots$$

**Eq. 23 — Expected choice ratio** (`eq:bottleneck_null`; $1/\nu = \int_0^1 x^{\nu-1}dx$,
$\mathbf Z(x) = (\mathbf I - xM)^{-1}$):

$$\bar{R}_{\mathrm{G}\to\star}(\beta) = p^{\mathrm{goal}}_\star \int_0^1 \Bigl[\mathbf{c}_\star^{\top}\mathbf{Z}(x)\,\mathbf{p}_{\mathrm{first}} + x\,\mathbf{c}_\star^{\top}\mathbf{Z}(x)\,M_\star\,\mathbf{Z}(x)\,\mathbf{p}_{\mathrm{first}}\Bigr]\,dx$$

The first term counts the mandatory final exit into the bottleneck, the second the bottleneck
exits in between. The largest eigenvalue of $M$ is 0.78–0.94, so $\mathbf Z(x)$ exists on
$[0,1]$. Values (outbound / homebound): $\beta = 0.5$ → **0.30 / 0.32** (the chance line of every
bottleneck panel, `random_walk.walker_choice_ratio`); $\hat\beta = 0.62$ → 0.32 / 0.35; $\beta = 1$
→ 0.37 / 0.45.

### Model error-rate predictions (`sec:endo`, `sec:rl`)

**Eq. 24 — Endotaxis, Mask A** (`eq:endo_maskA`; every genuine decision position $d$):

$$\rho_{\text{Endo}}(d,b) = E_{\text{Endo}}(d,b) = \begin{cases} 0.5 & b = 1,\\ 0 & b \ge 2.\end{cases}$$

**Eq. 25 — Endotaxis, Mask D** (`eq:endo_maskD`):

$$\rho_{\text{Endo}}(b) = \begin{cases} \rho(\tfrac12) & b = 1,\\ 0 & b \ge 2,\end{cases}
\qquad
R_{\text{Endo}}(b) = \begin{cases} \bar R_{\mathrm{G}\to\star}(\tfrac12) & b = 1,\\ 1 & b \ge 2,\end{cases}$$

with $\rho(\tfrac12) = 0.47$ outbound (`tab:walker`) and $\bar R_{\mathrm{G}\to\star}(\tfrac12) =$
0.30 / 0.32.

**Eq. 26 — Model-free RL update** (`sec:rl`; off-policy TD(0)):

$$Q[s,a] \leftarrow Q[s,a] + \alpha\left(r + \gamma \max_{a'} Q[s',a'] - Q[s,a]\right)$$

**Eq. 27 — Model-free RL staircase, Mask A:**

$$\rho_{\text{RL}}(d,b) = E_{\text{RL}}(d,b) = \begin{cases} 0.5 & b \le d,\\ 0 & b > d.\end{cases}$$

In Eqs. 24 and 27 the forced dead-end start corridor is 0 for all $b$ (corridor metric only).
The RL greedy (argmax) readout depends only on the *order* in which positions acquire value, so
$\alpha$ and $\gamma$ do not affect the prediction; `sec:rl` names them but gives no values (code
defaults $\gamma=0.9$, $\alpha=0.5$). In Eq. 26, $s, a, r$ are local (state, action, reward) and
the same letters $\alpha, \gamma$ are reused for the endotaxis parameters below. Model details:
`docs/rl_error_propagation.md`.

---

## 2. Symbol Glossary

### Index symbols

| Symbol | Meaning | Range |
|--------|---------|-------|
| $a$ | Animal index (Eqs. 1–2) | Integer ≥ 1 |
| $b$ | Traverse index (Eqs. 1–2, 6, 24–27) | Positive integer, $b=1$ first traverse |
| $r$, $r'$ | Outbound traverse indices within a session (Eqs. 11, 14) | Positive integer |
| $s$, $s'$ | Homebound traverse indices (Eqs. 12–14); Day 2 session index (Eqs. 4–5); RL state (Eq. 26) | Positive integer |
| $i$, $j$ | Corridor indices (row $i$ = destination, column $j$ = source) | 0–21 |
| $j$, $j'$, $k$ | Gateway neighbours (arrival from $j$, $j'$; exit to $k$) in Eqs. 20–22 | One of $g$ neighbours |
| $k$ | Summation index over gateway neighbours (Eq. 8); generic rate placeholder in Eq. 6 | — |
| $l$ | Next node of the walker (Eq. 15) | node index |
| $m$ | Number of outbound traverses (Eq. 10); mask condition (Eqs. 4–5) | Integer ≥ 0 |
| $n$ | Number of homebound traverses in a session (dimension of $J_{\mathrm{H,H}}$) | Integer ≥ 0 |
| $p$, $q$ | Traverse indices for pairwise similarity (Eq. 9); $q$ also the bout index in Eq. 7 | Integer ≥ 0 |
| $u$, $v$ | Directed-edge state indices of the walker (state $(j\to i)$) | Integer ≥ 0 |
| $\ell$ | Bootstrap replicate index | Integer ≥ 1 |
| $t$ | Corridor-decision index ($c(t)$, Eq. 19); also the corridor-step counter in `fig:algo` C–E | Integer ≥ 1 |
| $\nu$ | Number of gateway exits in one journey (Eq. 22) | Integer ≥ 1 |
| $x$ | Integration variable for $1/\nu = \int_0^1 x^{\nu-1}dx$ and $E[1/\tau]$ | $[0,1]$ |

### Duration model (Eq. 1)

| Symbol | Meaning | Type | Units |
|--------|---------|------|-------|
| $D_{a,b}$ | Traverse duration of animal $a$ on traverse $b$ | Raw data | seconds; capped at 5 s per tile |
| $D_0$ | Fitted initial traverse duration at $b=1$ | Fitted parameter | seconds |
| $D_\infty$ | Fitted asymptotic traverse duration as $b \to \infty$ | Fitted parameter | seconds |
| $\delta$ | Non-negative exponential decay (learning) rate for duration | Fitted parameter | 1/traverse |
| $\xi^D_{a,b}$ | Per-animal per-traverse residual from the population curve | Residual | seconds |
| $\sigma_D^2$ | Assumed residual variance for the duration model | Model assumption | seconds² |

Bounds: $2 \leq D_\infty \leq 60$, $5 \leq D_0 \leq 800$, $0.01 \leq \delta \leq 1$.
Initial values: $D_\infty = 20$, $D_0 = 200$, $\delta = 0.1$.

### Turn-error model (Eq. 2)

| Symbol | Meaning | Type | Units |
|--------|---------|------|-------|
| $E_{a,b}$ | Turn error rate of animal $a$ on traverse $b$ | Raw data | Fraction 0–1 (first-decision per hole: fraction of distinct decision holes whose first shortest-path-corridor crossing turned the wrong way) |
| $E_0$ | Fitted initial turn error rate at $b=1$ | Fitted parameter | Dimensionless |
| $E_\infty$ | Fitted asymptotic turn error rate | Fitted parameter | Dimensionless |
| $\epsilon$ | Non-negative exponential decay (learning) rate for error | Fitted parameter | 1/traverse |
| $\xi^E_{a,b}$ | Per-animal per-traverse residual for the error model | Residual | Dimensionless |
| $\sigma_E^2$ | Assumed residual variance for the error model | Model assumption | Dimensionless |

Bounds: $0.001 \leq E_\infty \leq 0.5$, $0.1 \leq E_0 \leq 1$, $0.01 \leq \epsilon \leq 1$.
Initial values: $E_\infty = 0.1$, $E_0 = 0.5$, $\epsilon = 0.1$.

$E_{a,b}$ is the **first-decision-per-hole, approach-conditioned** rate: for each distinct decision
hole on the shortest path, only the *first* crossing entered on the shortest-path corridor is scored,
and $E_{a,b}$ is the fraction of those first decisions made in the wrong direction. From that approach
exactly two turn outcomes are possible (one correct), so the chance level is exactly 0.5. Scoring one
first decision per hole makes the denominator the geometry-fixed count of distinct decision holes:
reversals that re-cross a hole cannot inflate it, and every traverse is directly comparable. This is
`Bout.count_error`, which scores this measure and no other. The older pooled scorings are not
published and are no longer reachable through it: scoring every crossing gives an endogenous
denominator that reversals inflate, and additionally scoring perpendicular-corridor crossings
counts forced errors whose correct direction is unreachable. Either can still be reconstructed
from `Bout.get_seq_correctness` when a comparison is wanted.

### Relative-magnitude estimates (Eqs. 3–6)

| Symbol | Meaning | Units |
|--------|---------|-------|
| $\theta$ | Any fitted parameter compared across conditions ($D_0, D_\infty, \delta, E_0, E_\infty, \epsilon$) | (as parameter) |
| $\theta_1^{(\ell)}$, $\theta_2^{(\ell)}$ | Replicate-$\ell$ estimates for the two conditions compared (numerator, denominator) | (as parameter) |
| $R_\theta^{(\ell)}$ | Fold-change of $\theta$ between two conditions, per replicate | Ratio |
| $R_{\theta,s,m}^{(\ell)}$ | Day 2/Day 1 ratio for Day 2 session $s$, mask $m$ | Ratio |
| $R_{\theta,\mathrm{median}}^{(\ell)}$ | Median of $R_{\theta,s,m}$ across sessions/masks within a replicate | Ratio |
| $b_{\max}^{(s)}$ | Highest observed traverse number in session $s$ (text only) | Traverse # |
| $b_{\mathrm{late}}$ | Latest traverse number observed in every compared session (44 for the two-day tables) | Traverse # |
| $X_\infty$, $X_0$, $k$ | Generic asymptote, initial value and rate of Eq. 6 ($X = D$ or $E$; $k = \delta$ or $\epsilon$) | (as parameter) |
| $D_{\mathrm{late}}$, $E_{\mathrm{late}}$ | Data-anchored late performance (curve at $b_{\mathrm{late}}$) | seconds / dimensionless |

### Transition matrix and choice ratio (Eqs. 7–8)

| Symbol | Meaning | Units |
|--------|---------|-------|
| $T^{(q)}$ | Directed corridor transition matrix for bout $q$ | 22×22 integer matrix |
| $T^{(q)}_{i,j}$ | Count of $c_j \to c_i$ transitions in bout $q$ (row = destination, column = source) | Count ≥ 0 |
| $c_i$, $c_j$ | Corridor labels | Integer 0–21 |
| $c_\star$ | Bottleneck corridor (fixed by mask geometry; corridor 1) | Integer 0–21 |
| $c_{\mathrm{G}}$ | Gateway: the bottleneck-adjacent corridor where the choice is scored (direction-specific: outbound 19, homebound 12; degree 5) | Integer 0–21 |
| $N_{i,j}$ | Sum of $T^{(q)}_{i,j}$ across all bouts in one journey | Count |
| $R_{\mathrm{G}\to j}$ | Choice ratio at $c_{\mathrm{G}}$ toward $c_j$ (Eq. 8); bottleneck choice ratio $R_{\mathrm{G}\to\star}$ | Fraction 0–1 |
| $n_{\mathrm{G}}$, $n_\star$ | Per-journey exits from $c_{\mathrm{G}}$ and those entering $c_\star$ ($R_{\mathrm{G}\to\star} = n_\star/n_{\mathrm{G}}$) | Count |
| $\mathcal{N}^{+}(c_{\mathrm{G}})$ | Set of corridors reachable in one step from $c_{\mathrm{G}}$ ($\lvert\mathcal{N}^{+}\rvert = 5$) | Set of corridor indices |

### Adjusted Jaccard similarity (Eqs. 9–14)

| Symbol | Meaning | Units |
|--------|---------|-------|
| $J(T^{(p)}, T^{(q)})$ | Adjusted Jaccard similarity between traverses $p$ and $q$ | Dimensionless, 0–1 |
| $\mathbb{I}(\cdot)$ | Indicator function (1 if true, else 0) | — |
| $J_{\mathrm{O,O}}$ | $m \times m$ self-similarity among outbound traverses | Dimensionless matrix |
| $J_{\mathrm{H,H}}$ | $n \times n$ self-similarity among homebound traverses | Dimensionless matrix |
| $J_{\mathrm{O,H'}}$ | $m \times n$ cross-similarity: outbound vs. reversed homebound | Dimensionless matrix |
| $T^{(\mathrm{H'}_s)}$ | Transpose of $T^{(\mathrm{H}_s)}$; converts homebound → outbound direction | 22×22 integer matrix |

### First-order Markov walker (Eqs. 15–19)

| Symbol | Meaning | Units |
|--------|---------|-------|
| $\beta$ | Forward bias of the walker ($1/2$ = memoryless, $1$ = never reverse) | Dimensionless, $(0,1]$ |
| $A$ | Maze adjacency matrix ($A_{li}=1$ if a step $i\to l$ is possible; symmetric) | 0/1 matrix |
| $S$ | Column-stochastic transition matrix over directed-edge states; $S'$ its transient block | — |
| $e$ | Goal (absorbing) node | node index |
| $\tau_u$ | Expected steps to first reach $e$ from state $u$ | steps |
| $\boldsymbol\tau'$ | Transient hitting-time vector | steps |
| $\mathbf F$ | Fundamental matrix $(\mathbf I - S'^\top)^{-1}$ | — |
| $\bar\tau(\beta)$ | Expected completion time from the start node (average over first moves, +1) | steps (corridor or tile transitions) |
| $\tau$, $e$ (per walk) | Length and corridor-error count of one walk (lower-case $e$ here is a count, not the goal node) | steps / count |
| $\mathcal{E}(\beta)$ | Expected corridor errors (distance-increasing steps) | count per traverse |
| $\rho$ | Corridor error **rate** of one walk or traverse, $e/\tau$ | Fraction 0–1 |
| $\langle\rho\rangle(\beta)$ | Walker expectation of $\rho$, $\tfrac12(1-L\,E[1/\tau])$ — the plotted chance line | Fraction (0.40 A, 0.47 D; tile ~0.49) |
| $Q$, $\mathbf s$, $\mathbf r$ | Transient transition block, start distribution, one-step absorption probabilities in $E[1/\tau]$ (this $Q$ is not the RL value table) | — |
| $L$ | Shortest-path length from start to goal | holes |
| $\hat\beta$ | Empirical forward bias (Eq. 19); on the linear track $1-N_{\mathrm{rev}}/N_{\mathrm{dec}}$ | Dimensionless, $(0,1]$ |
| $p_{\mathrm{rev}}(\beta,g)$ | Reversal probability at an interior node of degree $g$ (Eq. 18; distinct from bout index $p$) | Fraction 0–1 |
| $g$ | Node (corridor) degree, $g=\sum_l A_{li}$; $g(t)=\deg(c(t))$ at decision $t$ | Integer ≥ 1 |
| $c(t)$ | Corridor occupied at the $t$-th corridor decision (sequence; vs. label $c_i$) | corridor index |
| $N_{\mathrm{dec}}$ | Number of corridor decisions scored | Count |
| $N_{\mathrm{rev}}$ | Number of reversals ($c(t+1)=c(t-1)$) among those decisions | Count |

### Bottleneck choice null (Eqs. 20–23)

| Symbol | Meaning | Units |
|--------|---------|-------|
| $p^{\mathrm{first}}_j$, $\mathbf p_{\mathrm{first}}$ | Probability that the first gateway arrival is from neighbour $j$ (vector over the $g$ neighbours) | Probability |
| $C_{kj}$ | Probability of exiting to $k$ on an arrival from $j$ (Eq. 20) | Probability |
| $\mathbf c_\star$ | Vector of $C_{\star j}$ over arrival neighbours $j$ | Probability |
| $p^{\mathrm{ret}}_{j'k}$ | After exiting to $k$, probability of next arriving at the gateway from $j'$ | Probability |
| $p^{\mathrm{goal}}_k$ | After exiting to $k$, probability of reaching the goal without returning ($0$ unless $k=\star$) | Probability |
| $M$, $M_\star$ | Return matrix between consecutive arrivals (Eq. 21) and its bottleneck term | $g\times g$ matrix |
| $\pi_\nu$ | Probability that a journey has $\nu$ gateway exits (Eq. 22) | Probability |
| $\mathbf Z(x)$ | Weighted fundamental matrix $(\mathbf I - xM)^{-1}$ | $g\times g$ matrix |
| $\bar R_{\mathrm{G}\to\star}(\beta)$ | Walker-expected per-journey bottleneck choice ratio (Eq. 23) | Fraction (0.30 / 0.32 at $\beta = 0.5$) |

### Endotaxis model parameters (`sec:endo`)

| Symbol | Meaning | Value used |
|--------|---------|-----------|
| $\gamma$ | Gain — controls propagation of activity through the learned map | 0.21 |
| $\theta$ | Threshold — determines when map-cell connections are updated (not the ratio parameter $\theta$ of Eqs. 3–5) | 0.2 |
| $\alpha$ | Goal-learning rate — updates goal-cell synapses after reward | 0.2 |
| decay | Synaptic decay rate — set to 0 to retain connections | 0 |

The endotaxis goal-learning rate $\alpha$ is distinct from the behavioral learning rates
$\delta$ (duration) and $\epsilon$ (turn error), and from the RL learning rate $\alpha$ of Eq. 26.

### Model error-rate predictions (Eqs. 24–27)

Corridor error rate uses $\rho$, turn error rate uses $E$ (matching the reserved data symbols);
where a model predicts the same value for both metrics they are written jointly.

| Symbol | Meaning | Value |
|--------|---------|-------|
| $d$ | Distance to reward at a decision position | holes |
| $\rho_{\text{RL}}(d,b)$, $E_{\text{RL}}(d,b)$ | Model-free RL staircase: corridor / turn error rate (Eq. 27) | $0.5$ if $b \le d$, else $0$ |
| $\rho_{\text{Endo}}(d,b)$, $E_{\text{Endo}}(d,b)$ | Endotaxis Mask A: corridor / turn error rate (Eq. 24) | $0.5$ if $b=1$, else $0$ |
| $\rho_{\text{Endo}}(b)$ | Endotaxis Mask D corridor error rate (Eq. 25) | $\rho(\tfrac12)$ if $b=1$, else $0$ |
| $R_{\text{Endo}}(b)$ | Endotaxis Mask D bottleneck choice ratio (Eq. 25) | $\bar R_{\mathrm{G}\to\star}(\tfrac12)$ (0.30 / 0.32) if $b=1$, else $1$ |
| $Q[s,a]$ | RL action-value table (Eq. 26) | — |

---

## 3. Additional notation

### Maze graph notation

| Notation | Meaning |
|----------|---------|
| $\mathrm{P}_k$ | Path graph with $k$ corridors and $k-1$ holes (P₂ = Mask O, P₁₀ = Masks A/B/C, P₄ = Masks E/F) |
| $\mathrm{K}_{4,4}$ | Complete bipartite graph (biclique), 4+4 corridors, all-to-all connected |
| Mask D graph | $\mathrm{K}_{4,4} + \mathrm{P}_3 + \mathrm{K}_{4,4} + \mathrm{P}_2$ (shortest path 5) |
| Bipartite corridor graph | Corridors split into horizontal (0–10) and vertical (11–21) sets; holes connect only across sets, so every edge changes goal distance by exactly 1 |
| $(x, y, z)$ | Tile coordinates: $x,y \in [0,10]$, $z \in \{0,1\}$ |
| H | Home port location $(0, 5, 0)$ |
| O | Out port location $(5, 9, 1)$ |

### Performance metrics

| Term | Meaning | Units |
|------|---------|-------|
| Time in maze | Session time minus time in the home cage or drinking at the ports (includes immobile time in the maze) | seconds |
| Reward interval | Time between successive rewards (time in maze); the first interval spans the start of the first bout to the first reward | seconds |
| Traverse duration | Active traversal time, capped at 5 s/tile to remove immobility | seconds |
| Turn error rate | Fraction of distinct decision holes whose first shortest-path-corridor crossing turned off the shortest-path direction (first-decision per hole, approach-conditioned; chance 0.5) | Fraction 0–1 |
| Corridor error | Steps into a corridor farther from the goal port | Count per traverse |
| Corridor error rate | Corridor errors divided by corridor steps in the bout ($\rho = e/\tau$) | Fraction 0–1 (walker null $\langle\rho\rangle$: 0.40 A/B/C, 0.47 D) |
| Tile error / tile error rate | Steps (tile resolution) farther from goal: wrong turns, overshooting, backtracking; rate = count / tile steps | Count / fraction (walker null 0.492 A/B/C, 0.495 D) |
| Tiles per corridor | Mean tiles traveled within a single corridor visit | Count |
| Bottleneck choice ratio | $R_{\mathrm{G}\to\star}$ per journey (Eq. 8) | Fraction (walker null 0.30 / 0.32) |
| Change in performance | Mean of the first 10 post-break traverses − mean of the last 10 pre-break traverses (same session pair) | As the metric |
| Relative performance | Mean of a later session's first 10 traverses ÷ the same mouse's Day 1 baseline | Ratio |

### Trajectory vocabulary

| Term | Definition |
|------|-----------|
| Session | A continuous period under one fixed mask configuration. |
| Bout | A trajectory segment that starts and ends at water ports. |
| Traverse | A bout between different ports (H→O or O→H). |
| Sortie | A bout between the same port (H→H or O→O). |
| Journey | All sorties from one port plus the subsequent traverse from that port. |
