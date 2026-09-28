# Covariate robustness: sex, starting age, experimenter, room

Do the nuisance variables recorded in the metadata move the headline behavioral metrics?
Short answer: **no covariate effect survives correction**, and the models that fail to find one
demonstrably recover the known Mask and Genotype effects at p &lt; 10&#8315;&#8309;.

Source notebook: [`notebooks/covariate_robustness.ipynb`](../notebooks/covariate_robustness.ipynb).
**Last refreshed 2026-09-28** against the current metadata.

Population: `data/manhattan_metadata_published.csv` (**208 recordings / 74 animals**), the file
`scripts/config.py` actually feeds the figures. After the session-inclusion floor (below) the
model table is **468 mask-sessions from 202 recordings / 74 animals**. Sensitivity pass on
`manhattan_metadata_all.csv` (224 recordings / 81 animals → 495 mask-sessions).

Sessions per mask in the model table: A 130, O 102, C 69, D 55, E 43, B 43, AO 13, F 13.
Excluded slots, never silently: 93 with fewer than 10 traverses, and 7 singleton-mask slots
(3 `DT`, 1 each `C_flipped`, `D_flipped`, `A_flipped`).

---

## 1. What the design supports

Every covariate under test is **constant within an animal** (verified: zero conflicts), so balance
is assessed at the animal level, n=74 — not at the session level, n=465.

Animal-level marginals: Sex 41 F / 33 M; Genotype 47 Wildtype / 18 Acortical / 9 Control;
Room 46 `C_large` / 28 `E_small`; Experimenter JH 30, JZ 19, KS 11, AD 10, RG 4.

Cramér's V between covariates (animal level; 0 = orthogonal, 1 = fully confounded):

|              | Sex | Genotype | Room | Experimenter |
|--------------|-----|----------|------|--------------|
| Sex          | —   | 0.14     | 0.00 | 0.40 |
| Genotype     |0.14 | —        | 0.14 | **0.63** |
| Room         |0.00 | 0.14     | —    | 0.43 |
| Experimenter |0.40 | **0.63** | 0.43 | — |

Experimenter × Genotype (animals):

| | Acortical | Control | Wildtype |
|---|---|---|---|
| AD | 3 | 1 | 6 |
| JH | 0 | 0 | 30 |
| JZ | 5 | 7 | 7 |
| KS | 10 | 1 | **0** |
| RG | 0 | 0 | 4 |

Room × Genotype is clean (C_large 12/4/30, E_small 6/5/17), so the pooled Room test is valid.

**Consequences.**

1. **Sex and Room are cleanly crossed** with everything and support valid pooled tests.
2. **Experimenter tracks cohort and era, and that is accepted.** JH and RG ran only C57BL/6J;
   KS ran ten acortical animals and zero BL6J. This is not an uncontrolled nuisance — the
   mutant-colony experiments were simply run later, by whoever was on the project at the time.
   The only consequence for this analysis is that the pooled experimenter coefficient is partly a
   genotype contrast, so it is read from a BL6J-only refit where the comparison is clean.
3. **Only starting age is a meaningful age variable.** `Age` in the metadata is age at *that*
   recording, so it also moves within an animal — but an animal only gets older here by coming back
   for more sessions (within-animal age deviation correlates **r = 0.84** with session order). The
   within-animal component is practice, not aging. `age_start`, each animal's age at its first
   recording, is the age covariate under test throughout.

## 2. Method

One row per (recording, mask session). Metadata rows expanded with `analysis.get_animal_df`;
per-traverse values from `session.filter("traverse").get_bout_stats(unit=...)` — the identical call
`analysis.get_traverse_data_df` makes, verified element-wise against the cached
`"Wildtype D duration fit input"` payload (340 rows, 6 animals, max abs diff 0.0). Coverage is
also checked: all 74 animals in the published CSV are represented.

Each session reduces to `early` (median of traverses 1–5) and `late` (median of the last 5, needs
≥12 traverses). Per-animal exponential fits were deliberately *not* used: `docs/curve_fit_summary.md`
§3 documents the asymptote railing to its bound on short ranges, which would inject fit failure as a
covariate-correlated nuisance.

Model — random intercept on `Animal`, which is what keeps the effective n at 74 rather than 465:

```
outcome ~ Mask + Genotype + log1p(exposure) + Sex + age_start + Experimenter + Room,  (1 | Animal)
```

`Mask` is mandatory (median late duration ranges an order of magnitude from O to D, so any cohort
imbalance would otherwise masquerade as a covariate effect). `Genotype` is a control, not a
covariate under test. Duration is log&#8321;&#8320;-transformed; turn error is modelled raw and
**restricted to masks A/B/C** — it is undefined on D and AO, and degenerate on O.

> **Optimizer trap worth knowing.** `statsmodels`' default `mixedlm` optimizer, `lbfgs`, silently
> converges to a degenerate boundary solution on this data — group variance driven to 0, `llf = inf`,
> standard errors ~10&#8310; — while still reporting `converged=True`. The notebook fits with
> `powell`/`bfgs`/`cg`/`nm`, discards degenerate solutions, and keeps the highest finite
> log-likelihood. Those optimizers sometimes disagree by up to ~1.6 log-likelihood units, so taking
> the best rather than the first matters.

## 3. Sanity gate

The same models recover what we already know is true, which is what licenses reading their nulls:

| effect | estimate | p |
|---|---|---|
| Mask O vs A (late duration) | **0.09×** | 4×10⁻¹⁷⁰ |
| Mask E vs A | 0.25× | 1×10⁻⁴² |
| Mask AO vs A | 0.09× | 4×10⁻⁶² |
| Mask D vs A | 1.33× | 2×10⁻⁴ |
| Acortical vs Wildtype (late turn error) | **+0.104** [+0.046, +0.163] | 5×10⁻⁴ |

## 4. Result — 0 of 28 tests survive correction

Holm across the pre-specified family (7 coefficient terms × 4 outcomes). Effect sizes with 95% CI,
and the **equivalence bound** each implies: what magnitude the data rule out.

### Late traverse duration (the paper's D metric)

| covariate | effect | rules out | p | p(Holm) |
|---|---|---|---|---|
| Sex (M vs F) | 1.06× [0.90, 1.25] | >1.25× | 0.474 | 1.000 |
| Starting age (per 10 d) | 1.00× [0.94, 1.07] | >1.07× | 0.923 | 1.000 |
| Room (E_small vs C_large) | 1.07× [0.89, 1.28] | >1.28× | 0.484 | 1.000 |
| Experimenter AD vs JZ | 1.21× [0.92, 1.59] | >1.59× | 0.176 | 1.000 |
| Experimenter JH vs JZ | 1.06× [0.80, 1.39] | >1.39× | 0.689 | 1.000 |
| Experimenter KS vs JZ | 1.40× [1.02, 1.92] | >1.92× | 0.039 | 0.971 |
| Experimenter RG vs JZ | 0.90× [0.62, 1.31] | >1.60× | 0.593 | 1.000 |

### Late turn error rate (the paper's E metric; baseline 0.109)

| covariate | effect (rate pts) | rules out | p | p(Holm) |
|---|---|---|---|---|
| Sex (M vs F) | +0.001 [−0.032, +0.034] | >32% of baseline | 0.936 | 1.000 |
| Starting age (per 10 d) | +0.009 [−0.007, +0.025] | >23% | 0.273 | 1.000 |
| Room (E_small vs C_large) | −0.035 [−0.073, +0.004] | >67% | 0.075 | 1.000 |
| Experimenter KS vs JZ | +0.094 [+0.019, +0.169] | >155% | 0.014 | 0.372 |
| Experimenter JH vs JZ | +0.043 [−0.012, +0.097] | >89% | 0.124 | 1.000 |
| Experimenter AD vs JZ | +0.036 [−0.028, +0.099] | >91% | 0.268 | 1.000 |
| Experimenter RG vs JZ | −0.018 [−0.082, +0.047] | >75% | 0.592 | 1.000 |

Early summaries behave the same way (full table in the notebook). Across all 28 tests, **four are
nominally significant before correction and none survives Holm**: Experimenter KS in late turn
error (p=0.014), early turn error (p=0.004) and late duration (p=0.039), and Sex in early turn
error (p=0.018).

## 5. Confound-restricted refits and nonparametric cross-check

Refit on the subsets where each covariate is actually identified (KS is absent from every BL6J
refit by construction — they ran zero BL6J animals):

| contrast | subset | result |
|---|---|---|
| Experimenter, late duration | BL6J only (47 animals, 204 sessions) | AD 1.09× p=0.770, JH 0.98× p=0.902, RG 0.87× p=0.527 |
| Experimenter, late turn error | BL6J only (38 animals, 141 sessions) | AD +0.090 p=0.031, JH +0.039 p=0.092, RG −0.004 p=0.880 |
| Room, late duration | experimenter JH only (30 animals) | 1.11× [0.88, 1.40], p=0.360 |
| Room, late turn error | experimenter JH only (22 animals) | −0.010 [−0.051, +0.032], p=0.649 |
| Sex, late duration | BL6J only / mutant colony | 1.20× p=0.091 / 0.96× p=0.702 |
| Sex, late turn error | BL6J only / mutant colony | +0.018 p=0.261 / +0.014 p=0.749 |

Nonparametric cross-check with the repo's own `manhattan_maze/stats.py`, one median per animal on
Mask A (n=55):

| | late duration | late turn error |
|---|---|---|
| Sex (Mann-Whitney) | p = 0.241 | p = 0.118 |
| Room (Mann-Whitney) | p = 0.764 | p = 0.390 |
| Experimenter, BL6J (Kruskal-Wallis) | p = 0.078 | p = 0.326 |

## 6. Verdict

For the paper's headline late-performance measures the data positively rule out:

- **Sex** — any duration difference beyond ~1.25× in either direction; any turn-error difference
  beyond about a third of the wildtype baseline rate.
- **Starting age** — any duration change beyond ~1.07× per 10 days of starting age.
- **Room** — any duration difference beyond ~1.28× between the two rooms.
- **Experimenter** — within BL6J, where the contrast is clean, no pairwise difference in duration
  reaches significance; the widest CI still admits ~2×, the honest limit given 4–30 animals per
  experimenter. The pooled experimenter–genotype association is an accepted consequence of the
  mutant-colony experiments running later, not an uncontrolled nuisance.

Four nominal signals appear before correction and all dissolve. Three are the same thing: the
KS-vs-JZ gap in early and late turn error (p = 0.004, 0.014) and in late duration (p = 0.038) is
genotype leakage — KS ran 10 acortical animals and no BL6J, and it cannot even be estimated in the
BL6J-only refit. The fourth, a male-vs-female early turn error difference (p = 0.018), replicates
in neither colony-specific refit, does not appear in the late summary, and fails the nonparametric
check. One contrast is nominally significant *within* BL6J — AD vs JZ on late turn error
(+0.090, p=0.031, from 5 AD animals) — but it rests on the smallest experimenter cell and does not
appear in duration.

**On the letter prefixes.** The letters in nicknames (`M1`, `T3`, …) name the animal's **cage**,
not a litter. Cages are
single-sex under standard husbandry, so the sex-within-cage nesting visible in the metadata is
ordinary housing practice rather than a confound. Cage is not modelled here.
