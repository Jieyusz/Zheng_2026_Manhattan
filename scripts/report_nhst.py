"""
Standalone, READ-ONLY reviewer-support report: the full null-hypothesis-test table
for every statistical test that reaches a manuscript figure -- test statistic,
degrees of freedom, effect size with 95% confidence interval, and the exact p-value.

Why this exists
---------------
Reviewers asked for effect-size estimates and how they were calculated. This
manuscript has *two* inferential families, and only one of them was documented:

* **Bootstrap ratio claims** -- every "~N x" effect in Results, shown as a forest
  plot of a ratio against a reference line. These were already specified in
  Methods (``sec:exponential``, ``sec:relative``) and in ``docs/ratio_ci_method.md``.
  They are **not** repeated here.
* **Rank tests** -- the Friedman / Kruskal-Wallis / Wilcoxon / Mann-Whitney
  comparisons drawn as significance brackets by ``scripts/plot_*.py``. These
  reported only asterisks or a bare threshold p, with no statistic, no df and no
  effect size. This script supplies them.

All tests are **two-sided** (the repo-wide convention; see ``manhattan_maze/stats.py``)
and **rank-based**, so no normality assumption is made and no normality test is
performed -- the right choice at these sample sizes (n = 4-25).

Degrees of freedom: rank tests (Mann-Whitney U, Wilcoxon signed-rank) have **none**.
Reporting a df for them would be a category error, so the group sizes are given in
their place. Only the omnibus tests carry df = k - 1.

Effect sizes
------------
====================  ==========================================================
Mann-Whitney U        rank-biserial ``r = 2U/(n1*n2) - 1`` (== Cliff's delta);
                      common-language ``A = U/(n1*n2)``; Hodges-Lehmann shift
                      (median of all n1*n2 pairwise between-group differences)
Wilcoxon signed-rank  matched-pairs rank-biserial ``r = (W+ - W-)/(W+ + W-)``;
                      Hodges-Lehmann shift (median of the Walsh averages of the
                      paired differences)
Kruskal-Wallis        ``epsilon^2 = H/(N-1)``; ``eta^2_H = (H-k+1)/(N-k)``
Friedman              Kendall's ``W = chi2/(n*(k-1))``
====================  ==========================================================

Confidence intervals are 95% percentile bootstrap intervals over ``N_BOOT``
resamples, resampling animals/sessions with replacement (pairs resampled jointly
for the within-subject tests). The RNG is seeded (``SEED``) so the table is
reproducible -- unseeded bootstraps are a known drift source in this repo.

This script does not modify anything. It writes ``docs/nhst_report.md``.

PII: the report emits only aggregate statistics. It never reads or prints
Nickname, sex, or age.

Run (from scripts/, in the m_maze env, with the repo on PYTHONPATH):
    python report_nhst.py
"""
import os

import numpy as np
from scipy import stats

from manhattan_maze import utils
import config

SEED = 20260916
N_BOOT = 10000
ALPHA = 0.05

# ---------------------------------------------------------------------------
# Load the figure-data cache (same source the plot scripts render from).
# ---------------------------------------------------------------------------
dd = utils.load_all_figure_data(str(config.SAVE_DIR))
RNG = np.random.default_rng(SEED)


# ---------------------------------------------------------------------------
# Formatting helpers.
# ---------------------------------------------------------------------------
def fmt(x, nd=3):
    """Fixed-point, or ``n/a`` for None/non-finite."""
    if x is None or not np.isfinite(x):
        return "n/a"
    return f"{x:.{nd}f}"


def fmt_p(p):
    """Exact p-value: fixed-point down to 1e-3, scientific below."""
    if p is None or not np.isfinite(p):
        return "n/a"
    return f"{p:.3f}" if p >= 1e-3 else f"{p:.1e}"


def fmt_ci(lo, hi, nd=3):
    if lo is None or not np.isfinite(lo) or not np.isfinite(hi):
        return "n/a"
    if np.isclose(lo, hi):
        return f"[{lo:.{nd}f}, {hi:.{nd}f}] (degenerate)"
    return f"[{lo:.{nd}f}, {hi:.{nd}f}]"


def percentile_ci(vals):
    """95% percentile interval over the finite bootstrap replicates."""
    vals = np.asarray(vals, dtype=float)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return (np.nan, np.nan)
    return (float(np.percentile(vals, 100 * ALPHA / 2)),
            float(np.percentile(vals, 100 * (1 - ALPHA / 2))))


# ---------------------------------------------------------------------------
# Effect-size primitives.
# ---------------------------------------------------------------------------
def rank_biserial_u(u_stat, n1, n2):
    """Rank-biserial correlation from a Mann-Whitney U (== Cliff's delta)."""
    return 2.0 * u_stat / (n1 * n2) - 1.0


def hl_independent(a, b):
    """Hodges-Lehmann shift: median of all pairwise differences a_i - b_j."""
    return float(np.median(np.subtract.outer(a, b)))


def hl_paired(diff):
    """Hodges-Lehmann shift for paired data: median of the Walsh averages."""
    i, j = np.triu_indices(len(diff))  # includes the diagonal (d_i + d_i)/2 = d_i
    return float(np.median((diff[i] + diff[j]) / 2.0))


def signed_rank_sums(diff):
    """``(W+, W-)`` from the nonzero paired differences."""
    nz = diff[diff != 0]
    if nz.size == 0:
        return (np.nan, np.nan)
    r = stats.rankdata(np.abs(nz))
    return (float(r[nz > 0].sum()), float(r[nz < 0].sum()))


def matched_rank_biserial(w_plus, w_minus):
    total = w_plus + w_minus
    return (w_plus - w_minus) / total if total > 0 else np.nan


# ---------------------------------------------------------------------------
# Test blocks. Each returns a dict row for the markdown tables.
# ---------------------------------------------------------------------------
def clean(x):
    x = np.asarray(x, dtype=float)
    return x[~np.isnan(x)]


def mann_whitney_row(panel, label, a, b):
    """Two-sided Mann-Whitney U with rank-biserial r and Hodges-Lehmann shift."""
    a, b = clean(a), clean(b)
    n1, n2 = len(a), len(b)
    res = stats.mannwhitneyu(a, b, alternative="two-sided")
    u1 = float(res.statistic)
    r_rb = rank_biserial_u(u1, n1, n2)
    hl = hl_independent(a, b)

    boot_r, boot_hl = [], []
    for _ in range(N_BOOT):
        aa = RNG.choice(a, n1, replace=True)
        bb = RNG.choice(b, n2, replace=True)
        uu = float(stats.mannwhitneyu(aa, bb, alternative="two-sided").statistic)
        boot_r.append(rank_biserial_u(uu, n1, n2))
        boot_hl.append(hl_independent(aa, bb))
    r_lo, r_hi = percentile_ci(boot_r)
    h_lo, h_hi = percentile_ci(boot_hl)

    return {
        "panel": panel, "comparison": label, "test": "Mann-Whitney U",
        "stat": f"U = {u1:.1f}", "n": f"{n1}, {n2}", "df": "none (rank test)",
        "p": fmt_p(res.pvalue),
        "effect": f"r = {fmt(r_rb)} {fmt_ci(r_lo, r_hi)}",
        "cles": fmt(u1 / (n1 * n2)),
        "shift": f"{fmt(hl)} {fmt_ci(h_lo, h_hi)}",
        "medians": f"{fmt(np.median(a))} vs {fmt(np.median(b))}",
    }


def wilcoxon_row(panel, label, a, b):
    """Two-sided paired Wilcoxon with matched-pairs r and Hodges-Lehmann shift."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    keep = ~(np.isnan(a) | np.isnan(b))
    a, b = a[keep], b[keep]
    n = len(a)
    diff = a - b
    w_plus, w_minus = signed_rank_sums(diff)
    res = stats.wilcoxon(a, b, alternative="two-sided")
    r_rb = matched_rank_biserial(w_plus, w_minus)
    hl = hl_paired(diff)

    boot_r, boot_hl = [], []
    for _ in range(N_BOOT):
        dd_b = diff[RNG.integers(0, n, n)]
        wp, wm = signed_rank_sums(dd_b)
        if not np.isfinite(wp):
            continue
        boot_r.append(matched_rank_biserial(wp, wm))
        boot_hl.append(hl_paired(dd_b))
    r_lo, r_hi = percentile_ci(boot_r)
    h_lo, h_hi = percentile_ci(boot_hl)

    return {
        "panel": panel, "comparison": label, "test": "Wilcoxon signed-rank",
        "stat": f"W+ = {w_plus:.0f}, W- = {w_minus:.0f}",
        "n": f"{n} pairs", "df": "none (rank test)", "p": fmt_p(res.pvalue),
        "effect": f"r = {fmt(r_rb)} {fmt_ci(r_lo, r_hi)}",
        "cles": "-",
        "shift": f"{fmt(hl)} {fmt_ci(h_lo, h_hi)}",
        "medians": f"{fmt(np.median(a))} vs {fmt(np.median(b))}",
    }


def kruskal_row(panel, data_dict):
    """Kruskal-Wallis omnibus with epsilon^2 (bootstrap CI) and eta^2_H."""
    arrs = [clean(v) for v in data_dict.values()]
    k = len(arrs)
    n_total = sum(len(x) for x in arrs)
    h_stat, p = stats.kruskal(*arrs)
    eps2 = h_stat / (n_total - 1)

    boot = []
    for _ in range(N_BOOT):
        rs = [RNG.choice(x, len(x), replace=True) for x in arrs]
        try:
            boot.append(stats.kruskal(*rs)[0] / (n_total - 1))
        except ValueError:  # every resample identical -> H undefined
            continue
    lo, hi = percentile_ci(boot)

    return {
        "panel": panel, "test": "Kruskal-Wallis",
        "stat": f"H = {h_stat:.3f}", "df": str(k - 1), "n": f"N = {n_total}",
        "p": fmt_p(p),
        "effect": f"epsilon^2 = {fmt(eps2)} {fmt_ci(lo, hi)}",
        "extra": f"eta^2_H = {fmt((h_stat - k + 1) / (n_total - k))}",
        "gate": "OPEN" if p < 0.05 else "CLOSED",
        "open": p < 0.05,
    }


def friedman_row(panel, data_dict):
    """Friedman omnibus with Kendall's W (bootstrap CI)."""
    arrs = [np.asarray(v, dtype=float) for v in data_dict.values()]
    k = len(arrs)
    n = len(arrs[0])
    chi2, p = stats.friedmanchisquare(*arrs)
    kendall_w = chi2 / (n * (k - 1))

    rows = np.column_stack(arrs)
    boot = []
    for _ in range(N_BOOT):
        s = RNG.integers(0, n, n)
        try:
            c = stats.friedmanchisquare(*[rows[s, i] for i in range(k)])[0]
            boot.append(c / (n * (k - 1)))
        except ValueError:
            continue
    lo, hi = percentile_ci(boot)

    return {
        "panel": panel, "test": "Friedman",
        "stat": f"chi2 = {chi2:.3f}", "df": str(k - 1), "n": f"n = {n}",
        "p": fmt_p(p),
        "effect": f"Kendall W = {fmt(kendall_w)} {fmt_ci(lo, hi)}",
        "extra": "-",
        "gate": "OPEN" if p < 0.05 else "CLOSED",
        "open": p < 0.05,
    }


def pairwise_rows(panel, data_dict, paired):
    """All i<j pairs, mirroring the loop order in ``manhattan_maze/stats.py``."""
    keys = list(data_dict)
    out = []
    row_fn = wilcoxon_row if paired else mann_whitney_row
    for i, k1 in enumerate(keys):
        for j, k2 in enumerate(keys):
            if i < j:
                out.append(row_fn(panel, f"{k1} vs {k2}", data_dict[k1], data_dict[k2]))
    return out


# ---------------------------------------------------------------------------
# Panel definitions -- each mirrors the data prep in the matching plot script.
# ---------------------------------------------------------------------------
def similarity_dict(key):
    """Complete-case per-animal similarity, as the Friedman panels prepare it."""
    arr = utils.drop_incomplete_rows(np.array(dd[key]))
    return {lab: arr[:, i] for i, lab in enumerate(config.SIMILARITY_LATEX)}


def mean_similarity(genotype):
    """Per-animal similarity averaged over the three groups (plot_d_gen_supp.py).

    Listwise-complete, matching that panel: an animal scored on $J_{O,H'}$ alone
    would otherwise enter as a one-group mean.
    """
    per_animal = np.array(dd[f"{genotype} D average traverse similarity"])
    return utils.drop_incomplete_rows(per_animal).mean(axis=1)


def collect():
    """Run every live figure test. Returns ``(omnibus_rows, pairwise_rows)``."""
    omnibus, pairwise = [], []

    # fig:ac_rapid C -- plot_ac_rapid.py: 2 groups, so no omnibus gate.  The panel compares
    # Acortical against the POOLED control group (sibling + wildtype), so pool here too:
    # testing against Wildtype alone reports a different comparison than the plotted asterisk.
    pooled_tpc, _ = utils.pool_by_prefix(dd, config.POOLED_CONTROL_SOURCES,
                                         "Mask A tiles per corridor")
    tpc_a = {"Acortical": dd["Acortical Mask A tiles per corridor"],
             config.POOLED_CONTROL_LABEL: pooled_tpc}
    pairwise += pairwise_rows("fig:ac_rapid C", tpc_a, paired=False)

    # fig:ac_oa_supp A -- plot_ac_oa_supp.py: 3 genotypes, Kruskal-gated.
    tpc_o = utils.select_by_prefix(dd, config.GENOTYPES, "Mask O tiles per corridor")
    row = kruskal_row("fig:ac_oa_supp A", tpc_o)
    omnibus.append(row)
    if row["open"]:
        pairwise += pairwise_rows("fig:ac_oa_supp A", tpc_o, paired=False)

    # fig:ac_mem_gen I -- plot_ac_mem_gen.py: acortical split by learner status.
    tpc_d = utils.select_by_prefix(dd, config.GENOTYPES[:2],
                                   "Mask D tiles per corridor")
    mem = {"Acor. -": [t for j, t in tpc_d["Acortical"] if j == 0],
           "Acor. +": [t for j, t in tpc_d["Acortical"] if j == 1],
           "Sibling": tpc_d["Sibling"]}
    row = kruskal_row("fig:ac_mem_gen I", mem)
    omnibus.append(row)
    if row["open"]:
        pairwise += pairwise_rows("fig:ac_mem_gen I", mem, paired=False)

    # fig:d_motif B -- plot_d_motif.py: wildtype route similarity, Friedman-gated.
    wt_sims = similarity_dict("Wildtype D average traverse similarity")
    row = friedman_row("fig:d_motif B", wt_sims)
    omnibus.append(row)
    if row["open"]:
        pairwise += pairwise_rows("fig:d_motif B", wt_sims, paired=True)

    # fig:ac_d_supp E -- plot_d_gen_supp.py: acortical route similarity.
    ac_sims = similarity_dict("Acortical D average traverse similarity")
    row = friedman_row("fig:ac_d_supp E", ac_sims)
    omnibus.append(row)
    if row["open"]:
        pairwise += pairwise_rows("fig:ac_d_supp E", ac_sims, paired=True)

    # fig:ac_d_supp F -- plot_d_gen_supp.py: mean similarity across genotypes.
    by_genotype = {gt: mean_similarity(gt) for gt in config.GENOTYPES}
    row = kruskal_row("fig:ac_d_supp F", by_genotype)
    omnibus.append(row)
    if row["open"]:
        pairwise += pairwise_rows("fig:ac_d_supp F", by_genotype, paired=False)

    # fig:north B and C -- plot_single_north.py: 2 groups each, no omnibus gate.
    for panel, key in [("fig:north B", "Wildtype A sortie count by direction"),
                       ("fig:north C", "Single north pooled sortie count by direction")]:
        arr = dd[key]
        arr = utils.drop_incomplete_rows(arr)  # listwise deletion, as the panel does
        pairwise += pairwise_rows(panel, {"H-H": arr[:, 0], "O-O": arr[:, 1]},
                                  paired=True)

    return omnibus, pairwise


# ---------------------------------------------------------------------------
# Markdown assembly.
# ---------------------------------------------------------------------------
def header():
    return [
        "# Null-hypothesis tests: statistic, df, effect size, CI, exact p",
        "",
        "Generated by `scripts/report_nhst.py` (read-only) from the artifacts in "
        "`data/figure_data/`. Regenerate those first if the cohort has changed.",
        "",
        "Every test below is **two-sided** and **rank-based**. Because the tests operate "
        "on ranks, no normality assumption is made and no normality test was performed "
        "-- the appropriate choice at these sample sizes (n = 4-25).",
        "",
        "**Degrees of freedom.** Mann-Whitney U and Wilcoxon signed-rank are rank tests "
        "and have *no* degrees of freedom; the group sizes are reported in their place. "
        "Only the omnibus tests carry df = k - 1.",
        "",
        "**Multiplicity.** Pairwise comparisons run only when the omnibus test reaches "
        "p < 0.05 (Fisher-LSD-style gating, implemented in `manhattan_maze/stats.py`); "
        "pairwise p-values are otherwise uncorrected. Two-group panels have no omnibus "
        "gate because the wrapper runs the pairwise test directly.",
        "",
        f"**Confidence intervals.** 95% percentile bootstrap, {N_BOOT:,} resamples, "
        f"seed {SEED}. Animals/sessions are resampled with replacement; pairs are "
        "resampled jointly for the within-subject tests.",
        "",
        "Effect sizes for the bootstrap **ratio** claims (every \"~N x\" effect in "
        "Results) are a separate family and are documented in `docs/ratio_ci_method.md` "
        "and Methods `sec:exponential` / `sec:relative`; they are not repeated here. "
        "Cohort sizes per panel: `docs/panel_n_report.md`.",
        "",
    ]


def omnibus_section(rows):
    md = ["## Omnibus tests", "",
          "| Panel | Test | Statistic | df | N | p | Effect size [95% CI] | Also | Gate |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['panel']} | {r['test']} | {r['stat']} | {r['df']} | {r['n']} "
                  f"| {r['p']} | {r['effect']} | {r['extra']} | {r['gate']} |")
    md += ["", "The gate is the omnibus significance test (p < 0.05) that decides whether a "
               "post-hoc is run at all: a CLOSED gate means no pairwise comparison was computed.",
           "",
           "An OPEN gate does not guarantee the panel *draws* the pairwise result. "
           "`fig:d_motif` B plots the omnibus only: at n = 5 the two-sided Wilcoxon "
           "signed-rank p cannot fall below 2/2**5 = 0.0625, so all three pairs are \"ns\" by "
           "construction and annotating them would report that floor as a null result. The "
           "comparisons are kept below as the internal record.", ""]
    return md


def pairwise_section(rows):
    md = ["## Pairwise comparisons", "",
          "| Panel | Comparison | Test | Statistic | n | df | p | "
          "Effect size [95% CI] | Hodges-Lehmann shift [95% CI] | Medians |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['panel']} | {r['comparison']} | {r['test']} | {r['stat']} "
                  f"| {r['n']} | {r['df']} | {r['p']} | {r['effect']} | {r['shift']} "
                  f"| {r['medians']} |")
    md.append("")
    return md


def caveats():
    return [
        "## Caveats that belong in the manuscript, not just here",
        "",
        "1. **Rank-biserial r saturates at +/-1.** When every paired difference shares a "
        "sign, each bootstrap resample does too, so the interval collapses to a point "
        "(marked *degenerate* above). In those panels the **Hodges-Lehmann shift** is "
        "the informative effect size -- it is in the reader's own units and its interval "
        "stays meaningful.",
        "2. **epsilon^2 and Kendall's W intervals are not significance tests.** Both "
        "statistics are non-negative by construction, so their percentile intervals "
        "exclude 0 even when p is far from significant. Read the p-value for the test "
        "and the interval only as a magnitude range.",
        "3. **Hodges-Lehmann intervals are wide and can be strongly asymmetric at small "
        "n.** That is the honest consequence of the sample size; report the interval "
        "rather than the point estimate alone.",
        "4. **Exact small-sample floors.** With n = 5 matched observations the smallest "
        "attainable two-sided Wilcoxon p is 0.0625, so those pairwise comparisons cannot "
        "reach alpha = 0.05 at that sample size regardless of effect magnitude. An 'ns' "
        "there is a statement about n, not about biology.",
        "",
    ]


def main():
    omnibus, pairwise = collect()

    md = header()
    md += omnibus_section(omnibus)
    md += pairwise_section(pairwise)
    md += caveats()

    out_dir = config.DATA_DIR.parent / "docs"  # repo-root/docs
    os.makedirs(out_dir, exist_ok=True)
    out_path = out_dir / "nhst_report.md"
    with open(out_path, "w") as f:
        f.write("\n".join(md))
    print(f"Wrote {out_path}")
    print(f"  {len(omnibus)} omnibus test(s), {len(pairwise)} pairwise comparison(s).")
    closed = [r["panel"] for r in omnibus if not r["open"]]
    if closed:
        print(f"  Gate CLOSED (no pairwise plotted): {', '.join(closed)}")


if __name__ == "__main__":
    main()
