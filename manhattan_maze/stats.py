"""Nonparametric group statistics (Friedman/Kruskal/Wilcoxon/Mann-Whitney) and helpers.

Split out of utils.py; see docs.

All figure tests in this project are **two-sided** -- every ``alternative`` argument below
is left at its ``"two-sided"`` default by the ``scripts/plot_*.py`` callers.  See the
``alternative`` notes on the pairwise helpers before overriding that.
"""
import pandas as pd
from scipy import stats

__all__ = ['friedman_with_pairwise_wilcoxon', 'kruskal_with_pairwise_mann_whitney', 'pairwise_wilcoxon_signed_rank_test', 'pairwise_mann_whitney_u_test']


def friedman_with_pairwise_wilcoxon(data_dict, **kwargs):
    """
    Friedman test followed by pairwise Wilcoxon signed-rank tests.

    For exactly two groups, skips Friedman and runs pairwise Wilcoxon directly.
    For three or more groups, runs Friedman first and performs pairwise tests
    only if the omnibus p-value < 0.05.

    Parameters
    ----------
    data_dict : dict of {str: array-like}
        Keys are group labels; values are matched (within-subject) 1-D arrays.
        Arrays are truncated to the length of the shortest group before testing.
    **kwargs
        Additional keyword arguments forwarded to
        :func:`pairwise_wilcoxon_signed_rank_test`.

    Returns
    -------
    friedman_stat : float or None
        Friedman test statistic; None when only two groups.
    friedman_p : float or None
        Friedman p-value; None when only two groups.
    pairwise_results : pd.DataFrame or None
        Output of :func:`pairwise_wilcoxon_signed_rank_test`, or None if
        Friedman was not significant.
    """
    vals = list(data_dict.values())
    if len(vals) == 2:
        pairwise_results = pairwise_wilcoxon_signed_rank_test(data_dict, **kwargs)
        return None, None, pairwise_results
    else:
        # make sure the array size is the same
        array_size = min([len(v) for v in vals])
        neat_dict = {key:val[:array_size] for key, val in data_dict.items()}
        neat_vals = list(neat_dict.values())
        friedman_stat, friedman_p = stats.friedmanchisquare(*neat_vals)
        if friedman_p < 0.05:
            pairwise_results = pairwise_wilcoxon_signed_rank_test(neat_dict, **kwargs)
            return friedman_stat, friedman_p, pairwise_results
        else:
            return friedman_stat, friedman_p, None


def kruskal_with_pairwise_mann_whitney(data_dict, **kwargs):
    """
    Kruskal-Wallis test followed by pairwise Mann-Whitney U tests.

    For exactly two groups, skips Kruskal-Wallis and runs pairwise Mann-Whitney
    directly.  For three or more groups, runs Kruskal-Wallis first and performs
    pairwise tests only if the omnibus p-value < 0.05.

    Parameters
    ----------
    data_dict : dict of {str: array-like}
        Keys are group labels; values are independent 1-D data arrays.
    **kwargs
        Additional keyword arguments forwarded to
        :func:`pairwise_mann_whitney_u_test`.

    Returns
    -------
    kruskal_stat : float or None
        Kruskal-Wallis H statistic; None when only two groups.
    kruskal_p : float or None
        Kruskal-Wallis p-value; None when only two groups.
    pairwise_results : pd.DataFrame or None
        Output of :func:`pairwise_mann_whitney_u_test`, or None if Kruskal was
        not significant.
    """
    # Perform Kruskal-Wallis test
    vals = list(data_dict.values())
    if len(vals) == 2:
        # only one pair, return mann_whitney_u_test results:
        pairwise_results = pairwise_mann_whitney_u_test(data_dict, **kwargs)
        return None, None, pairwise_results
    else:
        kruskal_stat, kruskal_p = stats.kruskal(*vals)
        # If the Kruskal-Wallis test is significant, perform pairwise comparisons
        if kruskal_p < 0.05:
            pairwise_results = pairwise_mann_whitney_u_test(data_dict, **kwargs)
            return kruskal_stat, kruskal_p, pairwise_results
        else:
            return kruskal_stat, kruskal_p, None




def pairwise_wilcoxon_signed_rank_test(data_dict, alternative="two-sided"):
    """
    Perform all pairwise Wilcoxon signed-rank tests between groups.

    Parameters
    ----------
    data_dict : dict of {any: array-like}
        Keys are group labels; values are matched (within-subject) 1-D arrays
        of equal length.
    alternative : {'two-sided', 'greater', 'less'}, default 'two-sided'

    Returns
    -------
    pd.DataFrame
        Columns: ``group1``, ``group2``, ``u_stat``, ``p_value``.  One row per
        unique pair (i < j).
    """
    pairwise_results = []
    group_names = list(data_dict.keys())
    for i, key1 in enumerate(group_names):
        for j, key2 in enumerate(group_names):
            if i >= j:
                continue
            u_stat, p_value = stats.wilcoxon(data_dict[key1], data_dict[key2],
                                                 alternative=alternative,)
            pairwise_results.append({
                'group1': key1,
                'group2': key2,
                'u_stat': u_stat,
                'p_value': p_value
            })
    return pd.DataFrame(pairwise_results)


def pairwise_mann_whitney_u_test(data_dict, alternative='two-sided', nan_policy="omit"):
    """
    Perform all pairwise Mann-Whitney U tests between groups.

    Parameters
    ----------
    data_dict : dict of {any: array-like}
        Keys are group labels; values are independent 1-D data arrays.
    alternative : {'two-sided', 'greater', 'less'}, default 'two-sided'
    nan_policy : {'omit', 'propagate', 'raise'}, default 'omit'
        How to handle NaN values.

    Returns
    -------
    pd.DataFrame
        Columns: ``group1``, ``group2``, ``u_stat``, ``p_value``.  One row per
        unique pair (i < j).
    """
    pairwise_results = []
    group_names = list(data_dict.keys())
    for i, key1 in enumerate(group_names):
        for j, key2 in enumerate(group_names):
            if i >= j:
                continue
            u_stat, p_value = stats.mannwhitneyu(data_dict[key1], data_dict[key2],
                                                 alternative=alternative, nan_policy=nan_policy)
            pairwise_results.append({
                'group1': key1,
                'group2': key2,
                'u_stat': u_stat,
                'p_value': p_value
            })
    return pd.DataFrame(pairwise_results)

