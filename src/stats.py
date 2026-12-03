"""Paired statistics for method comparison."""
from typing import Dict, List, Sequence

import numpy as np
from scipy.stats import wilcoxon


def holm(pvals: Sequence[float]) -> List[float]:
    """Holm-Bonferroni adjusted p-values (monotone)."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        val = min(1.0, (m - rank) * p[i])
        running = max(running, val)
        adj[i] = running
    return adj.tolist()


def paired_wilcoxon(a: Sequence[float], b: Sequence[float]) -> Dict[str, float]:
    """Two-sided Wilcoxon signed-rank on paired per-case values (NaNs dropped pairwise)."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    ok = ~(np.isnan(a) | np.isnan(b))
    a, b = a[ok], b[ok]
    if a.size < 5 or np.allclose(a, b):
        return {"n": int(a.size), "median_diff": float(np.median(a - b)) if a.size else float("nan"), "p": float("nan")}
    stat, p = wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
    return {"n": int(a.size), "median_diff": float(np.median(a - b)), "p": float(p)}
