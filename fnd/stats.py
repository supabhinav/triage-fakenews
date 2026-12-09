"""Paired significance tests used in the paper (seed-ensembled predictions on the same posts)."""
import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score


def paired_bootstrap(y, p_a, p_b, metric='acc', n=2000, seed=0, thr=0.5, clusters=None):
    """Bootstrap of metric(a) - metric(b). Returns (mean diff, 2.5%, 97.5%, one-sided p for diff <= 0).
    clusters: optional array of group ids (e.g. MediaEval events) -> cluster bootstrap."""
    y, p_a, p_b = map(np.asarray, (y, p_a, p_b)); rng = np.random.default_rng(seed)
    f = (lambda yy, pp: ((pp >= thr) == yy).mean()) if metric == 'acc' else roc_auc_score
    if clusters is None:
        draws = rng.integers(0, len(y), (n, len(y)))
    else:
        groups = {g: np.where(np.asarray(clusters) == g)[0] for g in np.unique(clusters)}; keys = list(groups)
        draws = [np.concatenate([groups[keys[k]] for k in rng.integers(0, len(keys), len(keys))]) for _ in range(n)]
    d = np.array([f(y[i], p_a[i]) - f(y[i], p_b[i]) for i in draws])
    return d.mean(), np.percentile(d, 2.5), np.percentile(d, 97.5), (d <= 0).mean()


def mcnemar(y, p_a, p_b, thr=0.5):
    """Exact McNemar test on the discordant pairs. Returns (a right / b wrong, a wrong / b right, p)."""
    y = np.asarray(y); ca = (np.asarray(p_a) >= thr) == y; cb = (np.asarray(p_b) >= thr) == y
    n01, n10 = int((ca & ~cb).sum()), int((~ca & cb).sum())
    return n01, n10, (binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0)
