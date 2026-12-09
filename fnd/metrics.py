"""Metrics used throughout the paper. Fake = positive class; threshold 0.5 unless stated."""
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score


def metrics(y_true, p_fake, thr=0.5):
    y = np.asarray(y_true); p = np.asarray(p_fake, dtype=float); yp = (p >= thr).astype(int)
    out = dict(acc=accuracy_score(y, yp), precision=precision_score(y, yp, zero_division=0),
               recall=recall_score(y, yp, zero_division=0), f1=f1_score(y, yp, zero_division=0),
               macro_f1=f1_score(y, yp, average='macro', zero_division=0))
    out['auc'] = roc_auc_score(y, p) if len(set(y.tolist())) > 1 else float('nan')
    return out


def ece(y_true, p_fake, bins=15):
    """Expected calibration error, equal-width bins on p(fake)."""
    y = np.asarray(y_true); p = np.asarray(p_fake, dtype=float)
    edges = np.linspace(0, 1, bins + 1); idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1); e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any(): e += m.mean() * abs(y[m].mean() - p[m].mean())
    return e


def logit(p, eps=1e-6):
    p = np.clip(np.asarray(p, dtype=np.float64), eps, 1 - eps)
    return np.log(p / (1 - p))
