# Limitation fix: calibrate zero-shot scores on a small labelled target set and report a deployment threshold (CPU).
# Systems: Snopes = knowledge expert (14B / 32B / VL-7B with allrev evidence, mean logit); MediaEval-EN = knowledge expert
# (evidence where available) and pattern expert. k labelled target posts (k = 20, 50, 100, 200) fit the calibrator; the rest is test.
# 50 repeated splits (ME event-grouped = unseen test events). Calibrators: Platt (a*z+b), temperature (z/T), bias-only (z+b, prior shift),
# isotonic. Metrics on held-out posts: ECE (15 equal-width bins), Brier, NLL, acc / macro-F1 at 0.5. Threshold = argmax macro-F1 on the
# k dev posts. Nadeau-Bengio corrected t-test vs. the uncalibrated scores.
import os, numpy as np, pandas as pd
from scipy.optimize import minimize
from sklearn.isotonic import IsotonicRegression
os.environ.setdefault('NREP', '1')
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'xdom_combo.py')).read().split('for dom, tag in')[0])
NREP = 50
def ece(y, p, nb=15):
    b = np.minimum((p * nb).astype(int), nb - 1); return sum(abs(p[b == i].mean() - y[b == i].mean()) * (b == i).mean() for i in range(nb) if (b == i).any())
def nll(y, p): p = np.clip(p, 1e-6, 1 - 1e-6); return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
def allm(y, p, t=.5):
    m = metrics(y, p, t); m.update(ece=ece(y, p), brier=np.mean((p - y) ** 2), nll=nll(y, p)); return m
def fit(kind, z, y):
    if kind == 'platt':  f = lambda w: nll(y, sig(w[0] * z + w[1])); w = minimize(f, [1., 0.], method='Nelder-Mead').x; return lambda q: sig(w[0] * q + w[1])
    if kind == 'temp':   f = lambda w: nll(y, sig(z / np.exp(w[0]))); w = minimize(f, [0.], method='Nelder-Mead').x; return lambda q: sig(q / np.exp(w[0]))
    if kind == 'bias':   f = lambda w: nll(y, sig(z + w[0])); w = minimize(f, [0.], method='Nelder-Mead').x; return lambda q: sig(q + w[0])
    if kind == 'iso':    ir = IsotonicRegression(out_of_bounds='clip', y_min=.01, y_max=.99).fit(z, y); return lambda q: ir.predict(q)
ROWS = []
def run(tag, z, y, grp=None):
    p0 = sig(z); print(f'\n=== {tag}: n={len(y)} fake={y.mean():.3f} | uncalibrated all posts', {k: round(v, 3) for k, v in allm(y, p0).items()})
    for k in (20, 50, 100, 200):
        per = {m: [] for m in ('uncal', 'uncal+thr', 'platt', 'platt+thr', 'temp', 'bias', 'iso')}; thr = []; ntr = nte = 0
        for r in range(NREP):
            rng = np.random.default_rng(2000 + r)
            if grp is None: tr = rng.choice(len(y), k, replace=False)
            else:
                tr = []
                for g in rng.permutation(np.unique(grp)):
                    if len(tr) >= k: break
                    tr += list(np.where(grp == g)[0])
                tr = np.array(tr)
            te = np.setdiff1d(np.arange(len(y)), tr)
            if min(np.bincount(y[tr], minlength=2)) < 2 or len(np.unique(y[te])) < 2: continue
            ntr += len(tr); nte += len(te)
            per['uncal'].append(allm(y[te], p0[te]))
            t0 = best_thr(y[tr], p0[tr]); per['uncal+thr'].append(allm(y[te], p0[te], t0))
            for kind in ('platt', 'temp', 'bias', 'iso'):
                if kind == 'iso' and k < 50: continue
                c = fit(kind, z[tr], y[tr]); pc = c(z[te]); per[kind].append(allm(y[te], pc))
                if kind == 'platt':
                    t = best_thr(y[tr], c(z[tr])); thr.append(t); per['platt+thr'].append(allm(y[te], pc, t))
        J = len(per['uncal']); ntr /= J; nte /= J; Z = pd.DataFrame(per['uncal'])
        print(f'-- k={k} ({"event-grouped" if grp is not None else "random"}, {J} splits): deployment threshold (Platt scale, max macro-F1 on dev) = {np.mean(thr):.2f} +/- {np.std(thr):.2f}')
        for m, L in per.items():
            if not L: continue
            D = pd.DataFrame(L); row = dict(set=tag, k=k, method=m, splits=J, thr_mean=np.mean(thr) if m == 'platt+thr' else np.nan, thr_sd=np.std(thr) if m == 'platt+thr' else np.nan); txt = []
            for c in ('ece', 'brier', 'nll', 'acc', 'mf1', 'f1', 'auc'):
                pv = np.nan if m == 'uncal' else nb_test(D[c] - Z[c], ntr, nte)
                row.update({c: D[c].mean(), 'd_' + c: (D[c] - Z[c]).mean(), 'p_' + c: pv})
                if c in ('ece', 'brier', 'nll', 'acc', 'mf1'): txt.append(f'{c} {D[c].mean():.3f}' + ('' if m == 'uncal' else f' ({(D[c]-Z[c]).mean():+.3f},p={pv:.3f})'))
            ROWS.append(row); print(f'   {m:10s}', ' | '.join(txt))
d = build('sn'); run('Snopes knowledge+evidence', d['zknow'], d['y'])
d = build('me'); run('MediaEval-EN knowledge', d['zknow'], d['y'], d['grp']); run('MediaEval-EN pattern', d['zpat'], d['y'], d['grp'])
pd.DataFrame(ROWS).round(4).to_csv(os.path.join(OUTD, 'xdom_calib_table.csv'), index=False)
