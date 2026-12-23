# Bootstrap summary of the limitation checks -> results/lim_summary.txt
import glob, os, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
W = os.environ.get('FND_WORK', 'work'); RES = f'{W}/results'; me = pd.read_csv(f'{W}/data/mediaeval_clean.csv', dtype={'id': str}); EN = set(me.id[me.en == 1]) if 'en' in me else set(me.id)
rng = np.random.default_rng(0); L = []
def ld(t, ds, c):
    f = f'{RES}/ev2_{t}_{ds}_{c}.csv'
    if not os.path.exists(f): return None
    d = pd.read_csv(f, dtype={'id': str}); return d[d.id.isin(EN)].reset_index(drop=True) if ds == 'me' else d
def boot_pair(a, b):  # same rows
    y, n = a.label.values, len(a); dd = []
    for _ in range(2000):
        i = rng.integers(0, n, n)
        if 0 < y[i].mean() < 1: dd.append(roc_auc_score(y[i], a.p_fake.values[i]) - roc_auc_score(y[i], b.p_fake.values[i]))
    dd = np.array(dd); return f'{dd.mean():+.3f} [{np.percentile(dd,2.5):+.3f},{np.percentile(dd,97.5):+.3f}] p {2*min((dd<=0).mean(),(dd>=0).mean()):.3f}'
def boot_ind(a, b):  # different rows (old vs new)
    dd = []
    for _ in range(2000):
        i, j = rng.integers(0, len(a), len(a)), rng.integers(0, len(b), len(b))
        if 0 < a.label.values[i].mean() < 1 and 0 < b.label.values[j].mean() < 1:
            dd.append(roc_auc_score(a.label.values[i], a.p_fake.values[i]) - roc_auc_score(b.label.values[j], b.p_fake.values[j]))
    dd = np.array(dd); return f'{dd.mean():+.3f} [{np.percentile(dd,2.5):+.3f},{np.percentile(dd,97.5):+.3f}] p {2*min((dd<=0).mean(),(dd>=0).mean()):.3f}'
import re
tags = sorted({m.group(1) for f in glob.glob(f'{RES}/ev2_*.csv') for m in [re.match(r'ev2_(.+)_(sn_new|sn_old|me|fd1k)_(none|time|clean)\.csv$', os.path.basename(f))] if m})
for t in tags:
    a, b = ld(t, 'sn_old', 'none'), ld(t, 'sn_new', 'none')
    if a is not None and b is not None: L.append(f'MEMO {t} AUC old(2020-22) {roc_auc_score(a.label,a.p_fake):.3f} n{len(a)} vs new(2025+) {roc_auc_score(b.label,b.p_fake):.3f} n{len(b)} | old-new {boot_ind(a,b)}')
    n0, nt, nc = ld(t, 'sn_new', 'none'), ld(t, 'sn_new', 'time'), ld(t, 'sn_new', 'clean')
    if n0 is not None and nt is not None: L.append(f'TIME {t} new: none {roc_auc_score(n0.label,n0.p_fake):.3f} time-filtered {roc_auc_score(nt.label,nt.p_fake):.3f} (ev/claim {nt.n_ev.mean():.1f}, cover {(nt.n_ev>0).mean():.2f}) | time-none {boot_pair(nt,n0)}')
    if nc is not None and nt is not None: L.append(f'TIME {t} new: unfiltered-clean {roc_auc_score(nc.label,nc.p_fake):.3f} | clean-time {boot_pair(nc,nt)}')
    for ds in ('me', 'fd1k', 'sn_old'):
        x0, x1 = ld(t, ds, 'none'), ld(t, ds, 'clean')
        if x0 is not None and x1 is not None: L.append(f'COVER {t} {ds}: none {roc_auc_score(x0.label,x0.p_fake):.3f} clean-ev {roc_auc_score(x1.label,x1.p_fake):.3f} (cover {(x1.n_ev>0).mean():.2f}) | ev-none {boot_pair(x1,x0)}')
open(f'{RES}/lim_summary.txt', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
