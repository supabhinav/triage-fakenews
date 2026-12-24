# Pre-registered analysis of date-bounded evidence (time2) on NEW Snopes claims. Reported whichever way it goes; no filter tuning.
#  (1) coverage; (2) covered claims: time2 vs no-evidence on the same claims; (3) all NEW claims: time2 where covered, else no-evidence score,
#  vs no-evidence; (4) reference: unfiltered clean web evidence (leaky) on the same covered claims. Paired bootstrap B=2000, two-sided.
#  Models: each LLM and the mean-logit ensemble of all LLMs that have both files.
import os, json, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
R = '/kaggle/working/results'; E = '/kaggle/working/data/ev2'; rng = np.random.default_rng(0)
EV = {json.loads(l)['id']: json.loads(l) for l in open(f'{E}/sn_new_time2.jsonl')}
def lg(p): p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))
def boot(y, a, b):
    dd = []
    for _ in range(2000):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].mean() < 1: dd.append(roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i]))
    dd = np.array(dd); return f'{roc_auc_score(y,a)-roc_auc_score(y,b):+.3f} [{np.percentile(dd,2.5):+.3f},{np.percentile(dd,97.5):+.3f}] p {min(1,2*min((dd<=0).mean(),(dd>=0).mean())):.3f}'
L = []; cov = np.mean([len(v['ev']) > 0 for v in EV.values()])
L.append(f'T2 coverage {cov:.2f} of {len(EV)} NEW claims; news hits {np.mean([v["n_news"]>0 for v in EV.values()]):.2f}, wiki {np.mean([v["n_wiki"]>0 for v in EV.values()]):.2f}, items/claim {np.mean([len(v["ev"]) for v in EV.values()]):.1f}')
M = {}
for t in ['qwen14b', 'phi4', 'llama31_8b', 'gemma2_9b']:
    f0, f2, fc = [f'{R}/ev2_{t}_sn_new_{c}.csv' for c in ('none', 'time2', 'clean')]
    if not (os.path.exists(f0) and os.path.exists(f2)): continue
    n0 = pd.read_csv(f0, dtype={'id': str}).set_index('id'); t2 = pd.read_csv(f2, dtype={'id': str}).set_index('id')
    M[t] = (n0, t2, pd.read_csv(fc, dtype={'id': str}).set_index('id') if os.path.exists(fc) else None)
def report(name, n0, t2, cl):
    ids = t2.index; y = n0.loc[ids, 'label'].values
    L.append(f'T2 {name} covered n{len(ids)}: none {roc_auc_score(y, n0.loc[ids,"p_fake"]):.3f} time2 {roc_auc_score(y, t2.p_fake):.3f} | time2-none {boot(y, t2.p_fake.values, n0.loc[ids,"p_fake"].values)}')
    allp = n0.p_fake.copy(); allp.loc[ids] = t2.p_fake; ya = n0.label.values
    L.append(f'T2 {name} all n{len(n0)}: none {roc_auc_score(ya, n0.p_fake):.3f} time2+fallback {roc_auc_score(ya, allp):.3f} | diff {boot(ya, allp.values, n0.p_fake.values)}')
    if cl is not None:
        c = cl.reindex(ids).dropna(subset=['p_fake'])
        if len(c) > 50: yc = n0.loc[c.index, 'label'].values; L.append(f'T2 {name} ref leaky-clean on covered n{len(c)}: clean {roc_auc_score(yc, c.p_fake):.3f} | clean-time2 {boot(yc, c.p_fake.values, t2.loc[c.index,"p_fake"].values)}')
for t, (n0, t2, cl) in M.items(): report(t, n0, t2, cl)
if len(M) >= 2:
    ids0 = M[next(iter(M))][0].index; ids2 = M[next(iter(M))][1].index
    mk = lambda df, ix: pd.DataFrame({'label': M[next(iter(M))][0].loc[ix, 'label'], 'p_fake': 1 / (1 + np.exp(-np.mean([lg(d.loc[ix, 'p_fake'].values) for d in df], 0)))}, index=ix)
    n0e = mk([m[0] for m in M.values()], ids0); t2e = mk([m[1] for m in M.values()], ids2)
    cle = mk([m[2] for m in M.values()], ids2) if all(m[2] is not None and set(ids2) <= set(m[2].index) for m in M.values()) else None
    report(f'ens{len(M)}', n0e, t2e, cle)
open(f'{R}/t2_summary.txt', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
