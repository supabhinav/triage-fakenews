# Reverse-image evidence results. Same metrics and bootstrap as ev_analysis.py (2,000 paired resamples, rng seed 0;
# MediaEval also event-cluster bootstrap). Delta AUC of revimg / allrev / revimg_raw vs (a) no evidence and (b) all_clean.
import os, glob, json
import numpy as np, pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
W = os.environ.get('FND_WORK', 'work'); EV = f'{W}/data/evidence'; RES = f'{W}/results'
def logit(p): p = np.clip(np.asarray(p, float), 1e-15, 1 - 1e-15); return np.log(p / (1 - p))
def met(y, p):
    yp = (p >= .5).astype(int)
    return dict(acc=accuracy_score(y, yp), P=precision_score(y, yp, zero_division=0), R=recall_score(y, yp, zero_division=0),
                F1=f1_score(y, yp, zero_division=0), mF1=f1_score(y, yp, average='macro', zero_division=0), AUC=roc_auc_score(y, p))
me_ev = pd.read_csv(f'{W}/data/mediaeval_clean.csv', dtype={'id': str}).set_index('id').event.to_dict()
OLD = {'snopes': {'14b': 'llm14b_snopes_fact', '32b': 'llm32b_snopes_fact'}, 'me': {'14b': 'llm14b_me_fact', '32b': 'llm32b_me_fact'},
       'fd': {'14b': 'llm14b_fakeddit_fact', '32b': 'llm32b_fakeddit_fact'}}
REVC = ('revimg', 'allrev', 'revimg_raw'); rows = []
def dstat(y, p, b, idx):
    d = np.array([roc_auc_score(y[i], p[i]) - roc_auc_score(y[i], b[i]) for i in idx if 0 < y[i].mean() < 1])
    return round(roc_auc_score(y, p) - roc_auc_score(y, b), 3), f'[{np.percentile(d, 2.5):.3f}, {np.percentile(d, 97.5):.3f}]', round(float((d <= 0).mean()), 4)
for DS in ['snopes', 'me', 'fd']:
    cl = pd.read_csv(f'{EV}/{DS}_claims.csv', dtype={'id': str}); ids = cl.id.values; y = cl.label.values
    rng = np.random.default_rng(0); BI = list(rng.integers(0, len(y), (2000, len(y)))); CB = None
    if DS == 'me':
        ev = np.array([me_ev[i] for i in ids]); E = np.unique(ev); EI = {e: np.where(ev == e)[0] for e in E}
        CB = [np.concatenate([EI[e] for e in rng.choice(E, len(E))]) for _ in range(2000)]
    S = {}
    for f in sorted(glob.glob(f'{RES}/ev_*_{DS}_*.csv')):
        m, c = os.path.basename(f)[3:-4].split(f'_{DS}_')
        d = pd.read_csv(f, dtype={'id': str}).drop_duplicates('id').set_index('id').p_fake
        if set(ids) <= set(d.index): S[(m, c)] = d.loc[ids].values
    for m, fn in OLD[DS].items():
        if (m, 'none') not in S and os.path.exists(f'{RES}/{fn}.csv'):
            d = pd.read_csv(f'{RES}/{fn}.csv', dtype={'id': str}).drop_duplicates('id').set_index('id').p_fake
            if set(ids) <= set(d.index): S[(m, 'none')] = d.loc[ids].fillna(.5).values
    ms = sorted({m for m, c in S if c in REVC})
    ens = {}
    for c in ('none', 'all_clean') + REVC:
        mm = [m for m in ('14b', '32b', 'vl7b4', 'vl7b') if (m, c) in S]
        if len(mm) > 1: ens[c] = (mm, 1 / (1 + np.exp(-np.mean([logit(S[(m, c)]) for m in mm], 0))))
    for m in ms + ['ens']:
        for c in ('none', 'all_clean') + REVC:
            if m == 'ens':
                if c not in ens: continue
                name, p = '+'.join(ens[c][0]) + ' ens', ens[c][1]
            else:
                if (m, c) not in S: continue
                name, p = m, S[(m, c)]
            r = {'dataset': DS, 'model': name, 'cond': c, 'n': len(y), **{k: round(v, 3) for k, v in met(y, p).items()}}
            a = [roc_auc_score(y[i], p[i]) for i in BI]; r['AUC_CI'] = f'[{np.percentile(a, 2.5):.3f}, {np.percentile(a, 97.5):.3f}]'
            if CB is not None:
                a = [roc_auc_score(y[i], p[i]) for i in CB if 0 < y[i].mean() < 1]; r['AUC_CI_event'] = f'[{np.percentile(a, 2.5):.3f}, {np.percentile(a, 97.5):.3f}]'
            if c in REVC and m != 'ens':
                for bc, tag in (('none', 'none'), ('all_clean', 'allc')):
                    if (m, bc) in S:
                        r[f'dAUC_vs_{tag}'], r[f'dCI_vs_{tag}'], r[f'p_vs_{tag}'] = dstat(y, p, S[(m, bc)], BI)
                        if CB is not None: _, r[f'dCIev_vs_{tag}'], r[f'pev_vs_{tag}'] = dstat(y, p, S[(m, bc)], CB)
            rows.append(r)
T = pd.DataFrame(rows); T.to_csv(f'{RES}/rev_table.csv', index=False)
pd.set_option('display.width', 300); pd.set_option('display.max_columns', 40); pd.set_option('display.max_rows', 300)
print(T.to_string(index=False))
if os.path.exists(f'{RES}/revleak_diag.csv'): print(pd.read_csv(f'{RES}/revleak_diag.csv').to_string(index=False))
print('REV ANALYSIS DONE')
