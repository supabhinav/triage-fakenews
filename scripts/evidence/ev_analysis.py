# Evidence-retrieval results: per dataset x model x evidence condition. Fake = positive class.
# acc / P / R / F1 at the fixed 0.5 threshold, macro-F1, AUC with 95% bootstrap CI (2,000 resamples);
# paired bootstrap vs the same model WITHOUT evidence; MediaEval also gets an event-cluster bootstrap.
# Few-shot (k=100 labelled target posts, 5 seeds x 20 draws): logistic regression on [no-evidence scores] vs [+ evidence scores].
import os, json, glob, itertools
import numpy as np, pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.linear_model import LogisticRegression
W = os.environ.get('FND_WORK', 'work'); EV = f'{W}/data/evidence'; RES = f'{W}/results'
NAMES = {'none': 'no evidence', 'wiki': 'Wikipedia (2018-12 snapshot)', 'web_raw': 'Web, unfiltered (leaky upper bound)',
         'web_dom': 'Web, fact-check domains removed', 'web_clean': 'Web, domains + verdict words removed',
         'cap_clean': 'Caption search (image proxy), clean', 'all_clean': 'Wiki + web + caption, clean'}
def logit(p): p = np.clip(np.asarray(p, float), 1e-15, 1 - 1e-15); return np.log(p / (1 - p))
def met(y, p):
    yp = (p >= .5).astype(int)
    return dict(acc=accuracy_score(y, yp), P=precision_score(y, yp, zero_division=0), R=recall_score(y, yp, zero_division=0),
                F1=f1_score(y, yp, zero_division=0), mF1=f1_score(y, yp, average='macro', zero_division=0), AUC=roc_auc_score(y, p))
rows, boots, fs_rows = [], [], []
me_ev = pd.read_csv(f'{W}/data/mediaeval_clean.csv', dtype={'id': str}).set_index('id').event.to_dict()
for DS in ['snopes', 'me', 'fd']:
    if not os.path.exists(f'{EV}/{DS}_claims.csv'): continue
    cl = pd.read_csv(f'{EV}/{DS}_claims.csv', dtype={'id': str}); ids = cl.id.values; y = cl.label.values
    rng = np.random.default_rng(0); BI = rng.integers(0, len(y), (2000, len(y)))
    CB = None
    if DS == 'me':
        ev = np.array([me_ev[i] for i in ids]); E = np.unique(ev); EI = {e: np.where(ev == e)[0] for e in E}
        CB = [np.concatenate([EI[e] for e in rng.choice(E, len(E))]) for _ in range(2000)]
    S = {}
    for f in sorted(glob.glob(f'{RES}/ev_*_{DS}_*.csv')):
        m, c = os.path.basename(f)[3:-4].split(f'_{DS}_')
        d = pd.read_csv(f, dtype={'id': str}).drop_duplicates('id').set_index('id').p_fake
        if set(ids) <= set(d.index): S[(m, c)] = d.loc[ids].values  # claims file may be a finalized subset
    # older no-evidence scores from weeks 4/ME (same prompt) if this run did not recompute them
    old = {'snopes': {'14b': 'llm14b_snopes_fact', '32b': 'llm32b_snopes_fact'}, 'me': {'14b': 'llm14b_me_fact', '32b': 'llm32b_me_fact'}, 'fd': {'14b': 'llm14b_fakeddit_fact', '32b': 'llm32b_fakeddit_fact'}}.get(DS, {})
    for m, fn in old.items():
        if (m, 'none') not in S and os.path.exists(f'{RES}/{fn}.csv'):
            d = pd.read_csv(f'{RES}/{fn}.csv', dtype={'id': str}).drop_duplicates('id').set_index('id').p_fake
            if set(ids) <= set(d.index): S[(m, 'none')] = d.loc[ids].fillna(.5).values
    for (m, c), p in sorted(S.items()):
        r = {'dataset': DS, 'model': m, 'evidence': NAMES.get(c, c), 'cond': c, 'n': len(y), **{k: round(v, 3) for k, v in met(y, p).items()}}
        a = [roc_auc_score(y[i], p[i]) for i in BI]; r['AUC_CI'] = f'[{np.percentile(a, 2.5):.3f}, {np.percentile(a, 97.5):.3f}]'
        if CB is not None:
            a = [roc_auc_score(y[i], p[i]) for i in CB if 0 < y[i].mean() < 1]; r['AUC_CI_event'] = f'[{np.percentile(a, 2.5):.3f}, {np.percentile(a, 97.5):.3f}]'
        if c != 'none' and (m, 'none') in S:
            b = S[(m, 'none')]; d = np.array([roc_auc_score(y[i], p[i]) - roc_auc_score(y[i], b[i]) for i in BI])
            r['dAUC_vs_none'] = round(roc_auc_score(y, p) - roc_auc_score(y, b), 3); r['dAUC_CI'] = f'[{np.percentile(d, 2.5):.3f}, {np.percentile(d, 97.5):.3f}]'
            r['p_one_sided'] = round(float((d <= 0).mean()), 4)
            if CB is not None:
                d = np.array([roc_auc_score(y[i], p[i]) - roc_auc_score(y[i], b[i]) for i in CB if 0 < y[i].mean() < 1])
                r['dAUC_CI_event'] = f'[{np.percentile(d, 2.5):.3f}, {np.percentile(d, 97.5):.3f}]'
        rows.append(r)
    # zero-shot ensembles: mean logit of 14B + 32B (+ VL-7B) for the same condition
    for c in sorted({c for _, c in S}):
        ms = [m for m in ('14b', '32b', 'vl7b', 'vl7b4') if (m, c) in S]
        if len(ms) > 1:
            p = 1 / (1 + np.exp(-np.mean([logit(S[(m, c)]) for m in ms], 0)))
            rows.append({'dataset': DS, 'model': '+'.join(ms) + ' ens', 'evidence': NAMES.get(c, c), 'cond': c, 'n': len(y),
                         **{k: round(v, 3) for k, v in met(y, p).items()}})
    # few-shot: k labelled target posts, LR on no-evidence scores vs no-evidence + evidence scores, 5 seeds x 20 draws
    base = [k for k in S if k[1] == 'none']; evk = [k for k in S if k[1] in ('wiki', 'web_clean', 'cap_clean', 'all_clean')]
    if base and evk and DS != 'fd':
        Xb = np.column_stack([logit(S[k]) for k in base]); Xe = np.column_stack([Xb] + [logit(S[k]) for k in evk])
        for kk in [k_ for k_ in (50, 100) if k_ < len(y) - 30]:
            res = {'b': [], 'e': []}
            for seed in range(5):
                rr = np.random.default_rng(100 + seed)
                for _ in range(20):
                    tr = rr.choice(len(y), kk, replace=False); te = np.setdiff1d(np.arange(len(y)), tr)
                    if y[tr].min() == y[tr].max(): continue
                    for nm, X in (('b', Xb), ('e', Xe)):
                        cf = LogisticRegression(C=0.5, max_iter=2000).fit(X[tr], y[tr]); res[nm].append(roc_auc_score(y[te], cf.predict_proba(X[te])[:, 1]))
            b, e = np.array(res['b']), np.array(res['e'])
            fs_rows.append({'dataset': DS, 'k': kk, 'features_base': '+'.join(m for m, _ in base), 'features_ev': '+'.join(f'{m}:{c}' for m, c in evk),
                            'AUC_base': round(b.mean(), 3), 'AUC_with_evidence': round(e.mean(), 3), 'dAUC': round((e - b).mean(), 3),
                            'frac_draws_better': round(float((e > b).mean()), 3)})
T = pd.DataFrame(rows); T.to_csv(f'{RES}/ev_table.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30); pd.set_option('display.max_rows', 300)
print(T.drop(columns=['evidence']).to_string(index=False))
if fs_rows: F = pd.DataFrame(fs_rows); F.to_csv(f'{RES}/ev_fewshot.csv', index=False); print(F.to_string(index=False))
for f in glob.glob(f'{RES}/evleak_diag_*.csv'): print(pd.read_csv(f).to_string(index=False))
print('ANALYSIS DONE')
