# Cross-domain improvement, CPU only, knowledge-branch scores (LLM / evidence-LLM per-post probabilities).
# k-shot target adaptation on Snopes / MediaEval: (A) Platt calibration, (B) threshold tuning, (C) stacked LR over all
# LLM/evidence scores, (D) C + calibrated. Repeated splits (R); ME splits are event-grouped (no event shared) or random.
# Out-of-sample predictions are averaged per post over the splits where the post is in test -> paired bootstrap vs zero-shot.
# usage: python xdom_llm.py [results_dir] [MediaEval posts_groundtruth.txt]   (defaults under $FND_WORK)
import sys, glob, os, numpy as np, pandas as pd
W = os.environ.get('FND_WORK', 'work')
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score
R = sys.argv[1] if len(sys.argv) > 1 else f'{W}/results'
GT = sys.argv[2] if len(sys.argv) > 2 else f'{W}/data/mediaeval/posts_groundtruth.txt'
NREP = 50; rng0 = np.random.default_rng(0)
def logit(p): p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6); return np.log(p / (1 - p))
def sig(z): return 1 / (1 + np.exp(-z))
def load(dom):
    files = sorted(glob.glob(f'{R}/*_{dom}_*.csv')); cols = {}; lab = {}
    for f in files:
        d = pd.read_csv(f, dtype={'id': str})
        if 'p_fake' not in d or 'id' not in d: continue
        d = d.drop_duplicates('id')
        n = os.path.basename(f)[:-4].replace(f'_{dom}', '')
        cols[n] = d.set_index('id').p_fake
        if 'label' in d: lab.update(dict(zip(d.id, d.label)))
    return pd.DataFrame(cols), pd.Series(lab)
def metrics(y, p, t=.5):
    h = (p >= t).astype(int)
    return dict(auc=roc_auc_score(y, p), acc=accuracy_score(y, h), f1=f1_score(y, h), mf1=f1_score(y, h, average='macro'))
def best_thr(y, p):
    ts = np.unique(np.quantile(p, np.linspace(.02, .98, 49)))
    return ts[np.argmax([f1_score(y, (p >= t).astype(int), average='macro') for t in ts])]
def boot(y, a, b, grp=None, B=2000, rng=np.random.default_rng(1)):
    out = {k: [] for k in ('auc', 'acc', 'mf1', 'f1')}
    G = np.unique(grp) if grp is not None else None
    for _ in range(B):
        if G is None: i = rng.integers(0, len(y), len(y))
        else: i = np.concatenate([np.where(grp == g)[0] for g in rng.choice(G, len(G))])
        if len(np.unique(y[i])) < 2: continue
        ma, mb = metrics(y[i], a[i]), metrics(y[i], b[i])
        for k in out: out[k].append(mb[k] - ma[k])
    return {k: (np.mean(v), 2 * min(np.mean(np.array(v) <= 0), np.mean(np.array(v) >= 0))) for k, v in out.items()}
from scipy import stats
from sklearn.linear_model import LogisticRegressionCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
def nb_test(d, ntr, nte):   # Nadeau-Bengio corrected resampled t-test over repeated splits
    d = np.asarray(d); J = len(d); v = d.var(ddof=1)
    if v == 0: return 1.0
    t = d.mean() / np.sqrt((1 / J + nte / ntr) * v); return 2 * stats.t.sf(abs(t), J - 1)
def stacker(Ltr, ytr, grp_tr=None):
    cv = 5 if grp_tr is None else min(5, len(np.unique(grp_tr)))
    return make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=[.003, .01, .03, .1, .3, 1], cv=cv, scoring='roc_auc', max_iter=3000)).fit(Ltr, ytr)
ROWS = []
def run(dom, X, y, base_cols, grp=None, tag='', curated=None):
    L = logit(X.values); cn = list(X.columns); zb = L[:, [cn.index(c) for c in base_cols]].mean(1); pb = sig(zb)
    Lc = L[:, [cn.index(c) for c in curated]] if curated else None
    print(f'\n=== {tag} n={len(y)} fake={y.mean():.3f} features={X.shape[1]} base={base_cols}')
    print('zero-shot base (all posts)', {k: round(v, 3) for k, v in metrics(y, pb).items()})
    for k in (50, 100, 200):
        per = {m: [] for m in ('zs', 'platt', 'thr', 'stack_all', 'stack_all_thr', 'stack_cur', 'stack_cur_thr')}; ntr = nte = 0
        for r in range(NREP):
            rng = np.random.default_rng(1000 + r)
            if grp is None: tr = rng.choice(len(y), k, replace=False)
            else:
                G = rng.permutation(np.unique(grp)); tr = []
                for g in G:
                    if len(tr) >= k: break
                    tr += list(np.where(grp == g)[0])
                tr = np.array(tr)
            te = np.setdiff1d(np.arange(len(y)), tr)
            if min(np.bincount(y[tr], minlength=2)) < 5 or len(np.unique(y[te])) < 2: continue
            ntr += len(tr); nte += len(te)
            P = {'zs': pb[te]}
            P['platt'] = LogisticRegression(C=1.0).fit(zb[tr, None], y[tr]).predict_proba(zb[te, None])[:, 1]
            P['thr'] = sig(zb[te] - logit(best_thr(y[tr], pb[tr])))
            for nm, LL in (('stack_all', L), ('stack_cur', Lc)):
                if LL is None: continue
                st = stacker(LL[tr], y[tr]); P[nm] = st.predict_proba(LL[te])[:, 1]
                t2 = best_thr(y[tr], st.predict_proba(LL[tr])[:, 1]); P[nm + '_thr'] = sig(logit(P[nm]) - logit(t2))
            for m, p in P.items(): per[m].append(metrics(y[te], p))
        J = len(per['zs']); ntr /= J; nte /= J
        print(f'-- k={k} ({"event-grouped" if grp is not None else "random"}), {J} splits, mean train {ntr:.0f} / test {nte:.0f}; metrics on held-out remainder, mean (sd); p = Nadeau-Bengio vs zero-shot')
        Z = pd.DataFrame(per['zs'])
        for m in per:
            if not per[m]: continue
            D = pd.DataFrame(per[m]); row = {'set': tag, 'k': k, 'method': m, 'splits': J}
            txt = []
            for c in ('auc', 'acc', 'mf1', 'f1'):
                p = nb_test(D[c] - Z[c], ntr, nte) if m != 'zs' else np.nan
                row[c] = D[c].mean(); row[c + '_sd'] = D[c].std(); row['d_' + c] = (D[c] - Z[c]).mean(); row['p_' + c] = p
                txt.append(f'{c}={D[c].mean():.3f}({D[c].std():.3f})' + ('' if m == 'zs' else f' d{(D[c]-Z[c]).mean():+.3f} p={p:.3f}'))
            ROWS.append(row); print(f'   {m:14s}', ' | '.join(txt))
# ---------- Snopes
X, lab = load('snopes'); X = X.dropna(thresh=int(.9 * X.shape[1]))
X = X.loc[:, X.notna().mean() > .95]; X = X.fillna(X.median()); y = lab.reindex(X.index).values.astype(int)
run('snopes', X, y, ['ev_14b_allrev', 'ev_32b_allrev', 'ev_vl7b4_allrev'], tag='Snopes', curated=['ev_14b_allrev', 'ev_32b_allrev', 'ev_vl7b4_allrev', 'ev_14b_all_clean', 'ev_32b_all_clean', 'ev_vl7b4_all_clean', 'llm32b_fact', 'llm14b_fact', 'qwen7b_claim_text', 'ev_vl7b4_none'])
# ---------- MediaEval
gt = pd.read_csv(GT, sep='\t', dtype={'post_id': str}, quoting=3); ev = dict(zip('me' + gt.post_id, gt.image_id.str.rsplit('_', n=1).str[0]))
X, lab = load('me')
Xa = X.dropna(); Xa = Xa.loc[:, Xa.notna().all()]
ya = lab.reindex(Xa.index).values.astype(int); ga = np.array([ev[i] for i in Xa.index])
run('me', Xa, ya, ['ev_14b_all_clean', 'ev_32b_all_clean', 'ev_vl7b4_all_clean'], grp=ga, tag='ME-evsubset', curated=['ev_14b_all_clean', 'ev_32b_all_clean', 'ev_vl7b4_all_clean', 'ev_14b_allrev', 'ev_vl7b4_none', 'llm14b_fact', 'llm32b_fact', 'qwen_claim_text', 'qwen_post_fake'])
Xn = X[[c for c in X.columns if not c.startswith('ev_') or c == 'ev_vl7b4_none']].dropna()
yn = lab.reindex(Xn.index).values.astype(int); gn = np.array([ev[i] for i in Xn.index])
run('me', Xn, yn, ['ev_vl7b4_none', 'llm14b_fact', 'llm32b_fact'], grp=gn, tag='ME-EN', curated=['ev_vl7b4_none', 'llm14b_fact', 'llm32b_fact', 'qwen_claim_text', 'qwen_post_fake', 'qwen7b_post_fake'])

pd.DataFrame(ROWS).round(4).to_csv(f'{W}/results/xdom_llm_table.csv', index=False)
