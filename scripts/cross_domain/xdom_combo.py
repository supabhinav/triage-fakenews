# Cross-domain adaptation combining both TRIAGE branches (CPU). Inputs: per-post probabilities, frozen features and LLM/evidence CSVs under $FND_WORK.
# Items: (1) gate/router between pattern and knowledge experts tuned on a k-shot target dev split; (2) few-shot target adaptation
# (stacked LR over expert logits; LR head on frozen CLIP+SigLIP PCA-128 embeddings + expert logits); (4) per-domain calibration/threshold.
# Protocol: k in {50,100,200} labelled target posts, rest = test; 50 repeated splits; MediaEval splits event-grouped (unseen events).
# Stats: mean (sd) over splits, Nadeau-Bengio corrected resampled t-test vs. zero-shot reference.
import sys, os, glob, numpy as np, pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score
PK = os.environ.get('FND_WORK', 'work'); R = f'{PK}/results'
OUTD = R; NREP = int(os.environ.get('NREP', 50)); KS = [50, 100, 200]
def logit(p): p = np.clip(np.nan_to_num(np.asarray(p, float), nan=.5), 1e-6, 1 - 1e-6); return np.log(p / (1 - p))
def sig(z): return 1 / (1 + np.exp(-z))
def metrics(y, p, t=.5):
    h = (p >= t).astype(int)
    return dict(auc=roc_auc_score(y, p), acc=accuracy_score(y, h), mf1=f1_score(y, h, average='macro'), f1=f1_score(y, h))
def best_thr(y, p):
    ts = np.unique(np.quantile(p, np.linspace(.02, .98, 49)))
    return ts[np.argmax([f1_score(y, (p >= t).astype(int), average='macro') for t in ts])]
def nb_test(d, ntr, nte):
    d = np.asarray(d); J = len(d); v = d.var(ddof=1)
    if v == 0: return 1.0
    return 2 * stats.t.sf(abs(d.mean() / np.sqrt((1 / J + nte / ntr) * v)), J - 1)
# ------------------------------------------------------------ data
sn = pd.read_csv(f'{PK}/data/snopes_clean.csv', dtype={'id': str}); me = pd.read_csv(f'{PK}/data/mediaeval_clean.csv', dtype={'id': str})
PAT4K = ['fusionme_all_mlp', 'siglipme_lora', 'clipLme_lora', 'b32me_lora', 'qvl3b_lora']            # TRIAGE pattern base models (Fakeddit 4k)
PAT20K = ['sc20000_fusion_all_mlp', 'sc20000_clipL', 'sc20000_b32', 'sc20000_deberta', 'sc20000_qvl3b_lora']
def seedmean(D, n): return np.nanmean([np.load(f) for f in sorted(glob.glob(f'{PK}/results/probs_{D}_{n}_s*.npy'))], 0)
def llm(D, n):
    f = f'{R}/{n.split(":")[0]}_{D}_{n.split(":")[1]}.csv'; d = pd.read_csv(f, dtype={'id': str}).drop_duplicates('id'); return dict(zip(d.id, d.p_fake))
def feats(D, df, mask):
    out = []
    for f in ('clip_b32', 'siglip_so400m'):
        z = np.load(f'{PK}/features/{D}_{f}.npz', allow_pickle=True); assert (z['ids'].astype(str) == df.id.values).all()
        for k in ('v', 't'):
            v = np.nan_to_num(z[k].astype(np.float32))
            if v.shape[1] > 128: v = PCA(128, random_state=0).fit_transform(v)      # label-free; paper-run features were stored already reduced to 128 dims
            out.append(v[mask])
    return np.hstack(out)
def build(dom):
    if dom == 'sn':
        df, mask, D, ED = sn, np.ones(len(sn), bool), 'snopes', 'snopes'
        KN = ['ev_14b:allrev', 'ev_32b:allrev', 'ev_vl7b4:allrev']; KN0 = ['ev_vl7b4:none', 'llm14b:fact', 'llm32b:fact']
    else:
        df, mask, D, ED = me, me.en.values == 1, 'me', 'me'
        KN = ['ev_14b:all_clean', 'ev_32b:all_clean', 'ev_vl7b4:all_clean']; KN0 = ['ev_vl7b4:none', 'llm14b:fact', 'llm32b:fact']
    ids = df.id.values[mask]; y = df.label.values[mask].astype(int)
    P = {n: logit(seedmean(D, n)[mask]) for n in PAT4K + PAT20K}
    K0 = {n: logit([llm(ED, n).get(i, np.nan) for i in ids]) for n in KN0}
    Kraw = {n: np.array([llm(ED, n).get(i, np.nan) for i in ids], float) for n in KN}
    has_ev = np.all([~np.isnan(v) for v in Kraw.values()], 0)
    zk0 = np.mean(list(K0.values()), 0); zke = np.mean([logit(v) for v in Kraw.values()], 0)
    zknow = np.where(has_ev, zke, zk0)                          # evidence-grounded where retrieval exists, else no-evidence ensemble
    zpat = np.mean([P[n] for n in PAT4K], 0)
    grp = df.event.values[mask] if dom == 'me' else None
    keep = ~np.isnan(zknow)
    E = feats(D, df, mask)
    LX = np.column_stack([P[n] for n in PAT4K + PAT20K] + [K0[n] for n in KN0] + [np.where(has_ev, logit(Kraw[n]), zk0) for n in KN] + [has_ev.astype(float)])
    return dict(ids=ids[keep], y=y[keep], zpat=zpat[keep], zknow=zknow[keep], LX=LX[keep], E=E[keep], grp=None if grp is None else grp[keep], has_ev=has_ev[keep])
# ------------------------------------------------------------ methods (each returns test probs; all fit only on the k-shot split)
def m_gate(d, tr, te):     # (1) per-domain gate weight w and bias tuned on dev (grid), i.e. router tuned on target dev
    best = None
    for w in np.linspace(0, 1, 21):
        z = w * d['zpat'] + (1 - w) * d['zknow']
        try: a = roc_auc_score(d['y'][tr], z[tr])
        except ValueError: continue
        if best is None or a > best[0] + 1e-9: best = (a, w)
    w = best[1]; z = w * d['zpat'] + (1 - w) * d['zknow']
    t = best_thr(d['y'][tr], sig(z[tr])); return sig(z[te] - logit(t)), w
def m_route(d, tr, te):    # hard router: use knowledge expert when pattern confidence |p-.5| < tau (tau tuned on dev) + threshold
    best = None; pp = sig(d['zpat'])
    for tau in np.linspace(0, .5, 26):
        z = np.where(np.abs(pp - .5) < tau, d['zknow'], d['zpat'])
        try: a = f1_score(d['y'][tr], (z[tr] >= 0).astype(int), average='macro') + roc_auc_score(d['y'][tr], z[tr])
        except ValueError: continue
        if best is None or a > best[0]: best = (a, tau)
    z = np.where(np.abs(pp - .5) < best[1], d['zknow'], d['zpat']); t = best_thr(d['y'][tr], sig(z[tr]))
    return sig(z[te] - logit(t)), best[1]
def lrcv(X, y):
    return make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=[.003, .01, .03, .1, .3, 1], cv=5, scoring='roc_auc', max_iter=3000)).fit(X, y)
def with_thr(model, X, tr, te, y):
    p = model.predict_proba(X[te])[:, 1]; t = best_thr(y[tr], model.predict_proba(X[tr])[:, 1]); return sig(logit(p) - logit(t))
def m_stack(d, tr, te):    # (2a) stacked LR over all expert logits
    X = d['LX']; return with_thr(lrcv(X[tr], d['y'][tr]), X, tr, te, d['y']), None
def m_head(d, tr, te):     # (2b) few-shot LR head on frozen CLIP+SigLIP embeddings (PCA-128 per tower/modality) + the two expert logits
    X = np.column_stack([d['E'], d['zpat'], d['zknow']]); return with_thr(lrcv(X[tr], d['y'][tr]), X, tr, te, d['y']), None
def m_head2(d, tr, te):    # (2c) gate + embeddings residual: head output averaged (logit) with tuned gate
    pg, w = m_gate(d, tr, te); ph, _ = m_head(d, tr, te); return sig((logit(pg) + logit(ph)) / 2), w
METHODS = {'gate_tuned': m_gate, 'route_tuned': m_route, 'stack_lr': m_stack, 'emb_head': m_head, 'gate+emb_head': m_head2}
ROWS = []
def splits(d, k, r):
    rng = np.random.default_rng(1000 + r); n = len(d['y'])
    if d['grp'] is None: return rng.choice(n, k, replace=False)
    tr = []
    for g in rng.permutation(np.unique(d['grp'])):
        if len(tr) >= k: break
        tr += list(np.where(d['grp'] == g)[0])
    return np.array(tr)
def evaluate(dom, d, tag):
    y = d['y']; ZS = {'zs_pattern': sig(d['zpat']), 'zs_knowledge': sig(d['zknow']), 'zs_avg': sig((d['zpat'] + d['zknow']) / 2)}
    print(f'\n=== {tag}: n={len(y)} fake={y.mean():.3f} events={len(np.unique(d["grp"])) if d["grp"] is not None else "-"} evidence={d["has_ev"].mean():.2f}')
    for nm, p in ZS.items(): print(f'   {nm:14s} all-posts', {k: round(v, 3) for k, v in metrics(y, p).items()})
    ref = max(['zs_pattern', 'zs_knowledge', 'zs_avg'], key=lambda m: roc_auc_score(y, ZS[m]))
    print('   reference for p-values = best zero-shot by AUC:', ref)
    for k in KS:
        per = {m: [] for m in list(ZS) + list(METHODS)}; par = {m: [] for m in METHODS}; ntr = nte = 0
        for r in range(NREP):
            tr = splits(d, k, r); te = np.setdiff1d(np.arange(len(y)), tr)
            if min(np.bincount(y[tr], minlength=2)) < 5 or len(np.unique(y[te])) < 2: continue
            ntr += len(tr); nte += len(te)
            for m, p in ZS.items(): per[m].append(metrics(y[te], p[te]))
            for m, f in METHODS.items():
                p, a = f(d, tr, te); per[m].append(metrics(y[te], p)); par[m].append(a)
        J = len(per[ref]); ntr /= J; nte /= J; Z = pd.DataFrame(per[ref])
        print(f'-- k={k} {"event-grouped" if d["grp"] is not None else "random"} | {J} splits | train {ntr:.0f} / test {nte:.0f}')
        for m in per:
            D = pd.DataFrame(per[m]); row = dict(set=tag, k=k, method=m, splits=J, ntr=round(ntr), nte=round(nte)); txt = []
            for c in ('auc', 'acc', 'mf1', 'f1'):
                p = np.nan if m == ref else nb_test(D[c] - Z[c], ntr, nte)
                row.update({c: D[c].mean(), c + '_sd': D[c].std(), 'd_' + c: (D[c] - Z[c]).mean(), 'p_' + c: p})
                txt.append(f'{c} {D[c].mean():.3f}' + ('' if m == ref else f' ({(D[c]-Z[c]).mean():+.3f}, p={p:.3f})'))
            if m in par and par[m][0] is not None: row['param_mean'] = float(np.mean(par[m])); txt.append(f'param {np.mean(par[m]):.2f}')
            ROWS.append(row); print(f'   {m:14s}', ' | '.join(txt))
for dom, tag in (('sn', 'Snopes'), ('me', 'MediaEval-EN')):
    d = build(dom); evaluate(dom, d, tag)
    if dom == 'me':   # secondary: random (event-overlapping) splits, the optimistic setting
        d2 = dict(d); d2['grp'] = None; evaluate(dom, d2, 'MediaEval-EN (random splits, events shared)')
pd.DataFrame(ROWS).round(4).to_csv(f'{OUTD}/xdom_combo_table.csv', index=False)
