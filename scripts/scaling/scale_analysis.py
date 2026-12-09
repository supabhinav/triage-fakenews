# Scaling-curve table (CPU): per training size N and component, mean +- sd over seeds of acc / fake-class P,R,F1 / AUC on the Fakeddit
# test set, plus zero-shot Snopes and MediaEval-EN AUC; late-fusion stack (LR on val logits, per seed) of
# frozen all+MLP + CLIP-L LoRA + DeBERTa + Qwen-3B (zero-shot, same at every N). N=3600 falls back to the 4k-regime runs.
import os, json, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
W = os.environ.get('FND_WORK', 'work'); DATA, RES = f'{W}/data', f'{W}/results'
df = pd.read_csv(f'{DATA}/fakeddit_clean.csv'); df['id'] = df.id.astype(str); lab = dict(zip(df.id, df.label))
sn = pd.read_csv(f'{DATA}/snopes_clean.csv'); me = pd.read_csv(f'{DATA}/mediaeval_clean.csv'); EN = me.en.values == 1
SPL = json.load(open(f'{DATA}/splits.json')); TE = [str(i) for i in SPL['test']]; yte = np.array([lab[i] for i in TE])
def met(y, p):
    yp = (p >= .5).astype(int)
    return dict(acc=accuracy_score(y, yp), P=precision_score(y, yp, zero_division=0), R=recall_score(y, yp, zero_division=0), F1=f1_score(y, yp, zero_division=0), AUC=roc_auc_score(y, p))
def logit(p): p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6); return np.log(p / (1 - p))
def q3(src, ids):
    f = f'{RES}/qwen_{src}_claim_true.csv'
    if not os.path.exists(f): return None
    d = pd.read_csv(f); m = dict(zip(d.id.astype(str), d.p_fake.fillna(.5))); return np.array([m.get(str(i), .5) for i in ids])
Q = {'val': None, '': q3('fakeddit', TE), 'snopes_': q3('snopes', sn.id), 'me_': q3('me', me.id)}
SIZES = [1000, 2000, 3600, 10000, 20000]
COMP = {'fusion_all_mlp': ('fusion_all_mlp', 'fusionme_all_mlp'), 'b32': ('b32', 'b32me_lora'), 'clipL': ('clipL', 'clipLme_lora'), 'deberta': ('deberta', 'deberta')}
NAME = {'fusion_all_mlp': 'Frozen CLIP+SigLIP fusion (all+MLP)', 'b32': 'CLIP B/32 + LoRA (paper method)', 'clipL': 'CLIP-L/14-336 + LoRA', 'deberta': 'DeBERTa-v3-large (text)', 'stack': 'Late-fusion stack (fusion + CLIP-L + DeBERTa + Qwen-3B)'}
def tag_of(c, n, s):
    t = f'sc{n}_{COMP[c][0]}_s{s}'
    if os.path.exists(f'{RES}/probs_{t}.npy'): return t
    if n == 3600 and os.path.exists(f'{RES}/probs_{COMP[c][1]}_s{s}.npy'): return f'{COMP[c][1]}_s{s}'
    return None
def ld(pre, t): f = f'{RES}/probs_{pre}{t}.npy'; return np.load(f) if os.path.exists(f) else None
rows = []
for n in SIZES:
    for c in COMP:
        R = []
        for s in range(5):
            t = tag_of(c, n, s)
            if t is None: continue
            r = met(yte, ld('', t)); ps, pm = ld('snopes_', t), ld('me_', t)
            r['sn_auc'] = roc_auc_score(sn.label, ps) if ps is not None else np.nan; r['me_auc'] = roc_auc_score(me.label[EN], pm[EN]) if pm is not None else np.nan
            R.append(r)
        if R:
            A = pd.DataFrame(R); rows.append({'N': n, 'model': NAME[c], 'seeds': len(R), **{k: A[k].mean() for k in A}, **{k + '_sd': A[k].std() for k in ('acc', 'F1', 'AUC')}})
    R = []
    for s in range(5):
        ts = [tag_of(c, n, s) for c in ('fusion_all_mlp', 'clipL', 'deberta')]
        if None in ts or Q[''] is None: continue
        va = [str(i) for i in SPL[f'val_{s}']]; yva = np.array([lab[i] for i in va])
        Xva = np.column_stack([logit(ld('val_', t)) for t in ts] + [logit(q3('fakeddit', va))]); clf = LogisticRegression(max_iter=1000).fit(Xva, yva)
        X = lambda pre: np.column_stack([logit(ld(pre, t)) for t in ts] + [logit(Q[pre])])
        r = met(yte, clf.predict_proba(X(''))[:, 1])
        try: r['sn_auc'] = roc_auc_score(sn.label, clf.predict_proba(X('snopes_'))[:, 1])
        except Exception: r['sn_auc'] = np.nan
        try: r['me_auc'] = roc_auc_score(me.label[EN], clf.predict_proba(X('me_'))[:, 1][EN])
        except Exception: r['me_auc'] = np.nan
        r['w'] = np.round(clf.coef_[0], 2).tolist(); R.append(r)
    if R:
        A = pd.DataFrame(R); rows.append({'N': n, 'model': NAME['stack'], 'seeds': len(R), **{k: A[k].mean() for k in A if k != 'w'}, **{k + '_sd': A[k].std() for k in ('acc', 'F1', 'AUC')}, 'weights_s0': R[0]['w']})
T = pd.DataFrame(rows); T.to_csv(f'{RES}/scaling_table.csv', index=False)
pd.set_option('display.width', 250); print(T.drop(columns=[c for c in T.columns if c.endswith('_sd')]).round(4).to_string(index=False))
try:
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for m_, g in T.groupby('model'):
        ax[0].errorbar(g.N, g.acc, yerr=g.acc_sd.fillna(0), marker='o', label=m_, capsize=3); ax[1].plot(g.N, g.F1, marker='o', label=m_)
    for a, k in zip(ax, ('Accuracy', 'Fake-class F1')): a.set_xscale('log'); a.set_xlabel('Fakeddit training posts'); a.set_ylabel(k); a.grid(alpha=.3)
    ax[0].axhline(0.833, ls='--', c='gray'); ax[0].text(1000, 0.835, 'paper CLIP+LoRA r16 (4k)', fontsize=8, color='gray'); ax[1].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(f'{RES}/scaling_curve.png', dpi=130)
except Exception as e: print('plot failed', e)
print('SCALE ANALYSIS DONE')
