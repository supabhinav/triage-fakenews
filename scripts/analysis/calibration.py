# Calibration (CPU): ECE (15 equal-width bins), Brier, NLL of every 4k-regime component and of the late-fusion stack,
# raw and after temperature scaling fitted on each seed's 400 val posts; in-domain (Fakeddit test) and cross-domain (Snopes, MediaEval-EN).
import os, json, numpy as np, pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
W = os.environ.get('FND_WORK', 'work'); DATA, RES = f'{W}/data', f'{W}/results'
df = pd.read_csv(f'{DATA}/fakeddit_clean.csv'); df['id'] = df.id.astype(str); lab = dict(zip(df.id, df.label))
sn = pd.read_csv(f'{DATA}/snopes_clean.csv'); me = pd.read_csv(f'{DATA}/mediaeval_clean.csv'); EN = me.en.values == 1
SPL = json.load(open(f'{DATA}/splits.json')); TE = [str(i) for i in SPL['test']]
Y = {'': np.array([lab[i] for i in TE]), 'snopes_': sn.label.values, 'me_': me.label.values}
def lg(p): p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6); return np.log(p / (1 - p))
sig = lambda z: 1 / (1 + np.exp(-z))
def ece(y, p, B=15):
    b = np.minimum((p * B).astype(int), B - 1); return sum(abs(y[b == k].mean() - p[b == k].mean()) * (b == k).mean() for k in range(B) if (b == k).any())
def scores(y, p): p = np.clip(p, 1e-6, 1 - 1e-6); return dict(ECE=ece(y, p), Brier=np.mean((p - y) ** 2), NLL=-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
def fitT(z, y): return minimize_scalar(lambda T: -np.mean(y * np.log(sig(z / T) + 1e-12) + (1 - y) * np.log(1 - sig(z / T) + 1e-12)), bounds=(0.05, 20), method='bounded').x
def q3(src, ids):
    d = pd.read_csv(f'{RES}/qwen_{src}_claim_true.csv'); m = dict(zip(d.id.astype(str), d.p_fake.fillna(.5))); return np.array([m.get(str(i), .5) for i in ids])
COMP = {'CLIP B/32 + LoRA (paper method)': ('b32me_lora', range(5)), 'CLIP-L/14-336 + LoRA': ('clipLme_lora', range(2)), 'SigLIP + LoRA': ('siglipme_lora', range(1)),
        'Frozen fusion (all+MLP)': ('sc3600_fusion_all_mlp', range(5)), 'DeBERTa-v3-large': ('sc3600_deberta', range(2)), 'Rationale-distilled CLIP-L': ('distill_clipL_lam0.5', range(2))}
def ld(pre, t, s): f = f'{RES}/probs_{pre}{t}_s{s}.npy'; return np.load(f) if os.path.exists(f) else None
rows = []
def add(name, getp, seeds):
    for dom, ids_mask in (('', None), ('snopes_', None), ('me_', EN)):
        R = []
        for s in seeds:
            pv, p = getp('val_', s), getp(dom, s)
            if pv is None or p is None: continue
            yva = np.array([lab[str(i)] for i in SPL[f'val_{s}']]); y = Y[dom]
            if ids_mask is not None: p, y = p[ids_mask], y[ids_mask]
            T = fitT(lg(pv), yva); r = {**{k + '_raw': v for k, v in scores(y, p).items()}, **{k + '_TS': v for k, v in scores(y, sig(lg(p) / T)).items()}, 'T': T}; R.append(r)
        if R: rows.append({'model': name, 'domain': {'': 'Fakeddit test', 'snopes_': 'Snopes', 'me_': 'MediaEval-EN'}[dom], 'seeds': len(R), **pd.DataFrame(R).mean().to_dict()})
for nm, (t, seeds) in COMP.items(): add(nm, lambda pre, s, t=t: ld(pre, t, s), seeds)
QS = {'val_': None, '': q3('fakeddit', TE), 'snopes_': q3('snopes', sn.id), 'me_': q3('me', me.id)}
add('Qwen2.5-VL-3B zero-shot', lambda pre, s: q3('fakeddit', SPL[f'val_{s}']) if pre == 'val_' else QS[pre], range(5))
def stack(pre, s):
    ts = [('sc3600_fusion_all_mlp', s), ('clipLme_lora', s), ('sc3600_deberta', s)]
    if any(ld('val_', t, ss) is None for t, ss in ts): return None
    va = [str(i) for i in SPL[f'val_{s}']]; yva = np.array([lab[i] for i in va])
    X = lambda p_: np.column_stack([lg(ld(p_, t, ss)) for t, ss in ts] + [lg(q3('fakeddit', va) if p_ == 'val_' else QS[p_])])
    # val probabilities from a 5-fold cross-fit so the temperature is not fitted on the stacker's own training data
    if pre == 'val_':
        from sklearn.model_selection import cross_val_predict
        return cross_val_predict(LogisticRegression(max_iter=1000), X('val_'), yva, cv=5, method='predict_proba')[:, 1]
    return LogisticRegression(max_iter=1000).fit(X('val_'), yva).predict_proba(X(pre))[:, 1]
add('Late-fusion stack (fusion + CLIP-L + DeBERTa + Qwen-3B)', stack, range(2))
T = pd.DataFrame(rows); T.to_csv(f'{RES}/calibration_table.csv', index=False); pd.set_option('display.width', 250)
print(T[['model', 'domain', 'seeds', 'ECE_raw', 'ECE_TS', 'Brier_raw', 'Brier_TS', 'NLL_raw', 'NLL_TS', 'T']].round(4).to_string(index=False))
try:
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    for a, dom, mask in zip(ax, ('', 'snopes_', 'me_'), (None, None, EN)):
        for nm, g in (('CLIP B/32 + LoRA (paper)', lambda p_: ld(p_, 'b32me_lora', 0)), ('Stack', lambda p_: stack(p_, 0)), ('Qwen-3B', lambda p_: QS[p_])):
            p = g(dom); y = Y[dom]
            if p is None: continue
            if mask is not None: p, y = p[mask], y[mask]
            b = np.minimum((p * 10).astype(int), 9); xs = [p[b == k].mean() for k in range(10) if (b == k).sum() > 5]; ys = [y[b == k].mean() for k in range(10) if (b == k).sum() > 5]
            a.plot(xs, ys, marker='o', label=nm)
        a.plot([0, 1], [0, 1], 'k--', lw=1); a.set_title({'': 'Fakeddit test', 'snopes_': 'Snopes', 'me_': 'MediaEval-EN'}[dom]); a.set_xlabel('predicted p(fake)'); a.set_ylabel('observed fake rate'); a.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(f'{RES}/reliability.png', dpi=120)
except Exception as e: print('plot failed', e)
print('CALIB DONE')
