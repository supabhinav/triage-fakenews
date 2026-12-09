# Paper analyses on saved probabilities (CPU only):
#  (1) leave-one-out ablation of the best late-fusion stack, (2) single components,
#  (3) significance vs the reproduced paper baseline (CLIP B/32 + LoRA r16), (4) error analysis.
# Every stack is a per-seed logistic regression on val logits (same as week5_w10s_analysis.py).
import os, json, re, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
W = os.environ.get('FND_WORK', 'work'); DATA, RES = f'{W}/data', f'{W}/results'
df = pd.read_csv(f'{DATA}/fakeddit_clean.csv'); df['id'] = df.id.astype(str); label_of = dict(zip(df.id, df.label)); text_of = dict(zip(df.id, df.text))
sn = pd.read_csv(f'{DATA}/snopes_clean.csv'); sn['id'] = sn.id.astype(str)
SPL = json.load(open(f'{DATA}/splits.json')); TE, SN = [str(i) for i in SPL['test']], list(sn.id)
yte, ysn = np.array([label_of[i] for i in TE]), sn.label.values; SEEDS = range(5)
def logit(p): p = np.clip(np.asarray(p, float), 1e-15, 1 - 1e-15); return np.log(p / (1 - p))
def ldq(f): d = pd.read_csv(f'{RES}/{f}.csv'); d['id'] = d.id.astype(str); return dict(zip(d.id, d.p_fake.fillna(0.5)))
Q3 = {**ldq('qwen_fakeddit_claim_true'), **ldq('qwen_snopes_claim_true')}
def has(t): return all(os.path.exists(f'{RES}/probs_{t}_s{s}.npy') for s in SEEDS)
NAMES = {'fusion_all_mlp': 'Frozen CLIP+SigLIP fusion (all+MLP)', 'siglip_lora': 'SigLIP-so400m LoRA', 'clipL_lora': 'CLIP ViT-L/14 LoRA',
         'deberta': 'DeBERTa-v3-large (text)', 'siglip2_lora': 'SigLIP LoRA v2', 'clipL2_lora': 'CLIP-L LoRA v2', 'Q3': 'Qwen2.5-VL-3B zero-shot'}
COMP = [t for t in NAMES if t == 'Q3' or has(t)]
def col(t, s, ids, pre):
    if t == 'Q3': return logit([Q3.get(i, 0.5) for i in ids])
    return logit(np.load(f'{RES}/probs{pre}{t}_s{s}.npy'))
def stack(comps):
    PT, PS = [], []
    for s in SEEDS:
        va = [str(i) for i in SPL[f'val_{s}']]; yva = np.array([label_of[i] for i in va])
        F = lambda ids, pre: np.column_stack([col(t, s, ids, pre) for t in comps])
        clf = LogisticRegression(max_iter=1000).fit(F(va, '_val_'), yva)
        PT.append(clf.predict_proba(F(TE, '_'))[:, 1]); PS.append(clf.predict_proba(F(SN, '_snopes_'))[:, 1])
    return np.array(PT), np.array(PS)
def prf(y, yp):
    tp = (y & yp).sum(-1); fp = ((1 - y) & yp).sum(-1); fn = (y & (1 - yp)).sum(-1)
    p = tp / np.maximum(tp + fp, 1); r = tp / np.maximum(tp + fn, 1); return p, r, 2 * p * r / np.maximum(p + r, 1e-12)
def met(y, p):
    yp = (p >= .5).astype(int); P, R, F = prf(y, yp); acc = (yp == y).mean()
    P0, R0, F0 = prf(1 - y, 1 - yp); return dict(acc=acc, precision=P, recall=R, f1=F, macro_f1=(F + F0) / 2, auc=roc_auc_score(y, p))
def row(name, PT, PS):
    a = pd.DataFrame([met(yte, p) for p in PT]); r = {'model': name}
    for k in a.columns: r[k] = a[k].mean(); r[k + '_sd'] = a[k].std()
    e = met(yte, PT.mean(0)); r.update({f'ens_{k}': v for k, v in e.items()})
    r['snopes_auc'] = np.mean([roc_auc_score(ysn, p) for p in PS]); return r
rng = np.random.default_rng(0); B = 2000; IDX = rng.integers(0, len(yte), (B, len(yte)))
def boot(pa, pb):  # pa, pb: ensemble probs (mean over seeds); returns deltas a-b with CI and one-sided p
    yb = yte[IDX]; out = {}
    for nm, fn in (('acc', lambda pp: ((pp >= .5).astype(int) == yb).mean(1)), ('precision', lambda pp: prf(yb, (pp >= .5).astype(int))[0]),
                   ('recall', lambda pp: prf(yb, (pp >= .5).astype(int))[1]), ('f1', lambda pp: prf(yb, (pp >= .5).astype(int))[2])):
        d = fn(pa[IDX]) - fn(pb[IDX]); out[nm] = (d.mean(), np.percentile(d, 2.5), np.percentile(d, 97.5), (d <= 0).mean())
    d = np.array([roc_auc_score(yte[i], pa[i]) - roc_auc_score(yte[i], pb[i]) for i in IDX[:500]])
    out['auc'] = (d.mean(), np.percentile(d, 2.5), np.percentile(d, 97.5), (d <= 0).mean()); return out
def mcnemar(pa, pb):
    a, b = (pa >= .5) == yte, (pb >= .5) == yte; n01, n10 = int((a & ~b).sum()), int((~a & b).sum())
    from scipy.stats import binomtest; return n01, n10, binomtest(n01, n01 + n10, .5).pvalue
FULL = [c for c in COMP if c not in ('siglip2_lora', 'clipL2_lora')]  # stack reported in run 9
EXTRA = [c for c in COMP if c in ('siglip2_lora', 'clipL2_lora')]
rows, ens = [], {}
PT, PS = stack(FULL); rows.append(row('FULL: ' + ' + '.join(NAMES[c] for c in FULL), PT, PS)); ens['FULL'] = PT.mean(0)
for c in FULL:
    rest = [x for x in FULL if x != c]; PT, PS = stack(rest); rows.append(row(f'FULL minus {NAMES[c]}', PT, PS)); ens[f'-{c}'] = PT.mean(0)
if EXTRA:
    PT, PS = stack(FULL + EXTRA); rows.append(row('FULL plus ' + ' + '.join(NAMES[c] for c in EXTRA), PT, PS)); ens['+extra'] = PT.mean(0)
for mn in (['clipL_lora', 'deberta', 'Q3'], ['fusion_all_mlp', 'clipL_lora', 'deberta', 'Q3'], ['clipL_lora', 'Q3']):
    PT, PS = stack(mn); rows.append(row('MIN: ' + ' + '.join(NAMES[c] for c in mn), PT, PS)); ens['min:' + '+'.join(mn)] = PT.mean(0)
for c in COMP:
    if c == 'Q3': p = np.array([[Q3.get(i, .5) for i in TE]] * 5); q = np.array([[Q3.get(i, .5) for i in SN]] * 5)
    else: p = np.array([np.load(f'{RES}/probs_{c}_s{s}.npy') for s in SEEDS]); q = np.array([np.load(f'{RES}/probs_snopes_{c}_s{s}.npy') for s in SEEDS])
    rows.append(row(f'alone: {NAMES[c]}', p, q))
BASE = 'lora_r16'
if has(BASE):
    p = np.array([np.load(f'{RES}/probs_{BASE}_s{s}.npy') for s in SEEDS]); q = np.array([np.load(f'{RES}/probs_snopes_{BASE}_s{s}.npy') for s in SEEDS]) if all(os.path.exists(f'{RES}/probs_snopes_{BASE}_s{s}.npy') for s in SEEDS) else np.full((5, len(SN)), .5)
    rows.append(row('baseline: CLIP B/32 + LoRA r16 (paper method, our reproduction)', p, q)); ens['base'] = p.mean(0)
T = pd.DataFrame(rows).round(4); T.to_csv(f'{RES}/paper_ablation.csv', index=False)
sig = []
for k, nm in [('base', 'FULL vs reproduced CLIP+LoRA r16 baseline')] + [(f'-{c}', f'FULL vs FULL minus {NAMES[c]}') for c in FULL] + ([('+extra', 'FULL plus v2 models vs FULL')] if EXTRA else []) + [(k, f'FULL vs {k}') for k in list(ens) if k.startswith('min:')]:
    if k not in ens: continue
    a, b = (ens['+extra'], ens['FULL']) if k == '+extra' else (ens['FULL'], ens[k]); o = boot(a, b); n01, n10, pm = mcnemar(a, b)
    r = {'comparison': nm, 'mcnemar_a_only_right': n01, 'mcnemar_b_only_right': n10, 'mcnemar_p': pm}
    for m, (d, lo, hi, p) in o.items(): r.update({f'd_{m}': d, f'd_{m}_lo': lo, f'd_{m}_hi': hi, f'p_{m}': p})
    sig.append(r)
S = pd.DataFrame(sig).round(4); S.to_csv(f'{RES}/paper_significance.csv', index=False)
# error analysis on the FULL 5-seed ensemble
pf = ens['FULL']; yp = (pf >= .5).astype(int); E = pd.DataFrame({'id': TE, 'y': yte, 'p_full': pf, 'pred': yp, 'text': [text_of[i] for i in TE]})
if 'base' in ens: E['p_base'] = ens['base']
E['nwords'] = E.text.fillna('').str.split().str.len(); E['correct'] = (E.pred == E.y)
E['len_bin'] = pd.cut(E.nwords, [-1, 5, 10, 15, 25, 1000], labels=['0-5', '6-10', '11-15', '16-25', '26+'])
L = E.groupby('len_bin', observed=True).agg(n=('y', 'size'), frac_fake=('y', 'mean'), acc=('correct', 'mean')).reset_index()
conf = {'TN': int(((yp == 0) & (yte == 0)).sum()), 'FP': int(((yp == 1) & (yte == 0)).sum()), 'FN': int(((yp == 0) & (yte == 1)).sum()), 'TP': int(((yp == 1) & (yte == 1)).sum())}
E['conf_bin'] = pd.cut((E.p_full - .5).abs(), [0, .1, .2, .3, .4, .5], include_lowest=True)
C = E.groupby('conf_bin', observed=True).agg(n=('y', 'size'), acc=('correct', 'mean')).reset_index()
L.to_csv(f'{RES}/paper_err_by_length.csv', index=False); C.to_csv(f'{RES}/paper_err_by_confidence.csv', index=False)
E[~E.correct].assign(conf=lambda d: (d.p_full - .5).abs()).sort_values('conf', ascending=False).head(200).to_csv(f'{RES}/paper_top_errors.csv', index=False)
if 'p_base' in E: flips = dict(fixed=int((((E.p_base >= .5) != E.y) & E.correct).sum()), broken=int((((E.p_base >= .5) == E.y) & ~E.correct).sum()))
else: flips = {}
json.dump({'confusion': conf, 'flips_vs_baseline': flips, 'components': COMP}, open(f'{RES}/paper_error_summary.json', 'w'))
cols = ['model', 'acc', 'acc_sd', 'precision', 'recall', 'f1', 'macro_f1', 'auc', 'snopes_auc', 'ens_acc', 'ens_precision', 'ens_f1', 'ens_auc']
print(T[cols].round(4).to_string(index=False))
print(S[['comparison', 'd_acc', 'p_acc', 'd_precision', 'p_precision', 'd_f1', 'p_f1', 'd_auc', 'p_auc', 'mcnemar_a_only_right', 'mcnemar_b_only_right', 'mcnemar_p']].to_string(index=False))
print('confusion', conf, '| flips vs baseline', flips); print(L.round(3).to_string(index=False)); print(C.round(3).to_string(index=False))
