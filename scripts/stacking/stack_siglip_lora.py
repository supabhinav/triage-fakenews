# Standalone W10: SigLIP-LoRA alone + late fusion with all+MLP (+ Qwen-3B). All metrics at 0.5,
# plus a val-tuned threshold (max val fake-F1) and a 5-seed probability ensemble.
import os, json, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
W = os.environ.get('FND_WORK', 'work'); DATA, RES = f'{W}/data', f'{W}/results'
df = pd.read_csv(f'{DATA}/fakeddit_clean.csv'); df['id'] = df.id.astype(str); label_of = dict(zip(df.id, df.label))
sn = pd.read_csv(f'{DATA}/snopes_clean.csv'); sn['id'] = sn.id.astype(str)
SPL = json.load(open(f'{DATA}/splits.json'))
TE, SN = [str(i) for i in SPL['test']], list(sn.id)
yte, ysn = np.array([label_of[i] for i in TE]), sn.label.values
def logit(p): p = np.clip(np.asarray(p, float), 1e-15, 1 - 1e-15); return np.log(p / (1 - p))
def metrics(y, p, t=0.5):
    y = np.asarray(y); yp = (np.asarray(p) >= t).astype(int)
    return dict(acc=accuracy_score(y, yp), precision=precision_score(y, yp, zero_division=0), recall=recall_score(y, yp, zero_division=0),
                f1=f1_score(y, yp, zero_division=0), macro_f1=f1_score(y, yp, average='macro', zero_division=0), auc=roc_auc_score(y, p))
def best_t(y, p):
    ts = np.linspace(0.2, 0.8, 61); f = [f1_score(y, (p >= t).astype(int), zero_division=0) for t in ts]; return float(ts[int(np.argmax(f))])
def ldq(f): d = pd.read_csv(f'{RES}/{f}.csv'); d['id'] = d.id.astype(str); return dict(zip(d.id, d.p_fake.fillna(0.5)))
Q3 = {**ldq('qwen_fakeddit_claim_true'), **ldq('qwen_snopes_claim_true')}
rows = []
def summ(name, PV, PT, PS, VY):
    r = {'model': name, 'seeds': len(PT)}
    a = pd.DataFrame([metrics(yte, p) for p in PT]); b = pd.DataFrame([metrics(ysn, p) for p in PS])
    for k in a.columns: r[f'fk_{k}'] = a[k].mean(); r[f'fk_{k}_sd'] = a[k].std()
    for k in ('acc', 'macro_f1', 'auc'): r[f'sn_{k}'] = b[k].mean()
    tt = [best_t(y, p) for y, p in zip(VY, PV)]
    c = pd.DataFrame([metrics(yte, p, t) for p, t in zip(PT, tt)])
    for k in ('acc', 'precision', 'recall', 'f1', 'macro_f1'): r[f'tuned_{k}'] = c[k].mean()
    r['tuned_t'] = float(np.mean(tt))
    # 5-seed ensemble: average probabilities; threshold 0.5 and threshold tuned on pooled val
    e = metrics(yte, np.mean(PT, 0))
    for k in e: r[f'ens_{k}'] = e[k]
    es = metrics(ysn, np.mean(PS, 0)); r['ens_sn_auc'] = es['auc']
    rows.append(r)
def val_y(s): return np.array([label_of[str(i)] for i in SPL[f'val_{s}']])
def single(name, tag):
    summ(name, [np.load(f'{RES}/probs_val_{tag}_s{s}.npy') for s in SEEDS], [np.load(f'{RES}/probs_{tag}_s{s}.npy') for s in SEEDS],
         [np.load(f'{RES}/probs_snopes_{tag}_s{s}.npy') for s in SEEDS], [val_y(s) for s in SEEDS])
TAGS = [t for t in ('siglip_lora', 'clipL_lora', 'deberta', 'siglip2_lora', 'clipL2_lora') if all(os.path.exists(f'{RES}/probs_{t}_s{s}.npy') for s in range(5))]
SEEDS = list(range(5)); print('W10S models', TAGS, flush=True)
single('all+MLP fusion', 'fusion_all_mlp')
for t in TAGS: single(t, t)
PROBS = {}
from sklearn.model_selection import cross_val_predict
def late(name, tags, use_q3):
    PV, PT, PS, VY = [], [], [], []
    for s in SEEDS:
        va = [str(i) for i in SPL[f'val_{s}']]; yva = val_y(s)
        def F_(ids, pre):
            cols = [logit(np.load(f'{RES}/probs{pre}{t}_s{s}.npy')) for t in ['fusion_all_mlp'] + tags]
            if use_q3: cols.append(logit([Q3.get(i, 0.5) for i in ids]))
            return np.column_stack(cols)
        Xv = F_(va, '_val_'); clf = LogisticRegression(max_iter=1000).fit(Xv, yva)
        PV.append(cross_val_predict(LogisticRegression(max_iter=1000), Xv, yva, cv=5, method='predict_proba')[:, 1]); VY.append(yva)
        PT.append(clf.predict_proba(F_(TE, '_'))[:, 1]); PS.append(clf.predict_proba(F_(SN, '_snopes_'))[:, 1])
        if s == SEEDS[0]: print('W10S', name, 'LR w', np.round(clf.coef_[0], 2), flush=True)
    summ(name, PV, PT, PS, VY); PROBS[name] = PT
late('late: all+MLP + Qwen-3B (week-3 best)', [], True)
for t in TAGS: late(f'late: all+MLP + {t} + Qwen-3B', [t], True)
if len(TAGS) > 1: late('late: all+MLP + ' + ' + '.join(TAGS) + ' + Qwen-3B', TAGS, True)
if len(TAGS) > 1: late('late: all+MLP + ' + ' + '.join(TAGS), TAGS, False)
T = pd.DataFrame(rows).round(4); T.to_csv(f'{RES}/week5_siglip_lora_full.csv', index=False)
a, b = PROBS[list(PROBS)[-2] if len(TAGS) > 1 else list(PROBS)[-1]], PROBS['late: all+MLP + Qwen-3B (week-3 best)']
rng = np.random.default_rng(0); idx = rng.integers(0, len(yte), (2000, len(yte)))
da = np.array([np.mean([((x[i] >= .5) == yte[i]).mean() - ((y[i] >= .5) == yte[i]).mean() for x, y in zip(a, b)]) for i in idx])
du = np.array([np.mean([roc_auc_score(yte[i], x[i]) - roc_auc_score(yte[i], y[i]) for x, y in zip(a, b)]) for i in idx[:300]])
df1 = np.array([np.mean([f1_score(yte[i], (x[i] >= .5).astype(int)) - f1_score(yte[i], (y[i] >= .5).astype(int)) for x, y in zip(a, b)]) for i in idx[:500]])
boot = (f'd_acc {da.mean():+.4f} [{np.percentile(da,2.5):.4f},{np.percentile(da,97.5):.4f}] p={(da<=0).mean():.4f}; '
        f'd_auc {du.mean():+.4f} [{np.percentile(du,2.5):.4f},{np.percentile(du,97.5):.4f}] p={(du<=0).mean():.4f}; '
        f'd_fakeF1 {df1.mean():+.4f} [{np.percentile(df1,2.5):.4f},{np.percentile(df1,97.5):.4f}] p={(df1<=0).mean():.4f}')
open(f'{RES}/week5_boot.txt', 'w').write(boot)
print('W10S BOOT', boot)
print(T.to_string(index=False))
