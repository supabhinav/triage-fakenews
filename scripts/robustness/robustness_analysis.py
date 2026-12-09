# Robustness table (CPU): per condition x model, mean over seeds of acc / fake-class F1 / AUC and drop vs clean,
# plus a late-fusion stack of the perturbable models (frozen fusion + CLIP B/32 LoRA + CLIP-L LoRA + SigLIP LoRA; LR on clean val logits).
import os, json, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, precision_score, recall_score
W = os.environ.get('FND_WORK', 'work'); DATA, RES = f'{W}/data', f'{W}/results'
df = pd.read_csv(f'{DATA}/fakeddit_clean.csv'); df['id'] = df.id.astype(str); lab = dict(zip(df.id, df.label))
SPL = json.load(open(f'{DATA}/splits.json')); y = np.array([lab[str(i)] for i in SPL['test']])
CONDS = ['clean', 'img_noise', 'img_jpeg', 'img_blur', 'img_swap', 'img_blank', 'txt_typo', 'txt_drop', 'txt_blank']
MOD = {'b32me_lora': ('CLIP B/32 + LoRA (paper method)', range(5)), 'clipLme_lora': ('CLIP-L/14-336 + LoRA', range(2)),
       'siglipme_lora': ('SigLIP-so400m + LoRA', range(1)), 'robfusion': ('Frozen CLIP+SigLIP fusion (all+MLP)', range(5))}
def met(p): yp = (p >= .5).astype(int); return dict(acc=accuracy_score(y, yp), P=precision_score(y, yp, zero_division=0), R=recall_score(y, yp, zero_division=0), F1=f1_score(y, yp, zero_division=0), AUC=roc_auc_score(y, p))
def ld(c, t, s): f = f'{RES}/rob_{c}_{t}_s{s}.npy'; return np.load(f) if os.path.exists(f) else None
def logit(p): p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))
rows = []
for c in CONDS:
    for t, (nm, seeds) in MOD.items():
        R = [met(p) for s in seeds if (p := ld(c, t, s)) is not None]
        if R: rows.append({'condition': c, 'model': nm, 'seeds': len(R), **pd.DataFrame(R).mean().to_dict()})
    R = []
    for s in (0, 1):
        sel = [('robfusion', s), ('b32me_lora', s), ('clipLme_lora', s), ('siglipme_lora', 0)]
        va = [str(i) for i in SPL[f'val_{s}']]; yva = np.array([lab[i] for i in va])
        V = [f'{RES}/probs_val_{t}_s{ss}.npy' for t, ss in sel]; P = [ld(c, t, ss) for t, ss in sel]
        if not all(os.path.exists(v) for v in V) or any(p is None for p in P): continue
        clf = LogisticRegression(max_iter=1000).fit(np.column_stack([logit(np.load(v)) for v in V]), yva)
        R.append(met(clf.predict_proba(np.column_stack([logit(p) for p in P]))[:, 1]))
    if R: rows.append({'condition': c, 'model': 'Stack (fusion + B/32 + CLIP-L + SigLIP)', 'seeds': len(R), **pd.DataFrame(R).mean().to_dict()})
T = pd.DataFrame(rows)
clean = T[T.condition == 'clean'].set_index('model')
for k in ('acc', 'F1', 'AUC'): T[f'd_{k}'] = T[k] - T.model.map(clean[k])
T.to_csv(f'{RES}/robustness_table.csv', index=False)
pd.set_option('display.width', 250); print(T.round(4).to_string(index=False))
print('pivot d_acc\n', T.pivot(index='condition', columns='model', values='d_acc').reindex(CONDS).round(3).to_string())
print('ROB ANALYSIS DONE')
