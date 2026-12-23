# Fuse Snopes 5-fold OOF text-LoRA (Qwen2.5-7B, mean over seeds) with the zero-shot evidence ensemble (allrev knowledge expert).
# Equal-weight logit average (no tuning -> no leakage). Paired bootstrap (5000) vs knowledge alone. Output results/xdom_fuse.txt
# Zero-shot expert logits (id, y, zknow, zpat) come from xdom_combo.py's build('sn'); the paper-run file is results/scores/snopes_zero_shot_logits.csv.
import numpy as np, pandas as pd, os
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score
W = os.environ.get('FND_WORK', 'work')
z = np.load(f'{W}/results/xdom_textlora_q7b.npz', allow_pickle=True)
ids = [str(i) for i in z['ids']]; ks = [k for k in z.files if k.startswith('cv5_s')]
def lg(p): p = np.clip(np.nan_to_num(np.asarray(p, float), nan=.5), 1e-6, 1 - 1e-6); return np.log(p / (1 - p))
L = pd.DataFrame({'id': ids, 'zl': np.mean([lg(z[k]) for k in ks], 0), 'zl0': lg(z['zero'])})
K = pd.read_csv(os.environ.get('SN_ZS', 'results/scores/snopes_zero_shot_logits.csv'), dtype={'id': str})
d = K.merge(L, on='id'); y = d.y.values
S = {'knowledge_zs': d.zknow.values, 'lora_oof': d.zl.values, 'lora_zeroshot': d.zl0.values,
     'fuse_know+lora': (d.zknow.values + d.zl.values) / 2, 'fuse_know+lora+pat': (d.zknow.values + d.zl.values + d.zpat.values) / 3}
def m(s): p = (s > 0).astype(int); return roc_auc_score(y, s), accuracy_score(y, p), f1_score(y, p, average='macro'), f1_score(y, p)
out = [f'n={len(d)} (matched of {len(K)}), seeds={ks}', 'name AUC acc mF1 fakeF1 | dAUC vs knowledge [95% CI] p(two-sided)']
rng = np.random.default_rng(0); B = [rng.integers(0, len(y), len(y)) for _ in range(5000)]
for n, s in S.items():
    a = m(s); line = f'{n} ' + ' '.join(f'{x:.3f}' for x in a)
    if n != 'knowledge_zs':
        dd = []
        for b in B:
            if len(set(y[b])) < 2: continue
            dd.append(roc_auc_score(y[b], s[b]) - roc_auc_score(y[b], S['knowledge_zs'][b]))
        dd = np.array(dd); p = 2 * min((dd <= 0).mean(), (dd >= 0).mean())
        line += f' | {a[0] - m(S["knowledge_zs"])[0]:+.3f} [{np.percentile(dd, 2.5):+.3f},{np.percentile(dd, 97.5):+.3f}] p={p:.3f}'
    out.append(line)
open(f'{W}/results/xdom_fuse.txt', 'w').write('\n'.join(out)); print('\n'.join(out))
