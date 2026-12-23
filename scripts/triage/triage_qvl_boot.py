# Paired bootstrap: TRIAGE run WITH QVL-LoRA in the pattern expert vs the original run (results/trust; results/trust_qvl = rerun with PAT += qvl3b_lora), same posts.
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import triage as T
W = os.environ.get('FND_WORK', 'work')
from sklearn.metrics import roc_auc_score
A = np.load(f'{W}/results/trust_qvl/triage_preds.npz', allow_pickle=True)
B = np.load(f'{W}/results/trust/triage_preds.npz', allow_pickle=True)
SYS = ['TRIAGE-U unsupervised reliability gate only (no router training)', 'TRIAGE (full)', 'Previous best system, raw (no recalibration)', 'Pattern expert only (DA-gated, calibrated)']
rng = np.random.default_rng(0); out = []
for proto in ('shift', 'strict'):
    for d in T.DOMS:
        y = T.Y[d]; n = len(y)
        if d == 'me' and T.me_event:
            ev = np.array([T.me_event[i] for i in T.IDS[d]]); E = np.unique(ev); EI = {e: np.where(ev == e)[0] for e in E}
            BI = [np.concatenate([EI[e] for e in rng.choice(E, len(E))]) for _ in range(2000)]
        else: BI = list(rng.integers(0, n, (2000, n)))
        for s in SYS:
            k = f'{proto}|{s}|{d}'
            if k not in A or k not in B: continue
            a = np.mean(A[k], 0) if np.ndim(A[k]) > 1 else A[k]; b = np.mean(B[k], 0) if np.ndim(B[k]) > 1 else B[k]
            dd = np.array([roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i]) for i in BI if 0 < y[i].mean() < 1])
            ac = np.array([((a[i] >= .5) == y[i]).mean() - ((b[i] >= .5) == y[i]).mean() for i in BI])
            out.append(f'{proto} {d} {s.split()[0]}{"-U" if "TRIAGE-U" in s else ""} AUC {roc_auc_score(y,a):.3f} vs {roc_auc_score(y,b):.3f} d {dd.mean():+.3f} CI [{np.percentile(dd,2.5):+.3f},{np.percentile(dd,97.5):+.3f}] p2 {2*min((dd<=0).mean(),(dd>=0).mean()):.3f} | dacc {ac.mean():+.3f} p2 {2*min((ac<=0).mean(),(ac>=0).mean()):.3f}')
txt = '\n'.join(out).replace('TRIAGE-U-U', 'TRIAGE-U'); open(f'{W}/results/trust_qvl/qvl_vs_noqvl_boot.txt', 'w').write(txt); print(txt)
