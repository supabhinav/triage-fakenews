# CPU analysis of the extension experiments -> results/ext/ext_tables.md (+ csvs). Reads baselines from results/, extensions from results/ext/.
import os, json, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from scipy.stats import binomtest
W = os.environ.get('FND_WORK', 'work'); DATA, RES, RX, EXT = f'{W}/data', f'{W}/results', f'{W}/results/ext', f'{W}/data/ext'
df = pd.read_csv(f'{DATA}/fakeddit_clean.csv'); sn = pd.read_csv(f'{DATA}/snopes_clean.csv'); me = pd.read_csv(f'{DATA}/mediaeval_clean.csv')
for x in (df, sn, me): x['id'] = x.id.astype(str)
lab = dict(zip(df.id, df.label)); SPL = json.load(open(f'{DATA}/splits.json')); TE = [str(i) for i in SPL['test']]; yte = np.array([lab[i] for i in TE])
ysn = sn.label.values; EN = me.en.values == 1; yme = me.label.values[EN]
OUT = []
def say(s=''): print(s, flush=True); OUT.append(s)
def logit(p): p = np.clip(np.asarray(p, float), 1e-15, 1 - 1e-15); return np.log(p / (1 - p))
ALIAS = {'fusion_all_mlp': ['fusion_all_mlp', 'fusionme_all_mlp', 'ext_base'], 'siglip_lora': ['siglip_lora', 'siglipme_lora'],
         'clipL_lora': ['clipL_lora', 'clipLme_lora'], 'deberta': ['deberta', 'sc3600_deberta']}
def path(pre, t, s):
    for a in ALIAS.get(t, [t]):
        for d in (RX, RES):
            f = f'{d}/{pre}{a}_s{s}.npy'
            if os.path.exists(f): return f
def ld(pre, t, s): f = path(pre, t, s); return None if f is None else np.nan_to_num(np.load(f), nan=0.5)
def seeds(t, pres=('probs_val_', 'probs_')): return [s for s in range(5) if all(path(p, t, s) for p in pres)]
def ldq(f): d = pd.read_csv(f'{RES}/{f}.csv'); return dict(zip(d.id.astype(str), d.p_fake.fillna(.5)))
Q3 = {**ldq('qwen_fakeddit_claim_true'), **ldq('qwen_snopes_claim_true')}
try: Q3.update(ldq('qwen_me_claim_true'))
except Exception: pass
def prf(y, yp):
    tp = (y & yp).sum(-1); fp = ((1 - y) & yp).sum(-1); fn = (y & (1 - yp)).sum(-1); p = tp / np.maximum(tp + fp, 1); r = tp / np.maximum(tp + fn, 1)
    return p, r, 2 * p * r / np.maximum(p + r, 1e-12)
def met(y, p):
    yp = (p >= .5).astype(int); P, R, F = prf(y, yp); return dict(acc=(yp == y).mean(), P=P, R=R, F1=F, AUC=roc_auc_score(y, p))
rng = np.random.default_rng(0); IDX = rng.integers(0, len(yte), (2000, len(yte)))
def boot(pa, pb):
    yb = yte[IDX]; o = {}
    for nm, k in (('acc', None), ('P', 0), ('R', 1), ('F1', 2)):
        f = (lambda pp: ((pp >= .5).astype(int) == yb).mean(1)) if k is None else (lambda pp, k=k: prf(yb, (pp >= .5).astype(int))[k])
        d = f(pa[IDX]) - f(pb[IDX]); o[nm] = (d.mean(), (d <= 0).mean())
    d = np.array([roc_auc_score(yte[i], pa[i]) - roc_auc_score(yte[i], pb[i]) for i in IDX[:500]]); o['AUC'] = (d.mean(), (d <= 0).mean())
    a, b = (pa >= .5) == yte, (pb >= .5) == yte; n01, n10 = int((a & ~b).sum()), int((~a & b).sum()); o['mcnemar_p'] = binomtest(n01, n01 + n10, .5).pvalue if n01 + n10 else 1.0
    return o
def fmt_boot(o): return ' '.join(f'{k} {o[k][0]:+.4f} (p={o[k][1]:.3f})' for k in ('acc', 'P', 'R', 'F1', 'AUC')) + f' | McNemar p={o["mcnemar_p"]:.3g}'
def table(rows, cols):
    say('| ' + ' | '.join(cols) + ' |'); say('|' + '---|' * len(cols))
    for r in rows: say('| ' + ' | '.join(str(r.get(c, '')) for c in cols) + ' |')
f3 = lambda m, s=None: f'{m:.3f}' + (f'±{s:.3f}' if s is not None and s == s else '')

RX2 = RX
say('## Qwen2.5-VL-3B LoRA fine-tune (Fakeddit) — single model and late-fusion stacks')
T = 'qvl3b_lora'; S = [s for s in range(5) if path('probs_', T, s) and path('probs_val_', T, s)]
say(f'seeds with Qwen-VL-LoRA outputs: {S}')
rows = []
for s in S:
    m = met(yte, ld('probs_', T, s)); r = {'model': f'Qwen2.5-VL-3B LoRA s{s}', **{k: f3(v) for k, v in m.items()}}
    if path('probs_snopes_', T, s): r['Snopes AUC'] = f3(roc_auc_score(ysn, ld('probs_snopes_', T, s))); r['Snopes acc'] = f3((((ld('probs_snopes_', T, s)) >= .5) == ysn).mean())
    if path('probs_me_', T, s): r['ME AUC'] = f3(roc_auc_score(yme, ld('probs_me_', T, s)[EN]))
    rows.append(r)
q0 = np.array([Q3.get(i, .5) for i in TE]); m = met(yte, q0); rows.append({'model': 'Qwen2.5-VL-3B zero-shot (claim_true)', **{k: f3(v) for k, v in m.items()},
    'Snopes AUC': f3(roc_auc_score(ysn, [Q3.get(i, .5) for i in sn.id]))})
table(rows, ['model', 'acc', 'P', 'R', 'F1', 'AUC', 'Snopes AUC', 'Snopes acc', 'ME AUC'])
def col(t, s, ids, pre): return logit([Q3.get(i, .5) for i in ids]) if t == 'Q3' else logit(ld(pre, t, s))
def stack(comps, dsets=('fd', 'sn')):
    S = sorted(set.intersection(*[set(seeds(c, ('probs_val_', 'probs_') + (('probs_snopes_',) if 'sn' in dsets else ()) + (('probs_me_',) if 'me' in dsets else ()))) for c in comps if c != 'Q3']))
    PT, PS, PM, W8 = [], [], [], []
    for s in S:
        va = [str(i) for i in SPL[f'val_{s}']]; yva = np.array([lab[i] for i in va]); Fm = lambda ids, pre: np.column_stack([col(c, s, ids, pre) for c in comps])
        clf = LogisticRegression(max_iter=1000).fit(Fm(va, 'probs_val_'), yva); W8.append(clf.coef_[0])
        PT.append(clf.predict_proba(Fm(TE, 'probs_'))[:, 1])
        if 'sn' in dsets: PS.append(clf.predict_proba(Fm(list(sn.id), 'probs_snopes_'))[:, 1])
        if 'me' in dsets: PM.append(clf.predict_proba(Fm(list(me.id), 'probs_me_'))[:, 1][EN])
    return S, np.array(PT), np.array(PS), np.array(PM), np.mean(W8, 0) if W8 else None

N20 = os.environ.get('QVL_N')
if N20:
    T = f'sc{N20}_qvl3b_lora'; S = [s for s in range(5) if path('probs_', T, s) and path('probs_val_', T, s)]
    say(f'\n## {N20}-post training set: Qwen-VL-LoRA seeds {S}')
    rows = []
    for s in S:
        m = met(yte, ld('probs_', T, s)); rows.append({'model': f'Qwen2.5-VL-3B LoRA ({N20}) s{s}', **{k: f3(v) for k, v in m.items()}, 'Snopes AUC': f3(roc_auc_score(ysn, ld('probs_snopes_', T, s))), 'ME AUC': f3(roc_auc_score(yme, ld('probs_me_', T, s)[EN]))})
    table(rows, ['model', 'acc', 'P', 'R', 'F1', 'AUC', 'Snopes AUC', 'ME AUC'])
    F20 = [f'sc{N20}_fusion_all_mlp', f'sc{N20}_clipL', f'sc{N20}_deberta', 'Q3']
    STK20 = {'20k stack (fusion + CLIP-L + DeBERTa + Qwen zero-shot)': F20, '20k stack + Qwen-VL-LoRA(20k)': F20 + [T], '20k stack + Qwen-VL-LoRA(4k)': F20 + ['qvl3b_lora'],
             '20k stack, Qwen zero-shot -> Qwen-VL-LoRA(20k)': F20[:3] + [T], 'fusion20k + CLIP-L20k + Qwen-VL-LoRA(20k)': F20[:2] + [T]}
AVS = [s for s in range(5) if path('probs_', 'siglip_lora', s) and path('probs_val_', 'siglip_lora', s)]
FULL = ['fusion_all_mlp', 'clipL_lora', 'deberta', 'Q3'] if len(AVS) < 2 else ['fusion_all_mlp', 'siglip_lora', 'clipL_lora', 'deberta', 'Q3']
say('FULL stack used here: ' + ' + '.join(FULL) + f' (SigLIP-LoRA seeds available: {AVS})')
def run_stacks(STK, B0, force=None):
    rows, SE = [], {}
    for nm, comps in STK.items():
        try: Sx, PT, PS, PM, w = stack(comps)
        except Exception as e: say(f'- skip {nm}: {e!r}'); continue
        if force is not None:
            keep = [j for j, s in enumerate(Sx) if s in force]; Sx = [Sx[j] for j in keep]; PT, PS = PT[keep], PS[keep]
        if not len(Sx): say(f'- skip {nm}: no common seeds'); continue
        M = pd.DataFrame([met(yte, p) for p in PT]); e = met(yte, PT.mean(0)); SE[nm] = PT.mean(0)
        rows.append({'stack': nm, 'seeds': str(list(Sx)), **{k: f3(M[k].mean(), M[k].std()) for k in M}, 'ens acc': f3(e['acc']), 'ens P': f3(e['P']), 'ens F1': f3(e['F1']), 'ens AUC': f3(e['AUC']),
                     'Snopes AUC': f3(np.mean([roc_auc_score(ysn, p) for p in PS])), 'Snopes acc': f3(np.mean([((p >= .5) == ysn).mean() for p in PS])), 'LR weights': np.round(w, 2).tolist()})
    table(rows, ['stack', 'seeds', 'acc', 'P', 'R', 'F1', 'AUC', 'ens acc', 'ens P', 'ens F1', 'ens AUC', 'Snopes AUC', 'Snopes acc', 'LR weights'])
    if B0 in SE:
        say(f'\nPaired bootstrap vs "{B0}" on the same seeds (seed ensembles, 2000 resamples, one-sided p that gain <= 0):')
        for nm in SE:
            if nm != B0: say(f'- {nm}: ' + fmt_boot(boot(SE[nm], SE[B0])))
SQ = set(S)
say('\n### A. Current best stack vs + Qwen-VL-LoRA (seeds with all components)')
run_stacks({'FULL (current best 4k stack)': FULL, 'FULL + Qwen-VL-LoRA': FULL + [T], 'FULL, Qwen zero-shot -> Qwen-VL-LoRA': [c for c in FULL if c != 'Q3'] + [T],
            'fusion + CLIP-L-LoRA + Qwen-VL-LoRA': ['fusion_all_mlp', 'clipL_lora', T]}, 'FULL (current best 4k stack)', SQ)
say('\n### B. Cheaper stacks on every Qwen-VL-LoRA seed (fusion available for all seeds)')
run_stacks({'fusion + Qwen zero-shot': ['fusion_all_mlp', 'Q3'], 'fusion + Qwen-VL-LoRA': ['fusion_all_mlp', T], 'fusion + Qwen zero-shot + Qwen-VL-LoRA': ['fusion_all_mlp', 'Q3', T]},
           'fusion + Qwen zero-shot', SQ)
say('\n### Reference: FULL on all available seeds')
run_stacks({'FULL (current best 4k stack)': FULL}, 'x')
if N20:
    say(f'\n### C. {N20}-post stacks (seeds with all components)'); run_stacks(STK20, '20k stack (fusion + CLIP-L + DeBERTa + Qwen zero-shot)', set(S))
open(f'{RES}/qvl_tables' + (f'_{N20}' if N20 else '') + '.md', 'w').write('\n'.join(OUT)); print('QVL ANALYSIS DONE')
