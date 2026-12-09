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
# ---------------- Round 2 (Dec 8): resolution TTA, double-QVL stacks, calibration, tuned threshold ----------------
from sklearn.model_selection import cross_val_predict
say('# Round 2 analysis (Dec 8)')
def tta(t, px):  # average of the 256-px and px-rescored probabilities -> tag {t}_tta{px}
    for s in range(5):
        for pre in ('probs_val_', 'probs_', 'probs_snopes_', 'probs_me_'):
            a, b = path(pre, t, s), path(pre, f'{t}_px{px}', s)
            if a and b: np.save(f'{RES}/{pre}{t}_tta{px}_s{s}.npy', (np.nan_to_num(np.load(a), nan=.5) + np.nan_to_num(np.load(b), nan=.5)) / 2)
for t in ('qvl3b_lora', 'sc20000_qvl3b_lora'): tta(t, 512)
say('\n## 1. Single Qwen-VL-LoRA: image resolution at test time (trained at 256*28*28 px)')
rows = []
for t in ('qvl3b_lora', 'qvl3b_lora_px512', 'qvl3b_lora_tta512', 'sc20000_qvl3b_lora', 'sc20000_qvl3b_lora_px512', 'sc20000_qvl3b_lora_tta512'):
    for s in range(5):
        p = ld('probs_', t, s)
        if p is None: continue
        m = met(yte, p); r = {'model': f'{t} s{s}', **{k: f3(v) for k, v in m.items()}}
        if path('probs_snopes_', t, s): r['Snopes AUC'] = f3(roc_auc_score(ysn, ld('probs_snopes_', t, s)))
        if path('probs_me_', t, s): r['ME AUC'] = f3(roc_auc_score(yme, ld('probs_me_', t, s)[EN]))
        rows.append(r)
table(rows, ['model', 'acc', 'P', 'R', 'F1', 'AUC', 'Snopes AUC', 'ME AUC'])
for t in ('qvl3b_lora', 'sc20000_qvl3b_lora'):
    for v in ('_px512', '_tta512'):
        Sx = [s for s in range(5) if path('probs_', t + v, s)]
        if Sx: say(f'- bootstrap {t}{v} vs {t} (seed-mean probs over {Sx}): ' + fmt_boot(boot(np.mean([ld("probs_", t + v, s) for s in Sx], 0), np.mean([ld("probs_", t, s) for s in Sx], 0))))
F20 = ['sc20000_fusion_all_mlp', 'sc20000_clipL', 'sc20000_deberta', 'Q3']; T20 = 'sc20000_qvl3b_lora'
B20 = '20k stack + QVL(20k)  [Dec 7 best]'
say('\n## 2. 20k stacks (seeds 0-1)')
run_stacks({B20: F20 + [T20], '20k stack + QVL(20k) + QVL(4k)': F20 + [T20, 'qvl3b_lora'], '20k stack + QVL(20k) TTA512': F20 + [T20 + '_tta512'],
            '20k stack + QVL(20k) + QVL(20k)@512': F20 + [T20, T20 + '_px512'], '20k stack + QVL(20k) TTA512 + QVL(4k) TTA512': F20 + [T20 + '_tta512', 'qvl3b_lora_tta512'],
            'fusion20k + CLIP-L20k + QVL(20k) + QVL(4k)': F20[:2] + [T20, 'qvl3b_lora']}, B20, {0, 1})
FULL = ['fusion_all_mlp', 'clipL_lora', 'deberta', 'Q3']; B4 = 'FULL + QVL(4k)  [Dec 7 4k best]'
say('\n## 3. 4k stacks (seeds with all components)')
run_stacks({B4: FULL + ['qvl3b_lora'], 'FULL + QVL(4k) TTA512': FULL + ['qvl3b_lora_tta512'], 'FULL + QVL(4k) + QVL(4k)@512': FULL + ['qvl3b_lora', 'qvl3b_lora_px512']}, B4,
           {s for s in range(5) if path('probs_', 'qvl3b_lora_px512', s)} or None)
say('\n## 4. Calibration (Fakeddit test; 15-bin ECE, Brier, NLL). Temperature/Platt fitted on each seed\'s 400 val posts')
def ece(y, p, b=15):
    e = np.linspace(0, 1, b + 1); k = np.clip(np.digitize(p, e) - 1, 0, b - 1)
    return sum(abs(p[k == i].mean() - y[k == i].mean()) * (k == i).mean() for i in range(b) if (k == i).any())
def cal(y, p): p = np.clip(p, 1e-6, 1 - 1e-6); return dict(ECE=ece(y, p), Brier=((p - y) ** 2).mean(), NLL=-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())
rows = []
for t in ('qvl3b_lora', T20, 'sc20000_clipL', 'sc20000_fusion_all_mlp'):
    for s in range(5):
        pv, pt = ld('probs_val_', t, s), ld('probs_', t, s)
        if pv is None or pt is None: continue
        va = [str(i) for i in SPL[f'val_{s}']]; yva = np.array([lab[i] for i in va])
        pl = LogisticRegression(C=1e4, max_iter=1000).fit(logit(pv)[:, None], yva); pc = pl.predict_proba(logit(pt)[:, None])[:, 1]
        a, b = cal(yte, pt), cal(yte, pc); rows.append({'model': f'{t} s{s}', **{f'raw {k}': f3(v) for k, v in a.items()}, **{f'Platt {k}': f3(v) for k, v in b.items()},
                                                          'raw acc': f3(met(yte, pt)['acc']), 'Platt acc': f3(met(yte, pc)['acc'])})
for nm, comps in ((B20, F20 + [T20]), (B4, FULL + ['qvl3b_lora'])):
    Sx, PT, _, _, _ = stack(comps)
    for s, p in zip(Sx, PT): rows.append({'model': f'stack: {nm} s{s}', **{f'raw {k}': f3(v) for k, v in cal(yte, p).items()}, 'raw acc': f3(met(yte, p)['acc'])})
table(rows, ['model', 'raw acc', 'raw ECE', 'raw Brier', 'raw NLL', 'Platt acc', 'Platt ECE', 'Platt Brier', 'Platt NLL'])
say('\n## 5. Decision threshold chosen on val (5-fold CV stack predictions on val, max val acc) vs 0.5')
rows = []
for nm, comps in ((B20, F20 + [T20]), (B4, FULL + ['qvl3b_lora'])):
    Sx, PT, _, _, _ = stack(comps); R = []
    for s, p in zip(Sx, PT):
        va = [str(i) for i in SPL[f'val_{s}']]; yva = np.array([lab[i] for i in va]); X = np.column_stack([col(c, s, va, 'probs_val_') for c in comps])
        pcv = cross_val_predict(LogisticRegression(max_iter=1000), X, yva, cv=5, method='predict_proba')[:, 1]
        grid = np.linspace(.3, .7, 41); thr = grid[np.argmax([((pcv >= g) == yva).mean() for g in grid])]
        yp = (p >= thr).astype(int); P, Rr, F = prf(yte, yp); R.append(dict(thr=thr, acc=(yp == yte).mean(), P=P, R=Rr, F1=F))
    M = pd.DataFrame(R); rows.append({'stack': nm, **{k: f3(M[k].mean(), M[k].std()) for k in M}})
table(rows, ['stack', 'thr', 'acc', 'P', 'R', 'F1'])

say('\n## 6. Qwen-VL-7B LoRA and 3B@512px ')
rows = []
for t in ('qvl7b_lora', 'sc10000_qvl7b_lora', 'sc20000_qvl3b_px512_lora'):
    for s in range(5):
        p = ld('probs_', t, s)
        if p is None: continue
        m = met(yte, p); r = {'model': f'{t} s{s}', **{k: f3(v) for k, v in m.items()}}
        if path('probs_snopes_', t, s): r['Snopes AUC'] = f3(roc_auc_score(ysn, ld('probs_snopes_', t, s)))
        if path('probs_me_', t, s): r['ME AUC'] = f3(roc_auc_score(yme, ld('probs_me_', t, s)[EN]))
        rows.append(r)
table(rows, ['model', 'acc', 'P', 'R', 'F1', 'AUC', 'Snopes AUC', 'ME AUC'])
Q7, Q7b, P512 = 'qvl7b_lora', 'sc10000_qvl7b_lora', 'sc20000_qvl3b_px512_lora'
say('\n### 6a. 4k setting')
run_stacks({B4: FULL + ['qvl3b_lora'], 'FULL + QVL7B(4k)': FULL + [Q7], 'FULL + QVL3B(4k) + QVL7B(4k)': FULL + ['qvl3b_lora', Q7]}, B4, {s for s in range(5) if path('probs_', Q7, s)} or None)
say('\n### 6b. 20k setting (seeds 0-1)')
run_stacks({B20: F20 + [T20], '20k stack + QVL3B(20k) + QVL7B(10k)': F20 + [T20, Q7b], '20k stack + QVL7B(10k)': F20 + [Q7b],
            '20k stack + QVL3B(20k) + QVL3B@512(20k)': F20 + [T20, P512], '20k stack + QVL3B(20k) + QVL7B(10k) + QVL3B@512(20k)': F20 + [T20, Q7b, P512],
            '20k stack + QVL3B(20k) + QVL7B(10k) + QVL3B(4k)': F20 + [T20, Q7b, 'qvl3b_lora'],
            'fusion20k + CLIP-L20k + QVL3B(20k) + QVL7B(10k)': F20[:2] + [T20, Q7b]}, B20, {0, 1})
open(f'{RES}/round2_tables.md', 'w').write('\n'.join(OUT)); print('ROUND2 ANALYSIS DONE')
