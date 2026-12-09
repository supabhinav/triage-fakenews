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
def ld(pre, t, s): f = path(pre, t, s); return None if f is None else np.load(f)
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
# ---------------- Table A: single fusion heads
say('## A. Fusion heads with consistency / caption / OCR inputs (Fakeddit test 4210, 5 seeds; Snopes 412 and MediaEval-EN zero-shot)')
NAMEA = {'base': 'all+MLP (re-run, reference)', 'cons': '+ consistency feats', 'cap': '+ Qwen-VL caption emb', 'ocr': '+ OCR text emb', 'capocr': '+ caption + OCR',
         'capcons': '+ caption + consistency', 'ocrcons': '+ OCR + consistency', 'full': '+ caption + OCR + consistency (concat)', 'gated': 'gated fusion (ICG), same inputs as full',
         'consonly': 'consistency feats only (23-d)', 'imgonly': 'image only (CLIP+SigLIP v)', 'textonly': 'text only (CLIP+SigLIP t)', 'textcap': 'text + caption (no image pixels)', 'textcapocr': 'text + caption + OCR (no image pixels)'}
rows, ENS = [], {}
for v, nm in NAMEA.items():
    t = f'ext_{v}'; S = seeds(t, ('probs_', 'probs_snopes_', 'probs_me_'))
    if not S: continue
    M = pd.DataFrame([met(yte, ld('probs_', t, s)) for s in S]); ENS[v] = np.mean([ld('probs_', t, s) for s in S], 0)
    snp = [ld('probs_snopes_', t, s) for s in S]; mep = [ld('probs_me_', t, s)[EN] for s in S]
    r = {'model': nm, 'seeds': len(S), **{k: f3(M[k].mean(), M[k].std()) for k in M}, 'Snopes AUC': f3(np.mean([roc_auc_score(ysn, p) for p in snp])),
         'Snopes acc': f3(np.mean([((p >= .5) == ysn).mean() for p in snp])), 'ME AUC': f3(np.mean([roc_auc_score(yme, p) for p in mep])), 'ME acc': f3(np.mean([((p >= .5) == yme).mean() for p in mep]))}
    rows.append(r)
table(rows, ['model', 'seeds', 'acc', 'P', 'R', 'F1', 'AUC', 'Snopes AUC', 'Snopes acc', 'ME AUC', 'ME acc'])
if 'base' in ENS:
    say('\nPaired bootstrap (5-seed ensembles, 2000 resamples; one-sided p that the gain is <= 0) vs the re-run all+MLP reference:')
    for v in ENS:
        if v != 'base': say(f'- {NAMEA[v]}: ' + fmt_boot(boot(ENS[v], ENS['base'])))
    if 'textcap' in ENS and 'textonly' in ENS: say(f'- text+caption vs text only: ' + fmt_boot(boot(ENS['textcap'], ENS['textonly'])))
    if 'gated' in ENS and 'full' in ENS: say(f'- gated vs concat (same inputs): ' + fmt_boot(boot(ENS['gated'], ENS['full'])))
# ---------------- DeBERTa with caption / OCR text
say('\n## B. DeBERTa-v3-large on title + caption / OCR text')
rows = []
for t, nm in (('deberta', 'title only (week 5)'), ('debcap', 'title + caption'), ('debocr', 'title + OCR'), ('debcapocr', 'title + caption + OCR')):
    S = seeds(t, ('probs_', 'probs_snopes_'))
    if not S: continue
    M = pd.DataFrame([met(yte, ld('probs_', t, s)) for s in S]); ENS[t] = np.mean([ld('probs_', t, s) for s in S], 0)
    mes = [s for s in S if path('probs_me_', t, s)]
    rows.append({'model': nm, 'seeds': len(S), **{k: f3(M[k].mean(), M[k].std()) for k in M}, 'Snopes AUC': f3(np.mean([roc_auc_score(ysn, ld('probs_snopes_', t, s)) for s in S])),
                 'ME AUC': f3(np.mean([roc_auc_score(yme, ld('probs_me_', t, s)[EN]) for s in mes])) if mes else 'n/a'})
table(rows, ['model', 'seeds', 'acc', 'P', 'R', 'F1', 'AUC', 'Snopes AUC', 'ME AUC'])
for t in ('debcap', 'debocr', 'debcapocr'):
    if t in ENS and 'deberta' in ENS: say(f'- {t} vs title-only DeBERTa: ' + fmt_boot(boot(ENS[t], ENS['deberta'])))
# ---------------- Table C: late-fusion stacks vs current best
say('\n## C. Late-fusion stacks (per-seed LR on val logits) vs the current best 4k stack')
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
AV = {t: [s for s in range(5) if path('probs_', t, s) and path('probs_val_', t, s)] for t in ('fusion_all_mlp', 'siglip_lora', 'clipL_lora', 'deberta', 'ext_full', 'debcapocr', 'debcap', 'debocr')}
say('Seeds available per component (aliases: fusion->fusionme/ext_base, LoRAs->*me_lora, deberta->sc3600_deberta): ' + str(AV))
FULL = ['fusion_all_mlp', 'clipL_lora', 'deberta', 'Q3'] if len(AV['siglip_lora']) < 2 else ['fusion_all_mlp', 'siglip_lora', 'clipL_lora', 'deberta', 'Q3']
say('FULL stack used here: ' + ' + '.join(FULL))
def swap(l, a, b): return [b if x == a else x for x in l]
STK = {'FULL (current best 4k stack)': FULL, 'FULL minus Qwen': [c for c in FULL if c != 'Q3'], 'FULL, fusion -> +caption+OCR+consistency': swap(FULL, 'fusion_all_mlp', 'ext_full'),
       'FULL, fusion -> gated ICG': swap(FULL, 'fusion_all_mlp', 'ext_gated'), 'FULL + consistency-only head': FULL + ['ext_consonly'],
       'FULL + DeBERTa(title+caption+OCR)': FULL + ['debcapocr'], 'FULL, DeBERTa -> DeBERTa(title+caption+OCR)': swap(FULL, 'deberta', 'debcapocr'),
       'FULL+EXT: fusion -> ext_full, + DeBERTa(cap+OCR)': swap(FULL, 'fusion_all_mlp', 'ext_full') + ['debcapocr'],
       'FULL+EXT minus consistency (ext_capocr)': swap(FULL, 'fusion_all_mlp', 'ext_capocr') + ['debcapocr'],
       'FULL+EXT minus caption (ext_ocrcons, DeBERTa ocr)': swap(FULL, 'fusion_all_mlp', 'ext_ocrcons') + ['debocr'],
       'FULL+EXT minus OCR (ext_capcons, DeBERTa cap)': swap(FULL, 'fusion_all_mlp', 'ext_capcons') + ['debcap'],
       'FULL, fusion -> +consistency (ext_cons)': swap(FULL, 'fusion_all_mlp', 'ext_cons'), 'FULL, fusion -> +caption+consistency (ext_capcons)': swap(FULL, 'fusion_all_mlp', 'ext_capcons'),
       'FULL+EXT (gated)': swap(FULL, 'fusion_all_mlp', 'ext_gated') + ['debcapocr']}
rows, SE = [], {}
for nm, comps in STK.items():
    try: S, PT, PS, PM, w = stack(comps)
    except Exception as e: say(f'- skip {nm}: {e!r}'); continue
    if not len(S): say(f'- skip {nm}: no common seeds'); continue
    M = pd.DataFrame([met(yte, p) for p in PT]); e = met(yte, PT.mean(0)); SE[nm] = PT.mean(0)
    rows.append({'stack': nm, 'seeds': len(S), **{k: f3(M[k].mean(), M[k].std()) for k in M}, 'ens acc': f3(e['acc']), 'ens F1': f3(e['F1']), 'ens P': f3(e['P']),
                 'Snopes AUC': f3(np.mean([roc_auc_score(ysn, p) for p in PS])), 'Snopes acc': f3(np.mean([((p >= .5) == ysn).mean() for p in PS])), 'LR weights': np.round(w, 2).tolist()})
table(rows, ['stack', 'seeds', 'acc', 'P', 'R', 'F1', 'AUC', 'ens acc', 'ens P', 'ens F1', 'Snopes AUC', 'Snopes acc', 'LR weights'])
B0 = 'FULL (current best 4k stack)'
if B0 in SE:
    say('\nPaired bootstrap vs FULL (seed ensembles):')
    for nm in SE:
        if nm != B0: say(f'- {nm}: ' + fmt_boot(boot(SE[nm], SE[B0])))
# ---------------- MediaEval stacks (uses the MediaEval-scored re-runs of the LoRA models)
say('\n## D. MediaEval-EN (n=%d) late-fusion stacks' % EN.sum())
MEB = ['fusionme_all_mlp', 'clipLme_lora', 'Q3']
rows = []
for nm, comps in {'Late (all+MLP + CLIP-L-LoRA + Qwen-3B)': MEB, 'fusion -> ext_full': swap(MEB, 'fusionme_all_mlp', 'ext_full'),
                  'fusion -> ext_gated': swap(MEB, 'fusionme_all_mlp', 'ext_gated'), 'fusion -> ext_full, + DeBERTa(cap+OCR)': swap(MEB, 'fusionme_all_mlp', 'ext_full') + ['debcapocr']}.items():
    try: S, PT, PS, PM, w = stack(comps, ('fd', 'me'))
    except Exception as e: say(f'- skip {nm}: {e!r}'); continue
    if not len(S): say(f'- skip {nm}: no common seeds'); continue
    m = met(yme, PM.mean(0)); rows.append({'stack': nm, 'seeds': len(S), 'ME AUC (ens)': f3(m['AUC']), 'ME acc': f3(m['acc']), 'ME F1': f3(m['F1']), 'Fakeddit acc': f3(np.mean([met(yte, p)['acc'] for p in PT]))})
table(rows, ['stack', 'seeds', 'ME AUC (ens)', 'ME acc', 'ME F1', 'Fakeddit acc'])
# ---------------- E. single consistency features: how well does each separate fake from real?
say('\n## E. Single consistency features: AUC for predicting FAKE (>.5 = higher value means more likely fake)')
rows = []
for k, ids, y, msk in (('fd', TE, yte, None), ('sn', list(sn.id), ysn, None), ('me', list(me.id), yme, EN)):
    d = np.load(f'{EXT}/ext_{k}.npz', allow_pickle=True); pos = {str(i): j for j, i in enumerate(d['ids'])}; C = d['cons'][[pos[i] for i in ids]]
    if msk is not None: C = C[msk]
    for j, n in enumerate(d['cons_names']):
        if k == 'fd': rows.append({'feature': n})
        r = next(x for x in rows if x['feature'] == n)
        r[f'{k} AUC'] = f3(roc_auc_score(y, C[:, j])) if C[:, j].std() > 0 else 'const'; r[f'{k} mean real/fake'] = f'{C[y == 0, j].mean():.3f}/{C[y == 1, j].mean():.3f}'
table(rows, ['feature', 'fd AUC', 'fd mean real/fake', 'sn AUC', 'sn mean real/fake', 'me AUC', 'me mean real/fake'])
# ---------------- F. gates, OCR coverage, caption examples
if os.path.exists(f'{RX}/ext_gates.csv'):
    say('\n## F. Gated fusion: mean gate weight per branch (5 seeds)'); G = pd.read_csv(f'{RX}/ext_gates.csv').drop(columns='seed').groupby('set').mean().round(3)
    say(G.to_string())
o = pd.read_csv(f'{EXT}/ocr.csv', keep_default_na=False); c = pd.read_csv(f'{EXT}/captions_qwen.csv', keep_default_na=False)
say(f'\nOCR: {len(o)} images, text found in {(o.ocr.str.len() > 0).mean():.1%}; captions: {len(c)} images, mean {c.caption.str.split().str.len().mean():.1f} words.')
open(f'{RX}/ext_tables.md', 'w').write('\n'.join(OUT)); print('EXT ANALYSIS DONE')
