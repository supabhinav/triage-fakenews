# MediaEval 2016 (third test set) analysis: zero-shot transfer of Fakeddit-trained models + knowledge scorers + router + few-shot.
# Primary set = English posts (627). Metrics: acc, fake-class P/R/F1, macro-F1, AUC; majority baseline;
# 95% bootstrap CIs (post-level, 2,000 resamples) and an event-cluster bootstrap for AUC (posts of one event are correlated).
import os, json, glob
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
W = os.environ.get('FND_WORK', 'work'); DATA, RES, FEAT = f'{W}/data', f'{W}/results', f'{W}/features'
df = pd.read_csv(f'{DATA}/fakeddit_clean.csv'); df['id'] = df.id.astype(str)
sn = pd.read_csv(f'{DATA}/snopes_clean.csv'); sn['id'] = sn.id.astype(str)
me = pd.read_csv(f'{DATA}/mediaeval_clean.csv'); me['id'] = me.id.astype(str)
SPL = json.load(open(f'{DATA}/splits.json')); label_of = dict(zip(df.id, df.label))
TE = [str(i) for i in SPL['test']]; yte = np.array([label_of[i] for i in TE])
EN = me.en.values == 1; y = me.label.values[EN]; ev = me.event.values[EN]; MEID = me.id.values
def logit(p): p = np.clip(np.asarray(p, float), 1e-15, 1 - 1e-15); return np.log(p / (1 - p))
sig = lambda z: 1 / (1 + np.exp(-z))
def metrics(yy, p, t=0.5):
    yy = np.asarray(yy); yp = (np.asarray(p) >= t).astype(int)
    return dict(acc=accuracy_score(yy, yp), precision=precision_score(yy, yp, zero_division=0), recall=recall_score(yy, yp, zero_division=0),
                f1=f1_score(yy, yp, zero_division=0), macro_f1=f1_score(yy, yp, average='macro', zero_division=0), auc=roc_auc_score(yy, p))
rng = np.random.default_rng(0); BI = rng.integers(0, len(y), (2000, len(y)))
EVS = np.unique(ev); EVI = {e: np.where(ev == e)[0] for e in EVS}
CB = [np.concatenate([EVI[e] for e in rng.choice(EVS, len(EVS))]) for _ in range(2000)]
def ci(f, p, boots):
    v = [f(y[i], p[i]) for i in boots if 0 < y[i].mean() < 1]; return np.percentile(v, 2.5), np.percentile(v, 97.5)
f_acc = lambda a, b: ((b >= .5) == a).mean(); f_f1 = lambda a, b: f1_score(a, (b >= .5).astype(int), zero_division=0)
SEEDS5 = list(range(5))
def seeds_of(tag): return [s for s in range(5) if all(os.path.exists(f'{RES}/{pre}{tag}_s{s}.npy') for pre in ('probs_val_', 'probs_', 'probs_me_'))]
def ld(pre, tag, s): return np.load(f'{RES}/{pre}{tag}_s{s}.npy')
def ldq(f):
    if not os.path.exists(f'{RES}/{f}.csv'): return None
    d = pd.read_csv(f'{RES}/{f}.csv'); return dict(zip(d.id.astype(str), d.p_fake.fillna(0.5)))
rows, PME = [], {}
def add(name, kind, pme, per_seed=None, fk=None):
    """pme: probabilities on the English MediaEval posts (seed-ensembled for trained models)."""
    m = metrics(y, pme); r = {'model': name, 'kind': kind, **{k: round(v, 4) for k, v in m.items()}}
    a, b = ci(f_acc, pme, BI); r['acc_ci'] = f'[{a:.3f}, {b:.3f}]'
    a, b = ci(f_f1, pme, BI); r['f1_ci'] = f'[{a:.3f}, {b:.3f}]'
    a, b = ci(roc_auc_score, pme, BI); r['auc_ci'] = f'[{a:.3f}, {b:.3f}]'
    a, b = ci(roc_auc_score, pme, CB); r['auc_ci_event'] = f'[{a:.3f}, {b:.3f}]'
    if per_seed: r['seeds'] = len(per_seed); r['auc_seed_sd'] = round(float(np.std([roc_auc_score(y, p) for p in per_seed], ddof=1)), 4) if len(per_seed) > 1 else 0
    if fk is not None: r['fakeddit_acc'] = round(fk[0], 4); r['fakeddit_auc'] = round(fk[1], 4)
    rows.append(r); PME[name] = pme
# majority baseline (always "fake")
maj = metrics(y, np.full(len(y), 0.99)); maj['auc'] = 0.5
rows.append({'model': 'Majority class (always fake)', 'kind': 'baseline', **{k: round(v, 4) for k, v in maj.items()}})
TRAINED = [('CLIP B/32 frozen concat + linear (paper baseline)', 'fusionme_concat_linear'), ('CLIP B/32 frozen concat + MLP', 'fusionme_concat_mlp'),
           ('CLIP B/32 LoRA r16 (paper method, re-run)', 'b32me_lora'), ('all+MLP frozen fusion (CLIP+SigLIP)', 'fusionme_all_mlp'),
           ('SigLIP-so400m LoRA r16', 'siglipme_lora'), ('CLIP-L/14-336 LoRA r16', 'clipLme_lora')]
for name, tag in TRAINED:
    S = seeds_of(tag)
    if not S: print('missing', tag); continue
    ps = [ld('probs_me_', tag, s)[EN] for s in S]; pt = [ld('probs_', tag, s) for s in S]
    fk = (np.mean([metrics(yte, p)['acc'] for p in pt]), np.mean([metrics(yte, p)['auc'] for p in pt]))
    add(name, f'Fakeddit-trained, zero-shot ({len(S)}-seed ens)', np.mean(ps, 0), ps, fk)
# Qwen-3B claim_true on Fakeddit (old scores) + MediaEval (new)
Q3 = {**(ldq('qwen_fakeddit_claim_true') or {}), **(ldq('qwen_me_claim_true') or {})}
def late(name, tags, use_q3):
    S = sorted(set.intersection(*[set(seeds_of(t)) for t in tags]))
    if not S or (use_q3 and not ldq('qwen_me_claim_true')): print('skip', name); return
    PT, PM = [], []
    for s in S:
        va = [str(i) for i in SPL[f'val_{s}']]; yva = np.array([label_of[i] for i in va])
        def Fm(ids, pre):
            c = [logit(ld(pre, t, s)) for t in tags]
            if use_q3: c.append(logit([Q3.get(i, 0.5) for i in ids]))
            return np.column_stack(c)
        clf = LogisticRegression(max_iter=1000).fit(Fm(va, 'probs_val_'), yva)
        PT.append(clf.predict_proba(Fm(TE, 'probs_'))[:, 1]); PM.append(clf.predict_proba(Fm(list(MEID), 'probs_me_'))[:, 1][EN])
    fk = (np.mean([metrics(yte, p)['acc'] for p in PT]), np.mean([metrics(yte, p)['auc'] for p in PT]))
    add(name, f'Fakeddit-trained late fusion ({len(S)}-seed ens)', np.mean(PM, 0), PM, fk)
late('Late: all+MLP + Qwen-3B (week 3)', ['fusionme_all_mlp'], True)
late('Late BEST: all+MLP + SigLIP-LoRA + CLIP-L-LoRA + Qwen-3B', ['fusionme_all_mlp', 'siglipme_lora', 'clipLme_lora'], True)
late('Late: all+MLP + SigLIP-LoRA + CLIP-L-LoRA (no Qwen)', ['fusionme_all_mlp', 'siglipme_lora', 'clipLme_lora'], False)
# zero-shot knowledge scorers
KS = {'Qwen2.5-VL-3B post_fake (image)': 'qwen_me_post_fake', 'Qwen2.5-VL-3B claim_true (image)': 'qwen_me_claim_true',
      'Qwen2.5-VL-3B claim_text': 'qwen_me_claim_text', 'Qwen2.5-VL-7B post_fake (image)': 'qwen7b_me_post_fake',
      'Qwen2.5-VL-7B claim_true (image)': 'qwen7b_me_claim_true', 'Qwen2.5-VL-7B claim_text': 'qwen7b_me_claim_text',
      'Qwen2.5-14B fact': 'llm14b_me_fact', 'Qwen2.5-14B claim': 'llm14b_me_claim', 'Qwen2.5-32B fact': 'llm32b_me_fact', 'Qwen2.5-32B claim': 'llm32b_me_claim'}
K = {}
for name, f in KS.items():
    m = ldq(f)
    if m is None or not all(i in m for i in MEID[EN]): print('missing', f); continue
    K[name] = np.array([m[i] for i in MEID[EN]]); add(name, 'zero-shot LLM', K[name])
ENSK = ['Qwen2.5-VL-7B claim_text', 'Qwen2.5-14B fact', 'Qwen2.5-32B fact']  # Snopes-best ensemble, fixed a priori
if all(k in K for k in ENSK): add('Knowledge ens: VL-7B text + 14B fact + 32B fact (Snopes recipe)', 'zero-shot LLM ens', sig(np.mean([logit(K[k]) for k in ENSK], 0)))
VLI = [k for k in K if 'image' in k and 'VL-7B' in k]
# domain router (run 6 recipe): LR on frozen CLIP/SigLIP projections, Fakeddit train (0) vs all Snopes (1); applied unchanged to MediaEval
def nz(a): return a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-9)
def feats(pref):
    c, s = np.load(f'{FEAT}/{pref}clip_b32.npz', allow_pickle=True), np.load(f'{FEAT}/{pref}siglip_so400m.npz', allow_pickle=True)
    return dict(zip([str(i) for i in c['ids']], np.hstack([nz(c['te']), nz(c['ve']), nz(s['te']), nz(s['ve'])])))
try:
    FD, SD, MD = feats(''), feats('snopes_'), feats('me_')
    X = np.vstack([np.array([FD[str(i)] for i in SPL['train_full']]), np.array([SD[i] for i in sn.id])])
    yr = np.r_[np.zeros(len(SPL['train_full'])), np.ones(len(sn))]
    router = LogisticRegression(max_iter=2000, C=1.0, class_weight='balanced').fit(X, yr)
    to_k = router.predict_proba(np.array([MD[i] for i in MEID[EN]]))[:, 1] > 0.5
    print(f'router sends {to_k.mean():.3f} of MediaEval-EN posts to the knowledge branch', flush=True)
    kname = 'Knowledge ens: VL-7B text + 14B fact + 32B fact (Snopes recipe)'
    for fb in ['all+MLP frozen fusion (CLIP+SigLIP)', 'Late BEST: all+MLP + SigLIP-LoRA + CLIP-L-LoRA + Qwen-3B']:
        if kname in PME and fb in PME:
            add(f'Router -> {"all+MLP" if fb.startswith("all") else "late BEST"} | knowledge ens', f'router ({to_k.mean():.0%} to LLM)', np.where(to_k, PME[kname], PME[fb]))
    json.dump({'me_en_to_knowledge': float(to_k.mean()), 'by_event': pd.Series(to_k).groupby(ev).mean().round(3).to_dict()}, open(f'{RES}/me_router.json', 'w'), indent=1)
except Exception as e: print('router skipped:', repr(e))
T = pd.DataFrame(rows); T.to_csv(f'{RES}/me_table.csv', index=False)
pd.set_option('display.width', 300); pd.set_option('display.max_columns', 30)
print(f'MediaEval 2016 test, English, n={len(y)}, fake share {y.mean():.3f}, {len(EVS)} events'); print(T.to_string(index=False))
# paired bootstrap on AUC (post-level and event-cluster)
def paired(a, b):
    out = {}
    for nm, B in (('post', BI), ('event', CB)):
        d = np.array([roc_auc_score(y[i], PME[a][i]) - roc_auc_score(y[i], PME[b][i]) for i in B if 0 < y[i].mean() < 1])
        out[nm] = f'{d.mean():+.4f} [{np.percentile(d, 2.5):+.4f}, {np.percentile(d, 97.5):+.4f}] p={(d <= 0).mean():.4f}'
    return out
CMP = [('Knowledge ens: VL-7B text + 14B fact + 32B fact (Snopes recipe)', 'Late BEST: all+MLP + SigLIP-LoRA + CLIP-L-LoRA + Qwen-3B'),
       ('Late BEST: all+MLP + SigLIP-LoRA + CLIP-L-LoRA + Qwen-3B', 'CLIP B/32 LoRA r16 (paper method, re-run)'),
       ('Qwen2.5-32B fact', 'Qwen2.5-14B fact'), ('Router -> late BEST | knowledge ens', 'Late BEST: all+MLP + SigLIP-LoRA + CLIP-L-LoRA + Qwen-3B')]
B = []
for a, b in CMP:
    if a in PME and b in PME: r = paired(a, b); B.append({'a': a, 'b': b, 'd_auc_post': r['post'], 'd_auc_event': r['event']}); print('BOOT', a, 'vs', b, r)
pd.DataFrame(B).to_csv(f'{RES}/me_boot.csv', index=False)
# per-event AUC is undefined for one-class events; report per-event accuracy of the two headline systems
E = pd.DataFrame({'event': ev, 'y': y})
for k in ('Late BEST: all+MLP + SigLIP-LoRA + CLIP-L-LoRA + Qwen-3B', 'Knowledge ens: VL-7B text + 14B fact + 32B fact (Snopes recipe)'):
    if k in PME: E[k[:12]] = ((PME[k] >= .5) == y).astype(int)
E.groupby('event').agg(['mean', 'size']).round(3).to_csv(f'{RES}/me_per_event.csv')
# few-shot adaptation with k labelled MediaEval posts: random split, and event-disjoint split (no event shared train/test)
FSF = {'fusion only (late BEST logit)': ['Late BEST: all+MLP + SigLIP-LoRA + CLIP-L-LoRA + Qwen-3B'],
       'knowledge only (VL-7B text, 14B, 32B fact)': ENSK,
       'fusion + knowledge': ['Late BEST: all+MLP + SigLIP-LoRA + CLIP-L-LoRA + Qwen-3B'] + ENSK,
       'fusion + all LLM scores': ['Late BEST: all+MLP + SigLIP-LoRA + CLIP-L-LoRA + Qwen-3B'] + list(K)}
FR = []
for k in (20, 50, 100):
    for nm, cols in FSF.items():
        if not all(c in PME for c in cols): continue
        Xf = np.column_stack([logit(PME[c]) for c in cols])
        for split in ('random', 'event-disjoint'):
            res = []
            for r in range(20):
                g = np.random.default_rng(r)
                if split == 'random':
                    tr = np.concatenate([g.choice(np.where(y == c)[0], max(2, round(k * (y == c).mean())), replace=False) for c in (0, 1)])
                else:
                    tr = []
                    for e in g.permutation(EVS):
                        if len(tr) >= k: break
                        tr += list(EVI[e])
                    tr = np.array(tr)
                    if len(np.unique(y[tr])) < 2: continue
                te = np.setdiff1d(np.arange(len(y)), tr)
                if len(np.unique(y[te])) < 2: continue
                mu, sd = Xf[tr].mean(0), Xf[tr].std(0) + 1e-6
                clf = LogisticRegression(C=0.5, max_iter=1000, class_weight='balanced').fit((Xf[tr] - mu) / sd, y[tr])
                res.append(metrics(y[te], clf.predict_proba((Xf[te] - mu) / sd)[:, 1]))
            if res:
                d = pd.DataFrame(res); FR.append({'k': k, 'split': split, 'features': nm, 'reps': len(d), **{c: round(d[c].mean(), 4) for c in d}, 'auc_sd': round(d.auc.std(), 4)})
FR = pd.DataFrame(FR); FR.to_csv(f'{RES}/me_fewshot.csv', index=False); print(FR.to_string(index=False))
print('ANALYSIS DONE')
