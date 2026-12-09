import numpy as np, pandas as pd, json, os, sys
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score, accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from scipy.stats import rankdata
# usage: python compute_all_f1.py [WORK_DIR] [OUT_CSV]   (defaults: $FND_WORK, $FND_WORK/results/all_results_f1.csv)
D = sys.argv[1] if len(sys.argv) > 1 else os.environ.get('FND_WORK', 'work'); RES = f'{D}/results'; SEEDS = range(5)
fd = pd.read_csv(f'{D}/data/fakeddit_clean.csv'); fd['id'] = fd.id.astype(str)
sn = pd.read_csv(f'{D}/data/snopes_clean.csv'); sn['id'] = sn.id.astype(str)
SP = {k: [str(i) for i in v] for k, v in json.load(open(f'{D}/data/splits.json')).items()}
lab = dict(zip(fd.id, fd.label)); TE, SN, TR = SP['test'], list(sn.id), SP['train_full']
yte = np.array([lab[i] for i in TE]); ysn = sn.label.values
def logit(p, eps=1e-15): p = np.clip(np.asarray(p, float), eps, 1 - eps); return np.log(p / (1 - p))
sig = lambda x: 1 / (1 + np.exp(-x))

def met(y, p, thr=0.5):
    yh = (p > thr).astype(int)
    return dict(acc=accuracy_score(y, yh), prec=precision_score(y, yh, zero_division=0), rec=recall_score(y, yh),
                f1=f1_score(y, yh), mf1=f1_score(y, yh, average='macro'), auc=roc_auc_score(y, p))
def best_thr(y, p):  # threshold maximising macro-F1 on the tuning set
    c = np.unique(np.quantile(p, np.linspace(0.01, 0.99, 197)))
    return c[np.argmax([f1_score(y, (p > t).astype(int), average='macro') for t in c])]
def cv_tuned(y, p, k=5):  # out-of-fold: threshold tuned on 4/5, applied to held-out 1/5
    yh = np.zeros(len(y), int)
    for tr, ho in StratifiedKFold(k, shuffle=True, random_state=0).split(p, y):
        yh[ho] = (p[ho] > best_thr(y[tr], p[tr])).astype(int)
    return dict(acc=accuracy_score(y, yh), prec=precision_score(y, yh, zero_division=0), rec=recall_score(y, yh),
                f1=f1_score(y, yh), mf1=f1_score(y, yh, average='macro'), auc=roc_auc_score(y, p))

ROWS = []
def add(week, model, dom, thr, ms, note=''):
    ms = ms if isinstance(ms, list) else [ms]; d = pd.DataFrame(ms)
    r = dict(week=week, model=model, dataset=dom, threshold=thr, n_seeds=len(ms), note=note)
    for k in ['acc', 'prec', 'rec', 'f1', 'mf1', 'auc']:
        r[k] = d[k].mean(); r[k + '_sd'] = d[k].std() if len(ms) > 1 else np.nan
    ROWS.append(r)
ld = lambda f: np.load(f'{RES}/{f}', allow_pickle=True)
def seeds(pat, y=yte, val=None, week='', model='', dom='Fakeddit'):
    add(week, model, dom, '0.5', [met(y, ld(pat.format(s=s))) for s in SEEDS])
    if val:
        ms = []
        for s in SEEDS:
            yv = np.array([lab[i] for i in SP[f'val_{s}']]); pv = ld(val.format(s=s))
            ms.append(met(y, ld(pat.format(s=s)), best_thr(yv, pv)))
        add(week, model, dom, 'val-tuned (seed val 400)', ms)

# ---------------- Week 1 / 2: trained probes, LoRA ----------------
NM = {'paper': 'paper recipe (literal 50 steps)', 'tuned': 'tuned probe'}
for tag, nm in [('clip_b32', 'CLIP ViT-B/32'), ('clip_b16', 'CLIP ViT-B/16'), ('align', 'ALIGN'), ('siglip_base', 'SigLIP-base'), ('siglip_so400m', 'SigLIP-so400m')]:
    for mode in ['concat', 'text', 'image']:
        for reg in ['tuned', 'paper']:
            f = f'probs_{tag}_{mode}_{reg}_s0.npy'
            if os.path.exists(f'{RES}/{f}'):
                wk = 'W2' if 'siglip' in tag else 'W1'
                seeds(f'probs_{tag}_{mode}_{reg}_s{{s}}.npy', week=wk, model=f'{nm} frozen {mode}' + (' [paper recipe, literal 50 iters]' if reg == 'paper' else ''))
for r in [4, 8, 16]: seeds(f'probs_lora_r{r}_s{{s}}.npy', week='W1', model=f'CLIP-B/32 + LoRA r={r}')

# ---------------- Week 2-4: fusion heads ----------------
FU = [('concat', 'linear'), ('concat', 'mlp'), ('inter', 'linear'), ('inter', 'mlp'), ('clipsiglip', 'linear'), ('clipsiglip', 'mlp'),
      ('all', 'linear'), ('all', 'mlp'), ('qwen', 'mlp'), ('all+qwen', 'mlp'), ('all+qwen', 'linear'), ('q3+q7', 'mlp'), ('all+q3+q7', 'mlp')]
WK = {'qwen': 'W3', 'all+qwen': 'W3', 'q3+q7': 'W4', 'all+q3+q7': 'W4'}
FN = {'concat': 'CLIP concat', 'inter': 'CLIP v,t,v*t,|v-t|', 'clipsiglip': 'CLIP+SigLIP', 'all': 'all (CLIP v,t,inter + SigLIP v,t)',
      'qwen': 'Qwen-3B scores only', 'all+qwen': 'all + Qwen-3B scores', 'q3+q7': 'Qwen-3B+7B scores only', 'all+q3+q7': 'all + Qwen-3B + 7B scores'}
for n, h in FU:
    v = f'probs_val_fusion_{n}_{h}_s{{s}}.npy'
    seeds(f'probs_fusion_{n}_{h}_s{{s}}.npy', val=v if os.path.exists(f'{RES}/' + v.format(s=0)) else None,
          week=WK.get(n, 'W2'), model=f'Fusion {FN[n]} + {h}')
    if os.path.exists(f'{RES}/probs_snopes_fusion_{n}_{h}_s0.npy'):
        seeds(f'probs_snopes_fusion_{n}_{h}_s{{s}}.npy', y=ysn, week=WK.get(n, 'W2'), model=f'Fusion {FN[n]} + {h}', dom='Snopes')
        add(WK.get(n, 'W2'), f'Fusion {FN[n]} + {h}', 'Snopes', 'Snopes 5-fold CV tuned',
            [cv_tuned(ysn, ld(f'probs_snopes_fusion_{n}_{h}_s{s}.npy')) for s in SEEDS])

# ---------------- zero-shot knowledge scores ----------------
def csv(f):
    d = pd.read_csv(f'{RES}/{f}.csv'); return dict(zip(d.id.astype(str), d.p_fake.fillna(0.5)))
K = {}
for src, tag in [('qwen', 'Qwen2.5-VL-3B'), ('qwen7b', 'Qwen2.5-VL-7B')]:
    for pr in ['post_fake', 'claim_true', 'claim_text', 'factcheck', 'img_support', 'claim_false', 'claim_false_text']:
        m = {}
        for dom in ['fakeddit', 'snopes']:
            if os.path.exists(f'{RES}/{src}_{dom}_{pr}.csv'): m.update(csv(f'{src}_{dom}_{pr}'))
        K[f'{tag} {pr}'] = m
for sz in ['7b', '14b', '32b']:
    for pr in ['claim', 'fact']:
        m = {}
        for dom in ['fakeddit', 'snopes']:
            if os.path.exists(f'{RES}/llm{sz}_{dom}_{pr}.csv'): m.update(csv(f'llm{sz}_{dom}_{pr}'))
        if m: K[f'Qwen2.5-{sz.upper()}-Instruct{" 4bit" if sz != "7b" else ""} {pr}'] = m
WKK = lambda k: 'W3' if ('VL-3B' in k and k.split()[-1] in ('post_fake', 'claim_true')) else 'W4'
ENS = {'Knowledge ens: VL-7B claim_text + 14B fact + 32B fact': ['Qwen2.5-VL-7B claim_text', 'Qwen2.5-14B-Instruct 4bit fact', 'Qwen2.5-32B-Instruct 4bit fact'],
       'Knowledge ens: all 4 text LLMs (7B/14B claim+fact)': ['Qwen2.5-7B-Instruct claim', 'Qwen2.5-7B-Instruct fact', 'Qwen2.5-14B-Instruct 4bit claim', 'Qwen2.5-14B-Instruct 4bit fact'],
       'Knowledge ens: all 7 (VL-3B true, VL-7B text/true, 4 text LLMs)': ['Qwen2.5-VL-3B claim_true', 'Qwen2.5-VL-7B claim_text', 'Qwen2.5-VL-7B claim_true', 'Qwen2.5-7B-Instruct claim', 'Qwen2.5-7B-Instruct fact', 'Qwen2.5-14B-Instruct 4bit claim', 'Qwen2.5-14B-Instruct 4bit fact'],
       'Knowledge ens: 14B fact + 32B fact': ['Qwen2.5-14B-Instruct 4bit fact', 'Qwen2.5-32B-Instruct 4bit fact'],
       'Knowledge ens: 32B claim + fact': ['Qwen2.5-32B-Instruct 4bit claim', 'Qwen2.5-32B-Instruct 4bit fact']}
def vec(k, ids):
    if k in ENS:
        if not all(all(i in K[c] for i in ids) for c in ENS[k]): return None
        return sig(np.mean([logit([K[c][i] for i in ids]) for c in ENS[k]], 0))
    if not all(i in K[k] for i in ids): return None
    return np.array([K[k][i] for i in ids])
for k in list(K) + list(ENS):
    wk = 'W4' if k in ENS else WKK(k)
    pte, ptr = vec(k, TE), vec(k, TR)
    if pte is not None:
        add(wk, f'Zero-shot {k}', 'Fakeddit', '0.5', met(yte, pte))
        if ptr is not None: add(wk, f'Zero-shot {k}', 'Fakeddit', 'tuned on Fakeddit train (4000)', met(yte, pte, best_thr(np.array([lab[i] for i in TR]), ptr)))
        else: add(wk, f'Zero-shot {k}', 'Fakeddit', 'test 5-fold CV tuned (no train scores)', cv_tuned(yte, pte))
    psn = vec(k, SN)
    if psn is not None:
        add(wk, f'Zero-shot {k}', 'Snopes', '0.5', met(ysn, psn))
        add(wk, f'Zero-shot {k}', 'Snopes', 'Snopes 5-fold CV tuned', cv_tuned(ysn, psn))

# ---------------- late fusion (LR on each seed's 400 val posts) ----------------
fus = lambda pre, s: ld(f'probs_{pre}fusion_all_mlp_s{s}.npy')
LATE = {'Late fusion all+MLP + VL-3B (post_fake, claim_true) [W3 best]': ['Qwen2.5-VL-3B post_fake', 'Qwen2.5-VL-3B claim_true'],
        'Late fusion all+MLP + VL-3B + VL-7B (4 scores)': ['Qwen2.5-VL-3B post_fake', 'Qwen2.5-VL-3B claim_true', 'Qwen2.5-VL-7B claim_text', 'Qwen2.5-VL-7B claim_true'],
        'Late fusion all+MLP + VL-7B claim_text': ['Qwen2.5-VL-7B claim_text'],
        'Late fusion all+MLP + VL-3B claim_true + 4 text LLMs': ['Qwen2.5-VL-3B claim_true', 'Qwen2.5-7B-Instruct claim', 'Qwen2.5-7B-Instruct fact', 'Qwen2.5-14B-Instruct 4bit claim', 'Qwen2.5-14B-Instruct 4bit fact']}
LATE_P = {}
for nm, cols in LATE.items():
    wk = 'W3' if 'W3' in nm else 'W4'
    ft, fs_, fv, sv, tv, svv = [], [], [], [], [], []
    for s in SEEDS:
        va = SP[f'val_{s}']; yv = np.array([lab[i] for i in va])
        Q = lambda ids: np.column_stack([logit([K[c][i] for i in ids]) for c in cols])
        Z = lambda pre, ids: np.column_stack([logit(fus(pre, s)), Q(ids)])
        Zv = np.column_stack([logit(ld(f'probs_val_fusion_all_mlp_s{s}.npy')), Q(va)])
        clf = LogisticRegression(C=1.0, max_iter=1000).fit(Zv, yv)
        pt, ps = clf.predict_proba(Z('', TE))[:, 1], clf.predict_proba(Z('snopes_', SN))[:, 1]
        thr = best_thr(yv, clf.predict_proba(Zv)[:, 1])
        ft.append(met(yte, pt)); fs_.append(met(ysn, ps)); tv.append(met(yte, pt, thr)); sv.append(cv_tuned(ysn, ps))
        LATE_P.setdefault(nm, []).append((pt, ps))
    add(wk, nm, 'Fakeddit', '0.5', ft); add(wk, nm, 'Fakeddit', 'val-tuned (seed val 400)', tv)
    add(wk, nm, 'Snopes', '0.5', fs_); add(wk, nm, 'Snopes', 'Snopes 5-fold CV tuned', sv)
# sanity: saved W3 late fusion probs
chk = np.mean([roc_auc_score(yte, ld(f'probs_late_2q_s{s}.npy')) for s in SEEDS])
print('saved late_2q AUC', round(chk, 4), 'recomputed', round(np.mean([roc_auc_score(yte, p[0]) for p in LATE_P[list(LATE)[0]]]), 4))
seeds('probs_late_2q_s{s}.npy', week='W3', model='Late fusion all+MLP + VL-3B [saved Kaggle probs]')
seeds('probs_late_4q_s{s}.npy', week='W4', model='Late fusion all+MLP + VL-3B + VL-7B [saved Kaggle probs]')

# ---------------- W4 run 5: untrained blends ----------------
z = lambda v: (v - v.mean()) / (v.std() + 1e-9)
kn_te, kn_sn = vec(list(ENS)[0], TE), vec(list(ENS)[0], SN)
k32_te, k32_sn = vec('Qwen2.5-32B-Instruct 4bit fact', TE), vec('Qwen2.5-32B-Instruct 4bit fact', SN)
for nm, kt, ks in [('32B fact', k32_te, k32_sn), ('knowledge ens', kn_te, kn_sn)]:
    for w in (0.5, 1.0, 2.0):
        a, b, c, d2 = [], [], [], []
        for s in SEEDS:
            pt = sig(z(logit(fus('', s))) + w * z(logit(kt))); ps = sig(z(logit(fus('snopes_', s))) + w * z(logit(ks)))
            a.append(met(yte, pt)); b.append(met(ysn, ps)); c.append(cv_tuned(yte, pt)); d2.append(cv_tuned(ysn, ps))
        m = f'Untrained blend z(fusion) + {w}x z({nm})'
        add('W4', m, 'Fakeddit', '0 (z-sum)', a); add('W4', m, 'Fakeddit', 'test 5-fold CV tuned', c)
        add('W4', m, 'Snopes', '0 (z-sum)', b); add('W4', m, 'Snopes', 'Snopes 5-fold CV tuned', d2)

# ---------------- W4 run 6: domain router ----------------
def _npz(name): return dict(np.load(f'{D}/features/{name}.npz', allow_pickle=True))
def feats(pre):
    nz = lambda a: a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-9)
    C, S = _npz(f'{pre}clip_b32'), _npz(f'{pre}siglip_so400m')
    assert list(C['ids']) == list(S['ids'])
    X = np.hstack([nz(C['te'].astype(np.float32)), nz(C['ve'].astype(np.float32)), nz(S['te'].astype(np.float32)), nz(S['ve'].astype(np.float32))])
    return dict(zip(C['ids'].astype(str), X))
FD, SD = feats(''), feats('snopes_')
Xtr, Xte, Xsn = np.array([FD[i] for i in TR]), np.array([FD[i] for i in TE]), np.array([SD[i] for i in SN])
fte = np.mean([fus('', s) for s in SEEDS], 0); fsn = np.mean([fus('snopes_', s) for s in SEEDS], 0)
for nshot in (20, 'cv5'):
    r_te, r_sn, n = np.zeros(len(TE)), np.zeros(len(SN)), 0
    for k, (tr, ho) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(Xsn, ysn)):
        if nshot == 20: tr = np.random.default_rng(k).choice(tr, 20, replace=False)
        rt = LogisticRegression(max_iter=2000, C=1.0, class_weight='balanced').fit(np.vstack([Xtr, Xsn[tr]]), np.r_[np.zeros(len(Xtr)), np.ones(len(tr))])
        r_te += rt.predict_proba(Xte)[:, 1]; n += 1; r_sn[ho] = rt.predict_proba(Xsn[ho])[:, 1]
    r_te /= n
    pte, psn = np.where(r_te > 0.5, kn_te, fte), np.where(r_sn > 0.5, kn_sn, fsn)
    nm = f'Domain router ({nshot}-shot Snopes domain examples): fusion vs knowledge ens'
    print(nm, 'routed', round(1 - (r_te > .5).mean(), 4), round((r_sn > .5).mean(), 4))
    add('W4', nm, 'Fakeddit', '0.5', met(yte, pte)); add('W4', nm, 'Fakeddit', 'test 5-fold CV tuned', cv_tuned(yte, pte))
    add('W4', nm, 'Snopes', '0.5', met(ysn, psn)); add('W4', nm, 'Snopes', 'Snopes 5-fold CV tuned', cv_tuned(ysn, psn))
    # per-branch thresholds: fusion 0.5, knowledge branch threshold tuned out-of-fold on Snopes (CV)
    yh = (psn > 0.5).astype(int); kmask = r_sn > 0.5
    for tr, ho in StratifiedKFold(5, shuffle=True, random_state=1).split(psn, ysn):
        t = best_thr(ysn[tr][kmask[tr]], psn[tr][kmask[tr]]); hk = ho[kmask[ho]]; yh[hk] = (psn[hk] > t).astype(int)
    add('W4', nm + ' + per-branch calibrated thr', 'Snopes', 'fusion 0.5 / LLM branch CV-tuned',
        dict(acc=accuracy_score(ysn, yh), prec=precision_score(ysn, yh), rec=recall_score(ysn, yh), f1=f1_score(ysn, yh), mf1=f1_score(ysn, yh, average='macro'), auc=roc_auc_score(ysn, psn)))

# ---------------- reference baselines ----------------
add('ref', 'Majority class (always fake)', 'Snopes', '-', dict(acc=ysn.mean(), prec=ysn.mean(), rec=1.0, f1=2 * ysn.mean() / (1 + ysn.mean()), mf1=f1_score(ysn, np.ones_like(ysn), average='macro'), auc=0.5))
add('ref', 'Majority class (always real)', 'Fakeddit', '-', dict(acc=1 - yte.mean(), prec=0, rec=0, f1=0, mf1=f1_score(yte, np.zeros_like(yte), average='macro'), auc=0.5))

T = pd.DataFrame(ROWS); T.to_csv(sys.argv[2] if len(sys.argv) > 2 else f'{RES}/all_results_f1.csv', index=False); print(len(T), 'rows')
print('Fakeddit fake share', yte.mean().round(4), 'Snopes fake share', ysn.mean().round(4))
