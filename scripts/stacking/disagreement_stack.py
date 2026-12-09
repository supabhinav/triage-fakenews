# Disagreement-aware late fusion (CPU, saved probabilities). The stacker sees not only each base model's logit but
# also how much the base models disagree on the post: std / range / mean pairwise gap of the base probabilities,
# entropy of the mean, image-vs-text branch gap, knowledge-vs-pattern gap (Qwen vs the rest).
# Variants: DA-feat (LR on logits + disagreement feats), DA-int (LR with logit x disagreement interactions, i.e. per-model
# weights that change with disagreement), DA-gate (softmax gate over base models conditioned on disagreement, torch, CPU).
# Reports overall metrics (5 seeds), bootstrap vs FULL, accuracy by disagreement tercile, Snopes, MediaEval.
import os, json, numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from scipy.stats import binomtest
W = os.environ.get('FND_WORK', 'work'); DATA, RES, RX = f'{W}/data', f'{W}/results', f'{W}/results/ext'
df = pd.read_csv(f'{DATA}/fakeddit_clean.csv'); sn = pd.read_csv(f'{DATA}/snopes_clean.csv'); me = pd.read_csv(f'{DATA}/mediaeval_clean.csv')
for x in (df, sn, me): x['id'] = x.id.astype(str)
lab = dict(zip(df.id, df.label)); SPL = json.load(open(f'{DATA}/splits.json')); TE = [str(i) for i in SPL['test']]; yte = np.array([lab[i] for i in TE])
ysn = sn.label.values; EN = me.en.values == 1; yme = me.label.values[EN]
OUT = []
def say(s=''): print(s, flush=True); OUT.append(s)
ALIAS = {'fusion_all_mlp': ['fusion_all_mlp', 'fusionme_all_mlp', 'ext_base'], 'siglip_lora': ['siglip_lora', 'siglipme_lora'],
         'clipL_lora': ['clipL_lora', 'clipLme_lora'], 'deberta': ['deberta', 'sc3600_deberta']}
def path(pre, t, s):
    for a in ALIAS.get(t, [t]):
        for d in (RX, RES):
            f = f'{d}/{pre}{a}_s{s}.npy'
            if os.path.exists(f): return f
def ldq(f):
    try: d = pd.read_csv(f'{RES}/{f}.csv'); return dict(zip(d.id.astype(str), d.p_fake.fillna(.5)))
    except Exception: return {}
Q3 = {**ldq('qwen_fakeddit_claim_true'), **ldq('qwen_snopes_claim_true'), **ldq('qwen_me_claim_true')}
def prob(t, s, ids, pre): return np.clip(np.array([Q3.get(i, .5) for i in ids]) if t == 'Q3' else np.load(path(pre, t, s)), 1e-6, 1 - 1e-6)
def logit(p): return np.log(p / (1 - p))
def prf(y, yp):
    tp = (y & yp).sum(-1); fp = ((1 - y) & yp).sum(-1); fn = (y & (1 - yp)).sum(-1); p = tp / np.maximum(tp + fp, 1); r = tp / np.maximum(tp + fn, 1)
    return p, r, 2 * p * r / np.maximum(p + r, 1e-12)
def met(y, p):
    yp = (p >= .5).astype(int); P, R, F = prf(y, yp); return dict(acc=(yp == y).mean(), P=P, R=R, F1=F, AUC=roc_auc_score(y, p))
def dis_feats(P, names):
    """P: n x k base probabilities. Returns n x d disagreement features."""
    k = P.shape[1]; m = P.mean(1); H = -(m * np.log(m) + (1 - m) * np.log(1 - m))
    pair = np.mean([np.abs(P[:, i] - P[:, j]) for i in range(k) for j in range(i + 1, k)], 0)
    hard = (P >= .5).astype(int); vote_split = np.minimum(hard.sum(1), k - hard.sum(1)) / k
    F = [P.std(1), P.max(1) - P.min(1), pair, H, vote_split]
    nm = ['std', 'range', 'pairgap', 'entropy', 'vote_split']
    if 'Q3' in names: q = names.index('Q3'); F.append(np.abs(P[:, q] - np.delete(P, q, 1).mean(1))); nm.append('qwen_vs_rest')
    for a, b, n in (('ext_imgonly', 'ext_textonly', 'img_vs_text'), ('clipL_lora', 'deberta', 'clipL_vs_deberta'), ('clipLme_lora', 'debcapocr', 'clipL_vs_debcapocr')):
        if a in names and b in names: F.append(np.abs(P[:, names.index(a)] - P[:, names.index(b)])); nm.append(n)
    return np.column_stack(F), nm
class Gate(nn.Module):
    def __init__(s, k, d): super().__init__(); s.g = nn.Sequential(nn.Linear(d, 16), nn.Tanh(), nn.Linear(16, k)); s.w = nn.Parameter(torch.ones(k)); s.b = nn.Parameter(torch.zeros(1))
    def forward(s, L, D): a = torch.softmax(s.g(D), -1) * L.shape[1]; return (a * s.w * L).sum(1) + s.b, a
def fit_gate(L, D, y, seed):
    torch.manual_seed(seed); m = Gate(L.shape[1], D.shape[1]); opt = torch.optim.Adam(m.parameters(), lr=1e-2, weight_decay=1e-2)
    L, D, y = [torch.tensor(a, dtype=torch.float32) for a in (L, D, y)]
    for _ in range(400): opt.zero_grad(); loss = nn.functional.binary_cross_entropy_with_logits(m(L, D)[0], y); loss.backward(); opt.step()
    return m
def run(comps, extra_sets):
    """Per seed: fit FULL / DA-feat / DA-int / DA-gate on the seed's val set; predict test and each extra set."""
    pres = ['probs_val_', 'probs_'] + [p for p, _ in extra_sets]
    S = [s for s in range(5) if all(c == 'Q3' or path(p, c, s) for c in comps for p in pres)]
    out = {v: {'te': [], **{p: [] for p, _ in extra_sets}} for v in ('FULL', 'DA-feat', 'DA-int', 'DA-gate')}; DTE, GW = [], []
    for s in S:
        va = [str(i) for i in SPL[f'val_{s}']]; yva = np.array([lab[i] for i in va])
        def block(ids, pre):
            P = np.column_stack([prob(c, s, ids, pre) for c in comps]); D, dn = dis_feats(P, comps); return logit(P), D, dn
        Lv, Dv, dn = block(va, 'probs_val_'); mu, sd = Dv.mean(0), Dv.std(0) + 1e-6; z = lambda D: (D - mu) / sd
        inter = lambda L, D: np.hstack([L, z(D), (L[:, :, None] * z(D)[:, None, :]).reshape(len(L), -1)])
        M = {'FULL': (LogisticRegression(max_iter=2000).fit(Lv, yva), lambda L, D: L),
             'DA-feat': (LogisticRegression(max_iter=2000).fit(np.hstack([Lv, z(Dv)]), yva), lambda L, D: np.hstack([L, z(D)])),
             'DA-int': (LogisticRegression(max_iter=4000, C=0.1).fit(inter(Lv, Dv), yva), inter)}
        gm = fit_gate(Lv, z(Dv), yva, s)
        for key, ids, pre in [('te', TE, 'probs_')] + [(p, ids_, p) for p, ids_ in extra_sets]:
            L, D, _ = block(ids, pre)
            for v, (clf, f) in M.items(): out[v][key].append(clf.predict_proba(f(L, D))[:, 1])
            with torch.no_grad():
                lo, a = gm(torch.tensor(L, dtype=torch.float32), torch.tensor(z(D), dtype=torch.float32)); out['DA-gate'][key].append(torch.sigmoid(lo).numpy())
            if key == 'te': DTE.append(D[:, 0]); GW.append(a.numpy())
    return S, {v: {k: np.array(x) for k, x in d.items()} for v, d in out.items()}, np.mean(DTE, 0) if DTE else None, dn if S else [], np.mean(GW, 0) if GW else None
rng = np.random.default_rng(0); IDX = rng.integers(0, len(yte), (2000, len(yte)))
def boot(pa, pb):
    yb = yte[IDX]; o = {}
    for nm, k in (('acc', None), ('P', 0), ('R', 1), ('F1', 2)):
        f = (lambda pp: ((pp >= .5).astype(int) == yb).mean(1)) if k is None else (lambda pp, k=k: prf(yb, (pp >= .5).astype(int))[k])
        d = f(pa[IDX]) - f(pb[IDX]); o[nm] = (d.mean(), (d <= 0).mean())
    d = np.array([roc_auc_score(yte[i], pa[i]) - roc_auc_score(yte[i], pb[i]) for i in IDX[:500]]); o['AUC'] = (d.mean(), (d <= 0).mean())
    a, b = (pa >= .5) == yte, (pb >= .5) == yte; n01, n10 = int((a & ~b).sum()), int((~a & b).sum()); o['mcn'] = binomtest(n01, n01 + n10, .5).pvalue if n01 + n10 else 1.0
    return ' '.join(f'{k} {o[k][0]:+.4f} (p={o[k][1]:.3f})' for k in ('acc', 'P', 'R', 'F1', 'AUC')) + f' | McNemar p={o["mcn"]:.3g}'
f3 = lambda v: f'{v:.3f}'
def report(title, comps, me_mode=False):
    sets = [('probs_me_', list(me.id))] if me_mode else [('probs_snopes_', list(sn.id))]
    S, O, dte, dn, gw = run(comps, sets)
    if not S: say(f'\n### {title}: skipped (missing probabilities)'); return
    say(f'\n### {title}\nBase models: {", ".join(comps)} | seeds {S} | disagreement features: {", ".join(dn)}')
    say('| stacker | acc | P | R | F1 | AUC | ens acc | ens F1 | ' + ('ME AUC | ME acc |' if me_mode else 'Snopes AUC | Snopes acc |')); say('|---|---|---|---|---|---|---|---|---|---|')
    for v, d in O.items():
        M = pd.DataFrame([met(yte, p) for p in d['te']]); e = met(yte, d['te'].mean(0)); key = sets[0][0]
        X = [p[EN] for p in d[key]] if me_mode else list(d[key]); yy = yme if me_mode else ysn
        say(f'| {v} | ' + ' | '.join(f'{M[k].mean():.3f}±{M[k].std():.3f}' for k in ('acc', 'P', 'R', 'F1', 'AUC')) + f' | {f3(e["acc"])} | {f3(e["F1"])} | {f3(np.mean([roc_auc_score(yy, p) for p in X]))} | {f3(np.mean([((p >= .5) == yy).mean() for p in X]))} |')
    for v in ('DA-feat', 'DA-int', 'DA-gate'): say(f'- {v} vs FULL (paired bootstrap on seed ensembles): ' + boot(O[v]['te'].mean(0), O['FULL']['te'].mean(0)))
    t = np.quantile(dte, [1 / 3, 2 / 3]); grp = np.digitize(dte, t)
    say('\nAccuracy by disagreement tercile (std of base probabilities, Fakeddit test, seed ensembles):')
    say('| tercile | n | fake share | ' + ' | '.join(O) + ' |'); say('|---|---|---|' + '---|' * len(O))
    for g, nm in enumerate(('low', 'mid', 'high')):
        m = grp == g; say(f'| {nm} | {m.sum()} | {yte[m].mean():.2f} | ' + ' | '.join(f3((((O[v]["te"].mean(0)) >= .5) == yte)[m].mean()) for v in O) + ' |')
    if gw is not None:
        say('Mean DA-gate weight per base model, low vs high disagreement: ' + ', '.join(f'{c} {gw[grp == 0, j].mean():.2f}->{gw[grp == 2, j].mean():.2f}' for j, c in enumerate(comps)))
FULL = ['fusion_all_mlp', 'clipL_lora', 'deberta', 'Q3'] if len([x for x in range(5) if path('probs_', 'siglip_lora', x)]) < 2 else ['fusion_all_mlp', 'siglip_lora', 'clipL_lora', 'deberta', 'Q3']
say('## G. Disagreement-aware late fusion')
report('G1. Current best 4k stack (FULL) + disagreement', FULL)
report('G2. FULL with image-only and text-only branch heads (gives the image-vs-text gap)', FULL + ['ext_imgonly', 'ext_textonly'])
report('G3. FULL+EXT (fusion -> ext_cons, + DeBERTa caption+OCR) + disagreement', [('ext_cons' if c == 'fusion_all_mlp' else c) for c in FULL] + ['debcapocr'])
report('G4. MediaEval: Late BEST (MediaEval-scored re-runs) + disagreement', ['fusionme_all_mlp', 'clipLme_lora', 'Q3'], me_mode=True)
os.makedirs(RX, exist_ok=True); open(f'{RX}/ext_disagree.md', 'w').write('\n'.join(OUT)); print('DISAGREE DONE')
