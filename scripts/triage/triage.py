# TRIAGE: Trust-aware Routing between Image-text pattern experts And Grounded-Evidence fact-checkers.  (CPU only)
#
# Two experts, one router, evaluated on three domains (Fakeddit test 4210, Snopes 412, MediaEval-EN 627):
#  E_pat  = multimodal "pattern" expert: Fakeddit-trained base models stacked with a DISAGREEMENT-AWARE GATE
#           (softmax weights over base models conditioned on std / range / pair-gap / entropy / vote split / branch gaps).
#  E_know = "knowledge" expert: zero-shot LLM fact-checker ensemble (VL-7B claim_text + Qwen2.5-14B fact + 32B fact),
#           optionally EVIDENCE-GROUNDED (leakage-controlled retrieval conditions only: all_clean / web_clean / wiki / cap_clean).
#  Router = per-expert Platt calibration + SOFT mixture-of-experts gate g(r) on label-free reliability signals r:
#           OOD scores of the post w.r.t. the Fakeddit training distribution (Mahalanobis + kNN, joint / image / text),
#           each expert's confidence, the expert-expert gap, and the pattern expert's internal disagreement.
#           p = g * p_pat + (1 - g) * p_know.
# Protocol (no target labels ever used by the router):
#  LODO-shift : target = one domain. Router/calibration trained on the OTHER shifted domain(s) + Fakeddit; when the
#               target is Fakeddit itself, Fakeddit enters through 5-fold cross-fitting (disjoint folds).
#  LODO-strict: the target domain is removed completely (for Fakeddit: router trained on Snopes + MediaEval only).
# Seeds 0-4 (pattern-expert stacker + gate init). Metrics: acc, fake-class P/R/F1, macro-F1, AUC, ECE.
# Paired bootstrap (seed-ensembled predictions) of TRIAGE vs every ablation per domain; MediaEval also event-cluster.
import os, json, glob, numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score, f1_score
from sklearn.model_selection import StratifiedKFold
torch.set_num_threads(max(1, (os.cpu_count() or 2) - 1))
W = os.environ.get('FND_WORK', 'work'); DATA, RES, FEAT = f'{W}/data', f'{W}/results', f'{W}/features'
RX, RT = f'{RES}/ext', f"{RES}/{os.environ.get('TRUST_OUT', 'trust')}"; os.makedirs(RT, exist_ok=True)
SEEDS = [int(s) for s in os.environ.get('SEEDS', '0,1,2,3,4').split(',')]
EV_CONDS = os.environ.get('EV_CONDS', 'all_clean,web_clean,wiki,cap_clean').split(',')   # preference order, clean only
OUT = []
def say(s=''): print(s, flush=True); OUT.append(str(s))
# ---------------------------------------------------------------- data
df = pd.read_csv(f'{DATA}/fakeddit_clean.csv', dtype={'id': str}); sn = pd.read_csv(f'{DATA}/snopes_clean.csv', dtype={'id': str})
me = pd.read_csv(f'{DATA}/mediaeval_clean.csv', dtype={'id': str}); SPL = json.load(open(f'{DATA}/splits.json'))
lab = {**dict(zip(df.id, df.label)), **dict(zip(sn.id, sn.label)), **dict(zip(me.id, me.label))}
txt = {**dict(zip(df.id, df.text)), **dict(zip(sn.id, sn.text)), **dict(zip(me.id, me.text))}
MEALL = list(me.id); ENM = me.en.values == 1
IDS = {'fd': [str(i) for i in SPL['test']], 'sn': list(sn.id), 'me': list(me.id[ENM])}
Y = {d: np.array([lab[i] for i in IDS[d]]) for d in IDS}
PRE = {'fd': 'probs_', 'sn': 'probs_snopes_', 'me': 'probs_me_'}
LLMNAME = {'fd': 'fakeddit', 'sn': 'snopes', 'me': 'me'}; EVNAME = {'fd': 'fd', 'sn': 'snopes', 'me': 'me'}
DOMS = ['fd', 'sn', 'me']; DN = {'fd': 'Fakeddit', 'sn': 'Snopes', 'me': 'MediaEval'}
me_event = dict(zip(me.id, me.event)) if 'event' in me.columns else {}
def clipp(p, e=1e-6): return np.clip(np.asarray(p, float), e, 1 - e)
def logit(p, e=1e-6): p = clipp(p, e); return np.log(p / (1 - p))
def sig(z): return 1 / (1 + np.exp(-z))
# ---------------------------------------------------------------- pattern expert inputs
def ldq(f):
    if not os.path.exists(f'{RES}/{f}.csv'): return {}
    d = pd.read_csv(f'{RES}/{f}.csv', dtype={'id': str}).drop_duplicates('id'); return dict(zip(d.id, d.p_fake.fillna(.5)))
Q3 = {**ldq('qwen_fakeddit_claim_true'), **ldq('qwen_snopes_claim_true'), **ldq('qwen_me_claim_true')}
def fpath(pre, t, s):
    for d in (RX, RES):
        f = f'{d}/{pre}{t}_s{s}.npy'
        if os.path.exists(f): return f
def comp_seeds(t):
    if t == 'Q3': return SEEDS if all(i in Q3 for d in DOMS for i in IDS[d]) else []
    return [s for s in range(5) if all(fpath(p, t, s) for p in ('probs_val_', 'probs_', 'probs_snopes_', 'probs_me_'))]
PAT_CAND = os.environ.get('PAT', 'fusionme_all_mlp,siglipme_lora,clipLme_lora,b32me_lora,Q3,ext_imgonly,ext_textonly').split(',')
COMPS = {t: comp_seeds(t) for t in PAT_CAND}; COMPS = {t: s for t, s in COMPS.items() if s}
assert COMPS, 'no pattern-expert base models found'
def base_prob(t, s, dom_or_val, ids):
    if t == 'Q3': return clipp([Q3.get(i, .5) for i in ids])
    ss = s if s in COMPS[t] else COMPS[t][s % len(COMPS[t])]          # fewer seeds available -> reuse one (logged)
    pre = 'probs_val_' if dom_or_val == 'val' else PRE[dom_or_val]; p = np.nan_to_num(np.load(fpath(pre, t, ss)), nan=.5)   # a few fp16 QVL scores are NaN
    if dom_or_val == 'me': p = p[ENM] if len(p) == len(MEALL) else p
    return clipp(p)
def dis_feats(P, names):
    k = P.shape[1]; m = P.mean(1); H = -(m * np.log(m) + (1 - m) * np.log(1 - m))
    pair = np.mean([np.abs(P[:, i] - P[:, j]) for i in range(k) for j in range(i + 1, k)], 0)
    hard = (P >= .5).astype(int); vs = np.minimum(hard.sum(1), k - hard.sum(1)) / k
    F, nm = [P.std(1), P.max(1) - P.min(1), pair, H, vs], ['std', 'range', 'pairgap', 'entropy', 'vote_split']
    if 'Q3' in names: q = names.index('Q3'); F.append(np.abs(P[:, q] - np.delete(P, q, 1).mean(1))); nm.append('qwen_vs_rest')
    if 'ext_imgonly' in names and 'ext_textonly' in names: F.append(np.abs(P[:, names.index('ext_imgonly')] - P[:, names.index('ext_textonly')])); nm.append('img_vs_text')
    return np.column_stack(F), nm
class DAGate(nn.Module):   # disagreement-aware gate over base-model logits
    def __init__(s, k, d): super().__init__(); s.g = nn.Sequential(nn.Linear(d, 16), nn.Tanh(), nn.Linear(16, k)); s.w = nn.Parameter(torch.ones(k)); s.b = nn.Parameter(torch.zeros(1))
    def forward(s, L, D): a = torch.softmax(s.g(D), -1) * L.shape[1]; return (a * s.w * L).sum(1) + s.b, a
def fit_dagate(L, D, y, seed):
    torch.manual_seed(seed); m = DAGate(L.shape[1], D.shape[1]); opt = torch.optim.Adam(m.parameters(), lr=1e-2, weight_decay=1e-2)
    L, D, y = [torch.tensor(a, dtype=torch.float32) for a in (L, D, y)]
    for _ in range(400): opt.zero_grad(); nn.functional.binary_cross_entropy_with_logits(m(L, D)[0], y).backward(); opt.step()
    return m
def pattern_expert(seed):
    """Returns {variant: {dom: p}}, {dom: disagreement std}, gate weights on Fakeddit test."""
    names = list(COMPS); va = [str(i) for i in SPL[f'val_{seed}']]; yva = np.array([lab[i] for i in va])
    def blk(dom, ids): P = np.column_stack([base_prob(t, seed, dom, ids) for t in names]); D, dn = dis_feats(P, names); return logit(P), D
    Lv, Dv = blk('val', va); mu, sd = Dv.mean(0), Dv.std(0) + 1e-6
    st = LogisticRegression(max_iter=2000).fit(Lv, yva); gm = fit_dagate(Lv, (Dv - mu) / sd, yva, seed)
    out = {'stack': {}, 'dagate': {}}; dis = {}; gw = None
    for d in DOMS:
        L, D = blk(d, IDS[d]); out['stack'][d] = st.predict_proba(L)[:, 1]
        with torch.no_grad(): z, a = gm(torch.tensor(L, dtype=torch.float32), torch.tensor((D - mu) / sd, dtype=torch.float32))
        out['dagate'][d] = sig(z.numpy()); dis[d] = D
        if d == 'fd': gw = a.numpy()
    return out, dis, gw, names
# ---------------------------------------------------------------- knowledge expert
KNOW_MEMBERS = [('qwen7b_{}_claim_text', 'vl7b4'), ('llm14b_{}_fact', '14b'), ('llm32b_{}_fact', '32b')]
def knowledge(dom, evidence):
    ids = IDS[dom]; Z, used = [], []
    for tmpl, evm in KNOW_MEMBERS:
        base = ldq(tmpl.format(LLMNAME[dom])); cov = np.mean([i in base for i in ids])
        if cov < .95: continue
        z = logit([base.get(i, .5) for i in ids], 1e-15); tag = tmpl.split('_')[0]
        if evidence:
            for c in EV_CONDS:
                e = ldq(f'ev_{evm}_{EVNAME[dom]}_{c}')
                if e:
                    m = np.array([i in e for i in ids]); z = np.where(m, logit([e.get(i, .5) for i in ids], 1e-15), z); tag += f'+ev:{c}({m.mean():.0%})'; break
        Z.append(z); used.append(tag)
    if not Z: return None, [], None
    Zc = np.clip(np.array(Z), -15, 15); return sig(np.mean(Z, 0)), used, sig(Zc).std(0)   # mean logit; Platt calibration later fixes the scale
# ---------------------------------------------------------------- OOD scores w.r.t. the Fakeddit training distribution
def emb(pref):
    out = {}
    for t in ('clip_b32', 'siglip_so400m'):
        f = f'{FEAT}/{pref}{t}.npz'
        if not os.path.exists(f): return None
        z = np.load(f, allow_pickle=True); out[t] = (np.array([str(i) for i in z['ids']]), z['ve'], z['te'])
    ids = out['clip_b32'][0]; nz = lambda a: a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-9)
    pos2 = {k: i for i, k in enumerate(out['siglip_so400m'][0])}; j = np.array([pos2[i] for i in ids])
    img = np.hstack([nz(out['clip_b32'][1]), nz(out['siglip_so400m'][1][j])]) / np.sqrt(2)
    tx = np.hstack([nz(out['clip_b32'][2]), nz(out['siglip_so400m'][2][j])]) / np.sqrt(2)
    return {k: (img[n], tx[n]) for n, k in enumerate(ids)}
def ood_scores():
    E = {}
    for pref in ('', 'snopes_', 'me_'):
        e = emb(pref)
        if e: E.update(e)
    TR = [str(i) for i in SPL['train_full']]
    if not all(i in E for i in TR) or not all(i in E for d in DOMS for i in IDS[d]): say('WARNING: embeddings missing -> OOD scores disabled'); return None
    S = {}
    for part, sl in (('img', lambda v: v[0]), ('txt', lambda v: v[1]), ('joint', lambda v: np.hstack(v) / np.sqrt(2))):
        Xtr = np.array([sl(E[i]) for i in TR]); pca = PCA(64, random_state=0).fit(Xtr); lw = LedoitWolf().fit(pca.transform(Xtr))
        for d in DOMS:
            X = np.array([sl(E[i]) for i in IDS[d]]); sim = X @ Xtr.T
            knn = 1 - np.sort(sim, 1)[:, -10:].mean(1)
            S.setdefault(d, {})[f'knn_{part}'] = knn
            if part == 'joint': S[d]['maha_joint'] = np.log(lw.mahalanobis(pca.transform(X)) + 1)
    return S
# ---------------------------------------------------------------- metrics
def met(y, p):
    yp = (p >= .5).astype(int); tp = (y & yp).sum(); fp = ((1 - y) & yp).sum(); fn = (y & (1 - yp)).sum()
    P = tp / max(tp + fp, 1); R = tp / max(tp + fn, 1); F = 2 * P * R / max(P + R, 1e-12)
    return dict(acc=(yp == y).mean(), P=P, R=R, F1=F, mF1=f1_score(y, yp, average='macro', zero_division=0), AUC=roc_auc_score(y, p), ECE=ece(y, p))
def _f1(y, yp):
    tp = (y & yp).sum(); fp = ((1 - y) & yp).sum(); fn = (y & (1 - yp)).sum(); return 2 * tp / max(2 * tp + fp + fn, 1)
def f_acc(y, p): return ((p >= .5) == y).mean()
def f_f1(y, p): return _f1(y, (p >= .5).astype(int))
def f_mf1(y, p): yp = (p >= .5).astype(int); return (_f1(y, yp) + _f1(1 - y, 1 - yp)) / 2
def ece(y, p, b=15):
    e = np.minimum((p * b).astype(int), b - 1); return sum(abs(y[e == k].mean() - p[e == k].mean()) * (e == k).mean() for k in range(b) if (e == k).any())
# ---------------------------------------------------------------- unsupervised target-domain reliability (spectral meta-learner, Parisi et al. 2014)
def sml_rel(views):
    """views: list of 3 score arrays on the UNLABELLED target domain. Each is binarised at its own median; under conditional
    independence the off-diagonal covariance is rank one, Q_ij = v_i v_j with v_i = 2*balanced_acc_i - 1. Returns v (3,)."""
    H = np.array([np.where(v > np.median(v), 1., -1.) for v in views]); Q = np.cov(H); v = np.zeros(3)
    for i in range(3):
        j, k = [x for x in range(3) if x != i]; v[i] = np.sqrt(max(Q[i, j] * Q[i, k] / Q[j, k], 0)) if Q[j, k] > 1e-6 else 0
    return np.clip(v, 0, 1)
def prior_em(p, pi_s, it=100):
    """Saerens et al. 2002: re-estimate the target fake prior from unlabelled posteriors and adjust them (label-shift correction)."""
    p = clipp(p); pi = pi_s
    for _ in range(it):
        a = pi / pi_s * p; b = (1 - pi) / (1 - pi_s) * (1 - p); q = a / (a + b); pi_new = float(np.clip(q.mean(), .02, .98))
        if abs(pi_new - pi) < 1e-6: break
        pi = pi_new
    return q, pi
# ---------------------------------------------------------------- router
RFEATS_ALL = ['maha_joint', 'knn_joint', 'knn_img', 'knn_txt', 'conf_pat', 'conf_know', 'gap', 'dis_pat', 'dis_know', 'rel', 'loglen']
def rfeats(dom, pp, pk, dis, ood, dk, rel):
    F = {'dis_know': dk, 'rel': np.full(len(pp), rel),'conf_pat': np.abs(pp - .5) * 2, 'conf_know': np.abs(pk - .5) * 2, 'gap': np.abs(pp - pk), 'dis_pat': dis[:, 0],
         'loglen': np.log1p([len(str(txt[i]).split()) for i in IDS[dom]])}
    if ood: F.update(ood[dom])
    return F
def platt(z, y, w):
    return LogisticRegression(C=100, max_iter=1000).fit(z[:, None], y, sample_weight=w)
class SoftRouter(nn.Module):
    def __init__(s, d): super().__init__(); s.l = nn.Linear(d, 1)
    def forward(s, R, pp, pk): g = torch.sigmoid(s.l(R)).squeeze(-1); return g * pp + (1 - g) * pk, g
class LogitRouter(nn.Module):   # input-dependent expert weights in logit space (generalises static stacking)
    def __init__(s, d): super().__init__(); s.l = nn.Linear(d, 2); s.b = nn.Parameter(torch.zeros(1))
    def forward(s, R, pp, pk):
        w = nn.functional.softplus(s.l(R) + 0.5413); lg = lambda p: torch.log(p.clamp(1e-6, 1 - 1e-6) / (1 - p.clamp(1e-6, 1 - 1e-6)))
        return torch.sigmoid(w[:, 0] * lg(pp) + w[:, 1] * lg(pk) + s.b), w[:, 0] / (w.sum(1) + 1e-9)
def fit_router(R, pp, pk, y, w, seed, logit_space=False):
    torch.manual_seed(seed); m = (LogitRouter if logit_space else SoftRouter)(R.shape[1]); opt = torch.optim.Adam(m.parameters(), lr=.05, weight_decay=1e-3)
    R, pp, pk, y, w = [torch.tensor(a, dtype=torch.float32) for a in (R, pp, pk, y, w)]
    for _ in range(500):
        opt.zero_grad(); p, _ = m(R, pp, pk); p = p.clamp(1e-6, 1 - 1e-6)
        (-(w * (y * torch.log(p) + (1 - y) * torch.log(1 - p))).sum() / w.sum()).backward(); opt.step()
    return m
def route(cfg, data, train_parts, test_part, seed):
    """data[dom] = dict(pp, pk, R(dict), y). train_parts / test_part = list of (dom, index array)."""
    pv, kv = cfg['pat'], cfg['know']
    def cat(parts, f): return np.concatenate([f(d, ix) for d, ix in parts])
    ytr = cat(train_parts, lambda d, ix: data[d]['y'][ix])
    ndom = len({d for d, _ in train_parts})
    d0_ = test_part[0]; ndom = len({d for d, _ in train_parts if d != d0_}) or 1; nsrc = sum(len(ix) for d, ix in train_parts if d != d0_)
    # domain-balanced source weights; labelled target shots (few-shot) get ordinary per-sample weight 1
    w = cat(train_parts, lambda d, ix: np.ones(len(ix)) if (cfg.get('w') == 'nat' or d == d0_) else np.full(len(ix), nsrc / len(ix) / ndom))
    isfd = cat(train_parts, lambda d, ix: np.full(len(ix), d == 'fd'))
    zp_tr, zk_tr = cat(train_parts, lambda d, ix: logit(data[d][pv][ix])), cat(train_parts, lambda d, ix: logit(data[d][kv][ix], 1e-15))
    d0, ix0 = test_part; zp_te, zk_te = logit(data[d0][pv][ix0]), logit(data[d0][kv][ix0], 1e-15)
    if cfg['mode'] == 'patraw': return sig(zp_te), np.ones(len(ix0))
    if cfg.get('calib', True):
        cm = isfd if (cfg.get('calsrc', 'fd') == 'fd' and isfd.any()) else np.ones(len(ytr), bool)
        cp, ck = platt(zp_tr[cm], ytr[cm], w[cm]), platt(zk_tr[cm], ytr[cm], w[cm])
        pp_tr, pk_tr = cp.predict_proba(zp_tr[:, None])[:, 1], ck.predict_proba(zk_tr[:, None])[:, 1]
        pp_te, pk_te = cp.predict_proba(zp_te[:, None])[:, 1], ck.predict_proba(zk_te[:, None])[:, 1]
    else:
        pp_tr, pk_tr, pp_te, pk_te = sig(zp_tr), sig(np.clip(zk_tr, -10, 10)), sig(zp_te), sig(np.clip(zk_te, -10, 10))
    mode = cfg['mode']; cm_ = isfd if (cfg.get('calsrc', 'fd') == 'fd' and isfd.any()) else np.ones(len(ytr), bool)
    pi_s = float(np.average(ytr[cm_], weights=w[cm_]))
    def post(p, g):
        if cfg.get('prior'): p, _ = prior_em(p, pi_s)
        return p, g
    if mode == 'pat': return post(pp_te, np.ones(len(ix0)))
    if mode == 'relgate':   # unsupervised: domain-level weight from SML reliabilities of the target domain (no training)
        vp, vk = data[d0]['v'][0], data[d0]['v'][1]; g = vp ** 2 / max(vp ** 2 + vk ** 2, 1e-9)
        return post(g * pp_te + (1 - g) * pk_te, np.full(len(ix0), g))
    if mode == 'know': return post(pk_te, np.zeros(len(ix0)))
    if mode == 'avg': return post((pp_te + pk_te) / 2, np.full(len(ix0), .5))
    if mode == 'stack':   # LR on the two calibrated logits (no input-dependent trust)
        clf = LogisticRegression(max_iter=1000).fit(np.column_stack([logit(pp_tr), logit(pk_tr)]), ytr, sample_weight=w)
        return post(clf.predict_proba(np.column_stack([logit(pp_te), logit(pk_te)]))[:, 1], np.full(len(ix0), np.nan))
    fe = [f for f in cfg['feats'] if f in data[d0]['R']]
    def RF(parts, ppc, pkc):   # recompute confidence/gap features from CALIBRATED probabilities
        out = []; o = 0
        for d, ix in parts:
            n = len(ix); a, b = ppc[o:o + n], pkc[o:o + n]; o += n
            cols = []
            for f in fe:
                if f == 'conf_pat': cols.append(np.abs(a - .5) * 2)
                elif f == 'conf_know': cols.append(np.abs(b - .5) * 2)
                elif f == 'gap': cols.append(np.abs(a - b))
                else: cols.append(data[d]['R'][f][ix])
            out.append(np.column_stack(cols))
        return np.vstack(out)
    Rtr, Rte = RF(train_parts, pp_tr, pk_tr), RF([test_part], pp_te, pk_te); mu, sd = Rtr.mean(0), Rtr.std(0) + 1e-6
    m = fit_router((Rtr - mu) / sd, pp_tr, pk_tr, ytr, w, seed, mode == 'logit')
    with torch.no_grad(): p, g = m(*[torch.tensor(a, dtype=torch.float32) for a in ((Rte - mu) / sd, pp_te, pk_te)])
    p, g = p.numpy(), g.numpy()
    if mode == 'hard': h = g >= .5; p = np.where(h, pp_te, pk_te); g = h.astype(float)
    if mode != 'logit': cfg.setdefault('_coef', []).append(dict(zip(fe, m.l.weight.detach().numpy()[0].round(3))))
    return post(p, g)
def evaluate(cfg, data, seed, strict):
    preds, gates = {}, {}
    for t in DOMS:
        if t != 'fd':
            src = [d for d in DOMS if d != t]
            tr = [(d, np.arange(len(data[d]['y']))) for d in src]; nt = len(data[t]['y']); k = cfg.get('fewshot', 0)
            if not k: preds[t], gates[t] = route(cfg, data, tr, (t, np.arange(nt)), seed)
            else:   # k labelled target posts join the router training set; two disjoint shot sets swap so no post is scored by a model that saw its label
                perm = np.random.default_rng(1000 + seed).permutation(nt); A, B = perm[:k], perm[k:2 * k]
                pa, ga = route(cfg, data, tr + [(t, A)], (t, np.arange(nt)), seed); pb, gb = route(cfg, data, tr + [(t, B)], (t, A), seed)
                pa[A], ga[A] = pb, gb; preds[t], gates[t] = pa, ga
        else:
            p, g = np.zeros(len(data['fd']['y'])), np.zeros(len(data['fd']['y']))
            others = [(d, np.arange(len(data[d]['y']))) for d in DOMS if d != 'fd']
            if strict:
                p, g = route(cfg, data, others, ('fd', np.arange(len(p))), seed)
            else:
                for tri, tei in StratifiedKFold(5, shuffle=True, random_state=seed).split(p, data['fd']['y']):
                    p[tei], g[tei] = route(cfg, data, others + [('fd', tri)], ('fd', tei), seed)
            preds[t], gates[t] = p, g
    return preds, gates
# ---------------------------------------------------------------- main
def main():
    say('# TRIAGE: trust-aware routing between pattern and knowledge experts\n')
    say(f'Pattern-expert base models (seeds available): ' + ', '.join(f'{t} {s}' for t, s in COMPS.items()))
    ood = ood_scores()
    K0, K0u = {}, {}; KE, KEu = {}, {}; DK = {}
    for d in DOMS:
        K0[d], K0u[d], _ = knowledge(d, False); KE[d], KEu[d], DK[d] = knowledge(d, True)
        say(f'- knowledge expert {DN[d]}: no-evidence = {K0u[d]} | evidence = {KEu[d]}')
    if any(K0[d] is None for d in DOMS): raise SystemExit('knowledge expert missing on some domain')
    has_ev = any('+ev' in u for d in DOMS for u in KEu[d])
    F0 = RFEATS_ALL; T = dict(pat='dagate', know='kev', mode='soft', feats=F0, prior=False, calsrc='all')
    def V_(**kw): c = dict(T); c.update(kw); return c
    CFG = {   # full framework first; every other row removes or replaces one component
        'TRIAGE (full)': V_(),
        'TRIAGE-U: unsupervised reliability gate only (no router training)': V_(mode='relgate'),
        'TRIAGE + 20 labelled target posts': V_(fewshot=20),
        'TRIAGE + 50 labelled target posts': V_(fewshot=50),
        'TRIAGE-logit (gate weights experts in logit space)': V_(mode='logit'),
        '- SML reliability feature': V_(feats=[f for f in F0 if f != 'rel']),
        '- disagreement signals (pattern + knowledge)': V_(pat='stack', feats=[f for f in F0 if f not in ('dis_pat', 'dis_know')]),
        '- OOD scores': V_(feats=[f for f in F0 if not f.startswith(('maha', 'knn'))]),
        '+ prior-shift correction (Saerens EM)': V_(prior=True),
        '- soft gate (hard routing)': V_(mode='hard'),
        'calibration on Fakeddit only (instead of pooled sources)': V_(calsrc='fd'),
        '- evidence (no-retrieval LLM)': V_(know='k0'),
        'Static stacking of the two experts': V_(mode='stack'),
        'Plain average of the two experts': V_(mode='avg'),
        'Pattern expert only (DA-gated, calibrated)': V_(mode='pat'),
        'Previous best system, raw (no recalibration)': V_(pat='stack', mode='patraw'),
        'Knowledge expert only (evidence LLM, calibrated)': V_(mode='know'),
        'Knowledge expert only (no evidence, calibrated)': V_(mode='know', know='k0'),
    }
    if not has_ev: say('- NOTE: no evidence-grounded LLM files yet -> "kev" equals "k0" (evidence rows are placeholders)')
    RESULTS = {}; SMLLINE = []
    import time; T0 = time.time()
    for strict in (False, True):
        P = {n: {d: [] for d in DOMS} for n in CFG}; G = {n: {d: [] for d in DOMS} for n in CFG}; GW = []; DSTD = {d: [] for d in DOMS}
        for s in SEEDS:
            pe, dis, gw, names = pattern_expert(s); GW.append(gw)
            for d in DOMS: DSTD[d].append(dis[d][:, 0])
            V = {d: sml_rel([pe['dagate'][d], KE[d], np.array([Q3.get(i, .5) for i in IDS[d]])]) for d in DOMS}
            if s == SEEDS[0] and not strict: SMLLINE.append('sml ' + ' '.join(f'{d} ' + ' '.join(f'{x:.2f}' for x in V[d]) for d in DOMS)); say('- SML reliability estimates v=2*balacc-1 [pattern, knowledge, Qwen-3B] (unlabelled): ' + ', '.join(f'{DN[d]} {np.round(V[d], 3).tolist()}' for d in DOMS))
            data = {d: dict(y=Y[d], v=V[d], stack=pe['stack'][d], dagate=pe['dagate'][d], k0=K0[d], kev=KE[d],
                            R=rfeats(d, pe['dagate'][d], KE[d], dis[d], ood, DK[d], V[d][0] - V[d][1])) for d in DOMS}
            for n, cfg in CFG.items():
                pr, gt = evaluate(cfg, data, s, strict)
                for d in DOMS: P[n][d].append(pr[d]); G[n][d].append(gt[d])
        RESULTS['strict' if strict else 'shift'] = (P, G, DSTD); print(f'[t] routing done {time.time() - T0:.0f}s', flush=True)
        tag = 'LODO-strict (target domain never seen by the router)' if strict else 'LODO-shift (held-out shifted domain never seen; Fakeddit via 5-fold cross-fitting)'
        say(f'\n## {tag}\n')
        for d in DOMS:
            maj = Y[d].mean(); say(f'\n### {DN[d]} (n={len(Y[d])}, fake share {maj:.3f}; majority acc {max(maj, 1 - maj):.3f})\n')
            say('| system | acc | P | R | F1 | macro-F1 | AUC | ECE | mean trust in pattern expert |'); say('|---|---|---|---|---|---|---|---|---|')
            for n in CFG:
                M = pd.DataFrame([met(Y[d], p) for p in P[n][d]]); g = np.mean([x.mean() for x in G[n][d]])
                say(f'| {n} | ' + ' | '.join(f'{M[k].mean():.3f}±{M[k].std():.3f}' for k in ('acc', 'P', 'R', 'F1', 'mF1', 'AUC', 'ECE')) + f' | {g:.2f} |'.replace('nan', '-'))
        say('\n### Domain-average (unweighted mean over the 3 domains, seed-mean)\n')
        say('| system | avg acc | avg macro-F1 | avg F1 | avg AUC | worst-domain AUC | pooled AUC |'); say('|---|---|---|---|---|---|---|')
        for n in CFG:
            A = {d: pd.DataFrame([met(Y[d], p) for p in P[n][d]]).mean() for d in DOMS}
            pooled = np.mean([roc_auc_score(np.concatenate([Y[d] for d in DOMS]), np.concatenate([P[n][d][i] for d in DOMS])) for i in range(len(SEEDS))])
            say(f'| {n} | ' + ' | '.join(f'{np.mean([A[d][k] for d in DOMS]):.3f}' for k in ('acc', 'mF1', 'F1', 'AUC')) + f' | {min(A[d]["AUC"] for d in DOMS):.3f} | {pooled:.3f} |')
        # bootstrap: TRIAGE vs each other system, seed-ensembled predictions
        say('\n### Paired bootstrap, TRIAGE (full) minus system (seed ensembles; 2000 resamples, AUC 500; one-sided p = share of resamples <= 0)\n')
        say('| domain | vs system | d acc (p) | d macro-F1 (p) | d F1 (p) | d AUC (p) |'); say('|---|---|---|---|---|---|')
        rng = np.random.default_rng(0)
        for d in DOMS:
            y = Y[d]; n_ = len(y)
            if d == 'me' and me_event:
                ev = np.array([me_event[i] for i in IDS[d]]); EVS = np.unique(ev); EI = {e: np.where(ev == e)[0] for e in EVS}
                BI = [np.concatenate([EI[e] for e in rng.choice(EVS, len(EVS))]) for _ in range(2000)]; bt = 'event-cluster'
            else: BI = list(rng.integers(0, n_, (2000, n_))); bt = 'post'
            a = np.mean(P['TRIAGE (full)'][d], 0)
            for n in CFG:
                if n == 'TRIAGE (full)': continue
                b = np.mean(P[n][d], 0); row = []
                for f, nb in ((f_acc, 2000), (f_mf1, 2000), (f_f1, 2000), (roc_auc_score, 500)):
                    dd = np.array([f(y[i], a[i]) - f(y[i], b[i]) for i in BI[:nb] if 0 < y[i].mean() < 1]); row.append(f'{dd.mean():+.3f} ({(dd <= 0).mean():.3f})')
                say(f'| {DN[d]} ({bt}) | {n} | ' + ' | '.join(row) + ' |')
        c = CFG['TRIAGE (full)'].get('_coef', [])
        if c: say('\nRouter coefficients (standardised; positive = trust the pattern expert more), mean over seeds x folds: ' + ', '.join(f'{k} {np.mean([x[k] for x in c]):+.2f}' for k in c[0]))
        for cfg in CFG.values(): cfg.pop('_coef', None)
    # compact plain-text summary (no markdown)
    S = []; codes = {n: f'S{i:02d}' for i, n in enumerate(CFG)}
    say('codes ' + ' | '.join(f'{c} {n}' for n, c in codes.items()))
    for k, (P, G, _) in RESULTS.items():
        for d in DOMS:
            S.append(f'{k} {d} n {len(Y[d])} maj {max(Y[d].mean(), 1 - Y[d].mean()):.3f}  [acc F1 mF1 AUC ECE trustPat]')
            for n, c in codes.items():
                M = pd.DataFrame([met(Y[d], p) for p in P[n][d]]).mean(); g = np.mean([x.mean() for x in G[n][d]])
                S.append(f' {c} {M.acc:.3f} {M.F1:.3f} {M.mF1:.3f} {M.AUC:.3f} {M.ECE:.3f} {g:.2f}'.replace('nan', 'NA'))
    # selective prediction: abstain on the most uncertain posts. u1 = low confidence of TRIAGE; u2 = pattern-model disagreement;
    # u3 = disagreement between the two experts. Accuracy / macro-F1 on the covered posts (seed-ensembled TRIAGE output).
    P, G, DSTD = RESULTS['shift']; say('\n## Selective prediction (LODO-shift, TRIAGE full, seed ensemble): accuracy | macro-F1 at coverage\n')
    say('| domain | abstention signal | 100% | 90% | 80% | 70% | 50% |'); say('|---|---|---|---|---|---|---|')
    for d in DOMS:
        p = np.mean(P['TRIAGE (full)'][d], 0); pp = np.mean(P['Pattern expert only (DA-gated, calibrated)'][d], 0); pk = np.mean(P['Knowledge expert only (evidence LLM, calibrated)'][d], 0)
        U = {'low confidence': -np.abs(p - .5), 'pattern-model disagreement': np.mean(DSTD[d], 0), 'expert-expert gap': np.abs(pp - pk)}
        for un, u in U.items():
            cells = []
            for cov in (1, .9, .8, .7, .5):
                keep = np.argsort(u)[:int(round(cov * len(u)))]; cells.append(f'{f_acc(Y[d][keep], p[keep]):.3f} / {f_mf1(Y[d][keep], p[keep]):.3f}')
            say(f'| {DN[d]} | {un} | ' + ' | '.join(cells) + ' |'); S.append(f'abst {d} {un.split()[0]} ' + ' '.join(c.replace(' / ', ' ') for c in cells))
    S += SMLLINE; S.append('evidence used ' + ' / '.join(f'{d} {KEu[d]}' for d in DOMS))
    txt_ = '\n'.join(S).replace('=', ' ').replace('%', 'pct').replace(':', ' ').replace('?', '').replace('&', '').replace(';', ' ')
    open(f'{RT}/triage_summary.txt', 'w').write(txt_)
    say('\nDA-gate mean weight per base model on Fakeddit test: ' + ', '.join(f'{t} {w:.2f}' for t, w in zip(names, np.mean(GW, 0).mean(0))))
    np.savez_compressed(f'{RT}/triage_preds.npz', **{f'{k}|{n}|{d}': np.array(RESULTS[k][0][n][d]) for k in RESULTS for n in RESULTS[k][0] for d in DOMS}, **{f'dstd|{d}': np.array(RESULTS['shift'][2][d]) for d in DOMS},
                        **{f'gate|{k}|{d}': np.array(RESULTS[k][1]['TRIAGE (full)'][d]) for k in RESULTS for d in DOMS})
    open(f'{RT}/triage_tables.md', 'w').write('\n'.join(OUT)); print('TRIAGE DONE', flush=True)
if __name__ == '__main__': main()
