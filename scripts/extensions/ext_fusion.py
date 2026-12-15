# Fusion-head experiments with consistency features, OCR text and VLM captions (Fakeddit 4k regime, 5 seeds).
# Same recipe as the week-2 'all'+MLP head (frozen CLIP B/32 v,t,inter + SigLIP v,t); every variant saves
# probs_val_/probs_/probs_snopes_/probs_me_ ext_<variant>_s<seed>.npy. usage: python ext_fusion.py [variant ...]
import os, sys, json, random, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from ext_common import DATA, FEAT, EXT, RESX as RES, frames
DEV = 'cuda' if __import__('torch').cuda.is_available() else 'cpu'; df, sn, me = frames(); SPL = json.load(open(f'{DATA}/splits.json')); EN = me.en.values == 1
lab = {**dict(zip(df.id, df.label)), **dict(zip(sn.id, sn.label)), **dict(zip(me.id, me.label))}
def L(p): return dict(np.load(p, allow_pickle=True))
F_ = {}
for k, pre in (('fd', ''), ('sn', 'snopes_'), ('me', 'me_')):
    for name, path in (('c32', f'{FEAT}/{pre}clip_b32.npz'), ('sig', f'{FEAT}/{pre}siglip_so400m.npz'), ('ext', f'{EXT}/ext_{k}.npz')):
        d = L(path); ids = [str(i) for i in d.pop('ids')]; d.pop('cons_names', None)
        for i, j in zip(ids, range(len(ids))): F_.setdefault(name, {}).setdefault('pos', {})[i] = (k, j)
        F_[name][k] = d
CN = list(L(f'{EXT}/ext_fd.npz')['cons_names']); OCRF = [CN.index(c) for c in ('has_ocr', 'ocr_logwords', 'ocr_conf', 'ocr_boxes', 'ocr_area')]
def get(name, key, ids):
    out = []
    for i in ids:
        k, j = F_[name]['pos'][str(i)]; out.append(F_[name][k][key][j])
    return np.array(out, dtype=np.float32)
def inter(ids): ve, te = get('c32', 've', ids), get('c32', 'te', ids); return np.concatenate([(ve * te).sum(1, keepdims=True), np.abs(ve - te), ve * te], 1)
BLK = {'v32': lambda i: get('c32', 'v', i), 't32': lambda i: get('c32', 't', i), 'inter': inter, 'vsig': lambda i: get('sig', 'v', i), 'tsig': lambda i: get('sig', 't', i),
       'cons': lambda i: get('ext', 'cons', i), 'cap32': lambda i: get('ext', 'cap_t32', i), 'capsig': lambda i: get('ext', 'cap_sig', i),
       'ocr32': lambda i: get('ext', 'ocr_t32', i), 'ocrsig': lambda i: get('ext', 'ocr_sig', i), 'ocrflags': lambda i: get('ext', 'cons', i)[:, OCRF]}
BASE = ['v32', 't32', 'inter', 'vsig', 'tsig']; CAP = ['cap32', 'capsig']; OCR = ['ocr32', 'ocrsig', 'ocrflags']
VAR = {'base': BASE, 'cons': BASE + ['cons'], 'cap': BASE + CAP, 'ocr': BASE + OCR, 'capocr': BASE + CAP + OCR, 'capcons': BASE + CAP + ['cons'],
       'ocrcons': BASE + OCR + ['cons'], 'full': BASE + CAP + ['ocr32', 'ocrsig', 'cons'], 'gated': BASE + CAP + ['ocr32', 'ocrsig', 'cons'],
       'xattn': BASE, 'bilinear': BASE, 'xattn_cons': BASE + ['cons'], 'bilinear_cons': BASE + ['cons'],
       'consonly': ['cons'], 'textonly': ['t32', 'tsig'], 'textcap': ['t32', 'tsig'] + CAP, 'textcapocr': ['t32', 'tsig'] + CAP + OCR, 'imgonly': ['v32', 'vsig']}
GATE_BR = {'visual': ['v32', 'vsig', 'cap32', 'capsig'], 'textual': ['t32', 'tsig', 'ocr32', 'ocrsig'], 'cross': ['inter', 'cons']}
def build(blocks, ids):
    parts = [BLK[b](ids) for b in blocks]; sl, o = {}, 0
    for b, p in zip(blocks, parts): sl[b] = (o, o + p.shape[1]); o += p.shape[1]
    return np.concatenate(parts, 1), sl, np.array([lab[str(i)] for i in ids])
class MLP(nn.Module):
    def __init__(s, d): super().__init__(); s.n = nn.Sequential(nn.Linear(d, 512), nn.GELU(), nn.Dropout(0.3), nn.Linear(512, 1))
    def forward(s, x): return s.n(x).squeeze(-1)
class Gated(nn.Module):
    """Inconsistency-aware gated fusion: three branch encoders (visual+caption, textual+OCR, cross-modal+consistency);
    softmax gate over branches computed from the consistency features alone."""
    def __init__(s, sl):
        super().__init__(); s.ix = {b: torch.tensor(np.concatenate([np.arange(*sl[k]) for k in ks])) for b, ks in GATE_BR.items()}
        s.cix = torch.arange(*sl['cons']); s.enc = nn.ModuleDict({b: nn.Sequential(nn.Linear(len(i), 256), nn.GELU(), nn.Dropout(0.3)) for b, i in s.ix.items()})
        s.gate = nn.Sequential(nn.Linear(len(s.cix), 64), nn.GELU(), nn.Linear(64, len(s.ix))); s.out = nn.Linear(256, 1); s.last_g = None
    def forward(s, x):
        g = torch.softmax(s.gate(x[:, s.cix.to(x.device)]), -1); s.last_g = g
        h = torch.stack([s.enc[b](x[:, i.to(x.device)]) for b, i in s.ix.items()], 1)
        return s.out((g.unsqueeze(-1) * h).sum(1)).squeeze(-1)
class XAttn(nn.Module):
    """Cross-attention fusion on pooled encoder features: each backbone embedding (CLIP B/32, SigLIP) becomes one token per modality;
    text tokens attend to image tokens and image tokens attend to text tokens (4-head MHA, residual + LayerNorm), then pooled.
    The CLIP interaction block (and consistency feats if present) are added to the classifier input."""
    def __init__(s, sl, d=256):
        super().__init__(); s.sl = sl; s.img = [b for b in ('v32', 'vsig') if b in sl]; s.txt = [b for b in ('t32', 'tsig') if b in sl]
        s.proj = nn.ModuleDict({b: nn.Sequential(nn.Linear(sl[b][1] - sl[b][0], d), nn.LayerNorm(d)) for b in s.img + s.txt})
        s.typ = nn.Parameter(torch.zeros(2, d)); s.t2i = nn.MultiheadAttention(d, 4, dropout=0.1, batch_first=True); s.i2t = nn.MultiheadAttention(d, 4, dropout=0.1, batch_first=True)
        s.ln1, s.ln2 = nn.LayerNorm(d), nn.LayerNorm(d); s.extra = [b for b in sl if b not in s.img + s.txt]
        de = sum(sl[b][1] - sl[b][0] for b in s.extra); s.ex = nn.Sequential(nn.Linear(de, d), nn.GELU()) if de else None
        s.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(4 * d + (d if de else 0), 256), nn.GELU(), nn.Dropout(0.3), nn.Linear(256, 1)); s.last_att = None
    def forward(s, x):
        I = torch.stack([s.proj[b](x[:, slice(*s.sl[b])]) for b in s.img], 1) + s.typ[0]; T = torch.stack([s.proj[b](x[:, slice(*s.sl[b])]) for b in s.txt], 1) + s.typ[1]
        t2, a = s.t2i(T, I, I); i2, _ = s.i2t(I, T, T); s.last_att = a; T2, I2 = s.ln1(T + t2).mean(1), s.ln2(I + i2).mean(1)
        h = [T2, I2, T2 * I2, (T2 - I2).abs()]
        if s.ex is not None: h.append(s.ex(torch.cat([x[:, slice(*s.sl[b])] for b in s.extra], 1)))
        return s.head(torch.cat(h, 1)).squeeze(-1)
class Bilinear(nn.Module):
    """Low-rank bilinear pooling (MFB, Yu et al. 2017): image = [CLIP v, SigLIP v], text = [CLIP t, SigLIP t];
    z = sum-pool_k(U x * V y), power + L2 normalisation; extra blocks (interaction, consistency) via a linear branch."""
    def __init__(s, sl, o=256, k=5):
        super().__init__(); s.sl, s.o, s.k = sl, o, k; s.img = [b for b in ('v32', 'vsig') if b in sl]; s.txt = [b for b in ('t32', 'tsig') if b in sl]
        di = sum(sl[b][1] - sl[b][0] for b in s.img); dt = sum(sl[b][1] - sl[b][0] for b in s.txt)
        s.U, s.V, s.dp = nn.Linear(di, o * k), nn.Linear(dt, o * k), nn.Dropout(0.1); s.extra = [b for b in sl if b not in s.img + s.txt]
        de = sum(sl[b][1] - sl[b][0] for b in s.extra); s.ex = nn.Sequential(nn.Linear(de, 128), nn.GELU()) if de else None
        s.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(o + (128 if de else 0), 256), nn.GELU(), nn.Dropout(0.3), nn.Linear(256, 1))
    def forward(s, x):
        cat = lambda bs: torch.cat([x[:, slice(*s.sl[b])] for b in bs], 1)
        z = s.dp(s.U(cat(s.img)) * s.V(cat(s.txt))).view(-1, s.o, s.k).sum(-1); z = torch.sign(z) * torch.sqrt(z.abs() + 1e-8); z = F.normalize(z, dim=1)
        h = [z] + ([s.ex(cat(s.extra))] if s.ex is not None else []); return s.head(torch.cat(h, 1)).squeeze(-1)
def set_seed(s): random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
def metrics(y, p):
    y = np.asarray(y); yp = (np.asarray(p) >= .5).astype(int)
    return dict(acc=accuracy_score(y, yp), precision=precision_score(y, yp, zero_division=0), recall=recall_score(y, yp, zero_division=0),
                f1=f1_score(y, yp, zero_division=0), macro_f1=f1_score(y, yp, average='macro', zero_division=0), auc=roc_auc_score(y, p))
def train(model, Xtr, ytr, Xva, yva, seed, lr=2e-4, bs=32, epochs=50, patience=5):
    set_seed(seed); model = model.to(DEV); opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    Xtr, ytr, Xva = [torch.tensor(a, dtype=torch.float32, device=DEV) for a in (Xtr, ytr, Xva)]; best, state, bad = -1, None, 0
    for ep in range(epochs):
        model.train(); perm = torch.randperm(len(Xtr), generator=torch.Generator().manual_seed(seed * 100 + ep))
        for i in range(0, len(Xtr), bs):
            b = perm[i:i+bs]; loss = F.binary_cross_entropy_with_logits(model(Xtr[b]), ytr[b]); opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad(): pv = torch.sigmoid(model(Xva)).cpu().numpy()
        f = metrics(yva, pv)['macro_f1']
        if f > best: best, state, bad = f, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience: break
    model.load_state_dict(state); model.eval(); return model
def pred(m, X):
    with torch.no_grad(): return torch.sigmoid(m(torch.tensor(X, dtype=torch.float32, device=DEV))).cpu().numpy()
TE, SN, ME = [str(i) for i in SPL['test']], sn.id.tolist(), me.id.tolist()
summary = {}
for v in (sys.argv[1:] or list(VAR)):
    R, G = [], []
    for s in range(5):
        tag = f'ext_{v}_s{s}'
        Xtr, sl, ytr = build(VAR[v], SPL[f'train_{s}']); Xva, _, yva = build(VAR[v], SPL[f'val_{s}']); mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        nz = lambda X: (X - mu) / sd
        net = Gated(sl) if v == 'gated' else XAttn(sl) if v.startswith('xattn') else Bilinear(sl) if v.startswith('bilinear') else MLP(Xtr.shape[1])
        m = train(net, nz(Xtr), ytr, nz(Xva), yva, s, lr=1e-4 if v.startswith(('xattn', 'bilinear')) else 2e-4)
        Xte, _, yte = build(VAR[v], TE); Xsn, _, ysn = build(VAR[v], SN); Xme, _, yme = build(VAR[v], ME)
        P = {'probs_val_': pred(m, nz(Xva)), 'probs_': pred(m, nz(Xte)), 'probs_snopes_': pred(m, nz(Xsn)), 'probs_me_': pred(m, nz(Xme))}
        for pre, p in P.items(): np.save(f'{RES}/{pre}{tag}.npy', p)
        r = metrics(yte, P['probs_']); r.update({'sn_auc': roc_auc_score(ysn, P['probs_snopes_']), 'sn_acc': ((P['probs_snopes_'] >= .5) == ysn).mean(),
                                                 'me_auc': roc_auc_score(yme[EN], P['probs_me_'][EN]), 'me_acc': ((P['probs_me_'][EN] >= .5) == yme[EN]).mean()}); R.append(r)
        if v == 'gated':
            for nm, X, y in (('fd', Xte, yte), ('sn', Xsn, ysn), ('me', Xme[EN], yme[EN])):
                pred(m, nz(X)); g = m.last_g.cpu().numpy()
                G.append({'seed': s, 'set': nm, **{f'g_{b}': g[:, j].mean() for j, b in enumerate(GATE_BR)}, **{f'g_{b}_fake': g[y == 1, j].mean() for j, b in enumerate(GATE_BR)},
                          **{f'g_{b}_real': g[y == 0, j].mean() for j, b in enumerate(GATE_BR)}})
                if nm == 'fd' and s == 0: np.save(f'{RES}/ext_gated_gates_fd_s0.npy', g)
    A = pd.DataFrame(R); summary[v] = {k: (round(A[k].mean(), 4), round(A[k].std(), 4)) for k in A}
    print('EXT', v, {k: x[0] for k, x in summary[v].items()}, flush=True)
    if G: pd.DataFrame(G).to_csv(f'{RES}/ext_gates.csv', index=False); print(pd.DataFrame(G).groupby('set').mean().round(3).to_string(), flush=True)
json.dump(summary, open(f'{RES}/ext_fusion_summary_{"_".join(sys.argv[1:]) or "all"}.json', 'w'), indent=1); print('EXT FUSION DONE', flush=True)
