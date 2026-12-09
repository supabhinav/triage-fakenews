# Frozen-feature heads (same code as K4/K5): CLIP B/32 + SigLIP features for MediaEval, then retrain
# 'concat' (CLIP B/32 v,t = paper baseline) and 'all' heads per seed and score val / test / Snopes / MediaEval.
import os, json, random, glob
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image, ImageFile
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from transformers import CLIPModel, CLIPProcessor, AutoModel, AutoProcessor
ImageFile.LOAD_TRUNCATED_IMAGES = True
W = os.environ.get('FND_WORK', 'work'); DATA, FEAT, RES = f'{W}/data', f'{W}/features', f'{W}/results'; DEVICE = 'cuda'
SEEDS = [0, 1, 2, 3, 4]
df = pd.read_csv(f'{DATA}/fakeddit_clean.csv'); df['id'] = df.id.astype(str)
sn = pd.read_csv(f'{DATA}/snopes_clean.csv'); sn['id'] = sn.id.astype(str)
me = pd.read_csv(f'{DATA}/mediaeval_clean.csv'); me['id'] = me.id.astype(str)
SPL = json.load(open(f'{DATA}/splits.json'))
label_of = {**dict(zip(df.id, df.label)), **dict(zip(sn.id, sn.label)), **dict(zip(me.id, me.label))}
def set_seed(s): random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
def metrics(y, p, thr=0.5):
    y = np.asarray(y); yp = (np.asarray(p) >= thr).astype(int)
    return dict(acc=accuracy_score(y, yp), precision=precision_score(y, yp, zero_division=0), recall=recall_score(y, yp, zero_division=0),
                f1=f1_score(y, yp, zero_division=0), macro_f1=f1_score(y, yp, average='macro', zero_division=0), auc=roc_auc_score(y, p))
def load_npz(p): return dict(np.load(p, allow_pickle=True))
@torch.no_grad()
def extract_clip(mid, frame, tag, bs=64):
    out = f'{FEAT}/{tag}.npz'
    if os.path.exists(out): return load_npz(out)
    model = CLIPModel.from_pretrained(mid, torch_dtype=torch.float16).to(DEVICE).eval(); proc = CLIPProcessor.from_pretrained(mid)
    V, T, VE, TE = [], [], [], []
    for i in range(0, len(frame), bs):
        c = frame.iloc[i:i+bs]; imgs = [Image.open(p).convert('RGB') for p in c.image_path]
        enc = proc(text=c.text.tolist(), images=imgs, return_tensors='pt', padding=True, truncation=True, max_length=77).to(DEVICE)
        v = model.vision_model(pixel_values=enc['pixel_values'].half()).pooler_output
        t = model.text_model(input_ids=enc['input_ids'], attention_mask=enc['attention_mask']).pooler_output
        ve = F.normalize(model.visual_projection(v), dim=-1); te = F.normalize(model.text_projection(t), dim=-1)
        for L, x in ((V, v), (T, t), (VE, ve), (TE, te)): L.append(x.float().cpu())
    d = dict(ids=frame.id.astype(str).values, v=torch.cat(V).numpy(), t=torch.cat(T).numpy(), ve=torch.cat(VE).numpy(), te=torch.cat(TE).numpy())
    np.savez(out, **d); del model; torch.cuda.empty_cache(); return d
@torch.no_grad()
def extract_siglip(mid, frame, tag, bs=32):
    out = f'{FEAT}/{tag}.npz'
    if os.path.exists(out): return load_npz(out)
    model = AutoModel.from_pretrained(mid, torch_dtype=torch.float16).to(DEVICE).eval(); proc = AutoProcessor.from_pretrained(mid)
    V, T = [], []
    for i in range(0, len(frame), bs):
        c = frame.iloc[i:i+bs]; imgs = [Image.open(p).convert('RGB') for p in c.image_path]
        enc = proc(text=c.text.tolist(), images=imgs, return_tensors='pt', padding='max_length', truncation=True, max_length=64).to(DEVICE)
        V.append(model.vision_model(pixel_values=enc['pixel_values'].half()).pooler_output.float().cpu())
        T.append(model.text_model(input_ids=enc['input_ids']).pooler_output.float().cpu())
    v, t = torch.cat(V), torch.cat(T)
    d = dict(ids=frame.id.astype(str).values, v=v.numpy(), t=t.numpy(), ve=F.normalize(v, dim=-1).numpy(), te=F.normalize(t, dim=-1).numpy())
    np.savez(out, **d); del model; torch.cuda.empty_cache(); return d
FE = {'clip_b32': extract_clip('openai/clip-vit-base-patch32', df, 'clip_b32'), 'siglip_so400m': extract_siglip('google/siglip-so400m-patch14-384', df, 'siglip_so400m')}
SNF = {'clip_b32': extract_clip('openai/clip-vit-base-patch32', sn, 'snopes_clip_b32'), 'siglip_so400m': extract_siglip('google/siglip-so400m-patch14-384', sn, 'snopes_siglip_so400m')}
MEF = {'clip_b32': extract_clip('openai/clip-vit-base-patch32', me, 'me_clip_b32'), 'siglip_so400m': extract_siglip('google/siglip-so400m-patch14-384', me, 'me_siglip_so400m')}
ALL = {k: {'ids': np.concatenate([X[k]['ids'] for X in (FE, SNF, MEF)]), **{f: np.concatenate([X[k][f] for X in (FE, SNF, MEF)]) for f in ('v', 't', 've', 'te')}} for k in FE}
print('features', {k: v['v'].shape for k, v in ALL.items()}, flush=True)
def block(feat, ids, keys):
    pos = {k: i for i, k in enumerate(feat['ids'])}; idx = np.array([pos[str(i)] for i in ids]); out = []
    for k in keys:
        if k == 'inter':
            ve, te = feat['ve'][idx], feat['te'][idx]; out += [(ve * te).sum(1, keepdims=True), np.abs(ve - te), ve * te]
        else: out.append(feat[k][idx])
    return np.concatenate(out, 1)
SETS = {'concat': [('clip_b32', ['v', 't'])], 'all': [('clip_b32', ['v', 't', 'inter']), ('siglip_so400m', ['v', 't'])]}
def build(name, ids): return np.concatenate([block(ALL[t], ids, k) for t, k in SETS[name]], 1).astype(np.float32), np.array([label_of[str(i)] for i in ids])
def train_head(Xtr, ytr, Xva, yva, head_type, seed, lr=2e-4, bs=32, epochs=50, patience=5):
    set_seed(seed); d = Xtr.shape[1]
    head = (nn.Linear(d, 1) if head_type == 'linear' else nn.Sequential(nn.Linear(d, 512), nn.GELU(), nn.Dropout(0.3), nn.Linear(512, 1))).to(DEVICE)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0.01)
    Xtr, ytr, Xva = [torch.tensor(a, dtype=torch.float32, device=DEVICE) for a in (Xtr, ytr, Xva)]
    best, state, bad = -1, None, 0
    for ep in range(epochs):
        head.train(); perm = torch.randperm(len(Xtr), generator=torch.Generator().manual_seed(seed * 100 + ep))
        for i in range(0, len(Xtr), bs):
            b = perm[i:i+bs]; loss = F.binary_cross_entropy_with_logits(head(Xtr[b]).squeeze(-1), ytr[b])
            opt.zero_grad(); loss.backward(); opt.step()
        head.eval()
        with torch.no_grad(): pv = torch.sigmoid(head(Xva).squeeze(-1)).cpu().numpy()
        f = metrics(yva, pv)['macro_f1']
        if f > best: best, state, bad = f, {k: v.clone() for k, v in head.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience: break
    head.load_state_dict(state); head.eval(); return head
def ph(head, X):
    with torch.no_grad(): return torch.sigmoid(head(torch.tensor(X, dtype=torch.float32, device=DEVICE)).squeeze(-1)).cpu().numpy()
en = me.en.values == 1
for name, ht in [('concat', 'mlp'), ('concat', 'linear'), ('all', 'mlp')]:
    tag = f'fusionme_{name}_{ht}'; Xte, yte = build(name, SPL['test']); Xsn, ysn = build(name, sn.id.tolist()); Xme, yme = build(name, me.id.tolist()); R = []
    for s in SEEDS:
        Xtr, ytr = build(name, SPL[f'train_{s}']); Xva, yva = build(name, SPL[f'val_{s}']); mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        h = train_head((Xtr - mu) / sd, ytr, (Xva - mu) / sd, yva, ht, s)
        P = {'probs_val_': ph(h, (Xva - mu) / sd), 'probs_': ph(h, (Xte - mu) / sd), 'probs_snopes_': ph(h, (Xsn - mu) / sd), 'probs_me_': ph(h, (Xme - mu) / sd)}
        for pre, p in P.items(): np.save(f'{RES}/{pre}{tag}_s{s}.npy', p)
        R.append({'fk_acc': metrics(yte, P['probs_'])['acc'], 'fk_auc': metrics(yte, P['probs_'])['auc'], 'sn_auc': metrics(ysn, P['probs_snopes_'])['auc'],
                  **{f'me_{k}': v for k, v in metrics(yme[en], P['probs_me_'][en]).items()}})
    print(tag, pd.DataFrame(R).mean().round(4).to_dict(), flush=True)
