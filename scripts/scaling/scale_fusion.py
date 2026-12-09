# Scaling curve, cheap component: frozen CLIP B/32 + SigLIP-so400m features for the extra posts, then the 'all'+MLP head
# (week 2 recipe) trained on each nested size, 5 seeds; scores val / Fakeddit test / Snopes / MediaEval.
import os, json, random, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image, ImageFile
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from transformers import CLIPModel, CLIPProcessor, AutoModel, AutoProcessor
ImageFile.LOAD_TRUNCATED_IMAGES = True
W = os.environ.get('FND_WORK', 'work'); DATA, FEAT, RES = f'{W}/data', f'{W}/features', f'{W}/results'; DEVICE = 'cuda'
df = pd.read_csv(f'{DATA}/fakeddit_clean.csv'); new = pd.read_csv(f'{DATA}/fd20k.csv')
sn = pd.read_csv(f'{DATA}/snopes_clean.csv'); me = pd.read_csv(f'{DATA}/mediaeval_clean.csv')
for x in (df, new, sn, me): x['id'] = x.id.astype(str); x['text'] = x.text.fillna('').astype(str)
SPL, SC = json.load(open(f'{DATA}/splits.json')), json.load(open(f'{DATA}/scale_splits.json'))
label_of = {**dict(zip(df.id, df.label)), **dict(zip(new.id, new.label)), **dict(zip(sn.id, sn.label)), **dict(zip(me.id, me.label))}
def set_seed(s): random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
def metrics(y, p, thr=0.5):
    y = np.asarray(y); yp = (np.asarray(p) >= thr).astype(int)
    return dict(acc=accuracy_score(y, yp), precision=precision_score(y, yp, zero_division=0), recall=recall_score(y, yp, zero_division=0),
                f1=f1_score(y, yp, zero_division=0), macro_f1=f1_score(y, yp, average='macro', zero_division=0), auc=roc_auc_score(y, p))
def load_npz(p): return dict(np.load(p, allow_pickle=True))
def img(p):
    try: return Image.open(p).convert('RGB')
    except Exception: return Image.new('RGB', (224, 224))
@torch.no_grad()
def extract_clip(mid, frame, tag, bs=64):
    out = f'{FEAT}/{tag}.npz'
    if os.path.exists(out): return load_npz(out)
    model = CLIPModel.from_pretrained(mid, torch_dtype=torch.float16).to(DEVICE).eval(); proc = CLIPProcessor.from_pretrained(mid)
    V, T, VE, TE = [], [], [], []
    for i in range(0, len(frame), bs):
        c = frame.iloc[i:i+bs]; imgs = [img(p) for p in c.image_path]
        enc = proc(text=c.text.tolist(), images=imgs, return_tensors='pt', padding=True, truncation=True, max_length=77).to(DEVICE)
        v = model.vision_model(pixel_values=enc['pixel_values'].half()).pooler_output
        t = model.text_model(input_ids=enc['input_ids'], attention_mask=enc['attention_mask']).pooler_output
        ve = F.normalize(model.visual_projection(v), dim=-1); te = F.normalize(model.text_projection(t), dim=-1)
        for L, x in ((V, v), (T, t), (VE, ve), (TE, te)): L.append(x.float().cpu())
        if i % 3200 == 0: print(tag, i, flush=True)
    d = dict(ids=frame.id.values, v=torch.cat(V).numpy(), t=torch.cat(T).numpy(), ve=torch.cat(VE).numpy(), te=torch.cat(TE).numpy())
    np.savez(out, **d); del model; torch.cuda.empty_cache(); return d
@torch.no_grad()
def extract_siglip(mid, frame, tag, bs=32):
    out = f'{FEAT}/{tag}.npz'
    if os.path.exists(out): return load_npz(out)
    model = AutoModel.from_pretrained(mid, torch_dtype=torch.float16).to(DEVICE).eval(); proc = AutoProcessor.from_pretrained(mid)
    V, T = [], []
    for i in range(0, len(frame), bs):
        c = frame.iloc[i:i+bs]; imgs = [img(p) for p in c.image_path]
        enc = proc(text=c.text.tolist(), images=imgs, return_tensors='pt', padding='max_length', truncation=True, max_length=64).to(DEVICE)
        V.append(model.vision_model(pixel_values=enc['pixel_values'].half()).pooler_output.float().cpu())
        T.append(model.text_model(input_ids=enc['input_ids']).pooler_output.float().cpu())
        if i % 3200 == 0: print(tag, i, flush=True)
    v, t = torch.cat(V), torch.cat(T)
    d = dict(ids=frame.id.values, v=v.numpy(), t=t.numpy(), ve=F.normalize(v, dim=-1).numpy(), te=F.normalize(t, dim=-1).numpy())
    np.savez(out, **d); del model; torch.cuda.empty_cache(); return d
B32, SIG = 'openai/clip-vit-base-patch32', 'google/siglip-so400m-patch14-384'
ALL = {}
for k, fn, mid in (('clip_b32', extract_clip, B32), ('siglip_so400m', extract_siglip, SIG)):
    parts = [fn(mid, df, k), fn(mid, new, f'fd20k_{k}'), fn(mid, sn, f'snopes_{k}'), fn(mid, me, f'me_{k}')]
    ALL[k] = {f: np.concatenate([np.asarray(p[f]).astype(str) if f == 'ids' else p[f] for p in parts]) for f in ('ids', 'v', 't', 've', 'te')}
print('features', {k: v['v'].shape for k, v in ALL.items()}, flush=True)
POS = {k: {i: j for j, i in enumerate(v['ids'])} for k, v in ALL.items()}
def block(k, ids, keys):
    f = ALL[k]; idx = np.array([POS[k][str(i)] for i in ids]); out = []
    for key in keys:
        if key == 'inter':
            ve, te = f['ve'][idx], f['te'][idx]; out += [(ve * te).sum(1, keepdims=True), np.abs(ve - te), ve * te]
        else: out.append(f[key][idx])
    return np.concatenate(out, 1)
SET = [('clip_b32', ['v', 't', 'inter']), ('siglip_so400m', ['v', 't'])]
def build(ids): return np.concatenate([block(k, ids, ks) for k, ks in SET], 1).astype(np.float32), np.array([label_of[str(i)] for i in ids])
def train_head(Xtr, ytr, Xva, yva, seed, lr=2e-4, bs=32, epochs=50, patience=5):
    set_seed(seed); d = Xtr.shape[1]
    head = nn.Sequential(nn.Linear(d, 512), nn.GELU(), nn.Dropout(0.3), nn.Linear(512, 1)).to(DEVICE)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0.01)
    Xtr, ytr, Xva = [torch.tensor(a, dtype=torch.float32, device=DEVICE) for a in (Xtr, ytr, Xva)]
    best, state, bad = -1, None, 0
    for ep in range(epochs):
        head.train(); perm = torch.randperm(len(Xtr), generator=torch.Generator().manual_seed(seed * 100 + ep))
        for i in range(0, len(Xtr), bs):
            b = perm[i:i+bs]; loss = F.binary_cross_entropy_with_logits(head(Xtr[b]).squeeze(-1), ytr[b]); opt.zero_grad(); loss.backward(); opt.step()
        head.eval()
        with torch.no_grad(): pv = torch.sigmoid(head(Xva).squeeze(-1)).cpu().numpy()
        f = metrics(yva, pv)['macro_f1']
        if f > best: best, state, bad = f, {k: v.clone() for k, v in head.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience: break
    head.load_state_dict(state); head.eval(); return head
def ph(h, X):
    with torch.no_grad(): return torch.sigmoid(h(torch.tensor(X, dtype=torch.float32, device=DEVICE)).squeeze(-1)).cpu().numpy()
Xte, yte = build(SPL['test']); Xsn, ysn = build(sn.id.tolist()); Xme, yme = build(me.id.tolist()); en = me.en.values == 1
sizes = sorted({int(k.split('_')[1]) for k in SC})
for n in sizes:
    R = []
    for s in range(5):
        tag = f'sc{n}_fusion_all_mlp_s{s}'
        Xtr, ytr = build(SC[f'train_{n}_{s}']); Xva, yva = build(SPL[f'val_{s}']); mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        h = train_head((Xtr - mu) / sd, ytr, (Xva - mu) / sd, yva, s)
        P = {'probs_val_': ph(h, (Xva - mu) / sd), 'probs_': ph(h, (Xte - mu) / sd), 'probs_snopes_': ph(h, (Xsn - mu) / sd), 'probs_me_': ph(h, (Xme - mu) / sd)}
        for pre, p in P.items(): np.save(f'{RES}/{pre}{tag}.npy', p)
        R.append({**metrics(yte, P['probs_']), 'sn_auc': roc_auc_score(ysn, P['probs_snopes_']), 'me_auc': roc_auc_score(yme[en], P['probs_me_'][en])})
    print('SCALE fusion_all_mlp n=%d' % n, pd.DataFrame(R).mean().round(4).to_dict(), flush=True)
print('FUSION DONE', flush=True)
