# Robustness of Fakeddit-trained models (4k regime, saved checkpoints) on the 4,210-post test set.
# Conditions: clean | image: gaussian noise, JPEG q15, blur, mismatched image (swap), blank image (text-only)
#             | text: typos, 30% word drop, blank text (image-only).
# Models: CLIP B/32 LoRA (paper method, 5 seeds), CLIP-L LoRA (2 seeds), SigLIP LoRA (1 seed), frozen CLIP+SigLIP all+MLP (5 seeds).
# Writes results/rob_<cond>_<tag>_s<seed>.npy ; analysis in rob_analysis.py (CPU).
import os, sys, io, json, random, time
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image, ImageFile, ImageFilter
from transformers import AutoModel, AutoProcessor, CLIPModel, CLIPProcessor
from peft import LoraConfig, get_peft_model
ImageFile.LOAD_TRUNCATED_IMAGES = True
W = os.environ.get('FND_WORK', 'work'); DATA, RES, CK, FEAT = f'{W}/data', f'{W}/results', f'{W}/ckpt', f'{W}/features'
df = pd.read_csv(f'{DATA}/fakeddit_clean.csv'); df['id'] = df.id.astype(str); df['text'] = df.text.fillna('').astype(str)
SPL = json.load(open(f'{DATA}/splits.json')); TE = [str(i) for i in SPL['test']]
row = df.set_index('id').loc[TE]; TXT = row.text.tolist(); Y = row.label.values
assert all(os.path.exists(p) for p in row.image_path[:50]), 'run scripts/data/prepare_data.py first (see scripts/data/prepare_data.py)'
def load_small(p):
    try: im = Image.open(p).convert('RGB')
    except Exception: im = Image.new('RGB', (384, 384))
    s = 384 / min(im.size)
    return im.resize((max(1, round(im.size[0] * s)), max(1, round(im.size[1] * s))), Image.BICUBIC) if s < 1 else im
t0 = time.time(); IMGS = [load_small(p) for p in row.image_path]; print('cached test images', len(IMGS), f'{time.time()-t0:.0f}s', flush=True)
N = len(TE); rng = np.random.default_rng(0)
perm = rng.permutation(N)
while (perm == np.arange(N)).any():
    bad = perm == np.arange(N); perm[bad] = rng.permutation(np.where(bad)[0]) if bad.sum() > 1 else (perm[bad] + 1) % N
GRAY = Image.new('RGB', (384, 384), (128, 128, 128))
def jpeg(im, q=15): b = io.BytesIO(); im.save(b, 'JPEG', quality=q); return Image.open(io.BytesIO(b.getvalue())).convert('RGB')
def noise(im, i, sd=0.1):
    a = np.asarray(im).astype(np.float32) / 255 + np.random.default_rng(i).normal(0, sd, (im.size[1], im.size[0], 3))
    return Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))
def typo(t, i, rate=0.2):
    r = random.Random(i); w = t.split()
    for k, x in enumerate(w):
        if len(x) > 3 and r.random() < rate:
            j = r.randrange(1, len(x) - 2); w[k] = x[:j] + x[j + 1] + x[j] + x[j + 2:]
    return ' '.join(w)
def drop(t, i, rate=0.3):
    r = random.Random(i); w = t.split(); k = [x for x in w if r.random() >= rate]; return ' '.join(k or w[:1])
COND = {'clean': lambda i: (IMGS[i], TXT[i]), 'img_noise': lambda i: (noise(IMGS[i], i), TXT[i]), 'img_jpeg': lambda i: (jpeg(IMGS[i]), TXT[i]),
        'img_blur': lambda i: (IMGS[i].filter(ImageFilter.GaussianBlur(3)), TXT[i]), 'img_swap': lambda i: (IMGS[perm[i]], TXT[i]),
        'img_blank': lambda i: (GRAY, TXT[i]), 'txt_typo': lambda i: (IMGS[i], typo(TXT[i], i)), 'txt_drop': lambda i: (IMGS[i], drop(TXT[i], i)),
        'txt_blank': lambda i: (IMGS[i], '')}
ONLY = sys.argv[1:] or list(COND)
CACHE = {}
def inputs(c):
    if c not in CACHE: CACHE.clear(); CACHE[c] = [COND[c](i) for i in range(N)]
    return CACHE[c]
# ---------- LoRA models (same definition as lora_me.py) ----------
CFG = {'b32': dict(mid='openai/clip-vit-base-patch32', r=16, fp16=False), 'siglip': dict(mid='google/siglip-so400m-patch14-384', r=16, fp16=True),
       'clipL': dict(mid='openai/clip-vit-large-patch14-336', r=16, fp16=True)}
class M(nn.Module):
    def __init__(self, arch):
        super().__init__(); self.arch = arch; c = CFG[arch]
        base = AutoModel.from_pretrained(c['mid'], torch_dtype=torch.float16 if c['fp16'] else torch.float32)
        self.m = get_peft_model(base, LoraConfig(r=c['r'], lora_alpha=2 * c['r'], lora_dropout=0.1, target_modules=['q_proj', 'v_proj'], bias='none'))
        cf = base.config
        if arch == 'b32': self.head = nn.Linear(cf.vision_config.hidden_size + cf.text_config.hidden_size, 1)
        else:
            d = cf.projection_dim if arch == 'clipL' else cf.vision_config.hidden_size
            self.head = nn.Sequential(nn.Linear(3 * d, 512), nn.GELU(), nn.Dropout(0.2), nn.Linear(512, 1))
    def forward(self, ids, px):
        b = self.m.base_model.model
        if self.arch == 'siglip':
            v = b.vision_model(pixel_values=px).pooler_output.float(); t = b.text_model(input_ids=ids[0]).pooler_output.float()
        else:
            v = b.vision_model(pixel_values=px.to(b.dtype)).pooler_output; t = b.text_model(input_ids=ids[0], attention_mask=ids[1]).pooler_output
            if self.arch == 'b32': return self.head(torch.cat([v.float(), t.float()], 1)).squeeze(-1)
            v, t = b.visual_projection(v).float(), b.text_projection(t).float()
        v, t = F.normalize(v, dim=-1), F.normalize(t, dim=-1)
        return self.head(torch.cat([v, t, v * t], 1)).squeeze(-1)
def load_lora(arch, ck):
    m = M(arch); sd = torch.load(ck, map_location='cpu'); miss = m.load_state_dict({k: v.float() for k, v in sd.items()}, strict=False)
    assert not miss.unexpected_keys, miss.unexpected_keys[:3]
    m = m.cuda().eval()
    if CFG[arch]['fp16']:
        for n, p in m.named_parameters():
            if 'lora_' in n: p.data = p.data.half()
    return m
@torch.no_grad()
def run_lora(m, arch, proc, data, bs=32):
    P = []
    for k in range(0, N, bs):
        im, tx = zip(*data[k:k + bs])
        if arch == 'siglip':
            e = proc(text=list(tx), images=list(im), padding='max_length', max_length=64, truncation=True, return_tensors='pt'); ids = (e['input_ids'].cuda(), None)
        else:
            e = proc(text=list(tx), images=list(im), padding=True, max_length=77, truncation=True, return_tensors='pt'); ids = (e['input_ids'].cuda(), e['attention_mask'].cuda())
        with torch.autocast('cuda', dtype=torch.float16): P.append(torch.sigmoid(m(ids, e['pixel_values'].cuda()).float()).cpu())
    return torch.cat(P).numpy()
# ---------- frozen all+MLP fusion: heads retrained on clean train features (same recipe), test features re-extracted per condition ----------
def load_npz(p): return dict(np.load(p, allow_pickle=True))
FT = {k: load_npz(f'{FEAT}/{k}.npz') for k in ('clip_b32', 'siglip_so400m')}
label_of = dict(zip(df.id, df.label))
def block(f, ids):
    pos = {str(k): i for i, k in enumerate(f['ids'])}; idx = np.array([pos[str(i)] for i in ids]); return f, idx
def feats_from(fc, fs, idx_c, idx_s):
    ve, te = fc['ve'][idx_c], fc['te'][idx_c]
    return np.concatenate([fc['v'][idx_c], fc['t'][idx_c], (ve * te).sum(1, keepdims=True), np.abs(ve - te), ve * te, fs['v'][idx_s], fs['t'][idx_s]], 1).astype(np.float32)
def build_ids(ids):
    pc = {str(k): i for i, k in enumerate(FT['clip_b32']['ids'])}; ps = {str(k): i for i, k in enumerate(FT['siglip_so400m']['ids'])}
    return feats_from(FT['clip_b32'], FT['siglip_so400m'], np.array([pc[str(i)] for i in ids]), np.array([ps[str(i)] for i in ids]))
@torch.no_grad()
def extract(data):
    cm = CLIPModel.from_pretrained('openai/clip-vit-base-patch32', torch_dtype=torch.float16).cuda().eval(); cp = CLIPProcessor.from_pretrained('openai/clip-vit-base-patch32')
    V, T, VE, TE_ = [], [], [], []
    for k in range(0, N, 64):
        im, tx = zip(*data[k:k + 64]); e = cp(text=list(tx), images=list(im), return_tensors='pt', padding=True, truncation=True, max_length=77).to('cuda')
        v = cm.vision_model(pixel_values=e['pixel_values'].half()).pooler_output; t = cm.text_model(input_ids=e['input_ids'], attention_mask=e['attention_mask']).pooler_output
        for L, x in ((V, v), (T, t), (VE, F.normalize(cm.visual_projection(v), dim=-1)), (TE_, F.normalize(cm.text_projection(t), dim=-1))): L.append(x.float().cpu())
    fc = {'v': torch.cat(V).numpy(), 't': torch.cat(T).numpy(), 've': torch.cat(VE).numpy(), 'te': torch.cat(TE_).numpy()}; del cm
    sm = AutoModel.from_pretrained('google/siglip-so400m-patch14-384', torch_dtype=torch.float16).cuda().eval(); sp = AutoProcessor.from_pretrained('google/siglip-so400m-patch14-384')
    V, T = [], []
    for k in range(0, N, 32):
        im, tx = zip(*data[k:k + 32]); e = sp(text=list(tx), images=list(im), return_tensors='pt', padding='max_length', truncation=True, max_length=64).to('cuda')
        V.append(sm.vision_model(pixel_values=e['pixel_values'].half()).pooler_output.float().cpu()); T.append(sm.text_model(input_ids=e['input_ids']).pooler_output.float().cpu())
    fs = {'v': torch.cat(V).numpy(), 't': torch.cat(T).numpy()}; del sm; torch.cuda.empty_cache()
    ar = np.arange(N); return feats_from(fc, fs, ar, ar)
def train_head(Xtr, ytr, Xva, yva, seed, lr=2e-4, bs=32, epochs=50, patience=5):
    from sklearn.metrics import f1_score
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    head = nn.Sequential(nn.Linear(Xtr.shape[1], 512), nn.GELU(), nn.Dropout(0.3), nn.Linear(512, 1)).cuda()
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0.01)
    Xtr, ytr, Xva = [torch.tensor(a, dtype=torch.float32, device='cuda') for a in (Xtr, ytr, Xva)]; best, state, bad = -1, None, 0
    for ep in range(epochs):
        head.train(); pm = torch.randperm(len(Xtr), generator=torch.Generator().manual_seed(seed * 100 + ep))
        for i in range(0, len(Xtr), bs):
            b = pm[i:i + bs]; loss = F.binary_cross_entropy_with_logits(head(Xtr[b]).squeeze(-1), ytr[b]); opt.zero_grad(); loss.backward(); opt.step()
        head.eval()
        with torch.no_grad(): pv = torch.sigmoid(head(Xva).squeeze(-1)).cpu().numpy()
        f = f1_score(yva, (pv >= .5).astype(int), average='macro')
        if f > best: best, state, bad = f, {k: v.clone() for k, v in head.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience: break
    head.load_state_dict(state); return head.eval()
HEADS = []
for s in range(5):
    Xtr = build_ids(SPL[f'train_{s}']); ytr = np.array([label_of[str(i)] for i in SPL[f'train_{s}']])
    Xva = build_ids(SPL[f'val_{s}']); yva = np.array([label_of[str(i)] for i in SPL[f'val_{s}']]); mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    h = train_head((Xtr - mu) / sd, ytr, (Xva - mu) / sd, yva, s); HEADS.append((h, mu, sd))
    with torch.no_grad(): np.save(f'{RES}/probs_val_robfusion_s{s}.npy', torch.sigmoid(h(torch.tensor((Xva - mu) / sd, device='cuda')).squeeze(-1)).cpu().numpy())
MODELS = []
for arch, tag, seeds in (('b32', 'b32me_lora', range(5)), ('clipL', 'clipLme_lora', range(2)), ('siglip', 'siglipme_lora', range(1))):
    proc = AutoProcessor.from_pretrained(CFG[arch]['mid'])
    for s in seeds:
        ck = f'{CK}/{tag}_s{s}.pt'
        if os.path.exists(ck): MODELS.append((tag, s, arch, load_lora(arch, ck), proc))
        else: print('missing', ck, flush=True)
print('loaded', [(t, s) for t, s, *_ in MODELS], f'GPU mem {torch.cuda.memory_allocated()/1e9:.1f} GB', flush=True)
for c in ONLY:
    t0 = time.time(); data = inputs(c); print(f'condition {c} built ({time.time()-t0:.0f}s)', flush=True)
    for tag, s, arch, m, proc in MODELS:
        out = f'{RES}/rob_{c}_{tag}_s{s}.npy'
        if os.path.exists(out): continue
        t1 = time.time(); p = run_lora(m, arch, proc, data); np.save(out, p)
        extra = f' | max|diff| vs saved clean probs {np.abs(p - np.load(f"{RES}/probs_{tag}_s{s}.npy")).max():.3f}' if c == 'clean' else ''
        print(f'ROB {tag} s{s} {c}: acc {((p >= .5) == Y).mean():.4f} ({time.time()-t1:.0f}s){extra}', flush=True)
    if not all(os.path.exists(f'{RES}/rob_{c}_robfusion_s{s}.npy') for s in range(5)):
        X = extract(data); A = []
        for s, (h, mu, sd) in enumerate(HEADS):
            with torch.no_grad(): p = torch.sigmoid(h(torch.tensor((X - mu) / sd, device='cuda')).squeeze(-1)).cpu().numpy()
            np.save(f'{RES}/rob_{c}_robfusion_s{s}.npy', p); A.append(((p >= .5) == Y).mean())
        print(f'ROB fusion {c}: acc mean {np.mean(A):.4f} ({time.time()-t0:.0f}s)', flush=True)
print('ROB DONE', flush=True)
