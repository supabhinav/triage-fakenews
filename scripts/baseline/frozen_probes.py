# Base-paper reproduction, frozen encoders: linear probe on CLIP ViT-B/32 (text | image | concat) and ALIGN (concat).
# Two training regimes:
#   'paper' : 50 optimiser steps, batch 8, Adam lr 2e-4 (as described by Setiawan et al.)
#   'tuned' : up to 50 epochs, batch 8, early stop on val macro-F1 (patience 5)
# Seeds 0-4 on the fixed splits; Fakeddit test (4,210). Writes results/probe_<enc>_<mode>_<regime>.json and per-seed probs.
# usage: python scripts/baseline/frozen_probes.py      (needs features/clip_b32.npz from frozen_fusion.py; extracts ALIGN itself)
import os, sys, json, random
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image, ImageFile
from tqdm.auto import tqdm
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from fnd.paths import DATA, FEAT, RES, ensure_dirs
from fnd.metrics import metrics
ImageFile.LOAD_TRUNCATED_IMAGES = True
ensure_dirs()
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'; SEEDS = [0, 1, 2, 3, 4]
df = pd.read_csv(f'{DATA}/fakeddit_clean.csv'); df['text'] = df.text.fillna('').astype(str)
SPLITS = json.load(open(f'{DATA}/splits.json')); label_of = dict(zip(df.id.astype(str), df.label))


def set_seed(s): random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


@torch.no_grad()
def extract_align(frame, tag='align', bs=32):
    out = f'{FEAT}/{tag}.npz'
    if os.path.exists(out): return dict(np.load(out, allow_pickle=True))
    from transformers import AlignModel, AlignProcessor
    model = AlignModel.from_pretrained('kakaobrain/align-base').to(DEVICE).eval()   # fp32 only (fp16 gives NaNs)
    proc = AlignProcessor.from_pretrained('kakaobrain/align-base'); V, T = [], []
    for i in tqdm(range(0, len(frame), bs), desc=tag):
        c = frame.iloc[i:i + bs]
        enc = proc(text=c.text.tolist(), images=[Image.open(p).convert('RGB') for p in c.image_path],
                   return_tensors='pt', padding=True, truncation=True, max_length=64).to(DEVICE)
        V.append(model.vision_model(pixel_values=enc['pixel_values']).pooler_output.float().cpu())
        T.append(model.text_model(input_ids=enc['input_ids'], attention_mask=enc['attention_mask']).pooler_output.float().cpu())
    d = dict(ids=frame.id.astype(str).values, v=torch.cat(V).numpy(), t=torch.cat(T).numpy())
    np.savez(out, **d); del model; torch.cuda.empty_cache(); return d


FEATS = {'clip_b32': dict(np.load(f'{FEAT}/clip_b32.npz', allow_pickle=True)), 'align': extract_align(df)}


def get_xy(feat, ids, mode):
    pos = {k: i for i, k in enumerate(feat['ids'])}; idx = np.array([pos[str(i)] for i in ids])
    parts = {'image': [feat['v']], 'text': [feat['t']], 'concat': [feat['v'], feat['t']]}[mode]
    X = np.concatenate([p[idx] for p in parts], 1); y = np.array([label_of[str(i)] for i in ids])
    return torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)


def train_probe(Xtr, ytr, Xva, yva, regime, seed, lr=2e-4, bs=8):
    set_seed(seed)
    head = nn.Linear(Xtr.shape[1], 1).to(DEVICE); opt = torch.optim.Adam(head.parameters(), lr=lr)
    Xtr, ytr, Xva = Xtr.to(DEVICE), ytr.to(DEVICE), Xva.to(DEVICE)
    def step(xb, yb):
        loss = F.binary_cross_entropy_with_logits(head(xb).squeeze(-1), yb); opt.zero_grad(); loss.backward(); opt.step()
    if regime == 'paper':
        g = torch.Generator().manual_seed(seed)
        for _ in range(50):
            b = torch.randint(0, len(Xtr), (bs,), generator=g); step(Xtr[b], ytr[b])
        return head
    best, best_state, bad = -1, None, 0
    for ep in range(50):
        perm = torch.randperm(len(Xtr), generator=torch.Generator().manual_seed(seed * 100 + ep))
        for i in range(0, len(Xtr), bs): b = perm[i:i + bs]; step(Xtr[b], ytr[b])
        with torch.no_grad(): pv = torch.sigmoid(head(Xva).squeeze(-1)).cpu().numpy()
        f = metrics(yva.numpy(), pv)['macro_f1']
        if f > best: best, best_state, bad = f, {k: v.clone() for k, v in head.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 5: break
    head.load_state_dict(best_state); return head


for tag, modes in [('clip_b32', ['text', 'image', 'concat']), ('align', ['concat'])]:
    for mode in modes:
        for regime in ['paper', 'tuned']:
            Xte, yte = get_xy(FEATS[tag], SPLITS['test'], mode); rows = []
            for s in SEEDS:
                Xtr, ytr = get_xy(FEATS[tag], SPLITS[f'train_{s}'], mode); Xva, yva = get_xy(FEATS[tag], SPLITS[f'val_{s}'], mode)
                head = train_probe(Xtr, ytr, Xva, yva, regime, s)
                with torch.no_grad(): p = torch.sigmoid(head(Xte.to(DEVICE)).squeeze(-1)).cpu().numpy()
                rows.append(metrics(yte.numpy(), p)); np.save(f'{RES}/probs_probe_{tag}_{mode}_{regime}_s{s}.npy', p)
            r = pd.DataFrame(rows); m = {k: (r[k].mean(), r[k].std()) for k in r.columns}
            json.dump({'per_seed': rows, 'mean_std': m}, open(f'{RES}/probe_{tag}_{mode}_{regime}.json', 'w'), indent=1)
            print(f"{tag:9s} {mode:7s} {regime:6s} acc {m['acc'][0]:.3f}+-{m['acc'][1]:.3f}  P {m['precision'][0]:.3f}  "
                  f"R {m['recall'][0]:.3f}  F1 {m['f1'][0]:.3f}  AUC {m['auc'][0]:.3f}", flush=True)
print('Paper Table 4 (single run): text 0.761, image 0.745, concat 0.814 accuracy')
