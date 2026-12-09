# Frozen-encoder fusion heads on Fakeddit (+ zero-shot Snopes), and late fusion with the zero-shot Qwen2.5-VL-3B scores.
#   features: CLIP ViT-B/32 (raw pooled v 768, t 512 + normalised projections ve/te) and SigLIP-so400m (v, t 1152)
#             -> $FND_WORK/features/{clip_b32,siglip_so400m,snopes_clip_b32,snopes_siglip_so400m}.npz
#   feature sets: 'concat' = CLIP v,t (paper baseline, frozen); 'all' = CLIP v,t,inter + SigLIP v,t
#                 ('inter' = [cos(ve,te), |ve-te|, ve*te]); 'all+qwen' adds logit p_fake of the two Qwen-3B prompts
#   head: 'linear' or 'mlp' = Linear(d,512)-GELU-Dropout(0.3)-Linear(512,1), standardised on train only,
#         AdamW lr 2e-4 wd 0.01, bs 32, <= 50 epochs, early stop on val macro-F1 (patience 5), seeds 0-4
#   late fusion: logistic regression on [logit p(all+MLP), logit q_post_fake, logit q_claim_true], fitted on each seed's
#                400 val posts (never on test).
# Writes results/probs_{,val_,snopes_}fusion_<set>_<head>_s<seed>.npy, probs_{,snopes_}latefusion_s<seed>.npy, fusion_*.json.
# Sanity check: all+MLP must give acc 0.858 +- 0.003, AUC 0.931 on the Fakeddit test set.
# usage: python scripts/pattern_experts/frozen_fusion.py [--no-qwen]
#        (the late-fusion part needs results/qwen_{fakeddit,snopes}_{post_fake,claim_true}.csv from
#         scripts/knowledge_experts/score_llm.py vl3b)
import os, sys, json, random
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image, ImageFile
from tqdm.auto import tqdm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from transformers import CLIPModel, CLIPProcessor, AutoModel, AutoProcessor
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from fnd.paths import DATA, FEAT, RES, ensure_dirs
from fnd.metrics import metrics, logit as _logit
ImageFile.LOAD_TRUNCATED_IMAGES = True
ensure_dirs()
DEVICE = 'cuda:0' if torch.cuda.is_available() else 'cpu'
SEEDS = [0, 1, 2, 3, 4]
df = pd.read_csv(f'{DATA}/fakeddit_clean.csv'); sn_df = pd.read_csv(f'{DATA}/snopes_clean.csv')
for d in (df, sn_df): d['text'] = d.text.fillna('').astype(str)
SPLITS = json.load(open(f'{DATA}/splits.json'))
label_of = dict(zip(df.id.astype(str), df.label)); label_of.update(zip(sn_df.id.astype(str), sn_df.label))


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def load_npz(path): return dict(np.load(path, allow_pickle=True))


def logit(p): return _logit(p, 1e-4)


# ------------------------------------------------------------------ features
@torch.no_grad()
def extract_clip(model_id, frame, tag, bs=64):
    # Towers are called directly: recent transformers return *projected* embeddings in CLIPModel(...).vision_model_output.
    out = f'{FEAT}/{tag}.npz'
    if os.path.exists(out): return load_npz(out)
    model = CLIPModel.from_pretrained(model_id, torch_dtype=torch.float16).to(DEVICE).eval()
    proc = CLIPProcessor.from_pretrained(model_id)
    V, T, VE, TE = [], [], [], []
    for i in tqdm(range(0, len(frame), bs), desc=tag):
        chunk = frame.iloc[i:i + bs]
        imgs = [Image.open(p).convert('RGB') for p in chunk.image_path]
        enc = proc(text=chunk.text.tolist(), images=imgs, return_tensors='pt', padding=True, truncation=True, max_length=77).to(DEVICE)
        v = model.vision_model(pixel_values=enc['pixel_values'].half()).pooler_output
        t = model.text_model(input_ids=enc['input_ids'], attention_mask=enc['attention_mask']).pooler_output
        ve = F.normalize(model.visual_projection(v), dim=-1); te = F.normalize(model.text_projection(t), dim=-1)
        for L, x in ((V, v), (T, t), (VE, ve), (TE, te)): L.append(x.float().cpu())
    d = dict(ids=frame.id.astype(str).values, v=torch.cat(V).numpy(), t=torch.cat(T).numpy(),
             ve=torch.cat(VE).numpy(), te=torch.cat(TE).numpy())
    np.savez(out, **d); del model; torch.cuda.empty_cache(); return d


@torch.no_grad()
def extract_siglip(model_id, frame, tag, bs=32):
    out = f'{FEAT}/{tag}.npz'
    if os.path.exists(out): return load_npz(out)
    model = AutoModel.from_pretrained(model_id, torch_dtype=torch.float16).to(DEVICE).eval()
    proc = AutoProcessor.from_pretrained(model_id)
    V, T = [], []
    for i in tqdm(range(0, len(frame), bs), desc=tag):
        chunk = frame.iloc[i:i + bs]
        imgs = [Image.open(p).convert('RGB') for p in chunk.image_path]
        enc = proc(text=chunk.text.tolist(), images=imgs, return_tensors='pt',
                   padding='max_length', truncation=True, max_length=64).to(DEVICE)   # SigLIP needs max_length padding
        V.append(model.vision_model(pixel_values=enc['pixel_values'].half()).pooler_output.float().cpu())
        T.append(model.text_model(input_ids=enc['input_ids']).pooler_output.float().cpu())
    v, t = torch.cat(V), torch.cat(T)
    d = dict(ids=frame.id.astype(str).values, v=v.numpy(), t=t.numpy(),
             ve=F.normalize(v, dim=-1).numpy(), te=F.normalize(t, dim=-1).numpy())
    np.savez(out, **d); del model; torch.cuda.empty_cache(); return d


FEATS = {'clip_b32': extract_clip('openai/clip-vit-base-patch32', df, 'clip_b32'),
         'siglip_so400m': extract_siglip('google/siglip-so400m-patch14-384', df, 'siglip_so400m')}
SNFEATS = {'clip_b32': extract_clip('openai/clip-vit-base-patch32', sn_df, 'snopes_clip_b32'),
           'siglip_so400m': extract_siglip('google/siglip-so400m-patch14-384', sn_df, 'snopes_siglip_so400m')}

# ------------------------------------------------------------------ fusion heads
QW = {}   # prompt -> {id: p_fake}


def block(feat, ids, keys):
    pos = {k: i for i, k in enumerate(feat['ids'])}; idx = np.array([pos[str(i)] for i in ids]); out = []
    for k in keys:
        if k == 'inter':
            ve, te = feat['ve'][idx], feat['te'][idx]
            out += [(ve * te).sum(1, keepdims=True), np.abs(ve - te), ve * te]
        else: out.append(feat[k][idx])
    return np.concatenate(out, 1)


SETS = {'concat': [('clip_b32', ['v', 't'])],
        'all': [('clip_b32', ['v', 't', 'inter']), ('siglip_so400m', ['v', 't'])],
        'all+qwen': [('clip_b32', ['v', 't', 'inter']), ('siglip_so400m', ['v', 't']), ('qwen', ['post_fake', 'claim_true'])],
        'qwen': [('qwen', ['post_fake', 'claim_true'])]}


def build(name, ids, feats=None):
    feats = FEATS if feats is None else feats; parts = []
    for tag, keys in SETS[name]:
        if tag == 'qwen': parts.append(np.stack([logit([QW[k][str(i)] for i in ids]) for k in keys], 1))
        else: parts.append(block(feats[tag], ids, keys))
    return np.concatenate(parts, 1).astype(np.float32), np.array([label_of[str(i)] for i in ids])


def train_head(Xtr, ytr, Xva, yva, head_type, seed, lr=2e-4, bs=32, epochs=50, patience=5):
    set_seed(seed); d = Xtr.shape[1]
    head = (nn.Linear(d, 1) if head_type == 'linear' else
            nn.Sequential(nn.Linear(d, 512), nn.GELU(), nn.Dropout(0.3), nn.Linear(512, 1))).to(DEVICE)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0.01)
    Xtr, ytr, Xva = [torch.tensor(a, dtype=torch.float32, device=DEVICE) for a in (Xtr, ytr, Xva)]
    best, state, bad = -1, None, 0
    for ep in range(epochs):
        head.train(); perm = torch.randperm(len(Xtr), generator=torch.Generator().manual_seed(seed * 100 + ep))
        for i in range(0, len(Xtr), bs):
            b = perm[i:i + bs]
            loss = F.binary_cross_entropy_with_logits(head(Xtr[b]).squeeze(-1), ytr[b])
            opt.zero_grad(); loss.backward(); opt.step()
        head.eval()
        with torch.no_grad(): pv = torch.sigmoid(head(Xva).squeeze(-1)).cpu().numpy()
        f = metrics(yva, pv)['macro_f1']
        if f > best: best, state, bad = f, {k: v.clone() for k, v in head.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience: break
    head.load_state_dict(state); head.eval(); return head


def predict_head(head, X):
    with torch.no_grad():
        return torch.sigmoid(head(torch.tensor(X, dtype=torch.float32, device=DEVICE)).squeeze(-1)).cpu().numpy()


def summ(rows): r = pd.DataFrame(rows); return {k: (r[k].mean(), r[k].std()) for k in r.columns}


def fmt(m): return ' '.join(f"{k} {m[k][0]:.3f}+-{m[k][1]:.3f}" for k in ['acc', 'precision', 'recall', 'f1', 'auc'])


def run_fusion(name, head_type):
    rows, sn_rows = [], []
    Xte, yte = build(name, SPLITS['test']); Xsn, ysn = build(name, sn_df.id.tolist(), feats=SNFEATS)
    for s in SEEDS:
        Xtr, ytr = build(name, SPLITS[f'train_{s}']); Xva, yva = build(name, SPLITS[f'val_{s}'])
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        head = train_head((Xtr - mu) / sd, ytr, (Xva - mu) / sd, yva, head_type, s)
        p = predict_head(head, (Xte - mu) / sd); rows.append(metrics(yte, p))
        ps = predict_head(head, (Xsn - mu) / sd); sn_rows.append(metrics(ysn, ps))
        np.save(f'{RES}/probs_fusion_{name}_{head_type}_s{s}.npy', p)
        np.save(f'{RES}/probs_val_fusion_{name}_{head_type}_s{s}.npy', predict_head(head, (Xva - mu) / sd))
        np.save(f'{RES}/probs_snopes_fusion_{name}_{head_type}_s{s}.npy', ps)
    m, msn = summ(rows), summ(sn_rows)
    json.dump({'fakeddit': {'per_seed': rows, 'mean_std': m}, 'snopes': msn}, open(f'{RES}/fusion_{name}_{head_type}.json', 'w'), indent=1)
    print(f'{name:9s} {head_type:6s} Fakeddit {fmt(m)} | Snopes AUC {msn["auc"][0]:.3f}', flush=True)
    return m, msn


for name, head in [('concat', 'linear'), ('concat', 'mlp'), ('all', 'linear'), ('all', 'mlp')]:
    run_fusion(name, head)
print('expected all + mlp: acc 0.858 +- 0.003, AUC 0.931 (Fakeddit); Snopes AUC about 0.54')

if '--no-qwen' in sys.argv: sys.exit(0)
# ------------------------------------------------------------------ Qwen-3B knowledge scores as features / late fusion
for name in ['post_fake', 'claim_true']:
    QW[name] = {}
    for src in ('fakeddit', 'snopes'):
        f = f'{RES}/qwen_{src}_{name}.csv'
        if not os.path.exists(f): sys.exit(f'missing {f}: run scripts/knowledge_experts/score_llm.py vl3b first')
        d = pd.read_csv(f); QW[name].update(zip(d.id.astype(str), d.p_fake.fillna(0.5)))
for name, head in [('qwen', 'mlp'), ('all+qwen', 'mlp'), ('all+qwen', 'linear')]:
    run_fusion(name, head)

yte = np.array([label_of[str(i)] for i in SPLITS['test']]); ysn = sn_df.label.values
def qfeat(ids): return np.stack([logit([QW[k][str(i)] for i in ids]) for k in ['post_fake', 'claim_true']], 1)
Qte, Qsn = qfeat(SPLITS['test']), qfeat(sn_df.id.tolist()); lf, lf_sn = [], []
for s in SEEDS:
    yva = np.array([label_of[str(i)] for i in SPLITS[f'val_{s}']])
    Zva = np.column_stack([logit(np.load(f'{RES}/probs_val_fusion_all_mlp_s{s}.npy')), qfeat(SPLITS[f'val_{s}'])])
    Zte = np.column_stack([logit(np.load(f'{RES}/probs_fusion_all_mlp_s{s}.npy')), Qte])
    Zsn = np.column_stack([logit(np.load(f'{RES}/probs_snopes_fusion_all_mlp_s{s}.npy')), Qsn])
    clf = LogisticRegression(C=1.0, max_iter=1000).fit(Zva, yva)
    p, ps = clf.predict_proba(Zte)[:, 1], clf.predict_proba(Zsn)[:, 1]
    np.save(f'{RES}/probs_latefusion_s{s}.npy', p); np.save(f'{RES}/probs_snopes_latefusion_s{s}.npy', ps)
    lf.append(metrics(yte, p)); lf_sn.append(metrics(ysn, ps))
print('late fusion all+MLP + Qwen-3B: Fakeddit', fmt(summ(lf)), '| Snopes AUC', round(summ(lf_sn)['auc'][0], 3),
      '(paper: 0.866 acc / 0.937 AUC)')

# paired bootstrap (seed-averaged probabilities, 2,000 resamples) vs all+MLP
avg = lambda pat: np.mean([np.load(pat.format(s=s)) for s in SEEDS], 0)
P = {'all+MLP': avg(f'{RES}/probs_fusion_all_mlp_s{{s}}.npy'), 'late fusion': avg(f'{RES}/probs_latefusion_s{{s}}.npy')}
idx = np.random.default_rng(0).integers(0, len(yte), (2000, len(yte)))
for met, f in [('acc', lambda y, p: ((p >= .5) == y).mean()), ('auc', roc_auc_score)]:
    dd = np.array([f(yte[i], P['late fusion'][i]) - f(yte[i], P['all+MLP'][i]) for i in idx])
    print(f"late fusion vs all+MLP {met}: {dd.mean():+.4f} 95% CI [{np.percentile(dd, 2.5):.4f}, {np.percentile(dd, 97.5):.4f}] p={(dd <= 0).mean():.4f}")
