# Rationale distillation (student never sees the LLM at test time): CLIP-L/14-336 LoRA r16 (same recipe as scale_lora.py at N=3600)
# + auxiliary head that regresses the sentence embedding (all-MiniLM-L6-v2, frozen) of the Qwen teacher's rationale for each
# training post; loss = BCE + LAM * (1 - cos). Control = clipLme_lora_s* (identical recipe and data, LAM=0).
# usage: CUDA_VISIBLE_DEVICES=0 python distill.py <seed> [<seed> ...]   (env LAM, default 0.5)
import os, sys, json, time, random
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image, ImageFile
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModel, AutoProcessor, AutoTokenizer
from peft import LoraConfig, get_peft_model
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
ImageFile.LOAD_TRUNCATED_IMAGES = True
W = os.environ.get('FND_WORK', 'work'); DATA, RES, CK = f'{W}/data', f'{W}/results', f'{W}/ckpt'
LAM = float(os.environ.get('LAM', 0.5)); TAG = f'distill_clipL_lam{LAM:g}'
MID, R_, EP, PAT, BS, ACC, LR = 'openai/clip-vit-large-patch14-336', 16, 6, 2, 8, 2, (1e-4, 5e-4)
df = pd.read_csv(f'{DATA}/fakeddit_clean.csv'); df['id'] = df.id.astype(str)
sn = pd.read_csv(f'{DATA}/snopes_clean.csv'); sn['id'] = sn.id.astype(str)
me = pd.read_csv(f'{DATA}/mediaeval_clean.csv'); me['id'] = me.id.astype(str)
SPL = json.load(open(f'{DATA}/splits.json'))
assert (~df.image_path.astype(str).map(os.path.exists)).mean() < 0.01, 'run scripts/data/prepare_data.py first'
rows = pd.concat([x[['id', 'text', 'label', 'image_path']] for x in (df, sn, me)]).drop_duplicates('id').set_index('id')
while not os.path.exists(f'{RES}/rationales_qwen3b.csv') or len(pd.read_csv(f'{RES}/rationales_qwen3b.csv')) < len(SPL['train_full']): print('waiting for rationales', flush=True); time.sleep(120)
RA = pd.read_csv(f'{RES}/rationales_qwen3b.csv'); RA['id'] = RA.id.astype(str); RA['rationale'] = RA.rationale.fillna('').astype(str)
EMB = f'{RES}/rationale_emb_minilm.npy'
if not os.path.exists(EMB):
    tk = AutoTokenizer.from_pretrained('sentence-transformers/all-MiniLM-L6-v2'); em = AutoModel.from_pretrained('sentence-transformers/all-MiniLM-L6-v2').cuda().eval(); E = []
    with torch.no_grad():
        for k in range(0, len(RA), 128):
            e = tk(RA.rationale.iloc[k:k + 128].tolist(), padding=True, truncation=True, max_length=128, return_tensors='pt').to('cuda')
            h = em(**e).last_hidden_state; m = e['attention_mask'].unsqueeze(-1).float(); E.append(F.normalize((h * m).sum(1) / m.sum(1), dim=-1).cpu())
    np.save(EMB, torch.cat(E).numpy()); del em; torch.cuda.empty_cache()
RE = dict(zip(RA.id, np.load(EMB))); DR = 384
proc = AutoProcessor.from_pretrained(MID)
def metrics(y, p):
    y = np.asarray(y); yp = (np.asarray(p) >= 0.5).astype(int)
    return dict(acc=accuracy_score(y, yp), precision=precision_score(y, yp, zero_division=0), recall=recall_score(y, yp, zero_division=0),
                f1=f1_score(y, yp, zero_division=0), macro_f1=f1_score(y, yp, average='macro', zero_division=0), auc=roc_auc_score(y, p))
class DS(Dataset):
    def __init__(self, ids): self.ids = [str(i) for i in ids]; self.r = rows.loc[self.ids].reset_index(drop=True)
    def __len__(self): return len(self.r)
    def __getitem__(self, i):
        r = self.r.iloc[i]
        try: im = Image.open(r.image_path).convert('RGB')
        except Exception: im = Image.new('RGB', (336, 336))
        e = RE.get(self.ids[i]); m = e is not None
        return im, str(r.text) if isinstance(r.text, str) else '', int(r.label), (e if m else np.zeros(DR, np.float32)), m
def collate(b):
    im, tx, y, e, m = zip(*b)
    x = proc(text=list(tx), images=list(im), padding=True, max_length=77, truncation=True, return_tensors='pt')
    return (x['input_ids'], x['attention_mask']), x['pixel_values'], torch.tensor(y, dtype=torch.float32), torch.tensor(np.stack(e), dtype=torch.float32), torch.tensor(m)
class M(nn.Module):
    def __init__(self):
        super().__init__()
        base = AutoModel.from_pretrained(MID, torch_dtype=torch.float16); base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        self.m = get_peft_model(base, LoraConfig(r=R_, lora_alpha=2 * R_, lora_dropout=0.1, target_modules=['q_proj', 'v_proj'], bias='none'))
        d = base.config.projection_dim
        self.head = nn.Sequential(nn.Linear(3 * d, 512), nn.GELU(), nn.Dropout(0.2), nn.Linear(512, 1)); self.aux = nn.Sequential(nn.Linear(3 * d, 512), nn.GELU(), nn.Linear(512, DR))
    def forward(self, ids, px, with_aux=False):
        b = self.m.base_model.model
        v = b.visual_projection(b.vision_model(pixel_values=px.to(b.dtype)).pooler_output).float(); t = b.text_projection(b.text_model(input_ids=ids[0], attention_mask=ids[1]).pooler_output).float()
        v, t = F.normalize(v, dim=-1), F.normalize(t, dim=-1); z = torch.cat([v, t, v * t], 1); lo = self.head(z).squeeze(-1)
        return (lo, self.aux(z)) if with_aux else lo
@torch.no_grad()
def predict(model, ids):
    model.eval(); P = []
    for i, px, *_ in DataLoader(DS(ids), 32, collate_fn=collate, num_workers=3):
        with torch.autocast('cuda', dtype=torch.float16): P.append(torch.sigmoid(model((i[0].cuda(), i[1].cuda()), px.cuda()).float()).cpu())
    return torch.cat(P).numpy()
def run(seed):
    name = f'{TAG}_s{seed}'
    if os.path.exists(f'{RES}/{name}.json'): print('skip', name, flush=True); return
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    tr, va = SPL[f'train_{seed}'], SPL[f'val_{seed}']; yva = rows.loc[[str(i) for i in va]].label.values
    model = M().cuda()
    lora = [p for n, p in model.named_parameters() if p.requires_grad and 'lora_' in n]
    for p in lora: p.data = p.data.float()
    opt = torch.optim.AdamW([{'params': lora, 'lr': LR[0]}, {'params': list(model.head.parameters()) + list(model.aux.parameters()), 'lr': LR[1]}], weight_decay=0.01)
    tl = DataLoader(DS(tr), BS, shuffle=True, collate_fn=collate, num_workers=3, drop_last=True)
    steps = EP * len(tl) // ACC; sch = torch.optim.lr_scheduler.OneCycleLR(opt, list(LR), total_steps=steps + 5, pct_start=0.1)
    scaler = torch.amp.GradScaler('cuda'); best, bad, state, curve, t0 = -1, 0, None, [], time.time()
    for ep in range(EP):
        model.train(); tot = taux = 0
        for k, (i, px, y, e, m) in enumerate(tl):
            with torch.autocast('cuda', dtype=torch.float16):
                lo, za = model((i[0].cuda(), i[1].cuda()), px.cuda(), with_aux=True)
                l1 = F.binary_cross_entropy_with_logits(lo.float(), y.cuda()); m = m.cuda()
                l2 = ((1 - F.cosine_similarity(za.float(), e.cuda(), dim=-1)) * m).sum() / m.sum().clamp(min=1)
                loss = (l1 + LAM * l2) / ACC
            scaler.scale(loss).backward(); tot += l1.item(); taux += l2.item()
            if (k + 1) % ACC == 0:
                scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g['params']], 1.0)
                scaler.step(opt); scaler.update(); opt.zero_grad(); sch.step()
            if k % 100 == 0: print(f'{name} ep{ep} step {k}/{len(tl)} bce {tot/(k+1):.4f} aux {taux/(k+1):.4f} {time.time()-t0:.0f}s', flush=True)
        pv = predict(model, va); mv = metrics(yva, pv); curve.append({'epoch': ep, 'bce': tot / len(tl), 'aux': taux / len(tl), **mv})
        print(f'{name} ep{ep} val acc {mv["acc"]:.4f} macroF1 {mv["macro_f1"]:.4f} auc {mv["auc"]:.4f} ({time.time()-t0:.0f}s)', flush=True)
        if mv['macro_f1'] > best: best, bad = mv['macro_f1'], 0; state = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}
        else:
            bad += 1
            if bad >= PAT: break
    model.load_state_dict(state, strict=False); torch.save({k: v.half() for k, v in state.items()}, f'{CK}/{name}.pt')
    pt, pv, ps, pm = predict(model, SPL['test']), predict(model, va), predict(model, sn.id.tolist()), predict(model, me.id.tolist())
    yte = rows.loc[[str(i) for i in SPL['test']]].label.values
    for pre, p in (('probs_val_', pv), ('probs_', pt), ('probs_snopes_', ps), ('probs_me_', pm)): np.save(f'{RES}/{pre}{name}.npy', p)
    en = me.en.values == 1
    res = {'test': metrics(yte, pt), 'snopes': metrics(sn.label.values, ps), 'me_en': metrics(me.label.values[en], pm[en]), 'val': metrics(yva, pv), 'curve': curve, 'lam': LAM, 'train_minutes': (time.time() - t0) / 60}
    json.dump(res, open(f'{RES}/{name}.json', 'w'), indent=1)
    print(f'{name} DONE', {s: {k: round(v, 4) for k, v in res[s].items()} for s in ('test', 'snopes', 'me_en')}, flush=True)
    del model, opt; torch.cuda.empty_cache()
for s in sys.argv[1:]: run(int(s))
