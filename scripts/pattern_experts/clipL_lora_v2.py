# CLIP ViT-L/14-336 + LoRA (q,v in both towers) + MLP head on projected [v, t, v*t]; one process per GPU.
# usage: python clipL_lora.py <seed> [<seed> ...]   (CUDA_VISIBLE_DEVICES picks the GPU)
import os, sys, json, time, random
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image, ImageFile
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModel, AutoProcessor
from peft import LoraConfig, get_peft_model
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
ImageFile.LOAD_TRUNCATED_IMAGES = True
W = os.environ.get('FND_WORK', 'work'); DATA, RES = f'{W}/data', f'{W}/results'
MID, R, EPOCHS, PAT, BS, ACC = 'openai/clip-vit-large-patch14-336', 8, 5, 2, 8, 2
df = pd.read_csv(f'{DATA}/fakeddit_clean.csv'); df['id'] = df.id.astype(str)
sn = pd.read_csv(f'{DATA}/snopes_clean.csv'); sn['id'] = sn.id.astype(str)
SPL = json.load(open(f'{DATA}/splits.json'))
rows = pd.concat([df[['id', 'text', 'label', 'image_path']], sn[['id', 'text', 'label', 'image_path']]]).set_index('id')
proc = AutoProcessor.from_pretrained(MID)
def metrics(y, p):
    y = np.asarray(y); yp = (np.asarray(p) >= 0.5).astype(int)
    return dict(acc=accuracy_score(y, yp), precision=precision_score(y, yp, zero_division=0), recall=recall_score(y, yp, zero_division=0),
                f1=f1_score(y, yp, zero_division=0), macro_f1=f1_score(y, yp, average='macro', zero_division=0), auc=roc_auc_score(y, p))
class DS(Dataset):
    def __init__(self, ids): self.r = rows.loc[[str(i) for i in ids]].reset_index()
    def __len__(self): return len(self.r)
    def __getitem__(self, i):
        r = self.r.iloc[i]
        try: im = Image.open(r.image_path).convert('RGB')
        except Exception: im = Image.new('RGB', (336, 336))
        return im, str(r.text) if isinstance(r.text, str) else '', int(r.label)
def collate(b):
    im, tx, y = zip(*b)
    e = proc(text=list(tx), images=list(im), padding=True, max_length=77, truncation=True, return_tensors='pt')
    return (e['input_ids'], e['attention_mask']), e['pixel_values'], torch.tensor(y, dtype=torch.float32)
class M(nn.Module):
    def __init__(self):
        super().__init__()
        base = AutoModel.from_pretrained(MID, torch_dtype=torch.float16)
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        self.m = get_peft_model(base, LoraConfig(r=R, lora_alpha=2 * R, lora_dropout=0.1, target_modules=['q_proj', 'k_proj', 'v_proj', 'out_proj', 'fc1', 'fc2'], bias='none'))
        d = base.config.projection_dim
        self.head = nn.Sequential(nn.Linear(3 * d, 512), nn.GELU(), nn.Dropout(0.2), nn.Linear(512, 1))
    def forward(self, ids, px):
        b = self.m.base_model.model
        v = b.visual_projection(b.vision_model(pixel_values=px).pooler_output).float()
        t = b.text_projection(b.text_model(input_ids=ids[0], attention_mask=ids[1]).pooler_output).float()
        v, t = F.normalize(v, dim=-1), F.normalize(t, dim=-1)
        return self.head(torch.cat([v, t, v * t], 1) * 10).squeeze(-1)
@torch.no_grad()
def predict(model, ids):
    model.eval(); P = []
    for i, px, y in DataLoader(DS(ids), 32, collate_fn=collate, num_workers=2):
        with torch.autocast('cuda', dtype=torch.float16): P.append(torch.sigmoid(model((i[0].cuda(), i[1].cuda()), px.cuda()).float()).cpu())
    return torch.cat(P).numpy()
def run(seed):
    name = f'clipL2_lora_s{seed}'
    if os.path.exists(f'{RES}/{name}.json'): print('skip', name, flush=True); return
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    tr, va = SPL[f'train_{seed}'], SPL[f'val_{seed}']; yva = rows.loc[[str(i) for i in va]].label.values
    model = M().cuda()
    lora = [p for n, p in model.named_parameters() if p.requires_grad and 'lora_' in n]
    for p in lora: p.data = p.data.float()
    opt = torch.optim.AdamW([{'params': lora, 'lr': 1e-4}, {'params': model.head.parameters(), 'lr': 5e-4}], weight_decay=0.01)
    tl = DataLoader(DS(tr), BS, shuffle=True, collate_fn=collate, num_workers=3, drop_last=True)
    steps = EPOCHS * len(tl) // ACC; sch = torch.optim.lr_scheduler.OneCycleLR(opt, [2e-4, 5e-4], total_steps=steps + 5, pct_start=0.1)
    scaler = torch.cuda.amp.GradScaler(); best, bad, state, curve, t0 = -1, 0, None, [], time.time()
    for ep in range(EPOCHS):
        model.train(); tot = 0
        for k, (i, px, y) in enumerate(tl):
            with torch.autocast('cuda', dtype=torch.float16):
                loss = F.binary_cross_entropy_with_logits(model((i[0].cuda(), i[1].cuda()), px.cuda()).float(), y.cuda()) / ACC
            scaler.scale(loss).backward(); tot += loss.item() * ACC
            if (k + 1) % ACC == 0:
                scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g['params']], 1.0)
                scaler.step(opt); scaler.update(); opt.zero_grad(); sch.step()
            if k % 100 == 0: print(f'{name} ep{ep} step {k}/{len(tl)} loss {tot/(k+1):.4f} {time.time()-t0:.0f}s', flush=True)
        pv = predict(model, va); mv = metrics(yva, pv); curve.append({'epoch': ep, 'loss': tot / len(tl), **mv})
        print(f'{name} ep{ep} val acc {mv["acc"]:.4f} macroF1 {mv["macro_f1"]:.4f} auc {mv["auc"]:.4f} ({time.time()-t0:.0f}s)', flush=True)
        if mv['macro_f1'] > best:
            best, bad = mv['macro_f1'], 0; state = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}
        else:
            bad += 1
            if bad >= PAT: break
    model.load_state_dict(state, strict=False)
    pv, pt, ps = predict(model, va), predict(model, SPL['test']), predict(model, sn.id.tolist())
    yte = rows.loc[[str(i) for i in SPL['test']]].label.values
    np.save(f'{RES}/probs_val_{name}.npy', pv); np.save(f'{RES}/probs_{name}.npy', pt); np.save(f'{RES}/probs_snopes_{name}.npy', ps)
    res = {'test': metrics(yte, pt), 'snopes': metrics(sn.label.values, ps), 'val': metrics(yva, pv), 'curve': curve, 'minutes': (time.time() - t0) / 60}
    json.dump(res, open(f'{RES}/{name}.json', 'w'), indent=1)
    print(f'{name} DONE test', {k: round(v, 4) for k, v in res['test'].items()}, 'snopes', {k: round(v, 4) for k, v in res['snopes'].items()}, flush=True)
    del model, opt; torch.cuda.empty_cache()
for s in sys.argv[1:]: run(int(s))
