# Scaling curve: same LoRA recipe as lora_me.py, trained on a nested training size N (scale_splits.json).
# usage: CUDA_VISIBLE_DEVICES=0 python scale_lora.py <b32|siglip|clipL> <N> <seed> [<seed> ...]   (env LORA_EP overrides epochs)
import os, sys, json, time, random
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image, ImageFile
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModel, AutoProcessor
from peft import LoraConfig, get_peft_model
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
ImageFile.LOAD_TRUNCATED_IMAGES = True
W = os.environ.get('FND_WORK', 'work'); DATA, RES, CK = f'{W}/data', f'{W}/results', f'{W}/ckpt'; os.makedirs(CK, exist_ok=True)
ARCH = sys.argv[1]
CFG = {'b32':    dict(mid='openai/clip-vit-base-patch32', r=16, ep=10, pat=3, bs=16, acc=1, lr=(1e-4, 2e-4), sz=224, fp16=False),
       'siglip': dict(mid='google/siglip-so400m-patch14-384', r=16, ep=6, pat=2, bs=8, acc=2, lr=(1e-4, 5e-4), sz=384, fp16=True),
       'clipL':  dict(mid='openai/clip-vit-large-patch14-336', r=16, ep=6, pat=2, bs=8, acc=2, lr=(1e-4, 5e-4), sz=336, fp16=True)}[ARCH]
if os.environ.get('LORA_EP'): CFG['ep'] = int(os.environ['LORA_EP'])
N = int(sys.argv[2]); TAG = f"sc{N}_{ARCH}"
if not os.environ.get('LORA_EP') and N >= 10000: CFG['ep'] = {'b32': 5, 'siglip': 3, 'clipL': 3}[ARCH] if N >= 20000 else {'b32': 6, 'siglip': 4, 'clipL': 4}[ARCH]
df = pd.read_csv(f'{DATA}/fakeddit_clean.csv'); df['id'] = df.id.astype(str)
sn = pd.read_csv(f'{DATA}/snopes_clean.csv'); sn['id'] = sn.id.astype(str)
me = pd.read_csv(f'{DATA}/mediaeval_clean.csv'); me['id'] = me.id.astype(str)
SPL = json.load(open(f'{DATA}/splits.json')); SC = json.load(open(f'{DATA}/scale_splits.json'))
new = pd.read_csv(f'{DATA}/fd20k.csv'); new['id'] = new.id.astype(str)
_miss = (~pd.concat([df.image_path, new.image_path]).astype(str).map(os.path.exists)).mean()
assert _miss < 0.01, f'{_miss:.1%} of Fakeddit images missing: run scripts/data/prepare_data.py first (see scripts/data/prepare_data.py)'
rows = pd.concat([x[['id', 'text', 'label', 'image_path']] for x in (df, sn, me, new)]).drop_duplicates('id').set_index('id')
proc = AutoProcessor.from_pretrained(CFG['mid'])
def metrics(y, p):
    y = np.asarray(y); yp = (np.asarray(p) >= 0.5).astype(int)
    return dict(acc=accuracy_score(y, yp), precision=precision_score(y, yp, zero_division=0), recall=recall_score(y, yp, zero_division=0),
                f1=f1_score(y, yp, zero_division=0), macro_f1=f1_score(y, yp, average='macro', zero_division=0), auc=roc_auc_score(y, p))
class DS(Dataset):
    def __init__(self, ids): self.r = rows.loc[[str(i) for i in ids]].reset_index(drop=True)
    def __len__(self): return len(self.r)
    def __getitem__(self, i):
        r = self.r.iloc[i]
        try: im = Image.open(r.image_path).convert('RGB')
        except Exception: im = Image.new('RGB', (CFG['sz'], CFG['sz']))
        return im, str(r.text) if isinstance(r.text, str) else '', int(r.label)
def collate(b):
    im, tx, y = zip(*b)
    if ARCH == 'siglip':
        e = proc(text=list(tx), images=list(im), padding='max_length', max_length=64, truncation=True, return_tensors='pt')
        return (e['input_ids'], None), e['pixel_values'], torch.tensor(y, dtype=torch.float32)
    e = proc(text=list(tx), images=list(im), padding=True, max_length=77, truncation=True, return_tensors='pt')
    return (e['input_ids'], e['attention_mask']), e['pixel_values'], torch.tensor(y, dtype=torch.float32)
class M(nn.Module):
    def __init__(self):
        super().__init__()
        base = AutoModel.from_pretrained(CFG['mid'], torch_dtype=torch.float16 if CFG['fp16'] else torch.float32)
        if CFG['fp16']: base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        R = CFG['r']; self.m = get_peft_model(base, LoraConfig(r=R, lora_alpha=2 * R, lora_dropout=0.1, target_modules=['q_proj', 'v_proj'], bias='none'))
        c = base.config
        if ARCH == 'b32': self.head = nn.Linear(c.vision_config.hidden_size + c.text_config.hidden_size, 1)  # paper: concat raw pooled 768+512 -> linear
        else:
            d = c.projection_dim if ARCH == 'clipL' else c.vision_config.hidden_size
            self.head = nn.Sequential(nn.Linear(3 * d, 512), nn.GELU(), nn.Dropout(0.2), nn.Linear(512, 1))
    def forward(self, ids, px):
        b = self.m.base_model.model
        if ARCH == 'siglip':
            v = b.vision_model(pixel_values=px).pooler_output.float(); t = b.text_model(input_ids=ids[0]).pooler_output.float()
        else:
            v = b.vision_model(pixel_values=px.to(b.dtype)).pooler_output; t = b.text_model(input_ids=ids[0], attention_mask=ids[1]).pooler_output
            if ARCH == 'b32': return self.head(torch.cat([v.float(), t.float()], 1)).squeeze(-1)
            v, t = b.visual_projection(v).float(), b.text_projection(t).float()
        v, t = F.normalize(v, dim=-1), F.normalize(t, dim=-1)
        return self.head(torch.cat([v, t, v * t], 1)).squeeze(-1)
@torch.no_grad()
def predict(model, ids):
    model.eval(); P = []
    for i, px, _ in DataLoader(DS(ids), 32, collate_fn=collate, num_workers=3):
        i = tuple(x.cuda() if x is not None else None for x in i)
        with torch.autocast('cuda', dtype=torch.float16): P.append(torch.sigmoid(model(i, px.cuda()).float()).cpu())
    return torch.cat(P).numpy()
def run(seed):
    name = f'{TAG}_s{seed}'
    if os.path.exists(f'{RES}/{name}.json'): print('skip', name, flush=True); return
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    tr, va = SC[f'train_{N}_{seed}'], SPL[f'val_{seed}']; yva = rows.loc[[str(i) for i in va]].label.values
    model = M().cuda()
    lora = [p for n, p in model.named_parameters() if p.requires_grad and 'lora_' in n]
    for p in lora: p.data = p.data.float()
    lr_l, lr_h = CFG['lr']
    opt = torch.optim.AdamW([{'params': lora, 'lr': lr_l}, {'params': model.head.parameters(), 'lr': lr_h}], weight_decay=0.01)
    tl = DataLoader(DS(tr), CFG['bs'], shuffle=True, collate_fn=collate, num_workers=3, drop_last=True)
    steps = CFG['ep'] * len(tl) // CFG['acc']; sch = torch.optim.lr_scheduler.OneCycleLR(opt, [lr_l, lr_h], total_steps=steps + 5, pct_start=0.1)
    scaler = torch.cuda.amp.GradScaler(); best, bad, state, curve, t0 = -1, 0, None, [], time.time()
    for ep in range(CFG['ep']):
        model.train(); tot = 0
        for k, (i, px, y) in enumerate(tl):
            i = tuple(x.cuda() if x is not None else None for x in i)
            with torch.autocast('cuda', dtype=torch.float16):
                loss = F.binary_cross_entropy_with_logits(model(i, px.cuda()).float(), y.cuda()) / CFG['acc']
            scaler.scale(loss).backward(); tot += loss.item() * CFG['acc']
            if (k + 1) % CFG['acc'] == 0:
                scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g['params']], 1.0)
                scaler.step(opt); scaler.update(); opt.zero_grad(); sch.step()
            if k % 100 == 0: print(f'{name} ep{ep} step {k}/{len(tl)} loss {tot/(k+1):.4f} {time.time()-t0:.0f}s', flush=True)
        pv = predict(model, va); mv = metrics(yva, pv); curve.append({'epoch': ep, 'loss': tot / len(tl), **mv})
        print(f'{name} ep{ep} val acc {mv["acc"]:.4f} macroF1 {mv["macro_f1"]:.4f} auc {mv["auc"]:.4f} ({time.time()-t0:.0f}s)', flush=True)
        if mv['macro_f1'] > best:
            best, bad = mv['macro_f1'], 0; state = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}
        else:
            bad += 1
            if bad >= CFG['pat']: break
    train_min = (time.time() - t0) / 60
    model.load_state_dict(state, strict=False); torch.save({k: v.half() for k, v in state.items()}, f'{CK}/{name}.pt')
    t1 = time.time(); pt = predict(model, SPL['test']); infer_s = (time.time() - t1) / len(SPL['test'])
    pv, ps, pm = predict(model, va), predict(model, sn.id.tolist()), predict(model, me.id.tolist())
    yte = rows.loc[[str(i) for i in SPL['test']]].label.values
    for pre, p in (('probs_val_', pv), ('probs_', pt), ('probs_snopes_', ps), ('probs_me_', pm)): np.save(f'{RES}/{pre}{name}.npy', p)
    en = me.en.values == 1
    res = {'test': metrics(yte, pt), 'snopes': metrics(sn.label.values, ps), 'me_en': metrics(me.label.values[en], pm[en]),
           'val': metrics(yva, pv), 'curve': curve, 'train_minutes': train_min, 'infer_s_per_post': infer_s,
           'trainable_params': int(sum(v.numel() for v in state.values())), 'total_params': int(sum(p.numel() for p in model.parameters()))}
    json.dump(res, open(f'{RES}/{name}.json', 'w'), indent=1)
    print(f'{name} DONE', {s: {k: round(v, 4) for k, v in res[s].items()} for s in ('test', 'snopes', 'me_en')}, flush=True)
    del model, opt; torch.cuda.empty_cache()
for s in sys.argv[3:]: run(int(s))
