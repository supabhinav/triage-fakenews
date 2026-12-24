# MIMoE-FND (Liu et al., WWW 2025, github.com/yifan40 code at commit 002e7478) on our Fakeddit split. PROTOCOL.md, run C.
# The authors' network (models/vimoe_v2.py) and training recipe are used as released. Ours: data loading, seeds, model selection on the
# 400 validation posts (the released script selects on its test set), and gradient accumulation (8 x 3 = their batch of 24; every loss term
# with a gradient is a batch mean, so gradients are the same). One fix in the baseline's favour: the released English loader rescales
# CLIP images by 1/255 twice; here once.
# usage: CUDA_VISIBLE_DEVICES=0 python run_mimoe.py <repo dir> <seed> [<seed> ...]     env: EPOCHS, SMOKE=1 (tiny random networks, CPU)
import os, sys, json, time, random, types
import numpy as np, pandas as pd, torch, torch.nn as nn, cv2
from torch.utils.data import Dataset, DataLoader
REPO = os.path.abspath(sys.argv[1]); SMOKE = os.environ.get('SMOKE') == '1'
W = os.environ.get('W', '/kaggle/working'); DATA, RES = f'{W}/data', f'{W}/mimoe/results'; os.makedirs(RES, exist_ok=True)
sys.path.insert(0, REPO); sys.modules.setdefault('clip', types.ModuleType('clip'))      # OpenAI clip is imported there but never used
import pytorch_warmup as warmup
from transformers import BertTokenizer, CLIPProcessor, CLIPModel
EPOCHS, PAT, MIN_EP, BS, MICRO = int(os.environ.get('EPOCHS', 30)), 8, 14, 24, 8
INT_LR, INT_BETA, FT_FROM = 1e-6, .1, 10          # GossipCop (English) training command in train_vimoe.sh; encoders are stepped from epoch index 10
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
if DEV == 'cpu': torch.Tensor.cuda = lambda s, *a, **k: s; nn.Module.cuda = lambda s, *a, **k: s
if SMOKE: import smoke_stub  # noqa: F401
from models.vimoe_v2 import Vimoe_V2
def _tensor(f):      # transformers 5 returns an output object whose pooler_output is the projected embedding; version 4 returned the tensor
    def g(*a, **k): o = f(*a, **k); return o if torch.is_tensor(o) else o.pooler_output
    return g
for _n in ('get_image_features', 'get_text_features'): setattr(CLIPModel, _n, _tensor(getattr(CLIPModel, _n)))
df, sn, me = [pd.read_csv(f'{DATA}/{f}_clean.csv', dtype={'id': str}) for f in ('fakeddit', 'snopes', 'mediaeval')]
rows = pd.concat([x[['id', 'text', 'label', 'image_path']] for x in (df, sn, me)]).drop_duplicates('id').set_index('id'); SPL = json.load(open(f'{DATA}/splits.json'))
assert (~df.image_path.map(os.path.exists)).mean() < .01, 'Fakeddit images missing in /tmp/raw'
btok = BertTokenizer.from_pretrained('bert-base-uncased'); cproc = CLIPProcessor.from_pretrained('openai/clip-vit-base-patch16')
class DS(Dataset):
    def __init__(s, ids): s.r = rows.loc[[str(i) for i in ids]].reset_index(drop=True)
    def __len__(s): return len(s.r)
    def __getitem__(s, i):
        r = s.r.iloc[i]; a = cv2.imread(r.image_path, cv2.IMREAD_COLOR)
        a = np.zeros((224, 224, 3), np.uint8) if a is None else a
        a = cv2.resize(a.astype(np.float32) / 255., (224, 224), interpolation=cv2.INTER_LINEAR)[:, :, ::-1]
        return r.text if isinstance(r.text, str) else '', torch.from_numpy(np.ascontiguousarray(a.transpose(2, 0, 1))), float(r.label)
def collate(b):
    t, im, y = zip(*b); im = torch.stack(im)
    k = btok(list(t), truncation=True, padding='max_length', max_length=197, return_tensors='pt'); c = cproc.tokenizer(list(t), truncation=True, padding='max_length', max_length=77, return_tensors='pt')
    px = cproc.image_processor(images=list(im), do_rescale=False, return_tensors='pt')['pixel_values']
    return dict(input_ids=k['input_ids'], attention_mask=k['attention_mask'], token_type_ids=k['token_type_ids'], image=im), dict(input_ids=c['input_ids'], attention_mask=c['attention_mask'], pixel_values=px), torch.tensor(y).float()[:, None]
def loader(ids, bs, **k): return DataLoader(DS(ids), bs, collate_fn=collate, num_workers=0 if SMOKE else 2, pin_memory=DEV == 'cuda', **k)
to = lambda d: {k: v.to(DEV, non_blocking=True) for k, v in d.items()}
@torch.no_grad()
def predict(m, ids):
    m.eval(); return np.concatenate([torch.sigmoid(m(**to(a), clip_inputs=to(c))[0]).float().cpu().numpy()[:, 0] for a, c, _ in loader(ids, 32)])
def run(seed):
    from sklearn.metrics import roc_auc_score
    if os.path.exists(f'{RES}/mimoe_s{seed}.json'): print('skip', seed); return
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    tr, va = SPL[f'train_{seed}'], SPL[f'val_{seed}']; ytr, yva = [rows.loc[[str(i) for i in x]].label.values for x in (tr, va)]
    real = 1 - ytr.mean(); crit = nn.BCEWithLogitsLoss(torch.tensor(real / ytr.mean()).float()).to(DEV)
    m = Vimoe_V2(dataset='gossip', batch_size=BS, thresh=real, agr_threshold=.3, sem_threshold=.3).to(DEV)
    G = {'enc': [], 'fast': [], 'int': []}
    for k, v in m.named_parameters():
        if v.requires_grad: G['enc' if ('image_model' in k or 'text_model' in k) else 'int' if 'interaction' in k else 'fast'].append(v)
    dl = loader(tr, BS, shuffle=True, drop_last=True); T = int(len(dl) * EPOCHS * 1.1)
    opt = {k: torch.optim.AdamW(G[k], lr=lr, betas=(.9, .999), weight_decay=.01) for k, lr in (('enc', 1e-5), ('fast', 5e-5), ('int', INT_LR))}
    sch = {k: torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=T) for k, o in opt.items()}; wu = {k: warmup.UntunedLinearWarmup(o) for k, o in opt.items()}
    best, st, bad, cur, t0 = (-1, -1), None, 0, [], time.time()
    for ep in range(EPOCHS):
        tot = 0; m.eval()                                                   # the released loop trains in eval mode (dropout off)
        for a, c, y in dl:
            for o in opt.values(): o.zero_grad(set_to_none=True)
            for j in range(0, len(y), MICRO):
                sl = lambda d: to({k: v[j:j + MICRO] for k, v in d.items()}); yy = y[j:j + MICRO].to(DEV); w = len(yy) / len(y)
                mix, im, tx, li = m(**sl(a), clip_inputs=sl(c)); loss = crit(mix, yy) + (crit(im, yy) + crit(tx, yy)) / 2 + INT_BETA * li
                (loss * w).backward(); tot += loss.item() * w
            nn.utils.clip_grad_norm_(m.parameters(), 1)
            for k, o in opt.items():
                if k != 'enc' or ep >= FT_FROM: o.step()
            for k in opt:
                with wu[k].dampening(): sch[k].step()
        pv = predict(m, va); ac = {n: float(((pv >= t) == yva).mean()) for n, t in (('0.5', .5), ('authors', real))}; au = roc_auc_score(yva, pv); sc = (max(ac.values()), au)
        cur.append(dict(epoch=ep, loss=tot / len(dl), val_auc=au, **ac)); print(f's{seed} ep{ep} loss {tot / len(dl):.4f} val {ac} auc {au:.4f} {time.time() - t0:.0f}s', flush=True)
        if not np.isfinite(tot): raise SystemExit('non-finite loss')
        if sc > best: best, bad, thr, st = sc, 0, (max(ac, key=ac.get)), {k: v.detach().cpu().clone() for k, v in m.state_dict().items() if not k.startswith('positional')}
        else:
            bad += 1
            if bad >= PAT and ep + 1 >= MIN_EP: break
    m.load_state_dict(st, strict=False)
    for pre, ids in (('probs_val_', va), ('probs_', SPL['test']), ('probs_snopes_', sn.id), ('probs_me_', me.id)): np.save(f'{RES}/{pre}mimoe_s{seed}.npy', predict(m, list(ids)))
    json.dump(dict(seed=seed, threshold_rule=thr, thresholds={'0.5': .5, 'authors': float(real)}, best_val=best, curve=cur, train_minutes=(time.time() - t0) / 60, commit='002e7478'), open(f'{RES}/mimoe_s{seed}.json', 'w'), indent=1)
    print(f's{seed} DONE', flush=True); del m, opt; torch.cuda.empty_cache()
for s in sys.argv[2:]: run(int(s))
