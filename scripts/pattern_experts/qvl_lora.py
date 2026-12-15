# LoRA fine-tune Qwen2.5-VL-3B-Instruct as a Yes/No fake-news classifier on Fakeddit (per-seed split), then score
# val / Fakeddit test / Snopes / MediaEval. p_fake = softmax(logit[Yes], logit[No]) at the answer position.
# usage: CUDA_VISIBLE_DEVICES=0 python qvl_lora.py <seed> [<seed> ...]   env: SMOKE=1 (tiny run), QVL_EP, QVL_MAXPIX, MAX_MIN
import os, sys, json, time, math, random
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from PIL import Image, ImageFile
from torch.utils.data import Dataset, DataLoader
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from peft import LoraConfig, get_peft_model
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
ImageFile.LOAD_TRUNCATED_IMAGES = True
W = os.environ.get('FND_WORK', 'work'); DATA, RES, CK = f'{W}/data', f'{W}/results', f'{W}/ckpt'; os.makedirs(CK, exist_ok=True)
SMOKE = os.environ.get('SMOKE') == '1'; NTR = int(os.environ.get('QVL_N', 0))
TAG = (f'sc{NTR}_' if NTR else '') + os.environ.get('QVL_TAG', 'qvl3b_lora') + ('_smoke' if SMOKE else '')
EVAL_EVERY = int(os.environ.get('QVL_EVAL', 0))  # optimizer-free: eval on val every N micro-steps (0 = only at epoch end)
MID = os.environ.get('QVL_MID', 'Qwen/Qwen2.5-VL-3B-Instruct')
EP = int(os.environ.get('QVL_EP', 2)); BS, ACC, LR, R = int(os.environ.get('QVL_BS', 4)), int(os.environ.get('QVL_ACC', 4)), 1e-4, 16
MAXPIX = int(os.environ.get('QVL_MAXPIX', 256)); MAX_MIN = float(os.environ.get('MAX_MIN', 150))
df = pd.read_csv(f'{DATA}/fakeddit_clean.csv'); sn = pd.read_csv(f'{DATA}/snopes_clean.csv'); me = pd.read_csv(f'{DATA}/mediaeval_clean.csv')
for x in (df, sn, me): x['id'] = x.id.astype(str); x['text'] = x.text.fillna('').astype(str)
SPL = json.load(open(f'{DATA}/splits.json'))
_miss = (~df.image_path.astype(str).map(os.path.exists)).mean()
assert _miss < 0.01, f'{_miss:.1%} of Fakeddit images missing: run scripts/data/prepare_data.py first (see scripts/data/prepare_data.py)'
FR = [df, sn, me]
if NTR:
    SC = json.load(open(f'{DATA}/scale_splits.json')); new = pd.read_csv(f'{DATA}/fd20k.csv'); new['id'] = new.id.astype(str); new['text'] = new.text.fillna('').astype(str); FR.append(new)
    _m2 = (~new.image_path.astype(str).map(os.path.exists)).mean(); assert _m2 < 0.02, f'{_m2:.1%} of fd20k images missing'
rows = pd.concat([x[['id', 'text', 'label', 'image_path']] for x in FR]).drop_duplicates('id').set_index('id')
proc = AutoProcessor.from_pretrained(MID, min_pixels=64 * 28 * 28, max_pixels=MAXPIX * 28 * 28); proc.tokenizer.padding_side = 'left'
YES = proc.tokenizer.encode('Yes', add_special_tokens=False)[0]; NO = proc.tokenizer.encode('No', add_special_tokens=False)[0]
Q = ('Here is a social media post with an image.\nPost text: "{t}"\n'
     'Is this post fake or misleading (for example satire, a manipulated or photoshopped image, a false connection between image and text, '
     'or a false claim)? Answer Yes or No.')
def prompt(t):
    t = ' '.join(str(t).split())[:300]
    msg = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': Q.format(t=t)}]}]
    return proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
def metrics(y, p):
    y = np.asarray(y); yp = (np.asarray(p) >= 0.5).astype(int)
    return dict(acc=accuracy_score(y, yp), precision=precision_score(y, yp, zero_division=0), recall=recall_score(y, yp, zero_division=0),
                f1=f1_score(y, yp, zero_division=0), macro_f1=f1_score(y, yp, average='macro', zero_division=0), auc=roc_auc_score(y, p))
class DS(Dataset):
    def __init__(self, ids): self.r = rows.loc[[str(i) for i in ids]].reset_index(drop=True)
    def __len__(self): return len(self.r)
    def __getitem__(self, i):
        r = self.r.iloc[i]
        try: im = Image.open(r.image_path).convert('RGB'); im.thumbnail((768, 768))
        except Exception: im = Image.new('RGB', (224, 224))
        return im, prompt(r.text), int(r.label)
def collate(b):
    im, tx, y = zip(*b)
    e = proc(text=list(tx), images=list(im), padding=True, return_tensors='pt')
    return dict(e), torch.tensor(y)
def logits2(model, enc):
    enc = {k: v.cuda(non_blocking=True) for k, v in enc.items()}
    try: out = model(**enc, use_cache=False, logits_to_keep=1)
    except TypeError: out = model(**enc, use_cache=False)
    z = out.logits[:, -1, :]
    return torch.stack([z[:, YES], z[:, NO]], 1).float()  # class 0 = Yes (fake), class 1 = No (real)
@torch.no_grad()
def predict(model, ids, bs=8):
    model.eval(); P = []
    for enc, _ in DataLoader(DS(ids), bs, collate_fn=collate, num_workers=3):
        with torch.autocast('cuda', dtype=torch.float16): P.append(torch.softmax(logits2(model, enc), 1)[:, 0].cpu())
    return np.nan_to_num(torch.cat(P).numpy(), nan=0.5)
def run(seed):
    name = f'{TAG}_s{seed}'
    if os.path.exists(f'{RES}/{name}.json'): print('skip', name, flush=True); return
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    tr = list(SC[f'train_{NTR}_{seed}']) if NTR else list(SPL[f'train_{seed}']); va = list(SPL[f'val_{seed}']); te = list(SPL['test']); snid, meid = sn.id.tolist(), me.id.tolist()
    TRF = os.environ.get('QVL_TRIDS'); XD = int(os.environ.get('QVL_XD', 0)); XSC = os.environ.get('QVL_XSC'); xd_ids = []
    if TRF: tr = [str(i) for i in json.load(open(TRF))[str(seed)]]
    if XD:  # mixed-domain: add XD Snopes + XD MediaEval-EN posts to training (they are excluded from cross-domain eval later)
        r_ = np.random.default_rng(100 + seed); mpool = me[me.en == 1].copy()
        if 'event' not in mpool.columns: mpool['event'] = mpool.image_id.astype(str).str.rsplit('_', n=1).str[0]
        if os.environ.get('QVL_XDEV'):  # event-disjoint: ME training posts only from even-indexed events; eval on odd-indexed events
            evs = sorted(mpool.event.astype(str).unique()); mpool = mpool[mpool.event.astype(str).isin(evs[0::2])]
        xd_ids = [str(i) for i in r_.choice(sn.id.values, XD, replace=False)] + [str(i) for i in r_.choice(mpool.id.values, min(XD, len(mpool)), replace=False)]
        tr = tr + xd_ids; json.dump(xd_ids, open(f'{RES}/xd_ids_{name}.json', 'w'))
    print(name, 'train posts', len(tr), flush=True)
    if SMOKE: tr, va, te, snid, meid = tr[:48], va[:24], te[:24], snid[:16], meid[:16]
    yva = rows.loc[[str(i) for i in va]].label.values
    base = Qwen2_5_VLForConditionalGeneration.from_pretrained(MID, torch_dtype=torch.float16, device_map=os.environ.get('QVL_DMAP', 'cuda'), low_cpu_mem_usage=True, **({'max_memory': {0: '12GiB', 1: '14GiB'}} if os.environ.get('QVL_DMAP') == 'auto' else {}), attn_implementation='sdpa')
    base.config.use_cache = False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False}); base.enable_input_require_grads()
    cfg = LoraConfig(r=R, lora_alpha=2 * R, lora_dropout=0.05, bias='none',
                     target_modules=r'^(?!.*visual).*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$')
    model = get_peft_model(base, cfg)
    lora = [p for n, p in model.named_parameters() if p.requires_grad]
    for p in lora: p.data = p.data.float()
    print(name, 'trainable', sum(p.numel() for p in lora), 'YES/NO ids', YES, NO, flush=True)
    t0 = time.time(); pv0 = predict(model, va); m0 = metrics(yva, pv0)
    print(f'{name} zero-shot val acc {m0["acc"]:.4f} auc {m0["auc"]:.4f} ({time.time()-t0:.0f}s, {(time.time()-t0)/len(va):.3f}s/post)', flush=True)
    opt = torch.optim.AdamW(lora, lr=LR, weight_decay=0.0)
    tl = DataLoader(DS(tr), BS, shuffle=True, collate_fn=collate, num_workers=3, drop_last=True)
    steps = max(1, EP * len(tl) // ACC); warm = max(1, int(0.05 * steps))
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1, s / steps))))
    scaler = torch.amp.GradScaler('cuda'); best, state, curve, t0, stop, nbad = -1, None, [{'epoch': -1, **m0}], time.time(), False, 0
    for ep in range(EP):
        model.train(); tot, n = 0, 0
        for k, (enc, y) in enumerate(tl):
            with torch.autocast('cuda', dtype=torch.float16):
                loss = F.cross_entropy(logits2(model, enc), (1 - y).cuda()) / ACC  # fake (1) -> Yes (0)
            if not torch.isfinite(loss): nbad += 1; print(f'{name} non-finite loss at step {k}, batch skipped ({nbad} so far)', flush=True)
            else: scaler.scale(loss).backward(); tot += loss.item() * ACC; n += 1
            if (k + 1) % ACC == 0:
                scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(lora, 1.0); scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sch.step()
            if k % 50 == 0: print(f'{name} ep{ep} step {k}/{len(tl)} loss {tot/n:.4f} {time.time()-t0:.0f}s', flush=True)
            if EVAL_EVERY and (k + 1) % EVAL_EVERY == 0 and k + 1 < len(tl):
                pv = predict(model, va); mv = metrics(yva, pv); curve.append({'epoch': ep + (k + 1) / len(tl), 'loss': tot / n, **mv}); model.train()
                print(f'{name} ep{ep} step {k+1} val acc {mv["acc"]:.4f} macroF1 {mv["macro_f1"]:.4f} auc {mv["auc"]:.4f} ({time.time()-t0:.0f}s)', flush=True)
                if mv['auc'] > best: best = mv['auc']; state = {n_: p.detach().cpu().clone() for n_, p in model.named_parameters() if p.requires_grad}
            if (time.time() - t0) / 60 > MAX_MIN: print(f'{name} time guard hit at ep{ep} step {k}', flush=True); stop = True; break
        pv = predict(model, va); mv = metrics(yva, pv); curve.append({'epoch': ep, 'loss': tot / max(n, 1), **mv})
        print(f'{name} ep{ep} val acc {mv["acc"]:.4f} macroF1 {mv["macro_f1"]:.4f} auc {mv["auc"]:.4f} ({time.time()-t0:.0f}s)', flush=True)
        if mv['auc'] > best: best = mv['auc']; state = {n_: p.detach().cpu().clone() for n_, p in model.named_parameters() if p.requires_grad}
        if stop: break
    train_min = (time.time() - t0) / 60
    model.load_state_dict(state, strict=False); torch.save({k: v.half() for k, v in state.items()}, f'{CK}/{name}.pt')
    if XSC:  # score extra ids (out-of-fold predictions for the noisy-label check)
        xs = [str(i) for i in json.load(open(XSC))[str(seed)]]; np.save(f'{RES}/probs_xs_{name}.npy', predict(model, xs)); json.dump(xs, open(f'{RES}/xs_ids_{name}.json', 'w'))
        if os.environ.get('QVL_XSONLY') == '1':
            json.dump({'xs_only': True, 'curve': curve, 'train_minutes': train_min}, open(f'{RES}/{name}.json', 'w')); print(name, 'DONE (xs only)', flush=True)
            del model, base, opt; torch.cuda.empty_cache(); return
    t1 = time.time(); pt = predict(model, te); infer_s = (time.time() - t1) / len(te)
    pv, ps, pm = predict(model, va), predict(model, snid), predict(model, meid)
    for pre, p in (('probs_val_', pv), ('probs_', pt), ('probs_snopes_', ps), ('probs_me_', pm)): np.save(f'{RES}/{pre}{name}.npy', p)
    yte = rows.loc[[str(i) for i in te]].label.values; en = (me.set_index('id').loc[meid].en.values == 1)
    res = {'test': metrics(yte, pt), 'snopes': metrics(rows.loc[snid].label.values, ps), 'me_en': metrics(rows.loc[meid].label.values[en], pm[en]) if en.sum() > 1 else {},
           'val': metrics(yva, pv), 'curve': curve, 'train_minutes': train_min, 'infer_s_per_post': infer_s, 'trainable_params': int(sum(v.numel() for v in state.values())),
           'cfg': dict(mid=MID, ep=EP, bs=BS, acc=ACC, lr=LR, r=R, maxpix=MAXPIX)}
    json.dump(res, open(f'{RES}/{name}.json', 'w'), indent=1)
    print(f'{name} DONE', {s: {k: round(v, 4) for k, v in res[s].items()} for s in ('test', 'snopes', 'me_en')}, flush=True)
    del model, base, opt; torch.cuda.empty_cache()
for s in sys.argv[1:]: run(int(s))
