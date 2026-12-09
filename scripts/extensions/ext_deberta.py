# DeBERTa-v3-large fine-tune on post title + Qwen-VL caption and/or OCR text (image content as text).
# usage: python ext_deberta.py <mode: cap|ocr|capocr> <seed> [<seed> ...]; outputs results/ext/probs_*deb<mode>_s<seed>.npy
import os, sys, json, time, random
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
W = os.environ.get('FND_WORK', 'work'); DATA, RES = f'{W}/data', f'{W}/results/ext'; EXT = f'{DATA}/ext'; MODE = sys.argv[1]
MID, EPOCHS, PAT, BS, LR = 'microsoft/deberta-v3-large', 5, 2, 16, 1e-5
df = pd.read_csv(f'{DATA}/fakeddit_clean.csv'); df['id'] = df.id.astype(str)
sn = pd.read_csv(f'{DATA}/snopes_clean.csv'); sn['id'] = sn.id.astype(str)
me = pd.read_csv(f'{DATA}/mediaeval_clean.csv'); me['id'] = me.id.astype(str); EN = me.en.values == 1
CAP = dict(pd.read_csv(f'{EXT}/captions_qwen.csv', keep_default_na=False).values); OCR = pd.read_csv(f'{EXT}/ocr.csv', keep_default_na=False).set_index('path').ocr.to_dict()
def aug(t, p):
    t = t if isinstance(t, str) else ''; c, o = CAP.get(p, ''), str(OCR.get(p, '') or '')
    if 'cap' in MODE and c: t += ' [SEP] Image: ' + c
    if 'ocr' in MODE and o: t += ' [SEP] Text in image: ' + o
    return t
for x in (df, sn, me): x['text'] = [aug(t, p) for t, p in zip(x.text, x.image_path)]
SPL = json.load(open(f'{DATA}/splits.json'))
rows = pd.concat([df[['id', 'text', 'label']], sn[['id', 'text', 'label']], me[['id', 'text', 'label']]]).drop_duplicates('id').set_index('id')
tok = AutoTokenizer.from_pretrained(MID)
def metrics(y, p):
    y = np.asarray(y); yp = (np.asarray(p) >= 0.5).astype(int)
    return dict(acc=accuracy_score(y, yp), precision=precision_score(y, yp, zero_division=0), recall=recall_score(y, yp, zero_division=0),
                f1=f1_score(y, yp, zero_division=0), macro_f1=f1_score(y, yp, average='macro', zero_division=0), auc=roc_auc_score(y, p))
def batches(ids, shuffle, seed=0):
    ids = [str(i) for i in ids]
    if shuffle: random.Random(seed).shuffle(ids)
    for k in range(0, len(ids), BS if shuffle else 64):
        b = ids[k:k + (BS if shuffle else 64)]
        tx = [t if isinstance(t, str) else '' for t in rows.loc[b].text]
        e = tok(tx, padding=True, truncation=True, max_length=192, return_tensors='pt')
        yield e, torch.tensor(rows.loc[b].label.values, dtype=torch.long)
@torch.no_grad()
def predict(model, ids):
    model.eval(); P = []
    for e, _ in batches(ids, False):
        with torch.autocast('cuda', dtype=torch.float16):
            P.append(torch.softmax(model(**{k: v.cuda() for k, v in e.items()}).logits.float(), -1)[:, 1].cpu())
    return torch.cat(P).numpy()
def run(seed):
    name = f'deb{MODE}_s{seed}'
    if os.path.exists(f'{RES}/{name}.json'): print('skip', name, flush=True); return
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    tr, va = SPL[f'train_{seed}'], SPL[f'val_{seed}']; yva = rows.loc[[str(i) for i in va]].label.values
    model = AutoModelForSequenceClassification.from_pretrained(MID, num_labels=2, torch_dtype=torch.float32).float().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    nb = (len(tr) + BS - 1) // BS; sch = get_linear_schedule_with_warmup(opt, int(0.1 * nb * EPOCHS), nb * EPOCHS)
    scaler = torch.cuda.amp.GradScaler(); best, bad, state, curve, t0 = -1, 0, None, [], time.time()
    for ep in range(EPOCHS):
        model.train(); tot = 0
        for k, (e, y) in enumerate(batches(tr, True, seed * 100 + ep)):
            opt.zero_grad(); MB = 8  # micro-batches of 8 (gradient accumulation) so batch-16 updates fit with long caption+OCR inputs
            for h in range(0, len(y), MB):
                with torch.autocast('cuda', dtype=torch.float16):
                    loss = F.cross_entropy(model(**{kk: v[h:h + MB].cuda() for kk, v in e.items()}).logits.float(), y[h:h + MB].cuda()) * len(y[h:h + MB]) / len(y)
                scaler.scale(loss).backward(); tot += loss.item()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update(); sch.step()
        pv = predict(model, va); mv = metrics(yva, pv); curve.append({'epoch': ep, 'loss': tot / nb, **mv})
        print(f'{name} ep{ep} loss {tot/nb:.4f} val acc {mv["acc"]:.4f} macroF1 {mv["macro_f1"]:.4f} auc {mv["auc"]:.4f} ({time.time()-t0:.0f}s)', flush=True)
        if mv['macro_f1'] > best:
            best, bad = mv['macro_f1'], 0; state = {n: p.detach().cpu().clone() for n, p in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PAT: break
    model.load_state_dict(state)
    pv, pt, ps, pm = predict(model, va), predict(model, SPL['test']), predict(model, sn.id.tolist()), predict(model, me.id.tolist())
    yte = rows.loc[[str(i) for i in SPL['test']]].label.values
    np.save(f'{RES}/probs_val_{name}.npy', pv); np.save(f'{RES}/probs_{name}.npy', pt); np.save(f'{RES}/probs_snopes_{name}.npy', ps); np.save(f'{RES}/probs_me_{name}.npy', pm)
    res = {'test': metrics(yte, pt), 'snopes': metrics(sn.label.values, ps), 'me': metrics(me.label.values[EN], pm[EN]), 'val': metrics(yva, pv), 'curve': curve, 'minutes': (time.time() - t0) / 60}
    json.dump(res, open(f'{RES}/{name}.json', 'w'), indent=1)
    print(f'{name} DONE test', {k: round(float(v), 4) for k, v in res['test'].items()}, 'snopes', {k: round(float(v), 4) for k, v in res['snopes'].items()}, 'me', {k: round(float(v), 4) for k, v in res['me'].items()}, flush=True)
    del model, opt; torch.cuda.empty_cache()
for s in sys.argv[2:]: run(int(s))
