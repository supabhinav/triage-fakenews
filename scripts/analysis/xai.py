# Explainability for the strongest single model (CLIP ViT-L/14-336 LoRA, seed 0, 4k regime) on the Fakeddit test set.
# (1) Grad-CAM on the penultimate vision block (last block's patch tokens get no gradient from the CLS pooler) (24x24 patches) + gradient x input on text token embeddings.
# (2) Faithfulness (deletion): mask the top-20% CAM patches vs 20% random patches; drop the top-2 attributed words vs 2 random words.
# (3) Modality attribution: 2-player Shapley value of image vs text per post (blank image = gray, blank text = '').
# (4) Figure: 8 examples (2 TP, 2 TN, 2 FP, 2 FN, most confident) with CAM overlays and coloured title tokens.
import os, json, random, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image, ImageFile
from transformers import AutoModel, AutoProcessor
from peft import LoraConfig, get_peft_model
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
ImageFile.LOAD_TRUNCATED_IMAGES = True
W = os.environ.get('FND_WORK', 'work'); DATA, RES, CK = f'{W}/data', f'{W}/results', f'{W}/ckpt'; os.makedirs(f'{RES}/xai', exist_ok=True)
df = pd.read_csv(f'{DATA}/fakeddit_clean.csv'); df['id'] = df.id.astype(str); df['text'] = df.text.fillna('').astype(str)
SPL = json.load(open(f'{DATA}/splits.json')); TE = [str(i) for i in SPL['test']]; row = df.set_index('id').loc[TE]
MID = 'openai/clip-vit-large-patch14-336'; proc = AutoProcessor.from_pretrained(MID)
base = AutoModel.from_pretrained(MID, torch_dtype=torch.float32)
pm = get_peft_model(base, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.1, target_modules=['q_proj', 'v_proj'], bias='none'))
head = nn.Sequential(nn.Linear(3 * base.config.projection_dim, 512), nn.GELU(), nn.Dropout(0.2), nn.Linear(512, 1))
class M(nn.Module):
    def __init__(s): super().__init__(); s.m, s.head = pm, head
M_ = M(); sd = torch.load(f'{CK}/clipLme_lora_s0.pt', map_location='cpu'); r = M_.load_state_dict({k: v.float() for k, v in sd.items()}, strict=False)
assert not r.unexpected_keys; M_ = M_.cuda().eval(); B = M_.m.base_model.model
ACT = {}
def hk(name):
    def f(mod, inp, out):
        o = out[0] if isinstance(out, tuple) else out
        if o.grad_fn is None: o.requires_grad_(True)
        else: o.retain_grad()
        ACT[name] = o
    return f
B.vision_model.encoder.layers[-2].register_forward_hook(hk('vis')); B.text_model.embeddings.register_forward_hook(hk('txt'))
def fwd(px, ids, am):
    with torch.autocast('cuda', dtype=torch.float16):
        v = B.visual_projection(B.vision_model(pixel_values=px).pooler_output).float(); t = B.text_projection(B.text_model(input_ids=ids, attention_mask=am).pooler_output).float()
        v, t = F.normalize(v, dim=-1), F.normalize(t, dim=-1); return M_.head(torch.cat([v, t, v * t], 1)).squeeze(-1).float()
def load(p):
    try: return Image.open(p).convert('RGB')
    except Exception: return Image.new('RGB', (336, 336))
GRAY = Image.new('RGB', (336, 336), (128, 128, 128))
def enc(ims, txs):
    e = proc(text=list(txs), images=list(ims), padding=True, max_length=77, truncation=True, return_tensors='pt')
    return e['pixel_values'].cuda(), e['input_ids'].cuda(), e['attention_mask'].cuda()
@torch.no_grad()
def prob(ims, txs):
    px, ids, am = enc(ims, txs); return torch.sigmoid(fwd(px, ids, am)).cpu().numpy()
def explain(ims, txs):
    px, ids, am = enc(ims, txs); logit = fwd(px, ids, am); M_.zero_grad(); logit.sum().backward()
    a, g = ACT['vis'].float(), ACT['vis'].grad.float()           # [B, 1+576, 1024]
    sg = torch.where(logit.detach() >= 0, 1., -1.).view(-1, 1)  # orient CAM toward the predicted class
    w = g[:, 1:].mean(1, keepdim=True); cam = F.relu(sg * (w * a[:, 1:]).sum(-1)).reshape(-1, 24, 24)
    tok = (ACT['txt'].grad.float() * ACT['txt'].float()).sum(-1)  # gradient x input per token (signed: + pushes toward fake)
    return torch.sigmoid(logit).detach().cpu().numpy(), cam.detach().cpu().numpy(), tok.detach().cpu().numpy(), ids.cpu().numpy(), am.cpu().numpy()
rng = np.random.default_rng(0); IDX = rng.choice(len(TE), 600, replace=False)
rec = []
for k in range(0, len(IDX), 8):
    b = IDX[k:k + 8]; ims = [load(row.image_path.iloc[i]) for i in b]; txs = [row.text.iloc[i] for i in b]
    p, cam, tok, ids, am = explain(ims, txs); pred = (p >= .5).astype(int)
    # image deletion: gray-out patches (in pixel space of the 336 crop) -> re-encode via masked pixel_values
    px, ids_, am_ = enc(ims, txs)
    def masked(sel):
        m = torch.ones(len(b), 1, 24, 24, device='cuda'); flat = m.view(len(b), -1)
        for j, s_ in enumerate(sel): flat[j, s_] = 0
        m = F.interpolate(m, size=336, mode='nearest'); return px * m
    q = int(0.2 * 576); top = [np.argsort(-c.ravel())[:q] for c in cam]; rnd = [rng.choice(576, q, replace=False) for _ in cam]; bot = [np.argsort(c.ravel())[:q] for c in cam]
    with torch.no_grad(): p_top = torch.sigmoid(fwd(masked(top), ids_, am_)).cpu().numpy(); p_rnd = torch.sigmoid(fwd(masked(rnd), ids_, am_)).cpu().numpy(); p_bot = torch.sigmoid(fwd(masked(bot), ids_, am_)).cpu().numpy()
    # text deletion: drop top-2 words by attribution toward the predicted class vs 2 random words
    t_top, t_rnd, words = [], [], []
    for j, i in enumerate(b):
        toks = proc.tokenizer.convert_ids_to_tokens(ids[j][am[j] == 1]); sc = tok[j][am[j] == 1] * (1 if pred[j] else -1)
        wl, ws, cur, cs = [], [], '', 0.0
        for t_, s_ in zip(toks[1:-1], sc[1:-1]):
            if t_.endswith('</w>'): wl.append(cur + t_[:-4]); ws.append(cs + s_); cur, cs = '', 0.0
            else: cur += t_; cs += s_
        words.append((wl, ws))
        if len(wl) >= 4:
            o = np.argsort(-np.array(ws)); kt = set(o[:2]); kr = set(rng.choice(len(wl), 2, replace=False))
            t_top.append(' '.join(w for n, w in enumerate(wl) if n not in kt)); t_rnd.append(' '.join(w for n, w in enumerate(wl) if n not in kr))
        else: t_top.append(None); t_rnd.append(None)
    ok = [j for j in range(len(b)) if t_top[j] is not None]
    pt_top = np.full(len(b), np.nan); pt_rnd = np.full(len(b), np.nan)
    if ok:
        pt_top[ok] = prob([ims[j] for j in ok], [t_top[j] for j in ok]); pt_rnd[ok] = prob([ims[j] for j in ok], [t_rnd[j] for j in ok])
    # Shapley modality attribution
    pI_ = prob([GRAY] * len(b), txs); p_T = prob(ims, [''] * len(b)); p__ = prob([GRAY] * len(b), [''] * len(b))
    for j, i in enumerate(b):
        conf = lambda x: x if pred[j] else 1 - x
        rec.append(dict(i=int(i), id=TE[i], y=int(row.label.iloc[i]), p=float(p[j]), pred=int(pred[j]),
                        del_img_top=float(conf(p[j]) - conf(p_top[j])), del_img_rnd=float(conf(p[j]) - conf(p_rnd[j])), del_img_bot=float(conf(p[j]) - conf(p_bot[j])),
                        del_txt_top=float(conf(p[j]) - conf(pt_top[j])) if j in ok else np.nan, del_txt_rnd=float(conf(p[j]) - conf(pt_rnd[j])) if j in ok else np.nan,
                        phi_img=float(0.5 * ((p[j] - p_T[j]) + (pI_[j] - p__[j]))), phi_txt=float(0.5 * ((p[j] - pI_[j]) + (p_T[j] - p__[j]))),
                        words=json.dumps([words[j][0], [float(x) for x in words[j][1]]])))
        np.save(f'{RES}/xai/cam_{TE[i]}.npy', cam[j])
    if k % 80 == 0: print('xai', k, flush=True)
R = pd.DataFrame(rec); R.to_csv(f'{RES}/xai_records.csv', index=False)
R['correct'] = R.y == R.pred; R['abs_img'] = R.phi_img.abs(); R['abs_txt'] = R.phi_txt.abs(); R['img_share'] = R.abs_img / (R.abs_img + R.abs_txt + 1e-9)
S = {'n': len(R), 'acc': float(R.correct.mean()),
     'del_img_top_mean': R.del_img_top.mean(), 'del_img_rnd_mean': R.del_img_rnd.mean(), 'del_img_bot_mean': R.del_img_bot.mean(), 'del_txt_top_mean': R.del_txt_top.mean(), 'del_txt_rnd_mean': R.del_txt_rnd.mean(),
     'img_share_mean': R.img_share.mean(), 'img_share_by_label': R.groupby('y').img_share.mean().to_dict(), 'img_share_by_correct': R.groupby('correct').img_share.mean().to_dict(),
     'phi_img_mean': R.phi_img.mean(), 'phi_txt_mean': R.phi_txt.mean()}
from scipy.stats import wilcoxon
S['p_img_top_vs_rnd'] = float(wilcoxon(R.del_img_top, R.del_img_rnd).pvalue); S['p_img_top_vs_bot'] = float(wilcoxon(R.del_img_top, R.del_img_bot).pvalue); t = R.dropna(subset=['del_txt_top'])
S['p_txt_top_vs_rnd'] = float(wilcoxon(t.del_txt_top, t.del_txt_rnd).pvalue)
json.dump(S, open(f'{RES}/xai_summary.json', 'w'), indent=1, default=float); print('XAI SUMMARY', json.dumps(S, default=float), flush=True)
# top words by mean attribution toward fake / real (words seen >= 8 times)
from collections import defaultdict
acc = defaultdict(list)
for _, r_ in R.iterrows():
    wl, ws = json.loads(r_.words); sgn = 1 if r_.pred else -1
    for w, s_ in zip(wl, ws): acc[w.lower()].append(s_ * sgn)
TW = pd.DataFrame([(w, np.mean(v), len(v)) for w, v in acc.items() if len(v) >= 8], columns=['word', 'mean_attr_to_fake', 'n']).sort_values('mean_attr_to_fake')
TW.to_csv(f'{RES}/xai_word_attr.csv', index=False); print('toward REAL', TW.head(12).word.tolist(), '\ntoward FAKE', TW.tail(12).word.tolist()[::-1], flush=True)
# figure
pick = []
for y_, pr_ in ((1, 1), (0, 0), (0, 1), (1, 0)):
    sub = R[(R.y == y_) & (R.pred == pr_)].copy(); sub['c'] = (sub.p - .5).abs(); pick += sub.sort_values('c', ascending=False).head(2).to_dict('records')
fig, ax = plt.subplots(2, 4, figsize=(18, 10))
for a, r_ in zip(ax.ravel(), pick):
    im = load(row.image_path.iloc[r_['i']]); e = proc.image_processor(im, return_tensors='pt')['pixel_values'][0]
    img = (e.permute(1, 2, 0).numpy() * np.array(proc.image_processor.image_std) + np.array(proc.image_processor.image_mean)).clip(0, 1)
    cam = np.load(f"{RES}/xai/cam_{r_['id']}.npy"); cam = np.kron(cam / (cam.max() + 1e-9), np.ones((14, 14)))
    a.imshow(img); a.imshow(cam, cmap='jet', alpha=0.4); a.axis('off')
    wl, ws = json.loads(r_['words']); top = [wl[n] for n in np.argsort(-np.array(ws))[:3]] if wl else []
    kind = {(1, 1): 'TP', (0, 0): 'TN', (0, 1): 'FP', (1, 0): 'FN'}[(r_['y'], r_['pred'])]
    title = row.text.iloc[r_['i']][:70]
    a.set_title(f"{kind} p(fake)={r_['p']:.2f} | img share {abs(r_['phi_img'])/(abs(r_['phi_img'])+abs(r_['phi_txt'])+1e-9):.2f}\n\"{title}\"\ntop words: {', '.join(top)}", fontsize=9)
plt.tight_layout(); plt.savefig(f'{RES}/xai_examples.png', dpi=110); print('XAI DONE', flush=True)
