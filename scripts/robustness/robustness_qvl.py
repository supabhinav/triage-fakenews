# Robustness of Qwen-VL-3B LoRA under the same 9 perturbations as rob.py (identical code for the perturbations).
# usage: CUDA_VISIBLE_DEVICES=0 python qvl_rob.py <seed>  -> results/rob_<cond>_qvl3b_lora_s<seed>.npy
import os, sys, io, json, random, time
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image, ImageFile, ImageFilter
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
SEED_ARG = sys.argv[1] if len(sys.argv) > 1 else None; sys.argv = sys.argv[:1]
import qvl_lora as Q
from transformers import Qwen2_5_VLForConditionalGeneration
from peft import LoraConfig, get_peft_model
seed = int(SEED_ARG or 0); name = f'qvl3b_lora_s{seed}'
base = Qwen2_5_VLForConditionalGeneration.from_pretrained(Q.MID, torch_dtype=torch.float16, device_map='cuda', low_cpu_mem_usage=True, attn_implementation='sdpa')
model = get_peft_model(base, LoraConfig(r=Q.R, lora_alpha=2 * Q.R, lora_dropout=0.05, bias='none', target_modules=r'^(?!.*visual).*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$'))
sd = torch.load(f'{CK}/{name}.pt'); model.load_state_dict(sd, strict=False); model.half().eval()
@torch.no_grad()
def score(pairs, bs=8):
    out = []
    for b in range(0, len(pairs), bs):
        ims, tx = zip(*pairs[b:b + bs]); im2 = []
        for im in ims: im = im.copy(); im.thumbnail((768, 768)); im2.append(im)
        e = Q.proc(text=[Q.prompt(t) for t in tx], images=im2, padding=True, return_tensors='pt')
        with torch.autocast('cuda', dtype=torch.float16): out.append(torch.softmax(Q.logits2(model, dict(e)), 1)[:, 0].cpu())
    return np.nan_to_num(torch.cat(out).numpy(), nan=.5)
for c in COND:
    f = f'{RES}/rob_{c}_qvl3b_lora_s{seed}.npy'
    if os.path.exists(f): continue
    t0 = time.time(); p = score([COND[c](i) for i in range(N)]); np.save(f, p)
    print(c, 'acc', round(float(((p >= .5) == Y).mean()), 4), f'{time.time()-t0:.0f}s', flush=True)
print('QVL ROB DONE')
