# Variant of snopes_text_lora.py: cv5 only, seeds from TL_SEEDS, OOF probs + ids saved per seed (results/xdom_textlora_{tag}.npz).
# Snopes-tuned text fact-checker: Qwen2.5-7B-Instruct (fp16, split over 2 T4s) + LoRA r16 on the claim text only.
# Protocols (all on the 412-claim Snopes set, p_fake = p(No) to "is this claim true?"):
#   cv5 : 5-fold stratified CV, repeated for seeds 0-2 (train ~330, test ~82 per fold)
#   k100: train on 100 random claims (seeded, same draw as the mixed-domain QVL run: rng(100+seed)), test on the other 312
# Zero-shot scores with the same prompt are saved for paired comparison. Output: results/snopes_textlora.csv + probs npz.
import os, json, time, numpy as np, pandas as pd, torch, torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, precision_score, recall_score
W = os.environ.get('FND_WORK', 'work'); RES = f'{W}/results'; MID = os.environ.get('TL_MID', 'Qwen/Qwen2.5-7B-Instruct'); EP = int(os.environ.get('TL_EP', 3))
sn = pd.read_csv(f'{W}/data/snopes_clean.csv'); sn['id'] = sn.id.astype(str); y = sn.label.values; texts = sn.text.fillna('').astype(str).tolist()
tok = AutoTokenizer.from_pretrained(MID); tok.padding_side = 'left'
YES, NO = tok.encode('Yes', add_special_tokens=False)[0], tok.encode('No', add_special_tokens=False)[0]
P = ('You are a professional fact-checker. A post makes this claim:\n"{t}"\n'
     'Based on scientific and medical facts and your knowledge of the world, is this claim true? Answer with only Yes or No.')
def chat(t): return tok.apply_chat_template([{'role': 'user', 'content': P.format(t=' '.join(t.split())[:400])}], tokenize=False, add_generation_prompt=True)
CH = [chat(t) for t in texts]
if torch.cuda.device_count() >= 2:
    model = AutoModelForCausalLM.from_pretrained(MID, torch_dtype=torch.float16, device_map='auto', max_memory={0: '13GiB', 1: '14GiB'}, low_cpu_mem_usage=True)
else:  # single 16 GB GPU (P100): 4-bit NF4 base + fp16 compute (QLoRA)
    from transformers import BitsAndBytesConfig
    model = AutoModelForCausalLM.from_pretrained(MID, quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True), torch_dtype=torch.float16, device_map={'': 0}, low_cpu_mem_usage=True)
print('GPUs', torch.cuda.device_count(), torch.cuda.get_device_name(0), flush=True)
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False}); model.enable_input_require_grads(); model.config.use_cache = False
model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']))
lora = [p for p in model.parameters() if p.requires_grad]
for p in lora: p.data = p.data.float()
init = [p.detach().clone() for p in lora]
def two(idx):
    e = tok([CH[i] for i in idx], return_tensors='pt', padding=True).to('cuda:0')
    z = model(**e).logits[:, -1, :].float(); return torch.stack([z[:, NO], z[:, YES]], 1)  # class 1 = fake = "No"
@torch.no_grad()
def predict(idx):
    model.eval(); out = []
    for b in range(0, len(idx), 16):
        with torch.autocast('cuda', dtype=torch.float16): out.append(torch.softmax(two(idx[b:b + 16]), 1)[:, 1].cpu())
    return np.nan_to_num(torch.cat(out).numpy(), nan=.5)
def train(idx, seed):
    for p, q in zip(lora, init): p.data.copy_(q)
    torch.manual_seed(seed); rng = np.random.default_rng(seed); opt = torch.optim.AdamW(lora, lr=1e-4); sc = torch.amp.GradScaler('cuda'); model.train()
    steps = EP * int(np.ceil(len(idx) / 8)); k = 0
    for ep in range(EP):
        perm = rng.permutation(idx)
        for b in range(0, len(perm), 8):
            bi = perm[b:b + 8]
            with torch.autocast('cuda', dtype=torch.float16): loss = F.cross_entropy(two(list(bi)), torch.tensor(y[bi]).cuda())
            if not torch.isfinite(loss): continue
            for g in opt.param_groups: g['lr'] = 1e-4 * 0.5 * (1 + np.cos(np.pi * k / steps))
            sc.scale(loss).backward(); sc.unscale_(opt); torch.nn.utils.clip_grad_norm_(lora, 1.0); sc.step(opt); sc.update(); opt.zero_grad(set_to_none=True); k += 1
def met(yy, p):
    yp = (p >= .5).astype(int); return dict(acc=accuracy_score(yy, yp), P=precision_score(yy, yp, zero_division=0), R=recall_score(yy, yp, zero_division=0), F1=f1_score(yy, yp, zero_division=0), AUC=roc_auc_score(yy, p))
allidx = np.arange(len(sn)); t0 = time.time()
with model.disable_adapter(): pz = predict(list(allidx))
print('zero-shot', {k: round(v, 4) for k, v in met(y, pz).items()}, f'{time.time()-t0:.0f}s', flush=True)
rows, store = [], {'zero': pz}
TAG = os.environ.get('TL_TAG', 'q7b'); SEEDS = [int(x) for x in os.environ.get('TL_SEEDS', '0,1,2,3,4').split(',')]; store['ids'] = sn.id.values.astype(str)
for seed in SEEDS:
    oof = np.zeros(len(sn))
    for f, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(allidx, y)):
        train(tr, seed * 10 + f); oof[te] = predict(list(te)); print(f'cv5 seed {seed} fold {f} done {time.time()-t0:.0f}s', flush=True)
    store[f'cv5_s{seed}'] = oof; rows.append({'protocol': 'cv5', 'seed': seed, 'n_test': len(sn), **met(y, oof), **{f'zs_{k}': v for k, v in met(y, pz).items()}})
    np.savez(f'{RES}/xdom_textlora_{TAG}.npz', **store)
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(f'{RES}/xdom_textlora_{TAG}.csv', index=False); np.savez(f'{RES}/xdom_textlora_{TAG}.npz', **store)
print(pd.DataFrame(rows).groupby('protocol').mean(numeric_only=True).round(4).to_string()); print('TEXTLORA DONE')
