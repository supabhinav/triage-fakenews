# Second LLM family (limitation: all knowledge experts are Qwen). Same zero-shot prompts + next-token Yes/No scoring
# as score_llm.py. Default microsoft/phi-4 (14B, MIT, ungated), 4-bit NF4 on one T4.
# usage: LLM2_MID=microsoft/phi-4 LLM2_TAG=phi4 python score_llm_family.py   -> results/llm2_{tag}_{ds}_{prompt}.csv (+ AUC lines)
import os, sys, time, gc, glob, shutil
os.environ.setdefault('HF_HOME', '/tmp/hf')
import numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
W = os.environ.get('FND_WORK', 'work'); DATA, RES = f'{W}/data', f'{W}/results'
MID = os.environ.get('LLM2_MID', 'microsoft/phi-4'); TAG = os.environ.get('LLM2_TAG', 'phi4')
CLAIM = ('Claim: "{t}"\nBased on scientific and medical facts and your knowledge of the world, '
         'is this claim true? Answer with only Yes or No.')
TFACT = ('You are a professional fact-checker. A post makes this claim: "{t}"\n'
         'Would you rate it True or Mostly True (not false, misleading, satire or miscaptioned)? Answer with only Yes or No.')
TP = {'fact': TFACT, 'claim': CLAIM}
sn = pd.read_csv(f'{DATA}/snopes_clean.csv'); sn['id'] = sn.id.astype(str)
me = pd.read_csv(f'{DATA}/mediaeval_clean.csv'); me['id'] = me.id.astype(str)
fd = pd.read_csv(f'{DATA}/fakeddit_clean.csv'); fd['id'] = fd.id.astype(str); fd = fd[fd.split.isin(['validation','val'])].reset_index(drop=True)
JOBS = [('snopes', sn, 'fact'), ('snopes', sn, 'claim'), ('me', me, 'fact'), ('me', me, 'claim'), ('fakeddit', fd, 'fact')]
q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=getattr(torch, os.environ.get('LLM2_CDT', 'float16')))
model = AutoModelForCausalLM.from_pretrained(MID, device_map={'': 0}, quantization_config=q, low_cpu_mem_usage=True, torch_dtype=getattr(torch, os.environ.get('LLM2_CDT', 'float16'))).eval()
tok = AutoTokenizer.from_pretrained(MID)
def tid(s):
    v = tok.encode(s, add_special_tokens=False); return v[0]
YN = [tid('Yes'), tid('No')]; print('YN ids', YN, tok.convert_ids_to_tokens(YN), flush=True)
@torch.no_grad()
def score(n, text):
    chat = tok.apply_chat_template([{'role': 'user', 'content': TP[n].format(t=str(text)[:1500])}], tokenize=False, add_generation_prompt=True)
    enc = tok(chat, return_tensors='pt', add_special_tokens=False).to('cuda:0')
    p = 1 - torch.softmax(model(**enc).logits[0, -1].float()[YN], 0)[0].item()
    return p if np.isfinite(p) else 0.5
for ds, fr, n in JOBS:
    out = f'{RES}/llm2_{TAG}_{ds}_{n}.csv'
    if os.path.exists(out) and len(pd.read_csv(out)) == len(fr): print(ds, n, 'cached', flush=True); continue
    t0 = time.time(); P = []
    for k, t in enumerate(fr.text.fillna('')):
        P.append(score(n, t))
        if k % 500 == 0: print(f'  {ds} {n} {k}/{len(fr)} {time.time()-t0:.0f}s', flush=True)
    o = fr[['id', 'label'] + (['en'] if 'en' in fr else [])].copy(); o['p_fake'] = P; o.to_csv(out, index=False)
    e = o[o.en == 1] if 'en' in o else o
    a = roc_auc_score(e.label, e.p_fake); acc = ((e.p_fake > .5) == e.label).mean()
    line = f'{TAG} {ds} {n} AUC {a:.3f} acc {acc:.3f} n {len(e)} ({time.time()-t0:.0f}s)'
    print(line, flush=True); open(f'{RES}/llm2_{TAG}_auc.txt', 'a').write(line + '\n')
del model; gc.collect(); torch.cuda.empty_cache(); print('LLM2 ALL DONE', flush=True)
