# GPU scoring for the remaining limitation checks: memorisation (Snopes OLD vs NEW, no evidence), time-filtered evidence (NEW),
# evidence coverage (MediaEval all posts, 1000 Fakeddit test posts). Same fact-checker prompts and Yes/No scoring as ev_llm.py.
# usage: EV2_MID=... EV2_TAG=... [EV2_CDT=float16] python ev_time_llm.py
import os, json, time, gc
os.environ.setdefault('HF_HOME', '/tmp/hf')
import numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
W = os.environ.get('FND_WORK', 'work'); D = f'{W}/data'; E = f'{D}/ev2'; RES = f'{W}/results'
MID = os.environ['EV2_MID']; TAG = os.environ['EV2_TAG']; CDT = getattr(torch, os.environ.get('EV2_CDT', 'float16'))
NOEV = ('You are a professional fact-checker. A post makes this claim: "{t}"\n'
        'Would you rate it True or Mostly True (not false, misleading, satire or miscaptioned)? Answer with only Yes or No.')
WEV = ('You are a professional fact-checker. A post makes this claim: "{t}"\n\n'
       'Evidence retrieved from Wikipedia and the web (it may be incomplete or irrelevant):\n{e}\n\n'
       'Using the evidence and your own knowledge, would you rate the claim True or Mostly True '
       '(not false, misleading, satire or miscaptioned)? Answer with only Yes or No.')
def prompt(t, ev):
    if ev is None: return NOEV.format(t=t)
    e = '\n'.join(f'[{k+1}] {p[:700]}' for k, p in enumerate(ev)) if ev else '(no relevant evidence found)'
    return WEV.format(t=t, e=e)
def ldev(n):
    f = f'{E}/{n}.jsonl'
    return {json.loads(l)['id']: json.loads(l)['ev'] for l in open(f)} if os.path.exists(f) else {}
SF = f'{D}/snopes_time.csv' if os.path.exists(f'{D}/snopes_time.csv') else f'{D}/snopes_time.csv.part'
st = pd.read_csv(SF, dtype={'id': str}) if os.path.exists(SF) else None
me = pd.read_csv(f'{D}/mediaeval_clean.csv', dtype={'id': str})
fd = pd.read_csv(f'{D}/fakeddit_clean.csv', dtype={'id': str}); fd = fd[fd.split.isin(['validation','val'])].sample(1000, random_state=0)
JOBS = []
if st is not None and len(st):
    nw, od = st[st.bucket == 'new'], st[st.bucket == 'old']
    JOBS += [('sn_new', nw, 'none', None), ('sn_new', nw, 'time', ldev('sn_new_time')), ('sn_new', nw, 'clean', ldev('sn_new_clean')),
             ('sn_old', od, 'none', None), ('sn_old', od, 'clean', ldev('sn_old_clean'))]
JOBS += [('me', me, 'none', None), ('me', me, 'clean', ldev('me_clean')), ('fd1k', fd, 'none', None), ('fd1k', fd, 'clean', ldev('fd_clean'))]
q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=CDT)
model = AutoModelForCausalLM.from_pretrained(MID, device_map={'': 0}, quantization_config=q, low_cpu_mem_usage=True, torch_dtype=CDT).eval()
tok = AutoTokenizer.from_pretrained(MID); YN = [tok.encode('Yes', add_special_tokens=False)[0], tok.encode('No', add_special_tokens=False)[0]]
@torch.no_grad()
def score(t, ev):
    chat = tok.apply_chat_template([{'role': 'user', 'content': prompt(str(t)[:1500], ev)}], tokenize=False, add_generation_prompt=True)
    enc = tok(chat, return_tensors='pt', add_special_tokens=False, truncation=True, max_length=3000).to('cuda:0')
    p = 1 - torch.softmax(model(**enc).logits[0, -1].float()[YN], 0)[0].item()
    return p if np.isfinite(p) else 0.5
for ds, fr, cond, EV in JOBS:
    out = f'{RES}/ev2_{TAG}_{ds}_{cond}.csv'
    if os.path.exists(out): continue
    if cond != 'none' and not EV: print(ds, cond, 'no evidence file, skip', flush=True); continue
    t0 = time.time(); P = []
    for r in fr.itertuples():
        P.append(score(r.text, None if cond == 'none' else EV.get(str(r.id), [])))
    o = fr[['id', 'label']].copy(); o['p_fake'] = P
    if cond != 'none': o['n_ev'] = [len(EV.get(str(i), [])) for i in fr.id]
    o.to_csv(out, index=False)
    e = o[me.set_index('id').loc[o.id, 'en'].values == 1] if ds == 'me' and 'en' in me else o
    line = f'{TAG} {ds} {cond} AUC {roc_auc_score(e.label, e.p_fake):.3f} acc {((e.p_fake > .5) == e.label).mean():.3f} n {len(e)} ({time.time()-t0:.0f}s)'
    print(line, flush=True); open(f'{RES}/ev2_auc.txt', 'a').write(line + '\n')
del model; gc.collect(); torch.cuda.empty_cache(); print('EV2 DONE', TAG, flush=True)
