# Caption+OCR-expanded variant of ev_llm.py: conditions none | capocr | allrev_capocr | all_clean_capocr.
# The image is described to the text LLM by the Dec 6 Qwen2.5-VL-3B caption and EasyOCR text (data/ext). Output ev_{M}_{DS}_{cond}.csv.
# Evidence-augmented zero-shot verifier. Same fact-checker prompt and next-token p(Yes)/p(No) scoring as weeks 3-4,
# with the top-K retrieved passages inserted. p_fake = p(No). No training, nothing tuned on the test sets.
# usage: python ev_capocr_llm.py 14b|32b|vl7b  DS  cond1,cond2,...      (cond 'none' = no evidence)
import os, sys, json, time, gc, subprocess
os.environ.setdefault('HF_HOME', '/tmp/hf')
import numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score
W = os.environ.get('FND_WORK', 'work'); EV = f'{W}/data/evidence'; RES = f'{W}/results'
M, DS, CONDS = sys.argv[1], sys.argv[2], sys.argv[3].split(',')
BS = int(os.environ.get('EV_BS', 4 if M != '32b' else 2))
cl = pd.read_csv(f'{EV}/{DS}_claims.csv', dtype={'id': str})
txt = {'snopes': pd.read_csv(f'{W}/data/snopes_clean.csv', dtype={'id': str}), 'me': pd.read_csv(f'{W}/data/mediaeval_clean.csv', dtype={'id': str}),
       'fd': pd.read_csv(f'{W}/data/fakeddit_clean.csv', dtype={'id': str})}[DS]
T = dict(zip(txt.id, txt.text)); cl['text'] = cl.id.map(T).fillna(cl['query'])
NOEV = ('You are a professional fact-checker. A post makes this claim: "{t}"\n'
        'Would you rate it True or Mostly True (not false, misleading, satire or miscaptioned)? Answer with only Yes or No.')
WEV = ('You are a professional fact-checker. A post makes this claim: "{t}"\n\n'
       'Evidence retrieved from Wikipedia and the web (it may be incomplete or irrelevant):\n{e}\n\n'
       'Using the evidence and your own knowledge, would you rate the claim True or Mostly True '
       '(not false, misleading, satire or miscaptioned)? Answer with only Yes or No.')
CAPT = pd.read_csv(f'{W}/data/ext/captions_qwen.csv'); CAP = dict(zip(CAPT.path, CAPT.caption.fillna('')))
OCRT = pd.read_csv(f'{W}/data/ext/ocr.csv'); OCR = dict(zip(OCRT.path, OCRT.ocr.fillna('').astype(str)))
def imgdesc(p):
    c = str(CAP.get(p, '') or '').strip() or '(not available)'; o = str(OCR.get(p, '') or '').strip()[:400] or '(none)'
    return f'The post has an attached image. Automatic description of the image: {c}\nText visible in the image (OCR): {o}\n'
CAPNOEV = ('You are a professional fact-checker. A post makes this claim: "{t}"\n\n{d}\n'
        'Considering the claim together with what the image shows, would you rate the post True or Mostly True '
        '(not false, misleading, satire, miscaptioned or a misused or edited image)? Answer with only Yes or No.')
CAPEV = ('You are a professional fact-checker. A post makes this claim: "{t}"\n\n{d}\n'
       'Evidence retrieved from Wikipedia and the web (it may be incomplete or irrelevant):\n{e}\n\n'
       'Using the image description, the evidence and your own knowledge, would you rate the post True or Mostly True '
       '(not false, misleading, satire, miscaptioned or a misused or edited image)? Answer with only Yes or No.')
def prompt(t, ev):
    if isinstance(ev, tuple):            # (image_path, evidence list or None)
        p, e = ev
        if e is None: return CAPNOEV.format(t=t, d=imgdesc(p))
        e = '\n'.join(f'[{k+1}] {x[:700]}' for k, x in enumerate(e)) if e else '(no relevant evidence found)'
        return CAPEV.format(t=t, d=imgdesc(p), e=e)
    if ev is None: return NOEV.format(t=t)
    e = '\n'.join(f'[{k+1}] {p[:700]}' for k, p in enumerate(ev)) if ev else '(no relevant evidence found)'
    return WEV.format(t=t, e=e)
try: import bitsandbytes  # noqa
except ImportError: subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'bitsandbytes>=0.46.1'], check=False)
ngpu = torch.cuda.device_count()
if M in ('14b', '32b'):
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    if M == '14b':
        mid = 'Qwen/Qwen2.5-14B-Instruct'
        model = AutoModelForCausalLM.from_pretrained(mid, device_map='auto', max_memory={i: '14GiB' for i in range(ngpu)}, low_cpu_mem_usage=True,
                    quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.float16)).eval()
    else:
        mid = 'unsloth/Qwen2.5-32B-Instruct-bnb-4bit'
        model = AutoModelForCausalLM.from_pretrained(mid, device_map='auto', max_memory={0: '14GiB', 1: '14GiB'}, torch_dtype=torch.float16, low_cpu_mem_usage=True).eval()
    tok = AutoTokenizer.from_pretrained(mid); tok.padding_side = 'left'
    YN = [tok.encode('Yes', add_special_tokens=False)[0], tok.encode('No', add_special_tokens=False)[0]]
    dev = model.get_input_embeddings().weight.device
    @torch.no_grad()
    def score(batch):  # batch of (text, ev, image_path)
        chats = [tok.apply_chat_template([{'role': 'user', 'content': prompt(t, e)}], tokenize=False, add_generation_prompt=True) for t, e, _ in batch]
        enc = tok(chats, return_tensors='pt', padding=True, truncation=True, max_length=2048).to(dev)
        lg = model(**enc).logits[:, -1].float()[:, YN]
        return (1 - torch.softmax(lg, 1)[:, 0]).cpu().numpy()
else:  # Qwen2.5-VL-7B with the image + evidence
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    from PIL import Image, ImageFile; ImageFile.LOAD_TRUNCATED_IMAGES = True
    mid = 'Qwen/Qwen2.5-VL-7B-Instruct'
    if ngpu > 1:
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(mid, attn_implementation='sdpa', device_map='auto', max_memory={0: '13GiB', 1: '13GiB'},
                    low_cpu_mem_usage=True, torch_dtype=torch.float16).eval()
    else:  # one T4: 4-bit nf4 (used for both the no-evidence and the evidence runs, so the comparison stays paired)
        from transformers import BitsAndBytesConfig
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(mid, attn_implementation='sdpa', device_map='cuda:0', low_cpu_mem_usage=True,
                    quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.float16)).eval()
        M = 'vl7b4'
    proc = AutoProcessor.from_pretrained(mid, min_pixels=128*28*28, max_pixels=448*448)
    YN = [proc.tokenizer.encode('Yes', add_special_tokens=False)[0], proc.tokenizer.encode('No', add_special_tokens=False)[0]]
    dev = model.get_input_embeddings().weight.device; BS = 1
    @torch.no_grad()
    def score(batch):
        t, e, p = batch[0]
        pr = prompt(t, e).replace('A post makes this claim', 'A post with the attached image makes this claim')
        chat = proc.apply_chat_template([{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': pr}]}], add_generation_prompt=True)
        try: im = Image.open(p).convert('RGB')
        except Exception: im = Image.new('RGB', (448, 448))
        enc = proc(text=[chat], images=[im], return_tensors='pt').to(dev)
        return np.array([1 - torch.softmax(model(**enc).logits[0, -1].float()[YN], 0)[0].item()])
for c in CONDS:
    out = f'{RES}/ev_{M}_{DS}_{c}.csv'
    if os.path.exists(out) and len(pd.read_csv(out)) == len(cl): print(M, DS, c, 'cached', flush=True); continue
    base = c[:-len('_capocr')] if c.endswith('_capocr') else ('none' if c == 'capocr' else c)
    EVS = None if base == 'none' else json.load(open(f'{EV}/{DS}_ev_{base}.json'))
    items = [(t, None if EVS is None else EVS.get(i, []), p) for i, t, p in zip(cl.id, cl.text, cl.image_path)]
    if 'capocr' in c: items = [(t, (p, e), p) for t, e, p in items]
    t0 = time.time(); P = []
    for k in range(0, len(items), BS):
        try: P.extend(score(items[k:k + BS]))
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); P.extend(np.concatenate([score([it]) for it in items[k:k + BS]]))
        if k % (50 * BS) == 0: print(f'  {M} {DS} {c} {k}/{len(items)} {time.time()-t0:.0f}s', flush=True)
    P = np.nan_to_num(np.array(P, float), nan=0.5)
    sc = cl[['id', 'label']].copy(); sc['p_fake'] = P; sc.to_csv(out, index=False)
    print(f'{M} {DS} {c:10s} AUC {roc_auc_score(sc.label, sc.p_fake):.3f} ({time.time()-t0:.0f}s, {len(sc)})', flush=True)
print(M, DS, 'EV LLM DONE', flush=True)
