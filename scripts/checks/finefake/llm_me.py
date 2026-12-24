# Zero-shot knowledge scorers on MediaEval, same prompts and next-token p(Yes)/p(No) scoring as weeks 3-4 (no tuning to the new domain).
# usage: python llm_me.py vl3b | vl7b | llm14b | llm32b      (vl3b / llm14b fit one T4; vl7b / llm32b use both)
import os, sys, time, gc, shutil, glob, subprocess
os.environ.setdefault('HF_HOME', '/tmp/hf')
import numpy as np, pandas as pd, torch
from PIL import Image, ImageFile
from sklearn.metrics import roc_auc_score
ImageFile.LOAD_TRUNCATED_IMAGES = True
W = '/kaggle/working'; DATA, RES = f'{W}/data', f'{W}/results'
me = pd.read_csv(f'{DATA}/mediaeval_clean.csv'); me['id'] = me.id.astype(str)
WHICH = sys.argv[1]
POST = ('Here is a social media / news post with its image.\nTitle: "{t}"\n'
        'Using the image and your knowledge of the world, is this post fake, false or misleading? Answer with only Yes or No.')
CLAIM = ('Claim: "{t}"\nBased on scientific and medical facts and your knowledge of the world, '
         'is this claim true? Answer with only Yes or No.')
TFACT = ('You are a professional fact-checker. A post makes this claim: "{t}"\n'
         'Would you rate it True or Mostly True (not false, misleading, satire or miscaptioned)? Answer with only Yes or No.')
VLP = {'post_fake': (POST, True, 'Yes'), 'claim_true': (CLAIM, True, 'No'), 'claim_text': (CLAIM, False, 'No')}
TP = {'fact': TFACT, 'claim': CLAIM}
mx = {0: '14GiB', 1: '14GiB'} if torch.cuda.device_count() > 1 else {0: '14GiB'}
def run(tag, names, scorer, frame):
    for n in names:
        out = f'{RES}/{tag}_me_{n}.csv'
        if os.path.exists(out) and len(pd.read_csv(out)) == len(frame): print(tag, n, 'cached'); continue
        t0 = time.time(); sc = frame[['id', 'label', 'en']].copy(); P = []
        for k, (p, t) in enumerate(zip(frame.image_path, frame.text)):
            P.append(scorer(n, p, t))
            if k % 200 == 0: print(f'  {tag} {n} {k}/{len(frame)} {time.time()-t0:.0f}s', flush=True)
        sc['p_fake'] = P; sc.to_csv(out, index=False); e = sc[sc.en == 1]
        print(f'{tag} {n:10s} MediaEval-EN zero-shot AUC {roc_auc_score(e.label, e.p_fake):.3f}  ({time.time()-t0:.0f}s, {len(frame)} posts)', flush=True)
def free(mid):
    gc.collect(); torch.cuda.empty_cache()
    for p in glob.glob('/tmp/hf/hub/models--' + mid.replace('/', '--')): shutil.rmtree(p, ignore_errors=True)
    # newer HF cache keeps blobs in a shared /tmp/hf/hub/blobs dir: drop blobs no snapshot links to
    keep = {os.path.realpath(q) for q in glob.glob('/tmp/hf/hub/models--*/snapshots/**/*', recursive=True) if os.path.islink(q)}
    for q in glob.glob('/tmp/hf/hub/blobs/**/*', recursive=True):
        if os.path.isfile(q) and os.path.realpath(q) not in keep: os.remove(q)
if WHICH in ('vl3b', 'vl7b'):
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    mid = {'vl3b': 'Qwen/Qwen2.5-VL-3B-Instruct', 'vl7b': 'Qwen/Qwen2.5-VL-7B-Instruct'}[WHICH]
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(mid, attn_implementation='sdpa', device_map='auto' if WHICH == 'vl7b' else 'cuda:0',
                **({'max_memory': {0: '13GiB', 1: '13GiB'}} if WHICH == 'vl7b' else {}), low_cpu_mem_usage=True, torch_dtype=torch.float16).eval()
    proc = AutoProcessor.from_pretrained(mid, min_pixels=128*28*28, max_pixels=448*448)
    YN = [proc.tokenizer.encode('Yes', add_special_tokens=False)[0], proc.tokenizer.encode('No', add_special_tokens=False)[0]]
    dev = model.get_input_embeddings().weight.device
    @torch.no_grad()
    def sc_vl(n, path, text):
        pr, use_img, tok = VLP[n]
        content = ([{'type': 'image'}] if use_img else []) + [{'type': 'text', 'text': pr.format(t=text)}]
        chat = proc.apply_chat_template([{'role': 'user', 'content': content}], add_generation_prompt=True)
        enc = proc(text=[chat], images=[Image.open(path).convert('RGB')] if use_img else None, return_tensors='pt').to(dev)
        py = torch.softmax(model(**enc).logits[0, -1].float()[YN], 0)[0].item(); p = py if tok == 'Yes' else 1 - py
        return p if np.isfinite(p) else 0.5
    tag = {'vl3b': 'qwen', 'vl7b': 'qwen7b'}[WHICH]
    run(tag, ['post_fake', 'claim_true', 'claim_text'], sc_vl, me)
else:
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    try: import bitsandbytes  # noqa
    except ImportError: subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'bitsandbytes>=0.46.1'], check=False)
    if WHICH == 'llm14b':
        mid = 'Qwen/Qwen2.5-14B-Instruct'
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.float16)
        model = AutoModelForCausalLM.from_pretrained(mid, device_map='auto', max_memory=mx, quantization_config=q, low_cpu_mem_usage=True).eval()
        frame = me
    else:
        mid = 'unsloth/Qwen2.5-32B-Instruct-bnb-4bit'
        model = AutoModelForCausalLM.from_pretrained(mid, device_map='auto', max_memory={0: '14GiB', 1: '14GiB'}, torch_dtype=torch.float16, low_cpu_mem_usage=True).eval()
        frame = me[me.en == 1]  # 32B: English primary set only (about 4 s/post)
    tok = AutoTokenizer.from_pretrained(mid); YN = [tok.encode('Yes', add_special_tokens=False)[0], tok.encode('No', add_special_tokens=False)[0]]
    dev = model.get_input_embeddings().weight.device
    @torch.no_grad()
    def sc_t(n, path, text):
        chat = tok.apply_chat_template([{'role': 'user', 'content': TP[n].format(t=text)}], tokenize=False, add_generation_prompt=True)
        enc = tok(chat, return_tensors='pt').to(dev)
        p = 1 - torch.softmax(model(**enc).logits[0, -1].float()[YN], 0)[0].item()
        return p if np.isfinite(p) else 0.5
    run(WHICH, os.environ.get('LLM_PROMPTS', 'fact,claim').split(','), sc_t, frame)
del model; free(mid); print(WHICH, 'ALL DONE', flush=True)
