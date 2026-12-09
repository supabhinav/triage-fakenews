# Zero-shot knowledge experts: next-token p(Yes)/p(No) scoring with Qwen2.5-VL (image + text) or Qwen2.5 text LLMs.
# No training and nothing tuned on any test set. Prompts: fnd/prompts.py.
#   model  vl3b   Qwen/Qwen2.5-VL-3B-Instruct  fp16, one T4            -> results/qwen_<ds>_<prompt>.csv
#          vl7b   Qwen/Qwen2.5-VL-7B-Instruct  fp16, split over 2 T4   -> results/qwen7b_<ds>_<prompt>.csv
#          llm7b  Qwen/Qwen2.5-7B-Instruct     fp16, 2 T4              -> results/llm7b_<ds>_<prompt>.csv
#          llm14b Qwen/Qwen2.5-14B-Instruct    4-bit nf4 (bitsandbytes) -> results/llm14b_<ds>_<prompt>.csv
#          llm32b unsloth/Qwen2.5-32B-Instruct-bnb-4bit (pre-quantised nf4), 2 T4 -> results/llm32b_<ds>_<prompt>.csv
#   dataset fakeddit (all 8,210 posts) | snopes (412) | me (MediaEval; llm32b scores the English subset only)
#   images capped at 448x448 for the VLMs. A non-finite score (fp16 overflow) is set to the neutral 0.5.
# usage: python scripts/knowledge_experts/score_llm.py vl3b snopes,fakeddit [post_fake,claim_true,...]
#   default prompts: vl* = post_fake,claim_true,claim_text ; llm* = claim,fact      (resumable, checkpoint every 500 posts)
import os, sys, time, gc
import numpy as np, pandas as pd, torch
from PIL import Image, ImageFile
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from fnd.paths import DATA, RES, ensure_dirs
from fnd.prompts import VL_PROMPTS, TEXT_PROMPTS
ImageFile.LOAD_TRUNCATED_IMAGES = True
ensure_dirs()
WHICH = sys.argv[1]; DSETS = sys.argv[2].split(',') if len(sys.argv) > 2 else ['snopes', 'fakeddit']
IS_VL = WHICH.startswith('vl')
PROMPTS = sys.argv[3].split(',') if len(sys.argv) > 3 else (['post_fake', 'claim_true', 'claim_text'] if IS_VL else ['claim', 'fact'])
TAG = {'vl3b': 'qwen', 'vl7b': 'qwen7b'}.get(WHICH, WHICH)
NGPU = torch.cuda.device_count(); MAXMEM = {i: '13GiB' for i in range(max(NGPU, 1))}


def frame(ds):
    f = {'fakeddit': 'fakeddit_clean', 'snopes': 'snopes_clean', 'me': 'mediaeval_clean'}[ds]
    d = pd.read_csv(f'{DATA}/{f}.csv'); d['id'] = d.id.astype(str); d['text'] = d.text.fillna('').astype(str)
    if ds == 'me' and WHICH == 'llm32b': d = d[d.en == 1]          # 32B: English primary set only (about 4 s/post)
    return d


if IS_VL:
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    MID = {'vl3b': 'Qwen/Qwen2.5-VL-3B-Instruct', 'vl7b': 'Qwen/Qwen2.5-VL-7B-Instruct'}[WHICH]
    kw = dict(device_map='auto', max_memory=MAXMEM) if WHICH == 'vl7b' else dict(device_map='cuda:0')
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(MID, attn_implementation='sdpa', low_cpu_mem_usage=True,
                                                               torch_dtype=torch.float16, **kw).eval()
    proc = AutoProcessor.from_pretrained(MID, min_pixels=128 * 28 * 28, max_pixels=448 * 448); tok = proc.tokenizer
else:
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    MID = {'llm7b': 'Qwen/Qwen2.5-7B-Instruct', 'llm14b': 'Qwen/Qwen2.5-14B-Instruct',
           'llm32b': 'unsloth/Qwen2.5-32B-Instruct-bnb-4bit'}[WHICH]
    kw = dict(device_map='auto', max_memory=MAXMEM if WHICH != 'llm32b' else {i: '14GiB' for i in MAXMEM}, low_cpu_mem_usage=True)
    if WHICH == 'llm14b':
        kw['quantization_config'] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.float16)
    else: kw['torch_dtype'] = torch.float16
    model = AutoModelForCausalLM.from_pretrained(MID, **kw).eval(); tok = AutoTokenizer.from_pretrained(MID)
YN = [tok.encode('Yes', add_special_tokens=False)[0], tok.encode('No', add_special_tokens=False)[0]]
DEV = model.get_input_embeddings().weight.device


@torch.no_grad()
def score(prompt_name, image_path, text):
    if IS_VL:
        pr, use_img, fake_tok = VL_PROMPTS[prompt_name]
        content = ([{'type': 'image'}] if use_img else []) + [{'type': 'text', 'text': pr.format(t=text)}]
        chat = proc.apply_chat_template([{'role': 'user', 'content': content}], add_generation_prompt=True)
        enc = proc(text=[chat], images=[Image.open(image_path).convert('RGB')] if use_img else None, return_tensors='pt').to(DEV)
    else:
        fake_tok = 'No'
        chat = tok.apply_chat_template([{'role': 'user', 'content': TEXT_PROMPTS[prompt_name].format(t=text)}],
                                       tokenize=False, add_generation_prompt=True)
        enc = tok(chat, return_tensors='pt').to(DEV)
    p_yes = torch.softmax(model(**enc).logits[0, -1].float()[YN], 0)[0].item()
    p = p_yes if fake_tok == 'Yes' else 1 - p_yes
    return p if np.isfinite(p) else 0.5


for ds in DSETS:
    fr = frame(ds)
    for pn in PROMPTS:
        out = f'{RES}/{TAG}_{ds}_{pn}.csv'
        done = pd.read_csv(out, dtype={'id': str}) if os.path.exists(out) else pd.DataFrame({'id': pd.Series(dtype=str), 'p_fake': pd.Series(dtype=float)})
        todo = fr[~fr.id.isin(done.id)]; buf, t0 = [], time.time()
        for i, (pid, p, t) in enumerate(zip(todo.id, todo.image_path, todo.text)):
            buf.append({'id': pid, 'p_fake': score(pn, p, t)})
            if len(buf) == 500 or i == len(todo) - 1:
                done = pd.concat([done, pd.DataFrame(buf)], ignore_index=True); done.to_csv(out, index=False); buf = []
                print(f'  {TAG} {ds} {pn}: {len(done)}/{len(fr)} ({time.time() - t0:.0f}s)', flush=True)
        m = done.merge(fr[['id', 'label'] + (['split'] if ds == 'fakeddit' else []) + (['en'] if ds == 'me' else [])], on='id')
        if ds == 'fakeddit': m = m[m.split == 'val']        # report on the test split only
        if ds == 'me': m = m[m.en == 1]                    # MediaEval primary set = English posts
        print(f'{TAG:7s} {ds:9s} {pn:17s} zero-shot AUC {roc_auc_score(m.label, m.p_fake):.3f}', flush=True)
del model; gc.collect(); torch.cuda.empty_cache(); print(WHICH, 'done')
