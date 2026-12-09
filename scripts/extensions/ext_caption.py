# Qwen2.5-VL-3B captions for every image (Fakeddit 8210, Snopes, MediaEval). usage: python ext_caption.py <shard> <nshards>
import os, sys, time, pandas as pd, torch
from PIL import Image, ImageFile; ImageFile.LOAD_TRUNCATED_IMAGES = True
from ext_common import EXT, all_paths, shard
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
K, N = int(sys.argv[1]), int(sys.argv[2]); out = f'{EXT}/cap_qwen_{K}of{N}.csv'
done = dict(pd.read_csv(out, keep_default_na=False).values) if os.path.exists(out) else {}
paths = [p for p in shard(all_paths(), K, N) if p not in done]; print('to caption', len(paths), 'done', len(done), flush=True)
MID = 'Qwen/Qwen2.5-VL-3B-Instruct'
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(MID, torch_dtype=torch.float16, device_map='cuda', low_cpu_mem_usage=True, attn_implementation='sdpa').eval()
proc = AutoProcessor.from_pretrained(MID, min_pixels=128 * 28 * 28, max_pixels=320 * 28 * 28); proc.tokenizer.padding_side = 'left'
Q = 'Describe this image in one sentence: what it shows, and say if it looks like a photo, a drawing, a meme, a screenshot or an edited image.'
msg = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': Q}]}]
prompt = proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
def load(p):
    try: im = Image.open(p).convert('RGB')
    except Exception: im = Image.new('RGB', (224, 224))
    return im
BS, t0 = 8, time.time()
for k in range(0, len(paths), BS):
    b = paths[k:k + BS]; ims = [load(p) for p in b]
    enc = proc(text=[prompt] * len(b), images=ims, padding=True, return_tensors='pt').to('cuda')
    with torch.no_grad(): o = model.generate(**enc, max_new_tokens=48, do_sample=False)
    caps = proc.batch_decode(o[:, enc['input_ids'].shape[1]:], skip_special_tokens=True)
    for p, c in zip(b, caps): done[p] = ' '.join(c.split())
    if (k // BS) % 25 == 0:
        pd.DataFrame(list(done.items()), columns=['path', 'caption']).to_csv(out, index=False)
        print(f'cap {k + len(b)}/{len(paths)} {time.time() - t0:.0f}s | {caps[0][:90]}', flush=True)
pd.DataFrame(list(done.items()), columns=['path', 'caption']).to_csv(out, index=False); print('CAPTION DONE', len(done), flush=True); open(f'{EXT}/DONE_cap_{K}of{N}', 'w').write('ok')
