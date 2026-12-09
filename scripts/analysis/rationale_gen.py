# Teacher rationales for LLM-rationale distillation: Qwen2.5-VL-3B writes a 1-2 sentence explanation for every Fakeddit
# TRAINING post (train_full = 4,000), conditioned on its gold training label (rationalisation; test posts never get one).
# Output results/rationales_qwen3b.csv (id, label, rationale); resumable, checkpoint every 25 batches.
import os, json, time, numpy as np, pandas as pd, torch
from PIL import Image, ImageFile
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
ImageFile.LOAD_TRUNCATED_IMAGES = True
W = os.environ.get('FND_WORK', 'work'); DATA, RES = f'{W}/data', f'{W}/results'; OUT = f'{RES}/rationales_qwen3b.csv'
df = pd.read_csv(f'{DATA}/fakeddit_clean.csv'); df['id'] = df.id.astype(str); df['text'] = df.text.fillna('').astype(str)
SPL = json.load(open(f'{DATA}/splits.json')); tr = df.set_index('id').loc[[str(i) for i in SPL['train_full']]].reset_index()
done = pd.read_csv(OUT) if os.path.exists(OUT) else pd.DataFrame(columns=['id', 'label', 'rationale'])
todo = tr[~tr.id.isin(done.id.astype(str))]; print('todo', len(todo), flush=True)
MID = 'Qwen/Qwen2.5-VL-3B-Instruct'
q = Qwen2_5_VLForConditionalGeneration.from_pretrained(MID, attn_implementation='sdpa', device_map='cuda', low_cpu_mem_usage=True, torch_dtype=torch.float16).eval()
qp = AutoProcessor.from_pretrained(MID, min_pixels=128*28*28, max_pixels=448*448); qp.tokenizer.padding_side = 'left'
P = {1: ('Here is a Reddit post (image + title).\nTitle: "{t}"\nFact-checkers labeled this post FAKE or MISLEADING (for example satire, manipulated or '
         'doctored image, false connection between image and title, or a false claim). In at most two short sentences, explain which '
         'evidence in the image and title shows that it is fake. Do not repeat the title.'),
     0: ('Here is a Reddit post (image + title).\nTitle: "{t}"\nFact-checkers labeled this post REAL: the image is genuine and matches '
         'the title. In at most two short sentences, explain which evidence in the image and title shows that it is genuine. Do not repeat the title.')}
def load(p):
    try: return Image.open(p).convert('RGB')
    except Exception: return Image.new('RGB', (448, 448))
buf, t0, BS = [], time.time(), 8
for k in range(0, len(todo), BS):
    c = todo.iloc[k:k + BS]
    chats = [qp.apply_chat_template([{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': P[int(l)].format(t=t)}]}], add_generation_prompt=True) for t, l in zip(c.text, c.label)]
    enc = qp(text=chats, images=[load(p) for p in c.image_path], padding=True, return_tensors='pt').to('cuda')
    with torch.no_grad(): out = q.generate(**enc, max_new_tokens=60, do_sample=False)
    txt = qp.batch_decode(out[:, enc['input_ids'].shape[1]:], skip_special_tokens=True)
    buf += [dict(id=i, label=int(l), rationale=' '.join(r.split())) for i, l, r in zip(c.id, c.label, txt)]
    if len(buf) >= 25 * BS or k + BS >= len(todo):
        done = pd.concat([done, pd.DataFrame(buf)], ignore_index=True); done.to_csv(OUT, index=False); buf = []
        print(f'{len(done)}/{len(tr)} ({time.time()-t0:.0f}s) e.g. [{c.label.iloc[0]}] {txt[0][:160]}', flush=True)
print('RATIONALES DONE', flush=True)
