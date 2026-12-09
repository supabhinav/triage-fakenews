# Efficiency table: parameters (total / trainable), inference latency per post and peak GPU memory on ONE T4 (fp16 autocast,
# batch 32, 512 Fakeddit test posts, image decode + preprocessing excluded; 1 warm-up batch). Training minutes from the run jsons.
import os, json, time, glob, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image, ImageFile
from transformers import AutoModel, AutoProcessor, AutoTokenizer, AutoModelForSequenceClassification
from peft import LoraConfig, get_peft_model
ImageFile.LOAD_TRUNCATED_IMAGES = True
W = os.environ.get('FND_WORK', 'work'); DATA, RES = f'{W}/data', f'{W}/results'
df = pd.read_csv(f'{DATA}/fakeddit_clean.csv'); df['id'] = df.id.astype(str); df['text'] = df.text.fillna('').astype(str)
SPL = json.load(open(f'{DATA}/splits.json')); row = df.set_index('id').loc[[str(i) for i in SPL['test'][:512]]]
def ld(p):
    try: return Image.open(p).convert('RGB')
    except Exception: return Image.new('RGB', (336, 336))
IM = [ld(p) for p in row.image_path]; TX = row.text.tolist(); OUT = []
def timeit(fn, batches):
    torch.cuda.synchronize(); fn(batches[0]); torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t = time.time()
    for b in batches: fn(b)
    torch.cuda.synchronize(); return (time.time() - t) / sum(len(b[-1]) if isinstance(b, tuple) else len(b) for b in batches) * 1000, torch.cuda.max_memory_allocated() / 1e9
def npar(m, train=False): return sum(p.numel() for p in m.parameters() if (p.requires_grad or not train))
for name, mid, fp16, sl in (('CLIP B/32 + LoRA r16 (paper method)', 'openai/clip-vit-base-patch32', False, None), ('CLIP ViT-L/14-336 + LoRA r16', 'openai/clip-vit-large-patch14-336', True, None),
                            ('SigLIP-so400m + LoRA r16', 'google/siglip-so400m-patch14-384', True, 64)):
    proc = AutoProcessor.from_pretrained(mid); base = AutoModel.from_pretrained(mid, torch_dtype=torch.float16 if fp16 else torch.float32)
    m = get_peft_model(base, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.1, target_modules=['q_proj', 'v_proj'], bias='none')).cuda().eval(); b = m.base_model.model
    batches = []
    for k in range(0, 512, 32):
        e = proc(text=TX[k:k+32], images=IM[k:k+32], return_tensors='pt', truncation=True, **({'padding': 'max_length', 'max_length': 64} if sl else {'padding': True, 'max_length': 77}))
        batches.append((e['pixel_values'].cuda(), e['input_ids'].cuda(), e.get('attention_mask', torch.ones_like(e['input_ids'])).cuda()))
    @torch.no_grad()
    def f(x):
        with torch.autocast('cuda', dtype=torch.float16):
            b.vision_model(pixel_values=x[0].to(b.dtype)).pooler_output; b.text_model(input_ids=x[1], **({} if sl else {'attention_mask': x[2]})).pooler_output
    ms, mem = timeit(f, batches); OUT.append(dict(model=name, total_params_M=npar(m) / 1e6, trainable_params_M=npar(m, True) / 1e6, ms_per_post=ms, peak_gb=mem)); print(OUT[-1], flush=True)
    del m, base; torch.cuda.empty_cache()
tok = AutoTokenizer.from_pretrained('microsoft/deberta-v3-large'); m = AutoModelForSequenceClassification.from_pretrained('microsoft/deberta-v3-large', num_labels=2).cuda().eval()
batches = [tok(TX[k:k+32], padding=True, truncation=True, max_length=96, return_tensors='pt').to('cuda') for k in range(0, 512, 32)]
@torch.no_grad()
def f(x):
    with torch.autocast('cuda', dtype=torch.float16): m(**x)
torch.cuda.synchronize(); f(batches[0]); torch.cuda.reset_peak_memory_stats(); t = time.time()
for bb in batches: f(bb)
torch.cuda.synchronize(); OUT.append(dict(model='DeBERTa-v3-large (text, full FT)', total_params_M=npar(m) / 1e6, trainable_params_M=npar(m) / 1e6, ms_per_post=(time.time() - t) / 512 * 1000, peak_gb=torch.cuda.max_memory_allocated() / 1e9)); print(OUT[-1], flush=True)
del m; torch.cuda.empty_cache()
# Qwen2.5-VL-3B zero-shot scorer (claim_true prompt, image + title, one forward pass per post, batch 1) on 64 posts
from transformers import Qwen2_5_VLForConditionalGeneration
q = Qwen2_5_VLForConditionalGeneration.from_pretrained('Qwen/Qwen2.5-VL-3B-Instruct', attn_implementation='sdpa', device_map='cuda', low_cpu_mem_usage=True, torch_dtype=torch.float16).eval()
qp = AutoProcessor.from_pretrained('Qwen/Qwen2.5-VL-3B-Instruct', min_pixels=128*28*28, max_pixels=448*448)
CLAIM = 'Claim: "{t}"\nBased on scientific and medical facts and your knowledge of the world, is this claim true? Answer with only Yes or No.'
encs = []
for i in range(64):
    chat = qp.apply_chat_template([{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': CLAIM.format(t=TX[i])}]}], add_generation_prompt=True)
    encs.append(qp(text=[chat], images=[IM[i]], return_tensors='pt').to('cuda'))
with torch.no_grad():
    q(**encs[0]); torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t = time.time()
    for e in encs: q(**e)
    torch.cuda.synchronize()
OUT.append(dict(model='Qwen2.5-VL-3B zero-shot (claim_true)', total_params_M=npar(q) / 1e6, trainable_params_M=0, ms_per_post=(time.time() - t) / 64 * 1000, peak_gb=torch.cuda.max_memory_allocated() / 1e9)); print(OUT[-1], flush=True)
del q; torch.cuda.empty_cache()
T = pd.DataFrame(OUT)
TR = {}
for tag, nm in (('b32me_lora', 'CLIP B/32 + LoRA r16 (paper method)'), ('clipLme_lora', 'CLIP ViT-L/14-336 + LoRA r16'), ('siglipme_lora', 'SigLIP-so400m + LoRA r16')):
    js = [json.load(open(p)) for p in glob.glob(f'{RES}/{tag}_s*.json')]
    if js: TR[nm] = np.mean([j.get('train_minutes', np.nan) for j in js])
for p in glob.glob(f'{RES}/sc3600_deberta_s*.json') + glob.glob(f'{RES}/deberta_s*.json'):
    TR.setdefault('DeBERTa-v3-large (text, full FT)', json.load(open(p)).get('minutes'))
T['train_min_T4_3.6k'] = T.model.map(TR); T.to_csv(f'{RES}/efficiency.csv', index=False); print(T.round(3).to_string(), flush=True); print('BENCH DONE', flush=True)
