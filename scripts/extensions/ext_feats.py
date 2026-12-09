# Consistency features + caption/OCR text embeddings for Fakeddit / Snopes / MediaEval -> features/ext_{fd,sn,me}.npz
import os, glob, re, numpy as np, pandas as pd, torch, torch.nn.functional as F
from PIL import Image, ImageFile; ImageFile.LOAD_TRUNCATED_IMAGES = True
from transformers import CLIPModel, CLIPProcessor, AutoModel, AutoProcessor, AutoTokenizer, AutoModelForSequenceClassification
from ext_common import EXT, FEAT, frames
DEV = 'cuda'
def merged(pat, dst):
    fs = sorted(glob.glob(f'{EXT}/{pat}')); assert fs, pat
    d = pd.concat([pd.read_csv(f, keep_default_na=False) for f in fs]).drop_duplicates('path'); d.to_csv(f'{EXT}/{dst}', index=False)
    return d.set_index('path')
CAP = merged('cap_qwen_*of*.csv', 'captions_qwen.csv')['caption'].to_dict(); OCR = merged('ocr_*of*.csv', 'ocr.csv')
print('captions', len(CAP), 'ocr', len(OCR), 'ocr non-empty', (OCR.ocr.str.len() > 0).mean().round(3), flush=True)
df, sn, me = frames(); DS = {'fd': (df, ''), 'sn': (sn, 'snopes_'), 'me': (me, 'me_')}
def npz(p): return dict(np.load(p, allow_pickle=True))
def align(d, ids): pos = {str(i): j for j, i in enumerate(d['ids'])}; ix = np.array([pos[i] for i in ids]); return {k: v[ix] for k, v in d.items() if k != 'ids'}
@torch.no_grad()
def clip_text(model, proc, texts, bs=256):
    out = [], []
    for i in range(0, len(texts), bs):
        e = proc.tokenizer(texts[i:i+bs], padding=True, truncation=True, max_length=77, return_tensors='pt').to(DEV)
        t = model.text_model(**e).pooler_output; out[0].append(t.float().cpu()); out[1].append(F.normalize(model.text_projection(t), dim=-1).float().cpu())
    return torch.cat(out[0]).numpy(), torch.cat(out[1]).numpy()
@torch.no_grad()
def sig_text(model, proc, texts, bs=128):
    out = []
    for i in range(0, len(texts), bs):
        e = proc.tokenizer(texts[i:i+bs], padding='max_length', truncation=True, max_length=64, return_tensors='pt').to(DEV)
        out.append(model.text_model(input_ids=e['input_ids']).pooler_output.float().cpu())
    return torch.cat(out).numpy()
def img(p):
    try: return Image.open(p).convert('RGB')
    except Exception: return Image.new('RGB', (336, 336))
R = {}
for k, (fr, pre) in DS.items():
    cap = [CAP.get(p, '') or '' for p in fr.image_path]; o = OCR.reindex(fr.image_path)
    ocr = o.ocr.fillna('').astype(str).tolist()
    R[k] = dict(ids=fr.id.values, text=fr.text.tolist(), cap=cap, ocr=ocr, has_ocr=(o.ocr.fillna('').str.len() > 0).values.astype(float),
                ocr_conf=o.conf.replace('', 0).fillna(0).astype(float).values, ocr_n=o.n_boxes.replace('', 0).fillna(0).astype(float).values,
                ocr_area=o.area.replace('', 0).fillna(0).astype(float).values,
                c32=align(npz(f'{FEAT}/{pre}clip_b32.npz'), fr.id.tolist()), sig=align(npz(f'{FEAT}/{pre}siglip_so400m.npz'), fr.id.tolist()))
# --- CLIP B/32 text tower on caption / OCR
m = CLIPModel.from_pretrained('openai/clip-vit-base-patch32', torch_dtype=torch.float16).to(DEV).eval(); pr = CLIPProcessor.from_pretrained('openai/clip-vit-base-patch32')
for r in R.values(): (r['cap_t32'], r['cap_te32']), (r['ocr_t32'], r['ocr_te32']) = clip_text(m, pr, r['cap']), clip_text(m, pr, r['ocr'])
del m; torch.cuda.empty_cache()
# --- SigLIP text tower
m = AutoModel.from_pretrained('google/siglip-so400m-patch14-384', torch_dtype=torch.float16).to(DEV).eval(); pr = AutoProcessor.from_pretrained('google/siglip-so400m-patch14-384')
for r in R.values(): r['cap_sig'], r['ocr_sig'] = sig_text(m, pr, r['cap']), sig_text(m, pr, r['ocr'])
del m; torch.cuda.empty_cache()
# --- CLIP ViT-L/14-336 frozen image-text similarity (a stronger consistency signal)
mid = 'openai/clip-vit-large-patch14-336'; m = CLIPModel.from_pretrained(mid, torch_dtype=torch.float16).to(DEV).eval(); pr = CLIPProcessor.from_pretrained(mid)
with torch.no_grad():
    for k, r in R.items():
        fr = DS[k][0]; S, SC = [], []
        for i in range(0, len(fr), 64):
            c = fr.iloc[i:i+64]; e = pr(images=[img(p) for p in c.image_path], return_tensors='pt').to(DEV)
            v = F.normalize(m.visual_projection(m.vision_model(pixel_values=e['pixel_values'].half()).pooler_output), dim=-1)
            t = F.normalize(m.text_projection(m.text_model(**pr.tokenizer(c.text.tolist(), padding=True, truncation=True, max_length=77, return_tensors='pt').to(DEV)).pooler_output), dim=-1)
            cp = F.normalize(m.text_projection(m.text_model(**pr.tokenizer(r['cap'][i:i+64], padding=True, truncation=True, max_length=77, return_tensors='pt').to(DEV)).pooler_output), dim=-1)
            S.append((v * t).sum(-1).float().cpu()); SC.append((v * cp).sum(-1).float().cpu())
        r['clipL_it'], r['clipL_ic'] = torch.cat(S).numpy(), torch.cat(SC).numpy(); print('clipL', k, flush=True)
del m; torch.cuda.empty_cache()
# --- sentence embeddings (all-mpnet-base-v2, mean pooling)
tk = AutoTokenizer.from_pretrained('sentence-transformers/all-mpnet-base-v2'); m = AutoModel.from_pretrained('sentence-transformers/all-mpnet-base-v2').to(DEV).eval()
@torch.no_grad()
def st(texts, bs=128):
    out = []
    for i in range(0, len(texts), bs):
        e = tk(texts[i:i+bs], padding=True, truncation=True, max_length=128, return_tensors='pt').to(DEV); h = m(**e).last_hidden_state
        a = e['attention_mask'].unsqueeze(-1).float(); out.append(F.normalize((h * a).sum(1) / a.sum(1).clamp(min=1), dim=-1).cpu())
    return torch.cat(out).numpy()
for r in R.values(): r['text_st'], r['cap_st'], r['ocr_st'] = st(r['text']), st(r['cap']), st(r['ocr'])
del m; torch.cuda.empty_cache()
# --- NLI (premise -> hypothesis): caption -> post text, OCR -> post text
nid = 'cross-encoder/nli-deberta-v3-base'; tk = AutoTokenizer.from_pretrained(nid); m = AutoModelForSequenceClassification.from_pretrained(nid).to(DEV).eval()
lab = {v.lower(): int(k) for k, v in m.config.id2label.items()}; order = [lab['contradiction'], lab['entailment'], lab['neutral']]
@torch.no_grad()
def nli(prem, hyp, bs=64):
    out = []
    for i in range(0, len(prem), bs):
        e = tk(prem[i:i+bs], hyp[i:i+bs], padding=True, truncation=True, max_length=192, return_tensors='pt').to(DEV)
        with torch.autocast('cuda', dtype=torch.float16): out.append(torch.softmax(m(**e).logits.float(), -1)[:, order].cpu())
    return torch.cat(out).numpy()
for r in R.values():
    r['nli_ct'] = nli(r['cap'], r['text']); r['nli_ot'] = nli([o if o else '.' for o in r['ocr']], r['text']) * r['has_ocr'][:, None]
del m; torch.cuda.empty_cache()
def jac(a, b):
    A, B = set(re.findall(r'[a-z0-9]+', a.lower())), set(re.findall(r'[a-z0-9]+', b.lower())); return len(A & B) / max(len(A | B), 1)
NAMES = ['clip_it', 'sig_it', 'clipL_it', 'clip_ic', 'clipL_ic', 'clip_tc', 'st_tc', 'nli_ct_contra', 'nli_ct_entail', 'nli_ct_neutral',
         'has_ocr', 'ocr_logwords', 'ocr_conf', 'ocr_boxes', 'ocr_area', 'clip_to', 'st_to', 'jacc_to', 'nli_ot_contra', 'nli_ot_entail', 'nli_ot_neutral',
         'text_logwords', 'clipL_it_minus_ic']
for k, r in R.items():
    c32, sg = r['c32'], r['sig']; ho = r['has_ocr']
    cons = np.column_stack([(c32['ve'] * c32['te']).sum(1), (sg['ve'] * sg['te']).sum(1), r['clipL_it'], (c32['ve'] * r['cap_te32']).sum(1), r['clipL_ic'],
                            (c32['te'] * r['cap_te32']).sum(1), (r['text_st'] * r['cap_st']).sum(1), r['nli_ct'],
                            ho, np.log1p([len(o.split()) for o in r['ocr']]), r['ocr_conf'], np.log1p(r['ocr_n']), r['ocr_area'],
                            (c32['te'] * r['ocr_te32']).sum(1) * ho, (r['text_st'] * r['ocr_st']).sum(1) * ho, [jac(a, b) for a, b in zip(r['text'], r['ocr'])], r['nli_ot'],
                            np.log1p([len(t.split()) for t in r['text']]), r['clipL_it'] - r['clipL_ic']]).astype(np.float32)
    np.savez(f'{EXT}/ext_{k}.npz', ids=r['ids'], cons=cons, cons_names=np.array(NAMES), cap_te32=r['cap_te32'], cap_t32=r['cap_t32'], ocr_te32=r['ocr_te32'], ocr_t32=r['ocr_t32'],
             cap_sig=r['cap_sig'], ocr_sig=r['ocr_sig'], cap_st=r['cap_st'], ocr_st=r['ocr_st'], text_st=r['text_st'])
    print('saved ext', k, cons.shape, dict(zip(NAMES, cons.mean(0).round(3))), flush=True)
print('FEATS DONE', flush=True)
