# Build data/evidence/{snopes,me,fd}_claims.csv: id,label,query,cutoff,caption,image_path
#  - query = cleaned claim/post text (RT/@/#/URLs removed, <= 40 words)
#  - cutoff = time of the post/claim (ISO), used to pin Wikipedia to the revision in force at that time
#  - caption = BLIP-large caption of the image (CPU ok), used for caption-based web search
import os, sys, re, csv, json, glob
import numpy as np, pandas as pd
W = os.environ.get('FND_WORK', 'work'); DATA = f'{W}/data'; EV = f'{DATA}/evidence'; os.makedirs(EV, exist_ok=True)
def clean(t):
    t = re.sub(r'https?://\S+', ' ', str(t)); t = re.sub(r'^RT\s+@\w+:?', ' ', t); t = re.sub(r'@\w+', ' ', t)
    t = t.replace('#', ' ').replace('&amp;', '&'); t = re.sub(r'\s+', ' ', t).strip()
    return ' '.join(t.split()[:40])
iso = lambda ts: pd.Timestamp(ts).strftime('%Y-%m-%dT%H:%M:%SZ')
frames = {}
# --- Snopes
sn = pd.read_csv(f'{DATA}/snopes_clean.csv', dtype={'id': str}); print('snopes cols', list(sn.columns))
cut = os.environ.get('SNOPES_CUTOFF', '')  # filled in after inspecting the raw data (see ev_snopes_dates.py)
if os.path.exists(f'{EV}/snopes_dates.csv'):
    dd = pd.read_csv(f'{EV}/snopes_dates.csv', dtype={'id': str}); sn = sn.merge(dd, on='id', how='left')
else: sn['cutoff'] = cut
frames['snopes'] = pd.DataFrame({'id': sn.id, 'label': sn.label, 'query': sn.text.map(clean), 'cutoff': sn.cutoff.fillna(cut), 'image_path': sn.image_path})
# --- MediaEval (English primary set), cutoff = tweet timestamp
me = pd.read_csv(f'{DATA}/mediaeval_clean.csv', dtype={'id': str}); me = me[me.en == 1]
gt = pd.read_csv(f'{DATA}/mediaeval/posts_groundtruth.txt', sep='\t', quoting=csv.QUOTE_NONE, dtype=str)
ts = dict(zip('me' + gt.post_id, gt.timestamp))
def me_ts(i):
    t = ts.get(i)
    try: return pd.to_datetime(t, format='%a %b %d %H:%M:%S %z %Y').tz_convert('UTC').strftime('%Y-%m-%dT%H:%M:%SZ')
    except Exception: return ''
frames['me'] = pd.DataFrame({'id': me.id, 'label': me.label, 'query': me.text.map(clean), 'cutoff': me.id.map(me_ts), 'image_path': me.image_path})
# --- Fakeddit: 1,000-post stratified sample of the fixed test set; cutoff = Reddit created_utc (matched on title)
df = pd.read_csv(f'{DATA}/fakeddit_clean.csv', dtype={'id': str}); SPL = json.load(open(f'{DATA}/splits.json'))
te = df[df.id.isin([str(i) for i in SPL['test']])].sample(1000, random_state=0)
cu = {}
for f in glob.glob(f'{W}/fakeddit_tsv/*.tsv'):
    t = pd.read_csv(f, sep='\t', usecols=['clean_title', 'created_utc'], dtype={'clean_title': str})
    cu.update(dict(zip(t.clean_title.str.lower().str.strip(), t.created_utc)))
def fd_ts(t):
    v = cu.get(str(t).lower().strip())
    return pd.Timestamp(float(v), unit='s').strftime('%Y-%m-%dT%H:%M:%SZ') if v is not None and v == v else ''
frames['fd'] = pd.DataFrame({'id': te.id, 'label': te.label, 'query': te.text.map(clean), 'cutoff': te.text.map(fd_ts), 'image_path': te.image_path})
# --- captions (BLIP-large; one per unique image)
from PIL import Image, ImageFile; ImageFile.LOAD_TRUNCATED_IMAGES = True
import torch
from transformers import BlipProcessor, BlipForConditionalGeneration
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
proc = BlipProcessor.from_pretrained('Salesforce/blip-image-captioning-large')
model = BlipForConditionalGeneration.from_pretrained('Salesforce/blip-image-captioning-large').to(dev).eval()
capf = f'{EV}/captions.csv'; caps = dict(pd.read_csv(capf).values) if os.path.exists(capf) else {}
paths = sorted({p for fr in frames.values() for p in fr.image_path if isinstance(p, str)} - set(caps))
print('captioning', len(paths), 'images on', dev, flush=True)
torch.set_num_threads(os.cpu_count())
for k in range(0, len(paths), 8):
    b = paths[k:k + 8]; ims = []
    for p in b:
        try: ims.append(Image.open(p).convert('RGB'))
        except Exception: ims.append(Image.new('RGB', (384, 384)))
    with torch.no_grad():
        o = model.generate(**proc(images=ims, return_tensors='pt').to(dev), max_new_tokens=30, num_beams=3)
    for p, c in zip(b, proc.batch_decode(o, skip_special_tokens=True)): caps[p] = c.strip()
    if k % 200 == 0:
        print('  cap', k, len(paths), flush=True); pd.DataFrame(list(caps.items()), columns=['path', 'caption']).to_csv(capf, index=False)
pd.DataFrame(list(caps.items()), columns=['path', 'caption']).to_csv(capf, index=False)
for ds, fr in frames.items():
    fr['caption'] = fr.image_path.map(caps).fillna('')
    fr.to_csv(f'{EV}/{ds}_claims.csv', index=False)
    print(ds, len(fr), 'fake', round(fr.label.mean(), 3), 'with cutoff', (fr.cutoff.astype(str).str.len() > 0).mean().round(3),
          '| e.g.', fr['query'].iloc[0][:80], '|', fr.cutoff.iloc[0], '|', fr.caption.iloc[0], flush=True)
print('PREP DONE')
