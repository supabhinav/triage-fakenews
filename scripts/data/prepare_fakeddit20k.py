# Lean Fakeddit scaling pool (CPU only): full Fakeddit multimodal TSVs (Nakamura et al. 2020, Google Drive) ->
# extra training posts disjoint from our 4k train / 4210 test (ids AND normalised titles), same fake ratio as the
# 4k subset, images fetched from image_url (dead / removed links skipped), resized to <=512 px.
# Output: data/fd20k.csv (id,text,label,image_path,subreddit) + data/scale_splits.json (nested per seed).
import os, re, sys, json, io, glob, subprocess, random, time
import numpy as np, pandas as pd
from concurrent.futures import ThreadPoolExecutor
W = os.environ.get('FND_WORK', 'work'); DATA = f'{W}/data'; IMG = os.environ.get('FND_FD20K_IMG', f'{W}/raw/fd20k_img'); TSV = os.environ.get('FND_FD20K_TSV', f'{W}/raw/fakeddit_tsv')
for d in (IMG, TSV): os.makedirs(d, exist_ok=True)
N_NEW = int(os.environ.get('N_NEW', 16400)); SIZES = [1000, 2000, 3600, 10000, 20000]
import requests
from PIL import Image, ImageFile; ImageFile.LOAD_TRUNCATED_IMAGES = True
tr_tsv = glob.glob(f'{TSV}/**/multimodal_train.tsv', recursive=True)
if not tr_tsv:
    subprocess.run(['gdown', '--folder', 'https://drive.google.com/drive/folders/1jU7qgDqU1je9Y0PMKJ_f31yXRo5uWGFm', '-O', TSV, '--remaining-ok'])
    tr_tsv = glob.glob(f'{TSV}/**/multimodal_train.tsv', recursive=True)
print('tsv files', glob.glob(f'{TSV}/**/*.tsv', recursive=True), flush=True)
assert tr_tsv, 'multimodal_train.tsv not downloaded'
full = pd.read_csv(tr_tsv[0], sep='\t', dtype=str, on_bad_lines='skip')
print('full multimodal_train', full.shape, list(full.columns), flush=True)
df = pd.read_csv(f'{DATA}/fakeddit_clean.csv'); df['id'] = df.id.astype(str)
SPL = json.load(open(f'{DATA}/splits.json'))
norm = lambda s: re.sub(r'[^a-z0-9 ]', '', str(s).lower()).strip()
# label + text column calibration on ids shared with our subset
ov = full[full.id.isin(df.id)].merge(df[['id', 'text', 'label']], on='id')
print('overlap with our subset', len(ov), flush=True)
lab = full['2_way_label'].astype(int)
if len(ov):
    a0 = (ov['2_way_label'].astype(int) == 0).astype(int).eq(ov.label).mean(); print('agree(label==fake <-> 2way==0)', round(a0, 3))
    FAKE_IS_0 = a0 > 0.5
    for c in ('clean_title', 'title'): print('text match', c, round((ov[c].map(norm) == ov.text.map(norm)).mean(), 3))
    TXT = max(('clean_title', 'title'), key=lambda c: (ov[c].map(norm) == ov.text.map(norm)).mean())
else: FAKE_IS_0, TXT = True, 'clean_title'
full['label'] = ((lab == 0) if FAKE_IS_0 else (lab == 1)).astype(int); full['text'] = full[TXT].fillna('')
print('text column', TXT, 'fake_is_0', FAKE_IS_0, 'pool fake ratio', round(full.label.mean(), 3), flush=True)
ban_ids = set(df.id); ban_txt = set(df.text.map(norm))
pool = full[~full.id.isin(ban_ids) & ~full.text.map(norm).isin(ban_txt) & full.image_url.notna() & (full.text.str.len() > 0)].copy()
pool['nt'] = pool.text.map(norm); pool = pool.drop_duplicates('nt').drop_duplicates('image_url')
FR = df[df.split == 'train'].label.mean(); print('pool after filters', len(pool), 'target fake ratio', round(FR, 3), flush=True)
rng = np.random.default_rng(2026)
want = {1: int(round(N_NEW * FR)), 0: N_NEW - int(round(N_NEW * FR))}
cand = {k: pool[pool.label == k].sample(frac=1, random_state=2026) for k in (0, 1)}
S = requests.Session(); S.headers['User-Agent'] = 'Mozilla/5.0 (research dataset fetch)'
def fetch(r):
    out = f'{IMG}/{r.id}.jpg'
    if os.path.exists(out): return r.id
    try:
        u = r.image_url.replace('http://', 'https://')
        resp = S.get(u, timeout=15, allow_redirects=True)
        if resp.status_code != 200 or 'removed' in resp.url or len(resp.content) < 2000: return None
        im = Image.open(io.BytesIO(resp.content)).convert('RGB')
        if min(im.size) < 32: return None
        im.thumbnail((512, 512)); im.save(out, quality=90); return r.id
    except Exception: return None
got = {0: [], 1: []}
for k in (0, 1):
    c = cand[k]; pos = 0; t0 = time.time()
    while len(got[k]) < want[k] and pos < len(c):
        chunk = c.iloc[pos:pos + 2000]; pos += len(chunk)
        with ThreadPoolExecutor(48) as ex: ok = [i for i in ex.map(fetch, chunk.itertuples()) if i]
        got[k] += ok; print(f'label {k}: {len(got[k])}/{want[k]} ok after {pos} tried ({time.time()-t0:.0f}s)', flush=True)
    got[k] = got[k][:want[k]]
keep = set(got[0] + got[1]); new = pool[pool.id.isin(keep)].copy()
new['image_path'] = IMG + '/' + new.id + '.jpg'
new = new[['id', 'text', 'label', 'image_path', 'subreddit']].sample(frac=1, random_state=2026).reset_index(drop=True)
new.to_csv(f'{DATA}/fd20k.csv', index=False)
print('new posts', len(new), 'fake ratio', round(new.label.mean(), 3), 'subreddits', new.subreddit.value_counts().head(8).to_dict(), flush=True)
SC = {}
for s in range(5):
    base = list(SPL[f'train_{s}']); random.Random(s).shuffle(base)
    extra = new.id.sample(frac=1, random_state=s).tolist()
    for n in SIZES:
        if n - len(base) > len(extra): print('size', n, 'not reachable, have', len(base) + len(extra)); continue
        SC[f'train_{n}_{s}'] = base[:n] if n <= len(base) else base + extra[:n - len(base)]
print({k: len(v) for k, v in SC.items() if k.endswith('_0')})
json.dump(SC, open(f'{DATA}/scale_splits.json', 'w'))
print('PREP DONE', flush=True)
