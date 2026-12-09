# Download the base paper's data (Setiawan et al. 2025, figshare) and rebuild the clean tables and the fixed splits.
#   Fakeddit subset: authors' 4,000 train + 4,210 validation posts. label 1 = fake (the authors' "Yes" answer).
#   test  = the authors' validation file (4,210 posts, fixed for every run)
#   seeds 0-4: stratified 3,600 train / 400 val drawn from the 4,000 training posts; train_full = all 4,000
#   Snopes ("medical" subset): ratings mapped to real / fake, ambiguous ratings dropped -> 412 claims (70.9% fake)
# Outputs ($FND_WORK/data): fakeddit_clean.csv, snopes_clean.csv, splits.json. Images stay in $FND_RAW.
# usage: python scripts/data/prepare_data.py            (safe to re-run; downloads are cached and md5-checked)
import os, sys, json, re, hashlib, zipfile, urllib.request
import pandas as pd
from sklearn.model_selection import train_test_split
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from fnd.paths import DATA, RAW, ensure_dirs
from fnd.labels import SNOPES_REAL, SNOPES_FAKE
ensure_dirs()

FILES = {'fakeddit_subset.zip': ('https://ndownloader.figshare.com/files/54151397', 'ff15f06421ede911e5ce812bb155a748'),
         'snopes_medical.zip': ('https://ndownloader.figshare.com/files/53432579', 'd9a8d70103e941a1a3857706a56775b0')}

def md5(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''): h.update(c)
    return h.hexdigest()

for name, (url, want) in FILES.items():
    zp = f'{RAW}/{name}'
    if not os.path.exists(zp):
        print('downloading', name); urllib.request.urlretrieve(url, zp)
    assert md5(zp) == want, f'{name}: md5 mismatch, delete {zp} and re-run'
    out = f'{RAW}/{name[:-4]}'
    if not os.path.exists(out):
        with zipfile.ZipFile(zp) as z: z.extractall(out)

# ---- Fakeddit: parse the authors' Gemini-style jsonl files (image URI + "Title:" prompt + Yes/No answer)
FK = f'{RAW}/fakeddit_subset/fakeddit_subset'
img = {}
for dp, _, fs in os.walk(FK):
    for f in fs:
        if f.lower().endswith('.jpg'): img[os.path.splitext(f)[0]] = os.path.join(dp, f)

def parse(path, split):
    rows = []
    for line in open(path):
        rec = json.loads(line)['contents']; user, model = rec[0]['parts'], rec[1]['parts']
        uri = next(p['fileData']['fileUri'] for p in user if 'fileData' in p)
        prompt = next(p['text'] for p in user if 'text' in p)
        m = re.search(r'Title:"(.*?)"\s*\n', prompt, flags=re.S)
        rows.append(dict(id=os.path.splitext(os.path.basename(uri))[0], text=m.group(1) if m else '',
                         label=1 if model[0]['text'].strip().lower().startswith('yes') else 0, split=split))
    return rows

df = pd.DataFrame(parse(f'{FK}/training_data_fakeddit.jsonl', 'train') + parse(f'{FK}/validation_data_fakeddit.jsonl', 'val'))
df['image_path'] = df.id.map(img)
df = df[df.image_path.notna()].drop_duplicates('id').reset_index(drop=True)
df.to_csv(f'{DATA}/fakeddit_clean.csv', index=False)
df = pd.read_csv(f'{DATA}/fakeddit_clean.csv')   # re-read so id parsing matches every downstream script
print('fakeddit rows', len(df), '(expected 8210)'); print(pd.crosstab(df.split, df.label, margins=True))

# ---- fixed splits
test_df, pool = df[df.split == 'val'], df[df.split == 'train']
SPL = {'test': test_df.id.tolist(), 'train_full': pool.id.tolist()}
for s in range(5):
    tr, va = train_test_split(pool, test_size=400, stratify=pool.label, random_state=s)
    SPL[f'train_{s}'], SPL[f'val_{s}'] = tr.id.tolist(), va.id.tolist()
json.dump(SPL, open(f'{DATA}/splits.json', 'w'))
print({k: len(v) for k, v in SPL.items()})
ref = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data', 'splits', 'splits.json')
if os.path.exists(ref):
    print('splits identical to the released data/splits/splits.json:', json.load(open(ref)) == json.loads(json.dumps(SPL)))

# ---- Snopes
SN = f'{RAW}/snopes_medical/outputs'
sn = pd.read_csv(f'{SN}/data.csv'); sn = sn[sn.Rating.isin(SNOPES_REAL | SNOPES_FAKE)].copy()
sd = pd.DataFrame({'id': 'sn' + sn.ID.astype(str), 'text': sn.Title.fillna('').astype(str),
                   'label': sn.Rating.isin(SNOPES_FAKE).astype(int).values,
                   'image_path': [f'{SN}/images/{i}.jpg' for i in sn.ID]})
sd = sd[sd.image_path.map(os.path.exists)].reset_index(drop=True)
sd.to_csv(f'{DATA}/snopes_clean.csv', index=False)
print('snopes rows', len(sd), '(expected 412) | fake share', round(sd.label.mean(), 3), '(expected 0.709)')
