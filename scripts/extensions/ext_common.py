# Shared helpers for the extension experiments (consistency features, OCR, VLM captions).
import os, json, numpy as np, pandas as pd
W = os.environ.get('FND_WORK', 'work'); DATA, FEAT, RES = f'{W}/data', f'{W}/features', f'{W}/results'; EXT = f'{DATA}/ext'
RESX = f'{RES}/ext'
for d in (EXT, FEAT, RES, RESX): os.makedirs(d, exist_ok=True)
def frames():
    df = pd.read_csv(f'{DATA}/fakeddit_clean.csv'); sn = pd.read_csv(f'{DATA}/snopes_clean.csv'); me = pd.read_csv(f'{DATA}/mediaeval_clean.csv')
    for x in (df, sn, me): x['id'] = x.id.astype(str); x['text'] = x.text.fillna('').astype(str)
    return df, sn, me
def all_paths():
    df, sn, me = frames(); SPL = json.load(open(f'{DATA}/splits.json'))
    te = set(map(str, SPL['test'])); d1 = df[df.id.isin(te)]; d2 = df[~df.id.isin(te)]
    seen, out = set(), []
    for fr in (sn, me, d1, d2):  # priority: cross-domain first, then Fakeddit test, then train
        for p in fr.image_path:
            if isinstance(p, str) and p not in seen: seen.add(p); out.append(p)
    return out
def shard(lst, k, n): return lst[k::n]
