# EasyOCR (English) text found in every image. usage: python ext_ocr.py <shard> <nshards>
import os, sys, time, subprocess, pandas as pd, numpy as np
import easyocr  # pip install easyocr (see requirements-extras.txt)
from PIL import Image, ImageFile; ImageFile.LOAD_TRUNCATED_IMAGES = True
from ext_common import EXT, all_paths, shard
K, N = int(sys.argv[1]), int(sys.argv[2]); out = f'{EXT}/ocr_{K}of{N}.csv'
done = {}
if os.path.exists(out): d = pd.read_csv(out, keep_default_na=False); done = {r.path: (r.ocr, r.conf, r.n_boxes, r.area) for r in d.itertuples()}
paths = [p for p in shard(all_paths(), K, N) if p not in done]; print('to OCR', len(paths), flush=True)
reader = easyocr.Reader(['en'], gpu=True, verbose=False); t0 = time.time()
def save(): pd.DataFrame([(p, *v) for p, v in done.items()], columns=['path', 'ocr', 'conf', 'n_boxes', 'area']).to_csv(out, index=False)
for k, p in enumerate(paths):
    try:
        im = Image.open(p).convert('RGB'); s = 1024 / max(im.size)
        if s < 1: im = im.resize((int(im.width * s), int(im.height * s)))
        a = np.asarray(im); R = [r for r in reader.readtext(a, detail=1, paragraph=False) if r[2] >= 0.4 and len(r[1].strip()) > 1]
        area = sum(abs((np.max([q[0] for q in r[0]]) - np.min([q[0] for q in r[0]])) * (np.max([q[1] for q in r[0]]) - np.min([q[1] for q in r[0]]))) for r in R) / (a.shape[0] * a.shape[1])
        done[p] = (' '.join(r[1] for r in R)[:500], float(np.mean([r[2] for r in R])) if R else 0.0, len(R), float(area))
    except Exception as e: done[p] = ('', 0.0, 0, 0.0)
    if k % 500 == 0: save(); print(f'ocr {k}/{len(paths)} {time.time() - t0:.0f}s | {done[p][0][:80]}', flush=True)
save(); print('OCR DONE', len(done), flush=True); open(f'{EXT}/DONE_ocr_{K}of{N}', 'w').write('ok')
