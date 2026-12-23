"""Rebuild the per-post score files the CPU analyses read, from the csvs shipped in results/scores/.

  results/scores/llm/*.csv                     -> $FND_WORK/results/*.csv                      (LLM / evidence-LLM p_fake)
  results/scores/pattern_probs_{snopes,me}.csv -> $FND_WORK/results/probs_{snopes,me}_<model>_s<seed>.npy

usage: python scripts/unpack_scores.py      (existing files are kept)
"""
import glob, os, shutil
import numpy as np, pandas as pd

RES = os.path.join(os.environ.get('FND_WORK', 'work'), 'results'); os.makedirs(RES, exist_ok=True)
SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results', 'scores')
n = 0
for f in glob.glob(f'{SRC}/llm/*.csv'):
    dst = f'{RES}/{os.path.basename(f)}'
    if not os.path.exists(dst): shutil.copy(f, dst); n += 1
for dom in ('snopes', 'me'):
    d = pd.read_csv(f'{SRC}/pattern_probs_{dom}.csv', dtype={'id': str})
    for c in d.columns.drop(['id', 'label']):
        dst = f'{RES}/probs_{dom}_{c}.npy'
        if not os.path.exists(dst): np.save(dst, d[c].values.astype(np.float32)); n += 1
print('wrote', n, 'files to', RES)
