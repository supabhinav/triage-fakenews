"""Directory layout. Every script reads and writes under one work directory.

FND_WORK (default ./work): data/ (clean tables, splits), features/ (cached embeddings), results/ (per-post
probabilities, score csvs, tables), ckpt/ (LoRA adapters + heads), logs/.
FND_RAW (default $FND_WORK/raw): downloaded archives and images (large, never committed).
"""
import os

WORK = os.environ.get('FND_WORK', 'work')
RAW = os.environ.get('FND_RAW', os.path.join(WORK, 'raw'))
DATA, FEAT, RES, CKPT, LOGS = (os.path.join(WORK, d) for d in ('data', 'features', 'results', 'ckpt', 'logs'))


def ensure_dirs():
    for d in (DATA, FEAT, RES, CKPT, LOGS, RAW):
        os.makedirs(d, exist_ok=True)
