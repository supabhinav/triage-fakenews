# Restrict a claims file to ids whose web (and caption) retrieval finished, so every condition is evaluated on the same posts.
# usage: python ev_finalize.py DS mode1,mode2   (keeps the full file as {DS}_claims_full.csv)
import sys, os, glob, json, pandas as pd
EV = os.environ.get('FND_WORK', 'work') + '/data/evidence'; DS, MODES = sys.argv[1], sys.argv[2].split(',')
f = f'{EV}/{DS}_claims.csv'; full = f'{EV}/{DS}_claims_full.csv'
c = pd.read_csv(full if os.path.exists(full) else f, dtype={'id': str})
if not os.path.exists(full): c.to_csv(full, index=False)
keep = set(c.id)
for m in MODES:
    got = set()
    for g in glob.glob(f'{EV}/{DS}_{m}_raw_*.jsonl'):
        for l in open(g):
            try: got.add(json.loads(l)['id'])
            except Exception: pass
    keep &= got
c2 = c[c.id.isin(keep)]; c2.to_csv(f, index=False)
print(DS, 'finalized', len(c2), 'of', len(c), 'fake share', round(c2.label.mean(), 3), flush=True)
