# Noisy-label check, step 1: split each seed's 3600 train posts into halves A/B (2-fold cross-fit files).
import os, json, random
W = os.environ.get('FND_WORK', 'work'); SPL = json.load(open(f'{W}/data/splits.json'))
A, B = {}, {}
for s in (0, 1):
    tr = [str(i) for i in SPL[f'train_{s}']]; random.Random(500 + s).shuffle(tr); h = len(tr) // 2; A[str(s)], B[str(s)] = tr[:h], tr[h:]
for nm, d in (('A', A), ('B', B)): json.dump(d, open(f'{W}/data/noise_half{nm}.json', 'w'))
print('halves', {k: len(v) for k, v in A.items()})
