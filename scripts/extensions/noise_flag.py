# Noisy-label check, step 2: out-of-fold p_fake for every train post (model trained on the other half) ->
# flag posts whose given label gets p < THR; write data/noise_clean.json (train minus flagged) + results/noise_flags.csv.
import json, os, numpy as np, pandas as pd
W = os.environ.get('FND_WORK', 'work'); RES = f'{W}/results'; THR = float(os.environ.get('NOISE_THR', 0.1))
df = pd.read_csv(f'{W}/data/fakeddit_clean.csv'); df['id'] = df.id.astype(str); lab = dict(zip(df.id, df.label)); txt = dict(zip(df.id, df.text))
SPL = json.load(open(f'{W}/data/splits.json')); clean, rows = {}, []
for s in (0, 1):
    oof = {}
    for h in ('A', 'B'):
        nm = f'qvl3b_noise{h}_lora_s{s}'; ids = json.load(open(f'{RES}/xs_ids_{nm}.json')); p = np.load(f'{RES}/probs_xs_{nm}.npy'); oof.update(zip(ids, p))
    tr = [str(i) for i in SPL[f'train_{s}']]; y = np.array([lab[i] for i in tr]); p = np.array([oof[i] for i in tr]); pl = np.where(y == 1, p, 1 - p)
    fl = pl < THR; clean[str(s)] = [i for i, f in zip(tr, fl) if not f]
    acc = ((p >= .5) == y).mean(); print(f'seed {s}: OOF acc {acc:.4f}, flagged {fl.sum()} / {len(tr)} ({fl.mean():.1%}); flagged fake-labelled {int((fl & (y == 1)).sum())}, real-labelled {int((fl & (y == 0)).sum())}', flush=True)
    rows += [dict(seed=s, id=i, label=int(yy), p_fake=float(pp), text=txt[i]) for i, yy, pp, f in zip(tr, y, p, fl) if f]
json.dump(clean, open(f'{W}/data/noise_clean.json', 'w')); pd.DataFrame(rows).to_csv(f'{RES}/noise_flags.csv', index=False); print('NOISE FLAG DONE')
