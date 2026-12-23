# Mixed-source training (QVL-3B LoRA trained on Fakeddit + 100 Snopes + 100 MediaEval-EN posts from even-indexed events,
# run 'qvl3b_xdev_lora', Dec 12) evaluated on HELD-OUT target posts only (training ids reconstructed with the same RNG),
# alone and fused with the zero-shot knowledge expert. Paired bootstrap vs. zero-shot (ME: event-cluster too).
import os, numpy as np, pandas as pd
os.environ.setdefault('NREP', '1')
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'xdom_combo.py')).read().split('for dom, tag in')[0])
from sklearn.metrics import roc_auc_score
def xd_ids(seed):
    r_ = np.random.default_rng(100 + seed); mp = me[me.en == 1].copy(); evs = sorted(mp.event.astype(str).unique())
    mp = mp[mp.event.astype(str).isin(evs[0::2])]
    return set(map(str, r_.choice(sn.id.values, 100, replace=False))) | set(map(str, r_.choice(mp.id.values, min(100, len(mp)), replace=False))), set(evs[0::2])
def boot(y, a, b, grp=None, B=2000, rng=np.random.default_rng(0)):
    out = {k: [] for k in ('auc', 'acc', 'mf1', 'f1')}; G = None if grp is None else np.unique(grp)
    for _ in range(B):
        i = rng.integers(0, len(y), len(y)) if G is None else np.concatenate([np.where(grp == g)[0] for g in rng.choice(G, len(G))])
        if len(np.unique(y[i])) < 2: continue
        ma, mb = metrics(y[i], a[i]), metrics(y[i], b[i])
        for k in out: out[k].append(mb[k] - ma[k])
    return {k: (round(float(np.mean(v)), 3), round(float(2 * min(np.mean(np.array(v) <= 0), np.mean(np.array(v) >= 0))), 4)) for k, v in out.items()}
for dom, D in (('sn', 'snopes'), ('me', 'me')):
    d = build(dom); df = sn if dom == 'sn' else me; mask = np.ones(len(sn), bool) if dom == 'sn' else (me.en.values == 1)
    allids = df.id.values[mask]; keepi = np.isin(allids, d['ids'])
    for s in (0, 1):
        tr, evtr = xd_ids(s)
        px = np.load(f'{PK}/results/probs_{D}_qvl3b_xdev_lora_s{s}.npy')[mask][keepi]
        pb = np.load(f'{PK}/results/probs_{D}_qvl3b_lora_s{s}.npy')[mask][keepi]
        held = ~np.isin(d['ids'], list(tr))
        if dom == 'me': held &= ~pd.Series(d['grp']).isin(evtr).values      # unseen events only
        y = d['y'][held]; zx, zb = logit(px[held]), logit(pb[held]); zk, zp = d['zknow'][held], d['zpat'][held]
        g = None if dom == 'sn' else d['grp'][held]
        ref = zk if dom == 'sn' else zp
        cands = {'zero-shot ref (' + ('knowledge' if dom == 'sn' else 'pattern') + ')': ref, 'QVL base (Fakeddit only)': zb, 'QVL mixed-source': zx,
                 'ref + mixed (avg logit)': (ref + zx) / 2, 'knowledge + pattern + mixed': (zk + zp + zx) / 3}
        print(f'\n=== {dom} seed {s}: held-out n={held.sum()} fake={y.mean():.3f}' + ('' if g is None else f' events={len(np.unique(g))}'))
        for nm, z in cands.items():
            m = metrics(y, sig(z)); line = f'   {nm:32s} ' + ' '.join(f'{k}={v:.3f}' for k, v in m.items())
            if not nm.startswith('zero'): line += ' | post ' + str(boot(y, sig(ref), sig(z))) + ('' if g is None else ' | event ' + str(boot(y, sig(ref), sig(z), g)))
            print(line)
