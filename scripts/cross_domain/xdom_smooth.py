# Label-free test-time aggregation on MediaEval: average each expert's logit over posts sharing the same image
# (transductive, no labels). Paired bootstrap (post-level and event-cluster) vs. the raw scores.
import os, numpy as np, pandas as pd
os.environ.setdefault('NREP', '1')
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'xdom_combo.py')).read().split('for dom, tag in')[0]; exec(src)
d = build('me'); y = d['y']; ids = d['ids']
mm = me.set_index('id').loc[ids]; img = mm.image_id.values; ev = mm.event.values
def agg(z, g): return pd.Series(z).groupby(g).transform('mean').values
def boot(a, b, grp=None, B=2000, rng=np.random.default_rng(0)):
    out = {k: [] for k in ('auc', 'acc', 'mf1', 'f1')}; G = None if grp is None else np.unique(grp)
    for _ in range(B):
        i = rng.integers(0, len(y), len(y)) if G is None else np.concatenate([np.where(grp == g)[0] for g in rng.choice(G, len(G))])
        if len(np.unique(y[i])) < 2: continue
        ma, mb = metrics(y[i], a[i]), metrics(y[i], b[i])
        for k in out: out[k].append(mb[k] - ma[k])
    return {k: (round(float(np.mean(v)), 3), round(float(2 * min(np.mean(np.array(v) <= 0), np.mean(np.array(v) >= 0))), 3)) for k, v in out.items()}
rows = []
for nm, z in (('pattern', d['zpat']), ('knowledge', d['zknow']), ('avg', (d['zpat'] + d['zknow']) / 2)):
    p0, p1 = sig(z), sig(agg(z, img))
    r0, r1 = metrics(y, p0), metrics(y, p1)
    bp, be = boot(p0, p1), boot(p0, p1, ev)
    print(nm, 'raw', {k: round(v, 3) for k, v in r0.items()}, '\n   same-image', {k: round(v, 3) for k, v in r1.items()}, '\n   post-boot', bp, '\n   event-boot', be)
    rows.append(dict(expert=nm, **{f'raw_{k}': v for k, v in r0.items()}, **{f'img_{k}': v for k, v in r1.items()},
                     **{f'd_{k}': bp[k][0] for k in bp}, **{f'p_post_{k}': bp[k][1] for k in bp}, **{f'p_event_{k}': be[k][1] for k in be}))
pd.DataFrame(rows).round(4).to_csv(os.path.join(OUTD, 'xdom_smooth_me.csv'), index=False)
