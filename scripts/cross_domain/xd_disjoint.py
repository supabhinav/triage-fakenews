# Leakage check for xd100 MediaEval gain: (a) image-disjoint and (b) event-disjoint held-out ME-EN subsets.
# Covers random xd100 seeds (subset = images/events not in that seed's training posts) and the event-disjoint xdev runs (odd-indexed events).
import json, os, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, accuracy_score
W = os.environ.get('FND_WORK', 'work'); DATA, RES = f'{W}/data', f'{W}/results'
me = pd.read_csv(f'{DATA}/mediaeval_clean.csv'); me['id'] = me.id.astype(str)
if 'event' not in me.columns: me['event'] = me.image_id.astype(str).str.rsplit('_', n=1).str[0]
me['event'] = me.event.astype(str)
en = (me.en == 1).values; y = me.label.values; evs = sorted(me[me.en == 1].event.unique())
rows = []
def add(tag, s, kind, mask):
    for model, nm in (('xd', tag), ('base', 'qvl3b_lora')):
        f = f'{RES}/probs_me_{nm}_s{s}.npy'
        if not os.path.exists(f) or mask.sum() < 20 or len(set(y[mask])) < 2: continue
        p = np.load(f); rows.append(dict(run=tag, seed=s, subset=kind, model=model, n=int(mask.sum()), n_events=int(me[mask].event.nunique()), auc=roc_auc_score(y[mask], p[mask]), acc=accuracy_score(y[mask], p[mask] >= .5)))
for tag in ('qvl3b_xd100_lora', 'qvl3b_xdev_lora'):
    for s in range(4):
        fi = f'{RES}/xd_ids_{tag}_s{s}.json'
        if not os.path.exists(fi) or not os.path.exists(f'{RES}/probs_me_{tag}_s{s}.npy'): continue
        ids = set(json.load(open(fi))); tr = me[me.id.isin(ids)]
        held = en & ~me.id.isin(ids).values
        add(tag, s, 'heldout_posts', held)
        add(tag, s, 'image_disjoint', held & ~me.image_id.isin(set(tr.image_id)).values)
        add(tag, s, 'event_disjoint', held & ~me.event.isin(set(tr.event)).values)
R = pd.DataFrame(rows); R.to_csv(f'{RES}/xd_disjoint.csv', index=False)
open(f'{RES}/xd_disjoint.md', 'w').write(R.round(3).to_markdown(index=False))
print('XDJ>' + ' | '.join(R.round(3).to_string(index=False).splitlines()))
