# Mixed-domain (xd100) analysis: Fakeddit test + held-out Snopes / MediaEval-EN (xd training posts excluded), vs base 3B LoRA on the same subsets.
import json, os, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, precision_score, recall_score
W = os.environ.get('FND_WORK', 'work'); DATA, RES = f'{W}/data', f'{W}/results'
df = pd.read_csv(f'{DATA}/fakeddit_clean.csv'); sn = pd.read_csv(f'{DATA}/snopes_clean.csv'); me = pd.read_csv(f'{DATA}/mediaeval_clean.csv')
for x in (df, sn, me): x['id'] = x.id.astype(str)
SPL = json.load(open(f'{DATA}/splits.json')); lab = df.set_index('id').label
yte = lab.loc[[str(i) for i in SPL['test']]].values; ysn = sn.label.values; yme = me.label.values; en = me.en.values == 1
def m(y, p):
    yp = (p >= .5).astype(int)
    return dict(acc=accuracy_score(y, yp), P=precision_score(y, yp, zero_division=0), R=recall_score(y, yp, zero_division=0), F1=f1_score(y, yp, zero_division=0), AUC=roc_auc_score(y, p))
def boot_auc(y, pa, pb, n=2000, rng=np.random.default_rng(0)):
    d = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) < 2: continue
        d.append(roc_auc_score(y[i], pa[i]) - roc_auc_score(y[i], pb[i]))
    d = np.array(d); return d.mean(), 2 * min((d <= 0).mean(), (d >= 0).mean())
rows = []; L = ['# Mixed-domain fine-tune (xd100): 100 Snopes + 100 MediaEval-EN posts added to 3.6k Fakeddit training', '']
for s in range(4):
    nx = f'qvl3b_xd100_lora_s{s}'; nb = f'qvl3b_lora_s{s}'
    if not os.path.exists(f'{RES}/probs_{nx}.npy'): continue
    xd = set(json.load(open(f'{RES}/xd_ids_{nx}.json')))
    hs = ~sn.id.isin(xd).values; hm = en & ~me.id.isin(xd).values
    P = {k: np.load(f'{RES}/{pre}{nx}.npy') for k, pre in (('te', 'probs_'), ('sn', 'probs_snopes_'), ('me', 'probs_me_'))}
    r = dict(seed=s, model='xd100', **{f'te_{k}': v for k, v in m(yte, P['te']).items()}, sn_auc=roc_auc_score(ysn[hs], P['sn'][hs]), sn_acc=accuracy_score(ysn[hs], P['sn'][hs] >= .5),
             me_auc=roc_auc_score(yme[hm], P['me'][hm]), me_acc=accuracy_score(yme[hm], P['me'][hm] >= .5), n_sn=int(hs.sum()), n_me=int(hm.sum()))
    rows.append(r)
    if os.path.exists(f'{RES}/probs_{nb}.npy'):
        B = {k: np.load(f'{RES}/{pre}{nb}.npy') for k, pre in (('te', 'probs_'), ('sn', 'probs_snopes_'), ('me', 'probs_me_'))}
        rb = dict(seed=s, model='base', **{f'te_{k}': v for k, v in m(yte, B['te']).items()}, sn_auc=roc_auc_score(ysn[hs], B['sn'][hs]), sn_acc=accuracy_score(ysn[hs], B['sn'][hs] >= .5),
                  me_auc=roc_auc_score(yme[hm], B['me'][hm]), me_acc=accuracy_score(yme[hm], B['me'][hm] >= .5), n_sn=int(hs.sum()), n_me=int(hm.sum()))
        rows.append(rb)
        for k, y, msk in (('sn', ysn, hs), ('me', yme, hm)):
            d, p = boot_auc(y[msk], P[k][msk], B[k][msk]); L.append(f'- seed {s} {k} AUC xd - base = {d:+.3f} (bootstrap p={p:.3f})')
R = pd.DataFrame(rows); R.to_csv(f'{RES}/xd_analysis.csv', index=False)
L += ['', R.round(3).to_markdown(index=False), '', 'Means by model:', '', R.groupby('model').mean(numeric_only=True).drop(columns='seed').round(3).to_markdown()]
open(f'{RES}/xd_tables.md', 'w').write('\n'.join(L)); print(R.groupby('model').mean(numeric_only=True).round(3).to_string())
