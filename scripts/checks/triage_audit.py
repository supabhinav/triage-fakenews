# TRIAGE audit (CPU only, minutes). Run beside triage.py on the notebook holding the original predictions:
#   W=/kaggle/working python triage_audit.py            -> results/trust_audit/audit.csv, audit_stats.csv, sml.csv
# Questions: (1) does the label-free gate still pick the right expert when zero-shot Qwen-3B is NOT also an input of the pattern
# expert (it is the third SML view, so sharing it breaks the independence assumption)? (2) what does TRIAGE-U score without web
# evidence? (3) two-sided tests with 10,000 resamples, MediaEval resampled by event, Holm-corrected, including TRIAGE vs plain average.
import os, sys, zlib, numpy as np, pandas as pd
PATS = {'as_published': 'fusionme_all_mlp,siglipme_lora,clipLme_lora,b32me_lora,Q3,ext_imgonly,ext_textonly',
        'no_shared_view': 'fusionme_all_mlp,siglipme_lora,clipLme_lora,b32me_lora,ext_imgonly,ext_textonly'}
if len(sys.argv) == 1:
    import subprocess
    jobs = [subprocess.Popen([sys.executable, __file__, k], env={**os.environ, 'PAT': v}) for k, v in PATS.items()]
    rc = [j.wait() for j in jobs]; print('rc', rc)
    if any(rc): sys.exit(1)
    O = f"{os.environ.get('W', '/kaggle/working')}/results/trust_audit"
    for f in ('audit', 'audit_stats', 'sml'): pd.concat([pd.read_csv(f'{O}/{f}_{k}.csv') for k in PATS]).to_csv(f'{O}/{f}.csv', index=False)
    print('AUDIT DONE'); sys.exit(0)
KEY = sys.argv[1]; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import triage as T
from scipy.stats import rankdata
OUT = f'{T.W}/results/trust_audit'; os.makedirs(OUT, exist_ok=True); B = int(os.environ.get('B', 10000))
def auc(y, r): n1 = y.sum(); return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))
K0, KE = {}, {}
for d in T.DOMS: K0[d], _, _ = T.knowledge(d, False); KE[d], _, _ = T.knowledge(d, True)
q3 = {d: np.array([T.Q3.get(i, .5) for i in T.IDS[d]]) for d in T.DOMS}
base = dict(pat='dagate', feats=T.RFEATS_ALL, prior=False, calsrc='all')
CFG = {f'{m}|{k}': dict(base, mode=mode, know=k) for k in ('kev', 'k0') for m, mode in
       (('TRIAGE-U', 'relgate'), ('average', 'avg'), ('knowledge', 'know'), ('static stack', 'stack'))}
CFG['pattern|-'] = dict(base, mode='pat', know='kev'); ood = T.ood_scores()
for k in ('kev', 'k0'): CFG[f'TRIAGE|{k}'] = dict(base, mode='soft', know=k)
P = {n: {d: [] for d in T.DOMS} for n in CFG}; R, S = [], []; rng = np.random.default_rng(0)
for s in T.SEEDS:
    pe, dis, _, _ = T.pattern_expert(s)
    for know, K in (('kev', KE), ('k0', K0)):
        V = {d: T.sml_rel([pe['dagate'][d], K[d], q3[d]]) for d in T.DOMS}
        for d in T.DOMS:
            y = T.Y[d]; n = len(y); tr = [2 * ((v > np.median(v)) == y)[y == 1].mean() / 2 + ((v > np.median(v)) == y)[y == 0].mean() - 1 for v in (pe['dagate'][d], K[d], q3[d])]
            bs = [T.sml_rel([v[i] for v in (pe['dagate'][d], K[d], q3[d])]) for i in rng.integers(0, n, (300, n))]
            S.append(dict(pat=KEY, seed=s, know=know, domain=d, v_pat=V[d][0], v_know=V[d][1], v_q3=V[d][2], true_pat=tr[0], true_know=tr[1], true_q3=tr[2],
                          share_favour_llm=np.mean([b[1] > b[0] for b in bs]), share_degenerate=np.mean([(b == 0).any() for b in bs])))
        data = {d: dict(y=T.Y[d], v=V[d], stack=pe['stack'][d], dagate=pe['dagate'][d], k0=K0[d], kev=KE[d],
                        R=T.rfeats(d, pe['dagate'][d], K[d], dis[d], ood, np.zeros(len(T.Y[d])), V[d][0] - V[d][1])) for d in T.DOMS}
        for n, c in CFG.items():
            if c['know'] != know: continue
            pr, g = T.evaluate(dict(c), data, s, False)
            for d in T.DOMS: P[n][d].append(pr[d]); R.append(dict(pat=KEY, system=n, seed=s, domain=d, gate=np.mean(g[d]), **T.met(T.Y[d], pr[d])))
rows = []
for d in T.DOMS:
    y = T.Y[d]; n = len(y); E = {c: np.mean(P[c][d], 0) for c in P}; rr = np.random.default_rng(zlib.crc32(d.encode()))
    ev = np.array([T.me_event[i] for i in T.IDS[d]]) if d == 'me' and T.me_event else None
    I = {e: np.where(ev == e)[0] for e in np.unique(ev)} if ev is not None else None
    b = B if n < 2000 else min(B, 4000); acc = {c: [] for c in E}
    for _ in range(b):
        ix = rr.integers(0, n, n) if I is None else np.concatenate([I[e] for e in rr.choice(list(I), len(I))])
        if not 0 < y[ix].mean() < 1: continue
        for c in E: acc[c].append(auc(y[ix], rankdata(E[c][ix])))
    acc = {c: np.array(v) for c, v in acc.items()}
    for k in ('kev', 'k0'):
        for a, bb in ((f'TRIAGE-U|{k}', 'pattern|-'), (f'TRIAGE-U|{k}', f'knowledge|{k}'), (f'TRIAGE-U|{k}', f'average|{k}'), (f'TRIAGE|{k}', f'average|{k}'), (f'TRIAGE|{k}', 'pattern|-')):
            x = acc[a] - acc[bb]; p = min(1, 2 * min((x <= 0).sum() + 1, (x >= 0).sum() + 1) / (len(x) + 1)); lo, hi = np.percentile(x, [2.5, 97.5])
            rows.append(dict(pat=KEY, domain=d, a=a, b=bb, d_auc=auc(y, rankdata(E[a])) - auc(y, rankdata(E[bb])), lo=lo, hi=hi, p=p))
st = pd.DataFrame(rows).sort_values('p').reset_index(drop=True); st['p_holm'] = np.minimum(1, np.maximum.accumulate(st.p * (len(st) - np.arange(len(st)))))
pd.DataFrame(R).to_csv(f'{OUT}/audit_{KEY}.csv', index=False); pd.DataFrame(S).to_csv(f'{OUT}/sml_{KEY}.csv', index=False); st.to_csv(f'{OUT}/audit_stats_{KEY}.csv', index=False)
m = pd.DataFrame(R).groupby(['system', 'domain'])[['AUC', 'mF1', 'gate']].mean().unstack(); print(KEY); print(m.round(3).to_string()); print(pd.DataFrame(S).groupby(['know', 'domain']).mean(numeric_only=True).round(2).to_string())
