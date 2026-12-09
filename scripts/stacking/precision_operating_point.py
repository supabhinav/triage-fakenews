import os, numpy as np, json, pandas as pd, sys
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
from sklearn.linear_model import LogisticRegression
D=os.environ.get('FND_WORK','work'); R=f'{D}/results'
fd=pd.read_csv(f'{D}/data/fakeddit_clean.csv'); lab=dict(zip(fd.id.astype(str),fd.label))
SP={k:[str(i) for i in v] for k,v in json.load(open(f'{D}/data/splits.json')).items()}
y=np.array([lab[i] for i in SP['test']])
def logit(p,e=1e-15): p=np.clip(np.asarray(p,float),e,1-e); return np.log(p/(1-p))
def csv(f): d=pd.read_csv(f'{R}/{f}.csv'); return dict(zip(d.id.astype(str),d.p_fake.fillna(.5)))
Q={k:{**csv(f'qwen_fakeddit_{k}'),} for k in ['post_fake','claim_true']}
out=[]
for target in [0.881, 0.90]:
  rows=[]
  for s in range(5):
    va=SP[f'val_{s}']; yv=np.array([lab[i] for i in va])
    Qf=lambda ids: np.column_stack([logit(np.array([Q[k][i] for i in ids])) for k in Q])
    Zv=np.column_stack([logit(np.load(f'{R}/probs_val_fusion_all_mlp_s{s}.npy')),Qf(va)])
    Zt=np.column_stack([logit(np.load(f'{R}/probs_fusion_all_mlp_s{s}.npy')),Qf(SP['test'])])
    c=LogisticRegression(max_iter=1000).fit(Zv,yv); pv=c.predict_proba(Zv)[:,1]; pt=c.predict_proba(Zt)[:,1]
    ts=np.sort(np.unique(pv)); ok=[t for t in ts if (pv>t).sum()>=20 and precision_score(yv,pv>t)>=target]
    t=min(ok)
    yh=pt>t; rows.append(dict(thr=t,acc=accuracy_score(y,yh),prec=precision_score(y,yh),rec=recall_score(y,yh),f1=f1_score(y,yh)))
  d=pd.DataFrame(rows); print('late fusion, val-chosen thr for val precision >=',target); print(d.mean().round(3).to_dict(), 'prec sd', round(d.prec.std(),3))
# precision at paper recall (operating point read off the test PR curve, seed-avg probs) for reference
for nm,pat in [('late2q','probs_late_2q_s{s}.npy'),('lora_r16','probs_lora_r16_s{s}.npy'),('lora_r8','probs_lora_r8_s{s}.npy')]:
  for rr in [0.693,0.727]:
    ps=[]
    for s in range(5):
      p=np.load(f'{R}/'+pat.format(s=s)); t=np.quantile(p[y==1],1-rr); ps.append(precision_score(y,p>t))
    print(nm,'precision at recall',rr,round(np.mean(ps),3))
