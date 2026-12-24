# Two-sided paired bootstrap (10,000) + Holm for the evidence comparisons, from released per-post CSVs.
import numpy as np,pandas as pd
from scipy.stats import rankdata
import os;R=os.environ.get('RES','results');PK=os.environ.get('PK','work')
lab={}
for f in('snopes','mediaeval'):
    x=pd.read_csv(f'{PK}/data/{f}_clean.csv',dtype={'id':str});lab.update(zip(x.id,x.label))
me=pd.read_csv(f'{PK}/data/mediaeval_clean.csv',dtype={'id':str});ev=dict(zip(me.id,me.event))
lg=lambda p:np.log(np.clip(p,1e-15,1-1e-15)/(1-np.clip(p,1e-15,1-1e-15)))
def L(m,D,c):
    x=pd.read_csv(f'{R}/ev_{m}_{D}_{c}.csv',dtype={'id':str}).drop_duplicates('id').dropna(subset=['p_fake']);return dict(zip(x.id,x.p_fake))
def none(m,D):
    f=f'{R}/ev_{m}_{D}_none.csv' if m=='vl7b4' else f'{R}/llm{m}_{D}_fact.csv'
    x=pd.read_csv(f,dtype={'id':str}).drop_duplicates('id').dropna(subset=['p_fake']);return dict(zip(x.id,x.p_fake))
def auc(y,s):
    r=rankdata(s);n1=y.sum();return (r[y==1].sum()-n1*(n1+1)/2)/(n1*(len(y)-n1))
rng=np.random.default_rng(0);B=10000;rows=[]
def test(name,D,a,b):
    ids=sorted(set.intersection(*[set(x) for x in a+b]));y=np.array([lab[i] for i in ids]).astype(int)
    T1=(lambda v:v) if len(a)==1 else lg;sa=np.mean([T1(np.array([x[i] for i in ids])) for x in a],0);sb=np.mean([T1(np.array([x[i] for i in ids])) for x in b],0)
    n=len(ids);d=[];g=np.array([ev.get(i) for i in ids]) if D=='me' else None
    if D=='me':U=np.unique(g);I={u:np.where(g==u)[0] for u in U}
    for _ in range(B):
        ix=rng.integers(0,n,n) if g is None else np.concatenate([I[u] for u in rng.choice(U,len(U))])
        if 0<y[ix].mean()<1:d.append(auc(y[ix],sa[ix])-auc(y[ix],sb[ix]))
    d=np.array(d);p=min(1,2*min((d<=0).sum()+1,(d>=0).sum()+1)/(len(d)+1));lo,hi=np.percentile(d,[2.5,97.5])
    rows.append([D,name,n,auc(y,sa),auc(y,sb),auc(y,sa)-auc(y,sb),lo,hi,p])
T=['14b','32b','vl7b4']
for D in('snopes','me'):
    for m in T:
        test(f'{m} all_clean vs none',D,[L(m,D,'all_clean')],[none(m,D)])
        test(f'{m} allrev vs none',D,[L(m,D,'allrev')],[none(m,D)])
        test(f'{m} allrev vs all_clean',D,[L(m,D,'allrev')],[L(m,D,'all_clean')])
    test('ens all_clean vs none',D,[L(m,D,'all_clean') for m in T],[none(m,D) for m in T])
    test('ens allrev vs none',D,[L(m,D,'allrev') for m in T],[none(m,D) for m in T])
    test('ens allrev vs all_clean',D,[L(m,D,'allrev') for m in T],[L(m,D,'all_clean') for m in T])
o=pd.DataFrame(rows,columns='dataset comparison n auc_a auc_b d lo hi p'.split())
for D,k in o.groupby('dataset'):
    s=k.p.sort_values();a=0
    for r,(i,p) in enumerate(s.items()):a=max(a,min(1,p*(len(s)-r)));o.loc[i,'p_holm']=a
import os;os.makedirs('/mnt/project-files/paper/revision_dec23',exist_ok=True)
o.round(4).to_csv('/mnt/project-files/paper/revision_dec23/evidence_stats_two_sided_holm_v2.csv',index=False);print(o.round(4).to_string())
