import base64,zlib,numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score,f1_score
W='/kaggle/working';R=W+'/results'
sn=pd.read_csv(W+'/data/snopes_clean.csv',dtype={'id':str});me=pd.read_csv(W+'/data/mediaeval_clean.csv',dtype={'id':str})
IDS={'snopes':sn.id.tolist(),'me':me.id[me.en==1].tolist()};EV=dict(zip(me.id,me.event))
raw=np.frombuffer(zlib.decompress(base64.b64decode(open(W+'/code/stat/qr.b64').read())),'<u2');Q={};o=0
for k in ['qwen14b_snopes_fact','qwen14b_snopes_claim','qwen14b_me_fact','qwen14b_me_claim','qwen32b_snopes_fact','qwen32b_snopes_claim','qwen32b_me_fact']:
    n=len(IDS[k.split('_')[1]]);Q[k]=dict(zip(IDS[k.split('_')[1]],raw[o:o+n].astype(float)));o+=n
rng=np.random.default_rng(0);B=2000;L=[]
def idx(ds,ids):
    if ds!='me':return [rng.integers(0,len(ids),len(ids)) for _ in range(B)]
    ev=np.array([EV[i] for i in ids]);u=np.unique(ev);g={e:np.where(ev==e)[0] for e in u}
    return [np.concatenate([g[e] for e in rng.choice(u,len(u))]) for _ in range(B)]
ci=lambda x:f'[{np.percentile(x,2.5):.3f},{np.percentile(x,97.5):.3f}]'
for ds in ['snopes','me','fakeddit']:
    for pr in (['fact','claim'] if ds!='fakeddit' else ['fact']):
        for t in ['phi4','llama31_8b','gemma2_9b']:
            d=pd.read_csv(f'{R}/llm2_{t}_{ds}_{pr}.csv',dtype={'id':str})
            if ds!='fakeddit':d=d.set_index('id').loc[IDS[ds]].reset_index()
            y=d.label.values.astype(int);p=d.p_fake.values;I=idx(ds,d.id.tolist())
            ok=[i for i in I if 0<y[i].mean()<1]
            bs=[roc_auc_score(y[i],p[i]) for i in ok]
            s=f'{ds} {pr} {t} AUC {roc_auc_score(y,p):.3f} {ci(bs)} acc {((p>.5)==y).mean():.3f} F1 {f1_score(y,p>.5):.3f} n{len(d)}'
            for qm in ['qwen14b','qwen32b']:
                k=f'{qm}_{ds}_{pr}'
                if k not in Q:continue
                q=np.array([Q[k][i] for i in d.id])
                dd=np.array([roc_auc_score(y[i],p[i])-roc_auc_score(y[i],q[i]) for i in ok])
                pv=min(1,2*min((dd<=0).mean(),(dd>=0).mean()))
                s+=f' | {qm} {roc_auc_score(y,q):.3f} d {roc_auc_score(y,p)-roc_auc_score(y,q):+.3f} {ci(dd)} p {pv:.3f}'
            L.append(s);print('SG>',s,flush=True)
open(R+'/llm2_sig.txt','w').write('\n'.join(L)+'\n');print('SG> END')
