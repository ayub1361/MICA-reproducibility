"""Utilities of the roster members under the learned predictors, and their held-out quality. Run from the repository root."""
import numpy as np, pandas as pd, json, sys
from scipy.stats import kendalltau
sys.path.insert(0,'src')
from mica.exp_utilities import category_matrix, content_profiles, build_utility_matrix
D='data/processed/google_dj/'; M='models_google_pre_pandemic/'; T='google_pre_pandemic'
users=np.load('work/learned_predictor/users.npy',allow_pickle=True); items=np.load('work/learned_predictor/items.npy',allow_pickle=True); ux={u:j for j,u in enumerate(users)}; ix={u:j for j,u in enumerate(items)}
def load(f):
    x=np.fromfile(f,np.float32); U,I,k=map(int,x[:3]); mu=float(x[3]); o=4
    bu=x[o:o+U];o+=U;bi=x[o:o+I];o+=I;P=x[o:o+U*k].reshape(U,k);o+=U*k;Q=x[o:o+I*k].reshape(I,k); return mu,bu,bi,P,Q
mf,bpr=load('work/learned_predictor/mf.bin'),load('work/learned_predictor/bpr.bin')
print('factor share of MF score sd', float(np.std((mf[3][:20000]*mf[4][np.random.default_rng(0).integers(len(items),size=20000)]).sum(1))))
ub=pd.read_parquet(M+f'user_bias_{T}.parquet').set_index('user_id')['user_bias']; ib=pd.read_parquet(M+f'item_bias_{T}.parquet').set_index('business_id')['item_bias']; gm=json.load(open(M+f'predictor_meta_{T}.json'))['global_mean']
mm=lambda X:(X-X.min(1,keepdims=True))/(X.max(1,keepdims=True)-X.min(1,keepdims=True))
def pacc(S,ui,ii,st):
    df=pd.DataFrame(dict(u=ui,i=ii,s=st)); out=[]
    for u,g in df.groupby('u'):
        if g.s.nunique()<2: continue
        p=S[u,g.i.to_numpy()]; s=g.s.to_numpy(); a,b=np.triu_indices(len(s),1); m=s[a]!=s[b]; dp=np.sign(p[a][m]-p[b][m]); out.append((( dp==np.sign(s[a][m]-s[b][m])).sum()+.5*(dp==0).sum())/m.sum())
    return np.mean(out),len(out)
def auc(S,seen,ui,ii):
    out=[]; df=pd.DataFrame(dict(u=ui,i=ii)).drop_duplicates()
    for u,g in df.groupby('u'):
        pos=np.array([i for i in g.i if (u,i) not in seen]); 
        if len(pos)==0: continue
        neg=np.ones(S.shape[1],bool); neg[g.i.to_numpy()]=False
        for i in pos: neg[i]=False
        ng=np.array([j for j in np.flatnonzero(neg) if (u,j) not in seen]); p=S[u,pos][:,None]; n=S[u,ng][None]; out.append(((p>n)+.5*(p==n)).mean())
    return np.mean(out),len(out)
rows=[]
for c in ('philadelphia','tampa'):
    pois=pd.read_parquet(D+f'cities/pois_{c}_{T}.parquet'); pid=pois.business_id.to_numpy(); pj={q:j for j,q in enumerate(pid)}; f=[('business_id','in',list(pid))]
    tr=pd.read_parquet(D+f'reviews_train_{T}.parquet',columns=['user_id','business_id'],filters=f); te=pd.read_parquet(D+f'reviews_test_{T}.parquet',columns=['user_id','business_id','stars'],filters=f)
    g=pd.read_parquet(D+f'cities/groups_{c}_{T}_n3.parquet'); roster=[u for m in g.members for u in m]
    te=te[te.user_id.isin(ux)&te.user_id.isin(set(tr.user_id))]; cnt=te.user_id.value_counts(); ev=[u for u in cnt[cnt>=2].index]
    allu=list(dict.fromkeys(roster+ev)); uj={u:j for j,u in enumerate(allu)}
    cats=category_matrix(pois); iv,uv=content_profiles(tr,cats,set(allu))
    B=build_utility_matrix(allu,pois,gm,ub,ib,iv,uv,.5)
    ur=[ux[u] for u in allu]; ir=[ix[q] for q in pid]
    R=mf[0]+mf[1][ur][:,None]+mf[2][ir][None]+mf[3][ur]@mf[4][ir].T; A1=(np.clip(R,1,5)-1)/4
    Z=bpr[2][ir][None]+bpr[3][ur]@bpr[4][ir].T
    U={'eq13':B,'A1_mf_rating':A1,'A2_mf_minmax':mm(R),'A3_bpr_minmax':mm(Z)}
    te=te[te.user_id.isin(uj)]; ui=te.user_id.map(uj).to_numpy(); ii=te.business_id.map(pj).to_numpy(); st=te.stars.to_numpy()
    t2=tr[tr.user_id.isin(uj)]; seen=set(zip(t2.user_id.map(uj),t2.business_id.map(pj)))
    for n,S in U.items():
        S=S.astype(np.float64); k=[np.mean([kendalltau(S[uj[m[a]]],S[uj[m[b]]]).statistic for a,b in ((0,1),(0,2),(1,2))]) for m in g.members]
        pa=pacc(S,ui,ii,st); au=auc(S,seen,ui,ii); rows.append(dict(city=c,model=n,pair_acc=pa[0],n_users=pa[1],auc=au[0],n_auc=au[1],kendall=np.mean(k),spread=S[:len(roster)].std(1).mean())); print(rows[-1],flush=True)
        np.savez(f'work/learned_predictor/util_{n}_{c}.npz',users=np.array(roster,dtype=object),items=pid,U=S[:len(roster)])
pd.DataFrame(rows).to_csv('work/learned_predictor/model_quality.csv',index=False)
