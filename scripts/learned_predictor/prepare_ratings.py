"""Write the training split (up to 2017) as integer-coded arrays for factorize.c. Run from the repository root."""
import numpy as np, pandas as pd, time
D='data/processed/google_dj/'; T='google_pre_pandemic'; t0=time.time()
import pyarrow.parquet as pq
t=pq.read_table(D+f'reviews_train_{T}.parquet',columns=['user_id','business_id','stars','date'])
t=t.set_column(0,'user_id',t['user_id'].dictionary_encode()).set_column(1,'business_id',t['business_id'].dictionary_encode())
t=t.combine_chunks().unify_dictionaries(); 
u=t['user_id'].chunk(0) if t['user_id'].num_chunks==1 else t['user_id'].combine_chunks()
b=t['business_id'].combine_chunks() if hasattr(t['business_id'],'combine_chunks') else t['business_id']
uc=np.asarray(u.indices); un=np.asarray(u.dictionary.to_pylist(),dtype=object); bc=np.asarray(b.indices); bn=np.asarray(b.dictionary.to_pylist(),dtype=object)
r=t['stars'].to_numpy().astype(np.float32); d=t['date'].to_numpy()
keepU=set()
P=set()
for c in ('philadelphia','tampa'):
    g=pd.read_parquet(D+f'cities/groups_{c}_{T}_n3.parquet'); keepU|={x for m in g.members for x in m}
    P|=set(pd.read_parquet(D+f'cities/pois_{c}_{T}.parquet').business_id)
nu=np.bincount(uc); ni=np.bincount(bc)
ku=(nu>=5)|np.array([x in keepU for x in un]); ki=(ni>=10)|np.array([x in P for x in bn])
m=ku[uc]&ki[bc]; uc,bc,r,d=uc[m],bc[m],r[m],d[m]
uu,uc=np.unique(uc,return_inverse=True); ii,bc=np.unique(bc,return_inverse=True)
o=np.argsort(d,kind='stable'); uc,bc,r=uc[o].astype(np.int32),bc[o].astype(np.int32),r[o]
print(len(r),len(uu),len(ii),'roster found',len(keepU&set(un[uu])),len(keepU),'cat',len(P&set(bn[ii])),len(P),time.time()-t0)
uc.tofile('work/learned_predictor/u.bin');bc.tofile('work/learned_predictor/i.bin');r.tofile('work/learned_predictor/r.bin'); np.save('work/learned_predictor/users.npy',un[uu],allow_pickle=True); np.save('work/learned_predictor/items.npy',bn[ii],allow_pickle=True)
