"""Where does the negative signed error come from? sigma and e-bar with category profiles built
(a) for roster members only (as in fit_disjoint_calibration.py), (b) for every calibration user."""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0,'src')
from mica.exp_utilities import category_matrix, content_profiles, to_utility
from mica.s13_kappa_blend import blended_prediction
from mica.fit_disjoint_calibration import per_user_trajectory_sums, disjoint_partition
from mica.calibration_group import calibrate_group_max
D='data/processed/'; M='models/'; tag='pre_pandemic'
ub=pd.read_parquet(M+f'user_bias_{tag}.parquet').set_index('user_id')['user_bias']; ib=pd.read_parquet(M+f'item_bias_{tag}.parquet').set_index('business_id')['item_bias']
gm=json.load(open(M+f'predictor_meta_{tag}.json'))['global_mean']
for slug in ('philadelphia','tampa'):
    pois=pd.read_parquet(D+f'cities/pois_{slug}_{tag}.parquet'); g=pd.read_parquet(D+f'cities/groups_{slug}_{tag}_n3.parquet')
    ids=[('business_id','in',list(pois.business_id))]
    cal=pd.read_parquet(D+f'reviews_calibration_{tag}.parquet',filters=ids); tr=pd.read_parquet(D+f'reviews_train_{tag}.parquet',filters=ids)
    cal=cal[cal.user_id.isin(ub.index)&cal.business_id.isin(ib.index)].reset_index(drop=True)
    obs=to_utility(cal.stars.to_numpy(float)); roster={u for m in g.members for u in m}
    cats=category_matrix(pois)
    for lab,us in (('roster profiles',roster),('all calibration users',set(cal.user_id))):
        iv,uv=content_profiles(tr,cats,us); has=cal.user_id.isin(uv.index)
        pred=blended_prediction(cal,pois,gm,ub,ib,iv,uv,.5); c=cal.assign(over=pred-obs)
        rep=[]
        S=c.groupby('user_id')['over'].apply(np.array)
        for seed in (7,8,9,10,11):
            s=per_user_trajectory_sums(S,horizon=4,seed=seed); mat,_=disjoint_partition(s,n_members=3)
            rep.append(calibrate_group_max(mat,delta=.1,n_members=3,clip_at_zero=True).offset)
        bias=blended_prediction(cal,pois,gm,ub,ib,iv,uv,0.)
        print(slug,lab,'n',len(cal),'units',len(mat),'share with profile %.3f'%has.mean(),'ebar %.3f'%c.over.mean(),'ebar|profile %.3f'%c.over[has].mean(),'rating-part err %.3f'%(bias-obs).mean(),'sigma',np.round(rep,3), 'mean obs %.3f'%obs.mean())
