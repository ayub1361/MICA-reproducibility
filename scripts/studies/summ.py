import sys, numpy as np, pandas as pd
from scipy.stats import binomtest
def wilson(k,n,z=1.96):
    if n==0: return (np.nan,np.nan)
    p=k/n; d=1+z*z/n; c=(p+z*z/(2*n))/d; h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/d; return (max(0,c-h),min(1,c+h))
for f in sys.argv[1:]:
    d=pd.read_csv(f); d=d[d.policy.notna()]
    if 'family' in d: d=d[d.family!='adversarial']
    print('==',f, 'groups',d.group_id.nunique())
    rows=[]
    for p,g in d.groupby('policy',sort=False):
        k=int(g.irrecoverable.sum()); n=len(g); lo,hi=wilson(k,n)
        t=np.concatenate([np.array(str(x).split('|'),float) for x in g.times_ms if isinstance(x,str) and x])
        r=dict(policy=p,n=n,irrec=k/n,ci=f'[{lo:.3f},{hi:.3f}]',contract=g.contract_met.mean(),interv=g.n_overrides.sum()/g.n_decisions.clip(lower=0).sum() if g.n_decisions.sum() else np.nan,
               interv_per4=g.override_rate.mean(),loss=g.base_score_loss.mean(),worst=g.worst_cov.mean(),p50=np.median(t) if len(t) else np.nan,p95=np.percentile(t,95) if len(t) else np.nan,p99=np.percentile(t,99) if len(t) else np.nan,mx=t.max() if len(t) else np.nan, calls=g.milp_calls.sum()/g.n_decisions.sum())
        if 'eval_mf_contract_met' in g: r.update(mf_contract=g.eval_mf_contract_met.mean(), mf_cov=g.eval_mf_cov_min.mean())
        if 'realised_feasible' in g: r.update(real_feas=g.realised_feasible.mean())
        rows.append(r)
    print(pd.DataFrame(rows).round(4).to_string(index=False))
