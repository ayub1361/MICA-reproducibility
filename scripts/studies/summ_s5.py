import sys, pandas as pd, numpy as np
from scipy.stats import binomtest
def wil(k,n,z=1.96):
  p=k/n; d=1+z*z/n; c=(p+z*z/(2*n))/d; h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/d; return max(0,c-h),min(1,c+h)
for f in sys.argv[1:]:
  d=pd.read_csv(f); d=d[d.family!='adversarial'] if 'family' in d else d
  print('==',f.split('/')[-1][:40],'groups',d.group_id.nunique(), 'users', len(set('|'.join(d.members_ids.unique()).split('|'))))
  m=d[d.policy=='vista'].set_index('group_id').irrecoverable
  rows=[]
  for p,g in d.groupby('policy'):
    k=g.irrecoverable.sum(); n=len(g); o=g.set_index('group_id').irrecoverable
    b=((o==1)&(m==0)).sum(); c=((o==0)&(m==1)).sum(); pv=binomtest(int(b),int(b+c)).pvalue if b+c>0 else np.nan
    rows.append(dict(policy=p,k=k,n=n,irrec=k/n,lo=wil(k,n)[0],hi=wil(k,n)[1],contract=g.contract_met_robust.mean(),interv=g.override_rate.mean(),loss=g.base_score_loss.mean(),worst=g.worst_member_coverage.mean(),disc=f'{b}:{c}',p=pv))
  print(pd.DataFrame(rows).sort_values('irrec').round(4).to_string(index=False))
