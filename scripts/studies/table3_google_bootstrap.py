import glob, numpy as np, pandas as pd
from scipy.stats import binomtest
rng=np.random.default_rng(20261206)
def wil(k,n,z=1.96):
  p=k/n; d=1+z*z/n; c=(p+z*z/(2*n))/d; h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/d; return max(0,c-h),min(1,c+h)
out=[]
for c in ['philadelphia','tampa']:
  f=[x for x in glob.glob(f'runs/C_google_disjoint/s5_{c}*.csv') if not any(s in x for s in ('meta','excluded'))][0]
  d=pd.read_csv(f)
  P=d.pivot(index='group_id',columns='policy',values='override_rate'); L=d.pivot(index='group_id',columns='policy',values='base_score_loss'); W=d.pivot(index='group_id',columns='policy',values='worst_member_coverage'); I=d.pivot(index='group_id',columns='policy',values='irrecoverable')
  n=len(P); idx=np.arange(n); B=20000
  bs=rng.integers(0,n,(B,n))
  r=(P.horizon_maxmin.values[bs].mean(1))/(P.vista.values[bs].mean(1))
  dl=(L.vista.values[bs].mean(1)-L.horizon_maxmin.values[bs].mean(1)); dw=(W.vista.values[bs].mean(1)-W.horizon_maxmin.values[bs].mean(1)); di=(P.vista.values[bs].mean(1)-P.horizon_maxmin.values[bs].mean(1))
  print(c, 'n',n,'ratio %.2f [%.2f, %.2f]'%(P.horizon_maxmin.mean()/P.vista.mean(),*np.percentile(r,[2.5,97.5])))
  print('  interv diff %.3f [%.3f,%.3f]  loss diff %.4f [%.4f,%.4f]  worst diff %.4f [%.4f,%.4f]'%(di.mean(),*np.percentile(di,[2.5,97.5]),dl.mean(),*np.percentile(dl,[2.5,97.5]),dw.mean(),*np.percentile(dw,[2.5,97.5])))
  for p in ['utilitarian','weighted_deficit','ltprop_u','vista','horizon_maxmin']:
    k=int(I[p].sum()); b=int(((I[p]==1)&(I.vista==0)).sum()); cc=int(((I[p]==0)&(I.vista==1)).sum())
    pv=binomtest(b,b+cc).pvalue if b+cc else float('nan')
    print('  %-16s %d/%d %.3f [%.3f,%.3f] contract %.3f interv %.3f loss %.4f  disc %d:%d p=%.2e'%(p,k,n,k/n,*wil(k,n),d[d.policy==p].contract_met_robust.mean(),P[p].mean(),L[p].mean(),b,cc,pv))
  print('  loss ratio control/MICA %.2f'%(L.horizon_maxmin.mean()/L.vista.mean()))
  # per-family base rates
  print('  base by family', d[d.policy=='utilitarian'].groupby('family').irrecoverable.mean().round(3).to_dict())
  # day of loss
  b=d[(d.policy=='utilitarian')]
  print('  base irrec_day dist', b[b.irrecoverable==1].irrecoverable_day.value_counts().to_dict(), 'ops', int(b.irrec_ops.sum()))
