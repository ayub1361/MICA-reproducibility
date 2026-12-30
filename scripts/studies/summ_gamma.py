import pandas as pd,glob,re
rows=[]
for f in sorted(glob.glob('runs/G_gamma/*/s5_*.csv')):
    if re.search(r'_(excluded|meta)\.csv$',f): continue
    tag=f.split('/')[-2]; d=pd.read_csv(f); d=d[d.family!='adversarial']
    for p,g in d.groupby('policy'):
        rows.append(dict(run=tag,policy=p,n=len(g),k=int(g.irrecoverable.sum()),irrec=g.irrecoverable.mean(),interv=g.override_rate.mean(),contract=g.contract_met_robust.mean(),loss=g.base_score_loss.mean()))
r=pd.DataFrame(rows); r.to_csv('runs/G_gamma/summary.csv',index=False)
print(r.round(3).to_string(index=False))
