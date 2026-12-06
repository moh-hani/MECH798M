import numpy as np,pandas as pd,sys
exec(open('c1_diag.py').read().split("w,b=load")[0])
exec(open('analyze_runs.py').read().split('rows=[]')[0])
d=pd.read_csv('snapshots.csv')
cfg={'MLP':[('runs/C_s%d'%s,'MLP') for s in range(3)],'PINN A':[('runs/C_s%d'%s,'PINN') for s in range(3)],'PINN A + soft 0.1':[('runs/S10_s%d'%s,'PINN') for s in range(3)]}
rows=[]
for nm,L in cfg.items():
  for s,(dd,m) in enumerate(L):
    w_,b_=load(f'{dd}/V5_{m}.mat');mt=pd.read_csv(f'{dd}/metrics.csv');mt=mt[mt.model==m].set_index('H_W')
    for g in [0.9,1.1,1.35,1.5,1.6,1.8]:
      q=d[np.isclose(d.H_W,g)];T=q[['x','y','H_W']].values;Y=q[['u','v']].values
      mc=(np.hypot(T[:,0],g-T[:,1])<.05)|(np.hypot(1-T[:,0],g-T[:,1])<.05)
      e=((fwd(T,w_,b_)[:,:2]-Y)**2).sum(1)
      r=dict(model=nm,seed=s,H_W=g,rmse=np.sqrt(e.mean()),rmse_nolid=np.sqrt(e[~mc].mean()),lid=np.sqrt(e[mc].mean()))
      if g>=1.5: r.update(corner=mt.loc[g,'corner_rmse'],div=mt.loc[g,'div_rms'],r2v=mt.loc[g,'r2_v'],topo=topo(dd,m,g))
      rows.append(r)
D=pd.DataFrame(rows);D.to_csv('runs/summary_final.csv',index=False)
G=D.groupby(['H_W','model'])
out=G.agg(rmse=('rmse','mean'),sd=('rmse','std'),nolid=('rmse_nolid','mean'),sd_nolid=('rmse_nolid','std'),lid=('lid','mean'),corner=('corner','mean'),div=('div','mean'),r2v=('r2v','mean'),topo=('topo','mean'))
pd.set_option('display.width',200);print(out.round(4).to_string())
