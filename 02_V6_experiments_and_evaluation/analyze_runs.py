import pandas as pd,numpy as np,sys
def psi(df,uc,g):
  U=df.pivot(index='y',columns='x',values=uc).values; dy=g/80
  return np.cumsum(U,0)*dy-0.5*U*dy
def topo(d,m,g):
  p=pd.read_csv(f'{d}/predictions.csv');p=p[np.isclose(p.H_W,g)]
  pc=psi(p,'u',g);pm=psi(p,f'{m}_u',g);Y=(np.arange(80)[:,None]+.5)/80*np.ones((1,80))
  return (np.sign(pc)==np.sign(pm))[Y<0.6].mean()*100
rows=[]
for name,dirs,m in [('MLP',[f'runs/s15k_s{s}' for s in range(3)],'MLP'),('PINN V5-physics',[f'runs/s15k_s{s}' for s in range(3)],'PINN'),('PINN A',['runs/A_s0','runs/A_s1','runs/A_s2'],'PINN')]:
  for d in dirs:
    mt=pd.read_csv(f'{d}/metrics.csv');mt=mt[mt.model==m]
    for _,r in mt.iterrows(): rows.append(dict(model=name,dir=d,H_W=r.H_W,rmse=r.vector_rmse,corner=r.corner_rmse,div=r.div_rms,r2v=r.r2_v,topo=topo(d,m,r.H_W)))
D=pd.DataFrame(rows)
print(D.groupby(['H_W','model']).agg(rmse=('rmse','mean'),sd=('rmse','std'),corner=('corner','mean'),div=('div','mean'),r2v=('r2v','mean'),topo=('topo','mean')).round(4).to_string())
print(D.pivot_table(index=['H_W','dir'],columns='model',values='rmse').round(4))
mt=pd.read_csv('runs/Ax_s0/metrics.csv');mt=mt[mt.model=='PINN']
print('STRICT (exclude +-0.05) seed0');print(mt[['H_W','vector_rmse','corner_rmse','div_rms','r2_v']].round(4).to_string(index=False))
for g in [1.5,1.6,1.8]: print(g,'strict topo',round(topo('runs/Ax_s0','PINN',g),1),' A s0 topo',round(topo('runs/A_s0','PINN',g),1))
for d in ['runs/A_s0','runs/A_s1','runs/A_s2','runs/Ax_s0']:
  h=pd.read_csv(f'{d}/V5_PINN_history.csv');print(d,'best val',h.validation_mse.min().round(6))
D.to_csv('runs/summary_A.csv',index=False)
