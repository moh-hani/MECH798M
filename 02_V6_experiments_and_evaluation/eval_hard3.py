import numpy as np,pandas as pd
exec(open('eval_hard.py').read().split("M=[")[0])
h=.002
cfg={'MLP':lambda s:mk(f'runs/C_s{s}/V5_MLP.mat',0),'MLP hard':lambda s:mk(f'runs/N_MLP_s{s}/V5_MLP.mat',1),
     'PINN A':lambda s:mk(f'runs/C_s{s}/V5_PINN.mat',0),'PINN A hard':lambda s:mk(f'runs/N_PINN_s{s}/V5_PINN.mat',1),
     'Hybrid':lambda s:model('Hybrid',s)}
rows=[]
for nm,mkf in cfg.items():
  for s in range(3):
    f=mkf(s)
    for g in [0.9,1.1,1.35,1.5,1.6,1.8]:
      q=ref(g);P=q[['x','y','H_W']].values;Y=q[['u','v']].values
      lidc=(np.hypot(P[:,0],g-P[:,1])<.05)|(np.hypot(1-P[:,0],g-P[:,1])<.05);wall=np.minimum.reduce([P[:,0],1-P[:,0],P[:,1]/g,1-P[:,1]/g])<0.03
      r=evaluate(f,g);e=((f(P)[:,:2]-Y)**2).sum(1)
      D=(f(P+[h,0,0])[:,0]-f(P-[h,0,0])[:,0]+f(P+[0,h,0])[:,1]-f(P-[0,h,0])[:,1])/(2*h)
      xs=(np.arange(400)+.5)/400;Q=[np.mean(f(np.c_[xs,np.full(400,yy*g),np.full(400,g)])[:,1]) for yy in np.linspace(.01,.99,99)]
      rows.append(dict(model=nm,seed=s,H_W=g,rmse=r['rmse'],rmse_nolid=np.sqrt(e[~lidc].mean()),corner=r['corner'],slow=r['slow_rmse'],topo=r['topo'],div_int=np.sqrt((D[~wall]**2).mean()),netflux=np.sqrt(np.mean(np.square(Q)))/0.104*100))
R=pd.DataFrame(rows);R.to_csv('runs/summary_hard_3seeds.csv',index=False)
pd.set_option('display.width',250)
A=R.groupby(['H_W','model']).agg(rmse=('rmse','mean'),sd=('rmse','std'),mx=('rmse','max'),mn=('rmse','min'),nolid=('rmse_nolid','mean'),corner=('corner','mean'),slow=('slow','mean'),topo=('topo','mean'),div_int=('div_int','mean'),netflux=('netflux','mean'))
print(A.round(4).to_string())
