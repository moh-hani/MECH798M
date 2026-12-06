import pandas as pd,numpy as np
src=open('eval_big.py').read();exec(src.split("cfg=[")[0])
def big(kind,s): return mkbig(f'runs/BIG_{kind}_s0/V5_{kind}.mat') if s==0 else mkgen(f'runs/BIG_{kind}_s{s}/V5_{kind}.mat')
d=pd.read_csv('snapshots.csv');v=d[d.split=='validation']
for s in (1,2):
  for k in ('MLP','PINN'):
    e=big(k,s)(v[['x','y','H_W']].values)[:,:2]-v[['u','v']].values;print('val check',k,s,(e**2).mean())
cfg=[]
for s in range(3):
  cfg+= [(f'MLP 3x64|{s}',mkgen(f'runs/N_MLP_s{s}/V5_MLP.mat')),(f'MLP 4x96|{s}',big('MLP',s)),(f'PINN 3x64|{s}',mkgen(f'runs/N_PINN_s{s}/V5_PINN.mat')),(f'PINN 4x96|{s}',big('PINN',s)),(f'Hybrid|{s}',model('Hybrid',s))]
R=run(cfg,tag='big_3seeds');R['seed']=R.model.str.split('|').str[1].astype(int);R['model']=R.model.str.split('|').str[0]
R.to_csv('runs/big_3seeds.csv',index=False)
pd.set_option('display.width',250)
A=R.groupby(['H_W','model'],sort=False).agg(rmse=('rmse','mean'),sd=('rmse','std'),mn=('rmse','min'),mx=('rmse','max'),lower=('lower','mean'),corners=('corners','mean'),div_int=('div_int','mean'),netflux=('netflux','mean'),strict=('strict','mean'),extra=('extra','mean'))
print(A.round(4).to_string())
