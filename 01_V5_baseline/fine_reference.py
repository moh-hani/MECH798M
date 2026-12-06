import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import pandas as pd,numpy as np,time
from scipy.io import loadmat
from pathlib import Path
p=Path(__file__).parent
d=pd.read_csv(p/'fine160.csv');d=d[d.H_W==1.5].copy()
x=np.c_[2*d.x-1,2*d.y/d.H_W-1,(d.H_W-1)/.2];ref=d[['u','v']].values
rows=[]
for seed in range(3):
 for name in ['MLP','PINN']:
  s=loadmat(p/f'seed{seed}/V5_{name}.mat')
  def f():
   a=x
   for i in range(1,4):a=np.tanh(a@s[f'W{i}']+s[f'b{i}'])
   return (a@s['W4']+s['b4'])[:,:2]
  pred=f();e=pred-ref;times=[]
  for i in range(20):
   t=time.perf_counter();f();times.append(time.perf_counter()-t)
  rows.append([seed,name,len(d),np.sqrt(np.mean(np.sum(e**2,1))),100*np.linalg.norm(e)/np.linalg.norm(ref),1000*np.median(times)])
pd.DataFrame(rows,columns=['seed','model','cells','vector_rmse','relative_l2_pct','inference_ms']).to_csv(p/'fine160_regression.csv',index=False)
