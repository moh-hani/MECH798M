import pandas as pd,numpy as np
src=open('eval_big.py').read();exec(src.split("cfg=[")[0])
def big(kind,s): return mkbig(f'runs/BIG_{kind}_s0/V5_{kind}.mat') if s==0 else mkgen(f'runs/BIG_{kind}_s{s}/V5_{kind}.mat')
cfg=[]
for s in range(3):
  cfg+=[(f'MLP 4x96|{s}',big('MLP',s)),(f'PINN 4x96 λ×1|{s}',big('PINN',s)),(f'PINN 4x96 λ×0.3|{s}',mkgen(f'runs/BIGL0.3_PINN_s{s}/V5_PINN.mat')),(f'PINN 4x96 λ×0.1|{s}',mkgen(f'runs/BIGL0.1_PINN_s{s}/V5_PINN.mat'))]
R=run(cfg,tag='bigl_3seeds');R['seed']=R.model.str.split('|').str[1].astype(int);R['model']=R.model.str.split('|').str[0]
R.to_csv('runs/bigl_3seeds.csv',index=False);pd.set_option('display.width',250)
A=R.groupby(['H_W','model'],sort=False).agg(rmse=('rmse','mean'),sd=('rmse','std'),mn=('rmse','min'),mx=('rmse','max'),lower=('lower','mean'),corners=('corners','mean'),div_int=('div_int','mean'),netflux=('netflux','mean'))
print(A.round(4).to_string())
import re
for tag,pat in [('MLP 4x96','runs/BIG_MLP_s{}.log'),('λ×1','runs/BIG_PINN_s{}.log'),('λ×0.3','runs/BIGL0.3_PINN_s{}.log'),('λ×0.1','runs/BIGL0.1_PINN_s{}.log')]:
  print(tag,'best val MSE per seed',[float(open(pat.format(s)).readline().split()[-1]) for s in range(3)])
