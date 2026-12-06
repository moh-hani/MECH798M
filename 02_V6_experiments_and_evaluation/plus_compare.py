"""Evaluate the friend's V6_plus run (seed 0, 1500 steps) with the same metrics as final_compare.py."""
import pandas as pd,numpy as np
from final_compare import MODELS,run
from streamnet_np import StreamNetNP
cfg=[("Friend's V6+ (1500 steps)|0",StreamNetNP('plus_runs/seed0/V6_PINN_weights.npz'))]
R=run(cfg,tag='plus_compare');R['seed']=0;R['model']=R.model.str.split('|').str[0]
F=pd.read_csv('runs/final_compare.csv');R=pd.concat([F,R]);R.to_csv('runs/plus_compare.csv',index=False)
pd.set_option('display.width',260)
A=R.groupby(['H_W','model'],sort=False).agg(n=('rmse','size'),rmse=('rmse','mean'),lower=('lower','mean'),corners=('corners','mean'),slow=('slow','mean'),div_int=('div_int','mean'),strict=('strict','mean'),extra=('extra','mean'))
print(A.round(4).to_string())
S0=R[R.seed==0].groupby(['H_W','model'],sort=False)[['rmse','lower','corners','strict','extra']].mean()
print('\nseed 0 only'); print(S0.round(4).to_string())
