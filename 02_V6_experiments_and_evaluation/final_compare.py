import pandas as pd,numpy as np
src=open('eval_big.py').read();exec(src.split("cfg=[")[0])
from streamnet_np import StreamNetNP
def big(kind,s): return mkbig(f'runs/BIG_{kind}_s0/V5_{kind}.mat') if s==0 else mkgen(f'runs/BIG_{kind}_s{s}/V5_{kind}.mat')
MODELS={'MLP 3×64':lambda s:mk(f'runs/C_s{s}/V5_MLP.mat',0),
 'MLP 4×96 + hard walls':lambda s:big('MLP',s),
 'PINN 3×64 + hard walls':lambda s:mkgen(f'runs/N_PINN_s{s}/V5_PINN.mat'),
 'PINN 4×96 + hard walls λ×0.3':lambda s:mkgen(f'runs/BIGL0.3_PINN_s{s}/V5_PINN.mat'),
 'Hybrid (CFD blend + PINN)':lambda s:model('Hybrid',s),
 "Friend's V6 (ψ-PINN, original)":lambda s:StreamNetNP(f'friend_runs/seed{s}/V6_PINN_weights.npz')}
if __name__=='__main__':
  cfg=[(f'{n}|{s}',f(s)) for n,f in MODELS.items() for s in range(3)]
  R=run(cfg,tag='final_compare');R['seed']=R.model.str.split('|').str[1].astype(int);R['model']=R.model.str.split('|').str[0]
  R.to_csv('runs/final_compare.csv',index=False);pd.set_option('display.width',260)
  A=R.groupby(['H_W','model'],sort=False).agg(rmse=('rmse','mean'),sd=('rmse','std'),lower=('lower','mean'),corners=('corners','mean'),slow=('slow','mean'),div_int=('div_int','mean'),netflux=('netflux','mean'),strict=('strict','mean'),extra=('extra','mean'),vref=('vort_ref','first'))
  print(A.round(4).to_string())
