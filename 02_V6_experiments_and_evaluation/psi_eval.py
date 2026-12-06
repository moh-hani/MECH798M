"""Evaluate new stream-function runs with the same metrics and particle test as the report."""
import sys,numpy as np,pandas as pd
from final_compare import run
from streamnet_np import StreamNetNP
import particles as PA
from viz_common import d
runs=[a.split('=') for a in sys.argv[1:]]   # name=path_to_npz
cfg=[(n,StreamNetNP(p)) for n,p in runs]
R=run(cfg,tag='psi_eval');pd.set_option('display.width',250)
rows=[]
for n,m in cfg:
  for g in [1.5,1.6,1.8]:
    o,h=PA.run(PA.field(m,g),g);rows.append(dict(model=n,H_W=g,unev=h[-1][1],empty=h[-1][2]))
P=pd.DataFrame(rows)
A=R.groupby(['model','H_W'],sort=False)[['rmse','lower','corners','slow','div_int','netflux','strict','extra']].mean().reset_index()
A=A.merge(P,on=['model','H_W'],how='left');print(A.round(4).to_string(index=False))
A.to_csv('runs/psi_eval_'+'_'.join(n for n,_ in runs)+'.csv',index=False)
