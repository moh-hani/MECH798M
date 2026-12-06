import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import pandas as pd,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.io import loadmat
from scipy.interpolate import RegularGridInterpolator
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
p=Path(__file__).parent
m=pd.concat([pd.read_csv(p/f'seed{i}/metrics.csv') for i in range(3)])
m.to_csv(p/'all_seed_metrics.csv',index=False)
cols=['vector_rmse','corner_rmse','relative_l2','div_rms','r2_u','r2_v','inference_ms']
s=m.groupby(['H_W','split','model'])[cols].agg(['mean','std'])
s.columns=['_'.join(c) for c in s.columns];s.reset_index().to_csv(p/'summary_metrics.csv',index=False)
d=pd.read_csv(p/'seed0/predictions.csv')
for ar,g in d.groupby('H_W'):
 x=np.sort(g.x.unique());y=np.sort(g.y.unique())
 def grid(k):return g.pivot(index='y',columns='x',values=k).values
 models=[('OpenFOAM','u','v'),('MLP','MLP_u','MLP_v'),('PINN','PINN_u','PINN_v')]
 U,V=grid('u'),grid('v')
 fig,ax=plt.subplots(2,3,figsize=(10,9),layout='constrained')
 for j,(name,uk,vk) in enumerate(models):
  u,v=grid(uk),grid(vk)
  for i in range(2):
   a=ax[i,j];im=a.pcolormesh(x,y,np.hypot(u,v),vmin=0,vmax=1 if i==0 else .08,cmap='viridis',shading='auto');a.streamplot(x,y,u,v,color='white',linewidth=.55,density=1.1,arrowsize=.7)
   a.set(xlabel='x (m)',ylabel='y (m)',aspect='equal',xlim=(0,1),ylim=(0,ar if i==0 else ar*.25),title=name+('' if i==0 else ' | lower region'))
   if j==2:fig.colorbar(im,ax=ax[i,:],shrink=.7,label='Speed (m/s)')
 fig.suptitle(f'V5 | H/W = {ar:g} | seed 0 | '+('regression' if ar==1.5 else 'independent geometry test'))
 fig.savefig(p/f'Comparison_AR{ar:g}.png',dpi=250);plt.close(fig)
 fig,ax=plt.subplots(1,2,figsize=(9,4),layout='constrained')
 for name,uk,vk in models:
  u,v=grid(uk),grid(vk)
  ax[0].plot((u[:,39]+u[:,40])/2,y/ar,label=name);ax[1].plot(x,(v[39,:]+v[40,:])/2,label=name)
 ax[0].set(xlabel='u (m/s)',ylabel='y/H',title='Vertical centerline');ax[1].set(xlabel='x/W',ylabel='v (m/s)',title='Horizontal centerline')
 for a in ax:a.grid(alpha=.25);a.legend()
 fig.savefig(p/f'Profiles_AR{ar:g}.png',dpi=250);plt.close(fig)
 fig,ax=plt.subplots(1,2,figsize=(7,5),layout='constrained')
 errs=[np.hypot(grid(uk)-U,grid(vk)-V) for _,uk,vk in models[1:]]
 vmax=max(q.max() for q in errs)
 for a,e,(name,_,_) in zip(ax,errs,models[1:]):
  im=a.pcolormesh(x,y,e,vmin=0,vmax=vmax,cmap='magma',shading='auto');a.set(aspect='equal',xlabel='x (m)',ylabel='y (m)',title=name+' vector error')
 fig.colorbar(im,ax=ax,label='Absolute vector error (m/s)',shrink=.7);fig.savefig(p/f'Errors_AR{ar:g}.png',dpi=250);plt.close(fig)
print(s.to_string())
