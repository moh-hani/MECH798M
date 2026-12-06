import sys
import numpy as np,pandas as pd
from scipy.interpolate import RegularGridInterpolator
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
files=sys.argv[1:4];out=Path(sys.argv[4]);out.mkdir(parents=True,exist_ok=True)
data=[pd.read_csv(f) for f in files];rows=[]
for ar in [1.,1.5]:
 fig,ax=plt.subplots(1,2,figsize=(9,4),layout='constrained')
 interps=[]
 for d in data:
  g=d[np.isclose(d.H_W,ar)&np.isclose(d.time_s,100)];x=np.sort(g.x.unique());y=np.sort(g.y.unique())
  u=g.pivot(index='y',columns='x',values='u').values;v=g.pivot(index='y',columns='x',values='v').values
  f=RegularGridInterpolator((y,x),np.stack([u,v],axis=-1));interps.append((len(x),x,y,f))
  ax[0].plot(f(np.c_[y,np.full(len(y),.5)])[:,0],y/ar,label=f'{len(x)}²')
  ax[1].plot(x,f(np.c_[np.full(len(x),ar/2),x])[:,1],label=f'{len(x)}²')
 n,x,y,ref=interps[0];xx,yy=np.meshgrid(x,y);q=np.c_[yy.ravel(),xx.ravel()]
 for (n1,_,_,f),(n2,_,_,g) in zip(interps[:-1],interps[1:]):
  e=f(q)-g(q);rows.append([ar,n1,n2,np.sqrt(np.mean(np.sum(e**2,axis=1))),100*np.linalg.norm(e)/np.linalg.norm(g(q))])
 for a in ax:a.grid(alpha=.3);a.legend()
 ax[0].set(xlabel='u (m/s)',ylabel='y/H');ax[1].set(xlabel='x/W',ylabel='v (m/s)')
 fig.savefig(out/f'mesh_profiles_AR{ar:g}.png',dpi=250);plt.close(fig)
pd.DataFrame(rows,columns=['H_W','mesh_a','mesh_b','vector_rms_difference','relative_l2_pct']).to_csv(out/'mesh_comparison.csv',index=False)
