import numpy as np,pandas as pd,matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from final_compare import MODELS
from streamnet_np import StreamNetNP
from friend_vortex_tools import grid_centers
import particles as PA
from viz_common import d
M={'OpenFOAM':None,'MLP':MODELS['MLP 4×96 + hard walls'](0),'PINN':MODELS['PINN 4×96 + hard walls λ×0.3'](0),'ψ-PINN (6k steps)':MODELS["Friend's V6 (ψ-PINN, original)"](0),'ψ-PINN converged':StreamNetNP('psi_runs/control_s0/V6_PINN_weights.npz')}
COL={'OpenFOAM':'#13293D','MLP':'#355F8D','PINN':'#037E80','ψ-PINN (6k steps)':'#B08FD0','ψ-PINN converged':'#7B4FA0'}
xs=(np.arange(80)+.5)/80
fig,axs=plt.subplots(2,5,figsize=(17,7.6),constrained_layout=True)
for r,g in enumerate([1.6,1.8]):
  q=d[np.isclose(d.H_W,g)].sort_values(['y','x']);ref=q[['u','v']].values.reshape(80,80,2);rc=[c for c in grid_centers(xs,xs*g,ref) if c['y']<.5*g]
  for c,(n,m) in enumerate(M.items()):
    F=ref if m is None else PA.field(m,g);ax=axs[r,c];sp=np.hypot(F[...,0],F[...,1])
    ax.pcolormesh(xs,xs*g,sp,cmap='cividis',norm=LogNorm(1e-4,.3),shading='auto');ax.streamplot(xs,xs*g,F[...,0],F[...,1],color='white',linewidth=.6,density=1.6,arrowsize=.5)
    for cc in rc: ax.plot(cc['x'],cc['y'],'o',mfc='none',mec='white',ms=11,mew=2)
    if m is not None:
      for cc in grid_centers(xs,xs*g,F):
        if cc['y']<.5*g: ax.plot(cc['x'],cc['y'],'+',color='#FF3B3B',ms=13,mew=2.5)
      e=np.sqrt(((F-ref)**2).sum(-1));low=(xs[None,:]>.08)&(xs[None,:]<.92)&(xs[:,None]>.035)&(xs[:,None]<.52);slow=np.hypot(ref[...,0],ref[...,1])<.01
      ax.set_xlabel(f'RMSE {1000*np.sqrt((e**2).mean()):.1f} · lower {1000*np.sqrt((e[low]**2).mean()):.1f} · slow {1000*np.sqrt((e[slow]**2).mean()):.1f} mm/s',fontsize=9.5)
    ax.set_xlim(0,1);ax.set_ylim(0,.5*g);ax.set_aspect('equal');ax.set_xticks([])
    if r==0: ax.set_title(n,color=COL[n],fontweight='bold',fontsize=13)
    if c==0: ax.set_ylabel(f'H/W = {g}, lower half')
fig.suptitle('Lower cavity, seed 0 (○ OpenFOAM centres, + model centres)',fontsize=13)
fig.savefig('viz/P1_psi_converged_lower.png',dpi=150);print('ok')
