import numpy as np,matplotlib,pandas as pd
matplotlib.use('Agg');import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
src=open('eval_big.py').read();exec(src.split("cfg=[")[0])
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':150,'savefig.bbox':'tight'})
F=[mkgen(f'runs/BIGL0.1_PINN_s{s}/V5_PINN.mat') for s in range(3)];xs=(np.arange(80)+.5)/80;C='#00553f'
GS=[1.5,1.6,1.8]
fig,axs=plt.subplots(3,4,figsize=(19,22))
for i,g in enumerate(GS):
  q=ref(g);P=q[['x','y','H_W']].values;Y=q[['u','v']].values.reshape(80,80,2)
  r=[np.sqrt(((F[s](P)[:,:2].reshape(80,80,2)-Y)**2).sum(-1).mean()) for s in range(3)];s=int(np.argsort(r)[1])
  uv=F[s](P)[:,:2].reshape(80,80,2);e=np.sqrt(((uv-Y)**2).sum(-1));ref_c=grid_centers(xs,xs*g,Y);mod_c=grid_centers(xs,xs*g,uv)
  for j,(t,fld) in enumerate([('OpenFOAM',Y),(f'PINN 4×96 λ×0.1 (seed {s})',uv)]):
    ax=axs[i,j];sp=np.hypot(fld[...,0],fld[...,1])+1e-7
    im=ax.pcolormesh(xs,xs*g,sp,cmap='cividis',norm=LogNorm(1e-4,1),shading='auto');ax.streamplot(xs,xs*g,fld[...,0],fld[...,1],color='white',linewidth=.6,density=1.8,arrowsize=.6)
    for hh in (ref_c if j==0 else mod_c): ax.plot(hh['x'],hh['y'],'+',color='#ff4d4d',ms=12,mew=2.4)
    if j==1:
      for hh in ref_c: ax.plot(hh['x'],hh['y'],'o',mfc='none',mec='white',ms=12,mew=1.6)
    ax.set_aspect('equal');ax.set_title(t,fontsize=12.5,color='#222' if j==0 else C,fontweight='bold')
    if j==0: ax.set_ylabel(f'H/W = {g}\ny (m)',fontsize=13)
  ax=axs[i,2];im2=ax.pcolormesh(xs,xs*g,e,cmap='magma',vmin=0,vmax=.06,shading='auto');ax.set_aspect('equal')
  ax.set_title(f'error, RMSE {r[s]:.4f} m/s\n(seeds: {r[0]:.4f} / {r[1]:.4f} / {r[2]:.4f})',fontsize=11.5,color=C,fontweight='bold')
  ax=axs[i,3];low=xs<0.5;spm=np.hypot(uv[...,0],uv[...,1])+1e-7
  ax.pcolormesh(xs,xs*g,spm,cmap='cividis',norm=LogNorm(1e-4,1),shading='auto');ax.streamplot(xs,xs*g,uv[...,0],uv[...,1],color='white',linewidth=.7,density=2.2,arrowsize=.7)
  for hh in mod_c: ax.plot(hh['x'],hh['y'],'+',color='#ff4d4d',ms=13,mew=2.5)
  for hh in ref_c: ax.plot(hh['x'],hh['y'],'o',mfc='none',mec='white',ms=13,mew=1.8)
  ax.set_xlim(0,1);ax.set_ylim(0,.55*g);ax.set_aspect('equal');ax.set_title('lower cavity zoom',fontsize=12,color=C,fontweight='bold')
fig.colorbar(im,ax=axs[:,:2],fraction=.02,pad=.02,location='bottom').set_label('|U| (m/s), log scale')
fig.colorbar(im2,ax=axs[:,2],fraction=.02,pad=.02,location='bottom').set_label('|error| (m/s), capped 0.06')
fig.suptitle('PINN 4×96 with λ×0.1 (hard walls, converged): median seed per geometry\nred + = vortex centres in the field shown   white o = OpenFOAM centres',fontsize=14)
fig.savefig('viz/T5_fields_lambda0.1.png',facecolor='white');plt.close();print('ok')
