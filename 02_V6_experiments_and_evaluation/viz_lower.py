import numpy as np,matplotlib
matplotlib.use('Agg');import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
exec(open('eval_models.py').read().split("if __name__")[0])
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':150,'savefig.bbox':'tight'})
M=[('OpenFOAM',None,'#222222'),('PINN + hard walls',mkgen('runs/N_PINN_s0/V5_PINN.mat'),'#00a383'),('+ lower-cavity emphasis',mkgen('runs/LS_PINN_s0/V5_PINN.mat'),'#e8601c'),('+ Fourier features',mkgen('runs/F_PINN_s0/V5_PINN.mat',fourier=5),'#6a4ce2')]
xs=(np.arange(80)+.5)/80;GS=[1.5,1.6,1.8]
def field(f,g):
  q=ref(g);P=q[['x','y','H_W']].values
  return (q[['u','v']].values if f is None else f(P)[:,:2]).reshape(80,80,2)
F={g:{n:field(f,g) for n,f,c in M} for g in GS}
REF={g:grid_centers(xs,xs*g,F[g]['OpenFOAM']) for g in GS}
# ---- 1. lower cavity streamlines, log speed, vortex centres
fig,axs=plt.subplots(3,4,figsize=(17,12.5))
for i,g in enumerate(GS):
  for j,(n,f,c) in enumerate(M):
    ax=axs[i,j];uv=F[g][n];sp=np.hypot(uv[...,0],uv[...,1])+1e-7
    im=ax.pcolormesh(xs,xs*g,sp,cmap='cividis',norm=LogNorm(1e-4,0.3),shading='auto')
    ax.streamplot(xs,xs*g,uv[...,0],uv[...,1],color='white',linewidth=.7,density=2.0,arrowsize=.7)
    hits=grid_centers(xs,xs*g,uv)
    for hh in hits:
      if hh['y']<0.55*g: ax.plot(hh['x'],hh['y'],'+',color='#ff4d4d',ms=13,mew=2.5)
    for hh in REF[g]:
      if hh['y']<0.55*g and n!='OpenFOAM': ax.plot(hh['x'],hh['y'],'o',mfc='none',mec='white',ms=13,mew=1.8)
    ax.set_xlim(0,1);ax.set_ylim(0,.55*g);ax.set_aspect('equal')
    if i==0: ax.set_title(n,fontsize=13,color=c,fontweight='bold')
    if j==0: ax.set_ylabel(f'H/W = {g}\ny (m)')
    if n!='OpenFOAM':
      q=ref(g);Y=q[['u','v']].values.reshape(80,80,2);low=(np.arange(80)[:,None]+.5)/80*np.ones((1,80))<0.52
      e=np.sqrt(((uv-Y)**2).sum(-1))[low];ax.text(.02,.97,f'lower-half RMSE {np.sqrt((e**2).mean()):.4f}',transform=ax.transAxes,va='top',fontsize=10.5,color='white',bbox=dict(fc='black',alpha=.45,ec='none'))
cb=fig.colorbar(im,ax=axs,fraction=.015,pad=.01);cb.set_label('|U| (m/s), log scale')
fig.text(.5,.06,'red + = vortex centres found in the model    white o = OpenFOAM centres (target)',ha='center',fontsize=12)
fig.savefig('viz/L1_lower_streamlines.png',facecolor='white');plt.close()
# ---- 2. lower-cavity error maps (log)
fig,axs=plt.subplots(3,3,figsize=(13,12.5))
for i,g in enumerate(GS):
  q=ref(g);Y=q[['u','v']].values.reshape(80,80,2)
  for j,(n,f,c) in enumerate(M[1:]):
    ax=axs[i,j];e=np.sqrt(((F[g][n]-Y)**2).sum(-1))+1e-7
    im=ax.pcolormesh(xs,xs*g,e,cmap='magma',norm=LogNorm(3e-4,0.05),shading='auto');ax.set_xlim(0,1);ax.set_ylim(0,.55*g);ax.set_aspect('equal')
    if i==0: ax.set_title(n,fontsize=13,color=c,fontweight='bold')
    if j==0: ax.set_ylabel(f'H/W = {g}\ny (m)')
cb=fig.colorbar(im,ax=axs,fraction=.02,pad=.01);cb.set_label('|velocity error| (m/s), log scale')
fig.savefig('viz/L2_lower_errors.png',facecolor='white');plt.close()
# ---- 3. profiles through the lower cavity
fig,axs=plt.subplots(2,3,figsize=(17,9))
for j,g in enumerate(GS):
  for n,f,c in M:
    uv=F[g][n];st=dict(color=c,lw=2.2,label=n)
    if n=='OpenFOAM': st.update(lw=4.5,alpha=.4)
    row=int(round(0.2*80-0.5));axs[0,j].plot(xs,uv[row,:,1]*1000,**st)
    col=[int(round(.25*80-.5)),int(round(.75*80-.5))]
    axs[1,j].plot(uv[:42,col[1],0]*1000,xs[:42]*g,**st)
  axs[0,j].set_title(f'H/W = {g}: v across the cavity at y/H = 0.2',fontsize=12);axs[0,j].set_xlabel('x / W');axs[0,j].set_ylabel('v (mm/s)')
  axs[1,j].set_title(f'H/W = {g}: u up the line x/W = 0.75, lower half',fontsize=12);axs[1,j].set_xlabel('u (mm/s)');axs[1,j].set_ylabel('y (m)')
  for ax in axs[:,j]: ax.grid(alpha=.3);ax.axhline(0,color='#aaa',lw=.8) if ax is axs[0,j] else ax.axvline(0,color='#aaa',lw=.8)
axs[0,0].legend(frameon=False,fontsize=10)
fig.tight_layout();fig.savefig('viz/L3_lower_profiles.png',facecolor='white');plt.close()
# ---- 4. bar summary: overall vs lower-cavity metrics
import pandas as pd
R=pd.read_csv('runs/friend_ideas_s0.csv');R=R[R.model.isin(['PINN hard','PINN hard+lower','PINN hard+Fourier'])&R.H_W.isin(GS)]
names={'PINN hard':'PINN + hard walls','PINN hard+lower':'+ lower-cavity emphasis','PINN hard+Fourier':'+ Fourier features'};cols={'PINN hard':'#00a383','PINN hard+lower':'#e8601c','PINN hard+Fourier':'#6a4ce2'}
fig,axs=plt.subplots(1,4,figsize=(18,4.6))
for ax,(m,t) in zip(axs,[('rmse','Overall RMSE'),('lower','Lower-cavity RMSE'),('corners','Bottom-corner RMSE'),('slow','Slow-flow RMSE (|u| < 1 cm/s)')]):
  for k,(mod,d) in enumerate(R.groupby('model',sort=False)):
    ax.bar(np.arange(3)+(k-1)*.27,d[m].values*1000,.25,color=cols[mod],label=names[mod])
  ax.set_xticks(range(3),[f'H/W {g}' for g in GS]);ax.set_title(t,fontsize=12);ax.set_ylabel('mm/s');ax.grid(axis='y',alpha=.3)
axs[0].legend(frameon=False,fontsize=10)
fig.tight_layout();fig.savefig('viz/L4_lower_summary.png',facecolor='white');plt.close()
print('ok')
