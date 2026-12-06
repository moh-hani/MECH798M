import numpy as np,matplotlib,pandas as pd
matplotlib.use('Agg');import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
src=open('eval_big.py').read();exec(src.split("cfg=[")[0])
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':150,'savefig.bbox':'tight'})
M=[('OpenFOAM',None,'#222222'),('MLP 3×64',mkgen('runs/N_MLP_s0/V5_MLP.mat'),'#8fb8ec'),('MLP 4×96',mkbig('runs/BIG_MLP_s0/V5_MLP.mat'),'#1f5fb8'),('PINN 3×64',mkgen('runs/N_PINN_s0/V5_PINN.mat'),'#7fd4bf'),('PINN 4×96',mkbig('runs/BIG_PINN_s0/V5_PINN.mat'),'#00775f')]
xs=(np.arange(80)+.5)/80;GS=[1.5,1.6,1.8]
def field(f,g):
  q=ref(g);P=q[['x','y','H_W']].values;return (q[['u','v']].values if f is None else f(P)[:,:2]).reshape(80,80,2)
F={g:{n:field(f,g) for n,f,c in M} for g in GS}
# 1 full fields + errors at 1.5 and 1.8
for g in [1.5,1.8]:
  fig,axs=plt.subplots(2,5,figsize=(19,12.5))
  Y=F[g]['OpenFOAM']
  for j,(n,f,c) in enumerate(M):
    uv=F[g][n];ax=axs[0,j];sp=np.hypot(uv[...,0],uv[...,1])
    im=ax.pcolormesh(xs,xs*g,sp,cmap='viridis',vmin=0,vmax=1,shading='auto');ax.streamplot(xs,xs*g,uv[...,0],uv[...,1],color='white',linewidth=.55,density=1.5,arrowsize=.6)
    ax.set_aspect('equal');ax.set_title(n,fontsize=13,color=c,fontweight='bold')
    ax=axs[1,j]
    if f is None: ax.axis('off');ax.text(.5,.5,'velocity error\n(model − OpenFOAM)',ha='center',va='center',fontsize=13,transform=ax.transAxes);continue
    e=np.sqrt(((uv-Y)**2).sum(-1));im2=ax.pcolormesh(xs,xs*g,e,cmap='magma',vmin=0,vmax=.08,shading='auto');ax.set_aspect('equal')
    ax.set_title(f'RMSE {np.sqrt((e**2).mean()):.4f} m/s',fontsize=12,color=c,fontweight='bold')
  fig.colorbar(im,ax=axs[0],fraction=.012,pad=.01).set_label('|U| (m/s)');fig.colorbar(im2,ax=axs[1],fraction=.012,pad=.01).set_label('|error| (m/s), capped 0.08')
  fig.suptitle(f'H/W = {g} (held out) — seed 0, hard walls, converged',fontsize=14);fig.savefig(f'viz/B1_fields_{g}.png',facecolor='white');plt.close()
# 2 lower cavity, log speed, vortex centres
REF={g:grid_centers(xs,xs*g,F[g]['OpenFOAM']) for g in GS}
fig,axs=plt.subplots(3,5,figsize=(21,12.5))
for i,g in enumerate(GS):
  for j,(n,f,c) in enumerate(M):
    ax=axs[i,j];uv=F[g][n];sp=np.hypot(uv[...,0],uv[...,1])+1e-7
    im=ax.pcolormesh(xs,xs*g,sp,cmap='cividis',norm=LogNorm(1e-4,.3),shading='auto');ax.streamplot(xs,xs*g,uv[...,0],uv[...,1],color='white',linewidth=.7,density=2,arrowsize=.7)
    for hh in grid_centers(xs,xs*g,uv):
      if hh['y']<.55*g: ax.plot(hh['x'],hh['y'],'+',color='#ff4d4d',ms=13,mew=2.5)
    if f is not None:
      for hh in REF[g]:
        if hh['y']<.55*g: ax.plot(hh['x'],hh['y'],'o',mfc='none',mec='white',ms=13,mew=1.8)
      Y=F[g]['OpenFOAM'];low=(np.arange(80)[:,None]+.5)/80*np.ones((1,80))<.52;e=np.sqrt(((uv-Y)**2).sum(-1))[low]
      ax.text(.02,.97,f'lower-half RMSE {np.sqrt((e**2).mean()):.4f}',transform=ax.transAxes,va='top',fontsize=10.5,color='white',bbox=dict(fc='black',alpha=.45,ec='none'))
    ax.set_xlim(0,1);ax.set_ylim(0,.55*g);ax.set_aspect('equal')
    if i==0: ax.set_title(n,fontsize=13,color=c,fontweight='bold')
    if j==0: ax.set_ylabel(f'H/W = {g}\ny (m)')
fig.colorbar(im,ax=axs,fraction=.012,pad=.01).set_label('|U| (m/s), log scale')
fig.text(.5,.06,'red + = vortex centres in the model    white o = OpenFOAM centres',ha='center',fontsize=12)
fig.savefig('viz/B2_lower_cavity.png',facecolor='white');plt.close()
# 3 across all 16 geometries
gs=sorted(d.H_W.unique());res={n:[] for n,f,c in M[1:]}
for g in gs:
  q=ref(g);P=q[['x','y','H_W']].values;Y=q[['u','v']].values
  for n,f,c in M[1:]: res[n].append(np.sqrt(((f(P)[:,:2]-Y)**2).sum(1).mean()))
fig,ax=plt.subplots(figsize=(11,5.2));ax.axvspan(.67,1.325,color='#257de0',alpha=.05);ax.axvspan(1.425,1.85,color='#6a4ce2',alpha=.07);ax.grid(alpha=.3)
for n,f,c in M[1:]: ax.plot(gs,res[n],'-o',color=c,lw=2.2,ms=6,mec='white',label=n)
ax.set_xlabel('Aspect ratio H/W');ax.set_ylabel('Vector RMSE (m/s)');ax.legend(frameon=False,loc='upper left');ax.set_title('All 16 geometries — seed 0, hard walls, converged',fontsize=12)
ax.text(1.0,.0255,'training range',ha='center',color='#2a5d9e');ax.text(1.64,.0255,'held-out',ha='center',color='#4b3aa0')
fig.savefig('viz/B3_across_geometries.png',facecolor='white');plt.close()
# 4 centerline v at y/H=0.5 and lower-cavity v at y/H=0.2, H/W 1.8
fig,axs=plt.subplots(1,3,figsize=(17,4.8))
for n,f,c in M:
  uv=F[1.8][n];st=dict(color=c,lw=2.2,label=n)
  if n=='OpenFOAM': st.update(lw=4.5,alpha=.4)
  axs[0].plot((uv[:,39,0]+uv[:,40,0])/2,xs,**st);axs[1].plot(xs,(uv[39,:,1]+uv[40,:,1])/2,**st);axs[2].plot(xs,uv[15,:,1]*1000,**st)
axs[0].set(title='H/W 1.8: u at x/W = 0.5',xlabel='u (m/s)',ylabel='y / H');axs[1].set(title='H/W 1.8: v at y/H = 0.5',xlabel='x / W',ylabel='v (m/s)');axs[2].set(title='H/W 1.8: v at y/H = 0.2 (lower cavity)',xlabel='x / W',ylabel='v (mm/s)')
for ax in axs: ax.grid(alpha=.3)
axs[0].legend(frameon=False,fontsize=10);fig.tight_layout();fig.savefig('viz/B4_profiles_1.8.png',facecolor='white');plt.close()
print('ok')
