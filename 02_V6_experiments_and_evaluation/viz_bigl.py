import numpy as np,matplotlib,pandas as pd
matplotlib.use('Agg');import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
src=open('eval_big.py').read();exec(src.split("cfg=[")[0])
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':150,'savefig.bbox':'tight'})
def big(kind,s): return mkbig(f'runs/BIG_{kind}_s0/V5_{kind}.mat') if s==0 else mkgen(f'runs/BIG_{kind}_s{s}/V5_{kind}.mat')
MOD={'MLP 4×96':(lambda s:big('MLP',s),'#1f5fb8'),'PINN 4×96 λ×1':(lambda s:big('PINN',s),'#9ad9c6'),'PINN 4×96 λ×0.3':(lambda s:mkgen(f'runs/BIGL0.3_PINN_s{s}/V5_PINN.mat'),'#00a383'),'PINN 4×96 λ×0.1':(lambda s:mkgen(f'runs/BIGL0.1_PINN_s{s}/V5_PINN.mat'),'#00553f')}
F={n:[mk(s) for s in range(3)] for n,(mk,c) in MOD.items()}
gs=sorted(d.H_W.unique());h=.002
R={n:np.zeros((3,len(gs))) for n in MOD};DV={n:np.zeros((3,len(gs))) for n in MOD}
for gi,g in enumerate(gs):
  q=ref(g);P=q[['x','y','H_W']].values;Y=q[['u','v']].values
  wall=np.minimum.reduce([P[:,0],1-P[:,0],P[:,1]/g,1-P[:,1]/g])<0.03
  for n in MOD:
    for s,f in enumerate(F[n]):
      R[n][s,gi]=np.sqrt(((f(P)[:,:2]-Y)**2).sum(1).mean())
      D=(f(P+[h,0,0])[:,0]-f(P-[h,0,0])[:,0]+f(P+[0,h,0])[:,1]-f(P-[0,h,0])[:,1])/(2*h);DV[n][s,gi]=np.sqrt((D[~wall]**2).mean())
# 1 accuracy and divergence across geometries with seed bands
fig,axs=plt.subplots(1,2,figsize=(17,5.6))
for ax in axs: ax.axvspan(.67,1.325,color='#257de0',alpha=.05);ax.axvspan(1.425,1.85,color='#6a4ce2',alpha=.07);ax.grid(alpha=.3)
for n,(mk,c) in MOD.items():
  axs[0].plot(gs,R[n].mean(0),'-o',color=c,lw=2.2,ms=6,mec='white',label=n);axs[0].fill_between(gs,R[n].min(0),R[n].max(0),color=c,alpha=.18)
  axs[1].plot(gs,DV[n].mean(0),'-o',color=c,lw=2.2,ms=6,mec='white',label=n)
axs[0].set(xlabel='Aspect ratio H/W',ylabel='Vector RMSE (m/s)',title='Accuracy (band = min–max over 3 seeds)');axs[0].legend(frameon=False,loc='upper left')
axs[1].set(xlabel='Aspect ratio H/W',ylabel='Interior divergence RMS (1/s)',title='Mass conservation (lower = more physical), 3-seed mean');axs[1].set_ylim(bottom=0)
fig.savefig('viz/T1_accuracy_divergence.png',facecolor='white');plt.close()
# 2 trade-off scatter at test geometries
fig,axs=plt.subplots(1,3,figsize=(17,5))
for ax,g in zip(axs,[1.5,1.6,1.8]):
  gi=gs.index(g)
  for n,(mk,c) in MOD.items():
    ax.scatter(R[n][:,gi],DV[n][:,gi],s=90,color=c,edgecolor='white',lw=1.2,label=n,zorder=3)
    ax.scatter(R[n][:,gi].mean(),DV[n][:,gi].mean(),s=260,marker='*',color=c,edgecolor='black',lw=.8,zorder=4)
  ax.set(title=f'H/W = {g}',xlabel='RMSE (m/s)  → worse',ylabel='divergence (1/s)  → less physical');ax.grid(alpha=.3)
axs[0].legend(frameon=False,fontsize=10)
fig.suptitle('Accuracy vs physical consistency — dots = seeds, stars = mean; best is bottom-left',fontsize=13)
fig.tight_layout();fig.savefig('viz/T2_tradeoff.png',facecolor='white');plt.close()
# 3 seed instability at 1.8: lambda x1 vs x0.3, error maps per seed
g=1.8;q=ref(g);P=q[['x','y','H_W']].values;Y=q[['u','v']].values.reshape(80,80,2);xs=(np.arange(80)+.5)/80
fig,axs=plt.subplots(2,3,figsize=(12,12.5))
for i,n in enumerate(['PINN 4×96 λ×1','PINN 4×96 λ×0.3']):
  for s in range(3):
    ax=axs[i,s];uv=F[n][s](P)[:,:2].reshape(80,80,2);e=np.sqrt(((uv-Y)**2).sum(-1))
    im=ax.pcolormesh(xs,xs*g,e,cmap='magma',vmin=0,vmax=.08,shading='auto');ax.set_aspect('equal')
    ax.set_title(f'{n}, seed {s}\nRMSE {np.sqrt((e**2).mean()):.4f} m/s',fontsize=11.5,color=MOD[n][1] if i else '#3a8f78',fontweight='bold')
fig.colorbar(im,ax=axs,fraction=.02,pad=.02).set_label('|error| (m/s), capped 0.08')
fig.suptitle('H/W = 1.8: strong physics (top) is seed-sensitive; λ×0.3 (bottom) is consistent',fontsize=13)
fig.savefig('viz/T3_seed_stability_1.8.png',facecolor='white');plt.close()
# 4 fields + errors at 1.6 and 1.8 for seed-median models: MLP vs PINN λ×0.3
def med(n,gi):
  return int(np.argsort(R[n][:,gi])[1])
for g in [1.6,1.8]:
  gi=gs.index(g);q=ref(g);P=q[['x','y','H_W']].values;Y=q[['u','v']].values.reshape(80,80,2)
  fig,axs=plt.subplots(2,3,figsize=(13,12.5))
  items=[('OpenFOAM',Y,'#222')]+[(f'{n} (seed {med(n,gi)})',F[n][med(n,gi)](P)[:,:2].reshape(80,80,2),MOD[n][1]) for n in ['MLP 4×96','PINN 4×96 λ×0.3']]
  for j,(n,uv,c) in enumerate(items):
    ax=axs[0,j];sp=np.hypot(uv[...,0],uv[...,1])+1e-7
    im=ax.pcolormesh(xs,xs*g,sp,cmap='cividis',norm=LogNorm(1e-4,1),shading='auto');ax.streamplot(xs,xs*g,uv[...,0],uv[...,1],color='white',linewidth=.6,density=1.8,arrowsize=.6)
    ax.set_aspect('equal');ax.set_title(n,fontsize=12,color=c,fontweight='bold')
    for hh in grid_centers(xs,xs*g,uv): ax.plot(hh['x'],hh['y'],'+',color='#ff4d4d',ms=11,mew=2.2)
    ax=axs[1,j]
    if j==0: ax.axis('off');ax.text(.5,.5,'velocity error\n(model − OpenFOAM)',ha='center',va='center',fontsize=13,transform=ax.transAxes);continue
    e=np.sqrt(((uv-Y)**2).sum(-1));im2=ax.pcolormesh(xs,xs*g,e,cmap='magma',vmin=0,vmax=.06,shading='auto');ax.set_aspect('equal')
    ax.set_title(f'RMSE {np.sqrt((e**2).mean()):.4f} m/s',fontsize=12,color=c,fontweight='bold')
  fig.colorbar(im,ax=axs[0],fraction=.02,pad=.02).set_label('|U| (m/s), log scale');fig.colorbar(im2,ax=axs[1],fraction=.02,pad=.02).set_label('|error| (m/s), capped 0.06')
  fig.suptitle(f'H/W = {g}: median seeds, red + = vortex centres',fontsize=13);fig.savefig(f'viz/T4_fields_{g}.png',facecolor='white');plt.close()
print('ok')
