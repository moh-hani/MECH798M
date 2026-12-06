import numpy as np,pandas as pd,pickle,matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
COL={'OpenFOAM':'#333333','MLP 3×64':'#8fb8ec','MLP 4×96 + hard walls':'#1f5fb8','PINN 3×64 + hard walls':'#7fd4bf','PINN 4×96 + hard walls λ×0.3':'#00775f','Hybrid (CFD blend + PINN)':'#e8601c',"Friend's V6 (ψ-PINN, original)":'#b8338f'}
SH={'OpenFOAM':'OpenFOAM\n(control)','MLP 3×64':'MLP 3×64','MLP 4×96 + hard walls':'MLP 4×96\n+ hard walls','PINN 3×64 + hard walls':'PINN 3×64\n+ hard walls','PINN 4×96 + hard walls λ×0.3':'PINN 4×96 λ×0.3\n+ hard walls','Hybrid (CFD blend + PINN)':'Hybrid\n(blend + PINN)',"Friend's V6 (ψ-PINN, original)":'ψ-PINN\n(stream function)'}
S=pickle.load(open('runs/particle_snaps.pkl','rb'));R=pd.read_csv('runs/particles.csv');H=pd.read_csv('runs/particles_history.csv')
names=list(COL);g=1.8;xs=(np.arange(80)+.5)/80
fig,axs=plt.subplots(2,7,figsize=(17,7.6),constrained_layout=True)
for c,n in enumerate(names):
  F,o=S[(n,g,0)];sp=np.hypot(F[...,0],F[...,1])
  for r,t in enumerate([25,100]):
    ax=axs[r,c];ax.pcolormesh(xs,xs*g,sp,cmap='cividis',norm=LogNorm(1e-4,1),shading='auto',alpha=.55)
    x,e=o[t];ax.scatter(x,e*g,s=.8,c='k',lw=0)
    m=R[(R.model==n)&(R.H_W==g)&(R.seed.isin([0,-1]))].iloc[0] if t==100 else None
    ax.set_aspect('equal');ax.set_xlim(0,1);ax.set_ylim(0,g);ax.set_xticks([0,.5,1]);ax.tick_params(labelsize=8)
    if c: ax.set_yticklabels([])
    if r==0: ax.set_title(SH[n],fontsize=10.5,color=COL[n],fontweight='bold')
    if c==0: ax.set_ylabel(f't = {t} s\ny (m)')
    if t==100: ax.set_xlabel(f'unevenness {m.unev:.2f} · emptied {100*m['empty']:.0f}%',fontsize=9)
fig.suptitle('Particle transport test, H/W = 1.8 (held out), seed 0: 2 000 particles seeded evenly at t = 0 and moved through each steady velocity field',fontsize=12)
fig.savefig('report/figs/R4_particles_1.8.png',dpi=200);plt.close()
fig,(a,b)=plt.subplots(1,2,figsize=(12,4.2),gridspec_kw=dict(width_ratios=[1.15,1]))
for n in names:
  h=H[(H.model==n)&(H.H_W==1.8)].groupby('t').unev.agg(['mean','min','max'])
  a.plot(h.index,h['mean'],color=COL[n],lw=2.4 if n=='OpenFOAM' else 1.8,ls='--' if n=='OpenFOAM' else '-',label=SH[n].replace('\n',' '))
  if n!='OpenFOAM': a.fill_between(h.index,h['min'],h['max'],color=COL[n],alpha=.12,lw=0)
a.set_yscale('log');a.set_xlabel('particle travel time (s)');a.set_ylabel('unevenness (log)');a.set_title('H/W = 1.8: unevenness over time (3 seeds, band = range)',fontsize=10.5);a.grid(alpha=.3,which='both');a.legend(fontsize=7.6,frameon=False,ncol=2,loc='upper left')
gs=[1.5,1.6,1.8];w=.11
for i,n in enumerate(names):
  r=R[R.model==n].groupby('H_W').unev.agg(['mean','min','max']).loc[gs];x=np.arange(3)+(i-3)*w
  b.errorbar(x,r['mean'],yerr=[r['mean']-r['min'],r['max']-r['mean']],fmt='o',color=COL[n],ms=6,capsize=2,mec='white')
b.set_yscale('log');b.set_xticks(range(3));b.set_xticklabels([f'H/W {q}' for q in gs]);b.set_ylabel('unevenness at t = 100 s (log)');b.set_title('All held-out geometries (mean, bar = seed range)',fontsize=10.5);b.grid(axis='y',alpha=.3,which='both')
fig.tight_layout();fig.savefig('report/figs/R5_particle_metrics.png',dpi=200);plt.close()
