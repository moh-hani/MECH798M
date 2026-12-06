import numpy as np,pandas as pd,pickle,matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from friend_vortex_tools import grid_centers
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#485D6E','axes.labelcolor':'#13293D','xtick.color':'#485D6E','ytick.color':'#485D6E','text.color':'#13293D'})
KEYS=['MLP 4×96 + hard walls','PINN 4×96 + hard walls λ×0.3',"Friend's V6 (ψ-PINN, original)",'Hybrid (CFD blend + PINN)']
LAB={'OpenFOAM':'OpenFOAM','MLP 4×96 + hard walls':'MLP','PINN 4×96 + hard walls λ×0.3':'PINN',"Friend's V6 (ψ-PINN, original)":'ψ-PINN','Hybrid (CFD blend + PINN)':'Hybrid'}
COL={'OpenFOAM':'#13293D','MLP 4×96 + hard walls':'#355F8D','PINN 4×96 + hard walls λ×0.3':'#037E80',"Friend's V6 (ψ-PINN, original)":'#7B4FA0','Hybrid (CFD blend + PINN)':'#D9822B'}
R=pd.read_csv('runs/final_compare.csv');PT=pd.read_csv('runs/particles.csv');S=pickle.load(open('runs/particle_snaps.pkl','rb'))
G=[1.5,1.6,1.8];BG='#F6F8F9'
def bars(ax,metric,title,ylab,df=R,unit=1):
  w=.2
  for i,k in enumerate(KEYS):
    r=df[df.model==k].groupby('H_W')[metric].agg(['mean','min','max']).loc[G]*unit;x=np.arange(3)+(i-1.5)*w
    ax.bar(x,r['mean'],w*.92,color=COL[k],label=LAB[k],zorder=3)
    ax.errorbar(x,r['mean'],yerr=[r['mean']-r['min'],r['max']-r['mean']],fmt='none',ecolor='#13293D',elinewidth=.8,capsize=2,zorder=4)
  ax.set_xticks(range(3));ax.set_xticklabels([f'H/W {g}' for g in G]);ax.set_ylabel(ylab);ax.set_title(title,fontsize=12,fontweight='bold',loc='left')
  ax.grid(axis='y',color='#CCD9DF',lw=.8,zorder=0);ax.set_facecolor('white')
# ---- D1 RMSE
fig,ax=plt.subplots(figsize=(7.4,4.5),facecolor='white');bars(ax,'rmse','Overall velocity error (3 seeds, bar = seed range)','vector RMSE (mm/s)',unit=1000)
ax.legend(frameon=False,ncol=4,loc='upper left',fontsize=10);ax.set_ylim(0,60)
fig.tight_layout();fig.savefig('deckfigs/D1_rmse.png',dpi=220);plt.close()
# ---- D2 lower cavity: panels at 1.8 + slow-flow bars
g=1.8;xs=(np.arange(80)+.5)/80;low=xs*g<.5*g
fig=plt.figure(figsize=(12.6,4.6),facecolor='white');gs=fig.add_gridspec(1,7,width_ratios=[1,1,1,1,1,.12,2.5],wspace=.12)
ref=S[('OpenFOAM',g,0)][0];refc=[c for c in grid_centers(xs,xs*g,ref) if c['y']<.5*g]
for i,k in enumerate(['OpenFOAM']+KEYS):
  ax=fig.add_subplot(gs[0,i]);F=S[(k,g,0)][0];sp=np.hypot(F[...,0],F[...,1])
  ax.pcolormesh(xs,xs*g,sp,cmap='cividis',norm=LogNorm(1e-4,.3),shading='auto');ax.streamplot(xs,xs*g,F[...,0],F[...,1],color='white',linewidth=.6,density=1.5,arrowsize=.5)
  for c in refc: ax.plot(c['x'],c['y'],'o',mfc='none',mec='white',ms=10,mew=1.8)
  if k!='OpenFOAM':
    for c in grid_centers(xs,xs*g,F):
      if c['y']<.5*g: ax.plot(c['x'],c['y'],'+',color='#FF4D4D',ms=12,mew=2.4)
  ax.set_xlim(0,1);ax.set_ylim(0,.5*g);ax.set_aspect('equal');ax.set_xticks([0,.5,1]);ax.set_xticklabels(['0','','1']);ax.tick_params(labelsize=8)
  if i: ax.set_yticklabels([])
  else: ax.set_ylabel('y (m)')
  ax.set_title(LAB[k],color=COL[k],fontweight='bold',fontsize=12)
  if k!='OpenFOAM':
    m=R[(R.model==k)&(R.H_W==g)].slow.mean()*1000;ax.text(.5,-.2,f'slow-flow error\n{m:.1f} mm/s',transform=ax.transAxes,ha='center',va='top',fontsize=9.5,color='#13293D')
  else: ax.text(.5,-.2,'○ true vortex centre\n+ model centre',transform=ax.transAxes,ha='center',va='top',fontsize=9.5,color='#485D6E')
fig.text(.05,.93,'Lower half of the cavity at H/W = 1.8 (held out), seed 0',fontsize=12,fontweight='bold',color='#13293D')
ax=fig.add_subplot(gs[0,6]);bars(ax,'slow','Slow-flow error, |U| < 1 cm/s','RMSE (mm/s)',unit=1000);ax.set_ylim(0,35)
ax.legend(frameon=False,fontsize=9,loc='upper left')
fig.subplots_adjust(left=.05,right=.99,top=.86,bottom=.2);fig.savefig('deckfigs/D2_lower.png',dpi=220,bbox_inches='tight',pad_inches=.08);plt.close()
# ---- D3 particles: panels t=100 at 1.8 + unevenness bars
fig=plt.figure(figsize=(12.6,4.7),facecolor='white');gs=fig.add_gridspec(1,7,width_ratios=[1,1,1,1,1,.12,2.5],wspace=.12)
for i,k in enumerate(['OpenFOAM']+KEYS):
  ax=fig.add_subplot(gs[0,i]);F,o=S[(k,g,0)];sp=np.hypot(F[...,0],F[...,1]);x,e=o[100]
  ax.pcolormesh(xs,xs*g,sp,cmap='cividis',norm=LogNorm(1e-4,1),shading='auto',alpha=.45);ax.scatter(x,e*g,s=.7,c='#13293D',lw=0)
  ax.set_xlim(0,1);ax.set_ylim(0,g);ax.set_aspect('equal');ax.set_xticks([0,.5,1]);ax.set_xticklabels(['0','','1']);ax.tick_params(labelsize=8)
  if i: ax.set_yticklabels([])
  ax.set_title(LAB[k]+(' (control)' if k=='OpenFOAM' else ''),color=COL[k],fontweight='bold',fontsize=12)
  m=PT[(PT.model==k)&(PT.H_W==g)];m=m[m.seed.isin([0,-1])].iloc[0]
  ax.text(.5,-.09,f"{100*m['empty']:.0f}% emptied",transform=ax.transAxes,ha='center',va='top',fontsize=10,color='#13293D')
fig.text(.04,.93,'2 000 particles spread evenly, after 100 s in each predicted flow (H/W = 1.8, seed 0)',fontsize=12,fontweight='bold',color='#13293D')
ax=fig.add_subplot(gs[0,6]);bars(ax,'unev','Particle unevenness after 100 s','unevenness (OpenFOAM ≈ 0.5)',df=PT)
c=PT[PT.model=='OpenFOAM'].groupby('H_W').unev.mean().loc[G];ax.hlines(c.values,np.arange(3)-.42,np.arange(3)+.42,color='#13293D',lw=2.5,label='OpenFOAM (control)',zorder=5)
ax.legend(frameon=False,fontsize=9,loc='upper left');ax.set_ylim(0,6.5)
fig.subplots_adjust(left=.04,right=.99,top=.86,bottom=.1);fig.savefig('deckfigs/D3_particles.png',dpi=220,bbox_inches='tight',pad_inches=.08);plt.close()
print('ok')
