import numpy as np,matplotlib,pandas as pd
matplotlib.use('Agg');import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
exec(open('final_compare.py').read().split("if __name__")[0])
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':140,'savefig.bbox':'tight'})
COL={'MLP 3×64':'#8fb8ec','MLP 4×96 + hard walls':'#1f5fb8','PINN 3×64 + hard walls':'#7fd4bf','PINN 4×96 + hard walls λ×0.3':'#00775f','Hybrid (CFD blend + PINN)':'#e8601c',"Friend's V6 (ψ-PINN, original)":'#b8338f'}
SHORT={'MLP 3×64':'MLP 3×64','MLP 4×96 + hard walls':'MLP 4×96\n+ hard walls','PINN 3×64 + hard walls':'PINN 3×64\n+ hard walls','PINN 4×96 + hard walls λ×0.3':'PINN 4×96 λ×0.3\n+ hard walls','Hybrid (CFD blend + PINN)':'Hybrid\n(blend + PINN)',"Friend's V6 (ψ-PINN, original)":"Friend's V6\n(ψ-PINN)"}
R=pd.read_csv('runs/final_compare.csv');xs=(np.arange(80)+.5)/80;GS=[1.5,1.6,1.8]
def median_seed(n,g):
  r=R[(R.model==n)&np.isclose(R.H_W,g)].sort_values('rmse');return int(r.seed.iloc[1])
FLD={}
for g in GS:
  q=ref(g);P=q[['x','y','H_W']].values;FLD[g]={'OpenFOAM':(q[['u','v']].values.reshape(80,80,2),None)}
  for n,mkf in MODELS.items():
    s=median_seed(n,g);FLD[g][n]=(mkf(s)(P)[:,:2].reshape(80,80,2),s)
names=['OpenFOAM']+list(MODELS)
# 1 per geometry: fields (log speed) + error
for g in GS:
  Y=FLD[g]['OpenFOAM'][0];REF=grid_centers(xs,xs*g,Y)
  fig,axs=plt.subplots(2,7,figsize=(26,13))
  for j,n in enumerate(names):
    uv,s=FLD[g][n];ax=axs[0,j];sp=np.hypot(uv[...,0],uv[...,1])+1e-7
    im=ax.pcolormesh(xs,xs*g,sp,cmap='cividis',norm=LogNorm(1e-4,1),shading='auto');ax.streamplot(xs,xs*g,uv[...,0],uv[...,1],color='white',linewidth=.55,density=1.6,arrowsize=.55)
    for hh in grid_centers(xs,xs*g,uv): ax.plot(hh['x'],hh['y'],'+',color='#ff4d4d',ms=11,mew=2.2)
    if n!='OpenFOAM':
      for hh in REF: ax.plot(hh['x'],hh['y'],'o',mfc='none',mec='white',ms=11,mew=1.5)
    ax.set_aspect('equal');ax.set_title(SHORT.get(n,n)+(f'\n(seed {s})' if s is not None else '\n'),fontsize=12,color=COL.get(n,'#222'),fontweight='bold')
    ax=axs[1,j]
    if n=='OpenFOAM': ax.axis('off');ax.text(.5,.5,'velocity error\n(model − OpenFOAM)\n\nred + = model vortex centres\nwhite o = OpenFOAM centres',ha='center',va='center',fontsize=12,transform=ax.transAxes);continue
    e=np.sqrt(((uv-Y)**2).sum(-1));im2=ax.pcolormesh(xs,xs*g,e,cmap='magma',norm=LogNorm(5e-4,.1),shading='auto');ax.set_aspect('equal')
    up=(np.arange(80)[:,None]+.5)/80*np.ones((1,80))>=.52
    ax.set_title(f'RMSE {np.sqrt((e**2).mean()):.4f}\nupper {np.sqrt((e[up]**2).mean()):.4f} | lower {np.sqrt((e[~up]**2).mean()):.4f}',fontsize=10.5,color=COL[n],fontweight='bold')
  fig.colorbar(im,ax=axs[0],fraction=.01,pad=.01).set_label('|U| (m/s), log');fig.colorbar(im2,ax=axs[1],fraction=.01,pad=.01).set_label('|error| (m/s), log')
  fig.suptitle(f'H/W = {g} (held out): all approaches, median seed',fontsize=15);fig.savefig(f'viz/F1_all_fields_{g}.png',facecolor='white');plt.close()
# 2 lower cavity zoom all models, all test geometries
fig,axs=plt.subplots(3,7,figsize=(26,12.5))
for i,g in enumerate(GS):
  Y=FLD[g]['OpenFOAM'][0];REF=grid_centers(xs,xs*g,Y);low=(np.arange(80)[:,None]+.5)/80*np.ones((1,80))<.52
  for j,n in enumerate(names):
    uv,s=FLD[g][n];ax=axs[i,j];sp=np.hypot(uv[...,0],uv[...,1])+1e-7
    im=ax.pcolormesh(xs,xs*g,sp,cmap='cividis',norm=LogNorm(1e-4,.3),shading='auto');ax.streamplot(xs,xs*g,uv[...,0],uv[...,1],color='white',linewidth=.65,density=2.0,arrowsize=.6)
    for hh in grid_centers(xs,xs*g,uv):
      if hh['y']<.55*g: ax.plot(hh['x'],hh['y'],'+',color='#ff4d4d',ms=12,mew=2.4)
    if n!='OpenFOAM':
      for hh in REF:
        if hh['y']<.55*g: ax.plot(hh['x'],hh['y'],'o',mfc='none',mec='white',ms=12,mew=1.6)
      e=np.sqrt(((uv-Y)**2).sum(-1))[low];ax.text(.02,.97,f'{np.sqrt((e**2).mean()):.4f}',transform=ax.transAxes,va='top',fontsize=10.5,color='white',bbox=dict(fc='black',alpha=.5,ec='none'))
    ax.set_xlim(0,1);ax.set_ylim(0,.55*g);ax.set_aspect('equal')
    if i==0: ax.set_title(SHORT.get(n,n),fontsize=12,color=COL.get(n,'#222'),fontweight='bold')
    if j==0: ax.set_ylabel(f'H/W = {g}\ny (m)')
fig.colorbar(im,ax=axs,fraction=.01,pad=.01).set_label('|U| (m/s), log')
fig.suptitle('Lower half of the cavity — number = lower-half RMSE (m/s); red + = model centres, white o = OpenFOAM centres',fontsize=14)
fig.savefig('viz/F2_all_lower_cavity.png',facecolor='white');plt.close()
# 3 summary: overall vs lower-half error and divergence, 3-seed means
fig,axs=plt.subplots(1,3,figsize=(21,5.6))
gs=[0.9,1.1,1.35,1.5,1.6,1.8]
for n in MODELS:
  A=R[R.model==n].groupby('H_W').mean(numeric_only=True)
  axs[0].plot(gs,A.loc[gs,'rmse'],'-o',color=COL[n],lw=2.2,ms=6,mec='white',label=n);axs[1].plot(gs,A.loc[gs,'lower'],'-o',color=COL[n],lw=2.2,ms=6,mec='white');axs[2].semilogy(gs,A.loc[gs,'div_int'],'-o',color=COL[n],lw=2.2,ms=6,mec='white')
for ax,t,yl in zip(axs,['Overall RMSE','Lower-cavity RMSE','Interior divergence (log)'],['m/s','m/s','1/s']):
  ax.axvspan(1.42,1.85,color='#6a4ce2',alpha=.07);ax.set_title(t+' — 3-seed mean',fontsize=12);ax.set_xlabel('H/W  (0.9, 1.1, 1.35 = validation; 1.5–1.8 = held out)');ax.set_ylabel(yl);ax.grid(alpha=.3)
axs[0].legend(frameon=False,fontsize=10)
fig.tight_layout();fig.savefig('viz/F3_summary_curves.png',facecolor='white');plt.close()
print('ok')
