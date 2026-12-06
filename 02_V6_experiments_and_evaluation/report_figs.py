"""Extra figures for the V6 report: setup sketch, journey, scorecard."""
import numpy as np,pandas as pd,matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch,Rectangle
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
OUT='report/figs/'
# ---------- 1. setup
fig,(a,b)=plt.subplots(1,2,figsize=(10,3.6),gridspec_kw=dict(width_ratios=[1,2.4]))
a.add_patch(Rectangle((0,0),1,1.5,fill=False,lw=2,color='#333'));a.plot([0,1],[1.5,1.5],lw=5,color='#e8601c')
a.annotate('',xy=(.85,1.62),xytext=(.15,1.62),arrowprops=dict(arrowstyle='->',lw=1.8,color='#e8601c'));a.text(.5,1.67,'lid  U = 1 m/s',ha='center',color='#e8601c')
th=np.linspace(0,2*np.pi,100)
a.plot(.6+.28*np.cos(th),1.1+.27*np.sin(th),color='#1f5fb8',lw=1.4);a.text(.6,1.1,'primary\nvortex',ha='center',va='center',fontsize=8,color='#1f5fb8')
a.plot(.55+.25*np.cos(th),.33+.17*np.sin(th),color='#00775f',lw=1.2,ls='--');a.text(.55,.33,'lower\nvortex',ha='center',va='center',fontsize=8,color='#00775f')
a.annotate('',xy=(1,-.1),xytext=(0,-.1),arrowprops=dict(arrowstyle='<->'));a.text(.5,-.2,'W = 1 m',ha='center',va='top')
a.annotate('',xy=(1.1,1.5),xytext=(1.1,0),arrowprops=dict(arrowstyle='<->'));a.text(1.15,.75,'H',va='center')
a.text(.5,.66,'Re = 100, no-slip walls',ha='center',fontsize=7.5,color='#555')
a.set_xlim(-.1,1.35);a.set_ylim(-.35,1.85);a.set_aspect('equal');a.axis('off');a.set_title('Lid-driven cavity',fontsize=11)
S={'train':([.7,.8,.85,.95,1.0,1.05,1.15,1.2,1.25,1.3],'#1f5fb8','o','training (CFD data)'),'val':([.9,1.1,1.35],'#e8a21c','s','validation (model selection)'),
   'reg':([1.5],'#b8338f','D','held out (regression check)'),'test':([1.6,1.8],'#c0392b','D','held out (independent test)')}
b.axvspan(.7,2.0,ymin=.05,ymax=.25,color='#00775f',alpha=.13);b.text(1.35,.12,'physics (collocation) points: H/W drawn continuously from 0.7 to 2.0',ha='center',va='center',fontsize=8.5,color='#00775f')
for k,(g,c,m,l) in S.items(): b.scatter(g,[.55]*len(g),color=c,marker=m,s=70,zorder=3,label=l,edgecolor='white')
for g in [.7,1.0,1.3,1.35,1.5,1.6,1.8]: b.text(g,.68,f'{g}',ha='center',fontsize=8)
b.set_xlim(.65,2.05);b.set_ylim(0,1);b.set_yticks([]);b.spines['left'].set_visible(False);b.set_xlabel('aspect ratio H/W')
b.legend(loc='upper center',ncol=2,frameon=False,fontsize=8.5,bbox_to_anchor=(.5,1.02));b.set_title('16 OpenFOAM geometries (80 × 80 cells, t = 100 s) and their roles',fontsize=11)
fig.tight_layout();fig.savefig(OUT+'R1_setup.png',dpi=220);plt.close()
# ---------- 2. journey
J=[('V5 MLP (6k steps)',[.0383,.0504,.0833],'#8fb8ec'),('V5 PINN (6k steps)',[.0318,.0433,.0744],'#7fd4bf'),
('S1  MLP, 15k steps',[.0222,.0313,.0552],'#8fb8ec'),('S1  PINN (V5 physics), 15k',[.0229,.0337,.0620],'#7fd4bf'),
('S2  PINN A (physics over 0.7–2.0), 15k',[.0212,.0276,.0427],'#7fd4bf'),('S3  MLP, converged',[.0115,.0174,.0332],'#8fb8ec'),
('S3  PINN A, converged',[.0158,.0211,.0335],'#7fd4bf'),('S4  PINN A + soft lid corners',[.0147,.0208,.0356],'#7fd4bf'),
('S6  Hybrid (CFD blend + PINN)',[.0086,.0168,.0389],'#e8601c'),('S9  MLP + hard walls',[.0104,.0163,.0335],'#8fb8ec'),
('S9  PINN A + hard walls',[.0118,.0143,.0201],'#00775f'),('S11 MLP 4×96 + hard walls',[.0054,.0084,.0182],'#1f5fb8'),
('S11 PINN 4×96 + hard walls',[.0108,.0137,.0203],'#7fd4bf'),('S12 PINN 4×96 + hard walls, λ×0.3',[.0088,.0114,.0180],'#00775f')]
fig,ax=plt.subplots(figsize=(9,5.6));y=np.arange(len(J))[::-1]
for yi,(n,v,c) in zip(y,J):
  ax.plot([v[0],v[2]],[yi,yi],color='#ccc',lw=2,zorder=1)
  for vv,m in zip(v,['o','s','D']): ax.scatter(vv,yi,marker=m,s=46,color=c,edgecolor='#333',lw=.5,zorder=3)
  ax.text(v[2]+.0012,yi,f'{v[2]:.4f}',va='center',fontsize=8,color='#444')
ax.set_yticks(y);ax.set_yticklabels([j[0] for j in J],fontsize=8.8);ax.set_xlabel('vector RMSE (m/s), mean of 3 seeds')
for m,l in zip(['o','s','D'],['H/W 1.5','H/W 1.6','H/W 1.8']): ax.scatter([],[],marker=m,color='#999',edgecolor='#333',label=l)
ax.legend(frameon=False,loc='lower right');ax.grid(axis='x',alpha=.3);ax.set_xlim(0,.092)
ax.set_title('From V5 to V6: error at the three held-out geometries, step by step',fontsize=11)
fig.tight_layout();fig.savefig(OUT+'R2_journey.png',dpi=220);plt.close()
# ---------- 3. scorecard
R=pd.read_csv('runs/final_compare.csv');val=R.H_W.isin([.9,1.1,1.35]);te=R.H_W.isin([1.5,1.6,1.8])
names=list(dict.fromkeys(R.model));SH={'MLP 3×64':'MLP 3×64','MLP 4×96 + hard walls':'MLP 4×96 + hard walls','PINN 3×64 + hard walls':'PINN 3×64 + hard walls',
'PINN 4×96 + hard walls λ×0.3':'PINN 4×96 + hard walls (λ×0.3)','Hybrid (CFD blend + PINN)':'Hybrid (CFD blend + PINN)',"Friend's V6 (ψ-PINN, original)":'ψ-PINN (friend, 6k steps)'}
cols=['Validation\nRMSE','RMSE\n1.5','RMSE\n1.6','RMSE\n1.8','Lower-cavity\nRMSE','Bottom-corner\nRMSE','Slow-flow\nRMSE','Interior\ndivergence','Net flux\n(%)','Seed spread\nat 1.8','Spurious\ncentres','Particle\nunevenness']
PT=pd.read_csv('runs/particles.csv')
M=[]
for n in names:
  r=R[R.model==n];t=r[r.H_W.isin([1.5,1.6,1.8])]
  M.append([r[r.H_W.isin([.9,1.1,1.35])].rmse.mean()]+[r[r.H_W==g].rmse.mean() for g in [1.5,1.6,1.8]]+[t.lower.mean(),t.corners.mean(),t.slow.mean(),t.div_int.mean(),t.netflux.mean(),r[r.H_W==1.8].rmse.std(),t.extra.mean(),PT[PT.model==n].unev.mean()])
M=np.array(M);best=M.min(0);ratio=np.argsort(np.argsort(M,0),0).astype(float)
fig,ax=plt.subplots(figsize=(12.5,3.9));im=ax.imshow(np.clip(ratio,0,5),cmap='Blues',vmin=-.3,vmax=6.2,aspect='auto')
for i in range(M.shape[0]):
  for j in range(M.shape[1]):
    v=M[i,j];s=(f'{v:.3f}' if v<.01 else f'{v:.2f}') if j in (8,10,11) else (f'{v:.0e}' if v<1e-3 else f'{v:.4f}' if j!=7 else f'{v:.3f}')
    ax.text(j,i,s,ha='center',va='center',fontsize=8.2,color='white' if ratio[i,j]>=3.5 else '#111',fontweight='bold' if ratio[i,j]==0 else 'normal')
ax.set_xticks(range(len(cols)));ax.set_xticklabels(cols,fontsize=8.3);ax.set_yticks(range(len(names)));ax.set_yticklabels([SH[n] for n in names],fontsize=9)
ax.tick_params(length=0);[s.set_visible(False) for s in ax.spines.values()]
ax.set_title('Scorecard (3 seeds; test columns = mean over H/W 1.5, 1.6, 1.8; OpenFOAM particle control = 0.49)\nShade = rank in each column (lightest/bold = best, darkest = worst)',fontsize=10)
fig.tight_layout();fig.savefig(OUT+'R3_scorecard.png',dpi=220);plt.close()
pd.DataFrame(M,index=[SH[n] for n in names],columns=[c.replace('\n',' ') for c in cols]).to_csv('report/scorecard.csv')
print(pd.DataFrame(M,index=[SH[n] for n in names],columns=[c.replace('\n',' ') for c in cols]).round(4).to_string())
