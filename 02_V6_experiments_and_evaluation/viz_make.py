import numpy as np,matplotlib
matplotlib.use('Agg');import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
exec(open('viz_common.py').read())
SEED={'MLP':1,'PINN A':0,'Hybrid':0}
COL={'OpenFOAM':'#222222','MLP':'#257de0','PINN A':'#00a383','Hybrid':'#e8601c','Blend':'#888888'}
LAB={'MLP':'MLP (data only)','PINN A':'PINN A (physics 0.7–2.0)','Hybrid':'Hybrid (CFD blend + physics)'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':150,'savefig.bbox':'tight'})
M={k:model(k,s) for k,s in SEED.items()}
xs=(np.arange(80)+.5)/80
def fields(g):
  q=ref(g);P=q[['x','y','H_W']].values
  out={'OpenFOAM':q[['u','v']].values.reshape(80,80,2)}
  for k,f in M.items(): out[k]=f(P)[:,:2].reshape(80,80,2)
  return out
GS=[1.5,1.6,1.8]
F={g:fields(g) for g in GS}
# ---- 1. fields
fig,axs=plt.subplots(3,4,figsize=(15,19))
for i,g in enumerate(GS):
  for j,k in enumerate(['OpenFOAM','MLP','PINN A','Hybrid']):
    ax=axs[i,j];uv=F[g][k];sp=np.hypot(uv[...,0],uv[...,1])
    im=ax.pcolormesh(xs,xs*g,sp,cmap='viridis',vmin=0,vmax=1,shading='auto')
    ax.streamplot(xs,xs*g,uv[...,0],uv[...,1],color='white',linewidth=.55,density=1.5,arrowsize=.6)
    ax.set_aspect('equal');ax.set_xlim(0,1);ax.set_ylim(0,1.8)
    if i==0: ax.set_title({'OpenFOAM':'OpenFOAM (reference)'}.get(k,LAB.get(k,k)),fontsize=12.5,color=COL[k],fontweight='bold')
    if j==0: ax.set_ylabel(f'H/W = {g}\n\ny (m)',fontsize=13)
    if j>0:
      e=np.sqrt(((uv-F[g]['OpenFOAM'])**2).sum(-1).mean());ax.text(.5,(g+.12)/1.8,f'RMSE {e:.4f} m/s',transform=ax.transAxes,ha='center',va='bottom',fontsize=11.5,color=COL[k],fontweight='bold')
cb=fig.colorbar(im,ax=axs,fraction=.02,pad=.02);cb.set_label('|U| (m/s)')
fig.savefig('viz/1_fields.png',facecolor='white');plt.close()
# ---- 2. error maps
fig,axs=plt.subplots(3,3,figsize=(12,19))
for i,g in enumerate(GS):
  for j,k in enumerate(['MLP','PINN A','Hybrid']):
    ax=axs[i,j];e=np.sqrt(((F[g][k]-F[g]['OpenFOAM'])**2).sum(-1))
    im=ax.pcolormesh(xs,xs*g,e,cmap='magma',vmin=0,vmax=.12,shading='auto');ax.set_aspect('equal');ax.set_xlim(0,1);ax.set_ylim(0,1.8)
    ax.set_title((LAB[k]+'\n' if i==0 else '')+f'RMSE {np.sqrt((e**2).mean()):.4f} m/s',fontsize=12,color=COL[k],fontweight='bold')
    if j==0: ax.set_ylabel(f'H/W = {g}\n\ny (m)',fontsize=13)
cb=fig.colorbar(im,ax=axs,fraction=.025,pad=.02);cb.set_label('|velocity error| (m/s), capped at 0.12')
fig.savefig('viz/2_errors.png',facecolor='white');plt.close()
# ---- 3. lower cavity zoom, log speed
fig,axs=plt.subplots(2,4,figsize=(16,7.6))
for i,g in enumerate([1.5,1.8]):
  for j,k in enumerate(['OpenFOAM','MLP','PINN A','Hybrid']):
    ax=axs[i,j];uv=F[g][k];sp=np.hypot(uv[...,0],uv[...,1])+1e-6
    im=ax.pcolormesh(xs,xs*g,sp,cmap='cividis',norm=LogNorm(1e-4,0.3),shading='auto')
    ax.streamplot(xs,xs*g,uv[...,0],uv[...,1],color='white',linewidth=.7,density=2.2,arrowsize=.7)
    ax.set_xlim(0,1);ax.set_ylim(0,.5*g);ax.set_aspect('equal')
    if i==0: ax.set_title({'OpenFOAM':'OpenFOAM (reference)'}.get(k,LAB.get(k,k)),fontsize=12,color=COL[k],fontweight='bold')
    if j==0: ax.set_ylabel(f'H/W = {g}  (lower half)\ny (m)')
cb=fig.colorbar(im,ax=axs,fraction=.02,pad=.02);cb.set_label('|U| (m/s), log scale')
fig.savefig('viz/3_lower_cavity.png',facecolor='white');plt.close()
# ---- 4. RMSE and divergence vs H/W, all seeds
gs=sorted(d.H_W.unique());h=.002
res={k:np.zeros((3,len(gs))) for k in ['MLP','PINN A','Hybrid']};dv={k:np.zeros((3,len(gs))) for k in res};bl=[]
for gi,g in enumerate(gs):
  q=ref(g);P=q[['x','y','H_W']].values;Y=q[['u','v']].values
  bl.append(np.sqrt(((BL(P)[:,:2]-Y)**2).sum(1).mean()) if g not in [0.7,0.8,0.85,0.95,1.0,1.05,1.15,1.2,1.25,1.3] else np.nan)
  for k in res:
    for s in range(3):
      f=model(k,s);res[k][s,gi]=np.sqrt(((f(P)[:,:2]-Y)**2).sum(1).mean())
      D=(f(P+[h,0,0])[:,0]-f(P-[h,0,0])[:,0]+f(P+[0,h,0])[:,1]-f(P-[0,h,0])[:,1])/(2*h);dv[k][s,gi]=np.sqrt((D**2).mean())
np.savez('viz/curves.npz',gs=gs,bl=bl,**{k.replace(' ','_'):v for k,v in res.items()},**{'div_'+k.replace(' ','_'):v for k,v in dv.items()})
fig,axs=plt.subplots(1,2,figsize=(16,5.6))
for ax in axs: ax.axvspan(.67,1.325,color='#257de0',alpha=.05);ax.axvspan(1.425,1.85,color='#6a4ce2',alpha=.07);ax.grid(alpha=.3)
for k in res:
  m=res[k].mean(0);axs[0].plot(gs,m,'-o',color=COL[k],lw=2,ms=6,mec='white',label=LAB[k]);axs[0].fill_between(gs,res[k].min(0),res[k].max(0),color=COL[k],alpha=.15)
  axs[1].plot(gs,dv[k].mean(0),'-o',color=COL[k],lw=2,ms=6,mec='white',label=LAB[k])
gb=[g for g,b in zip(gs,bl) if b==b];axs[0].plot(gb,[b for b in bl if b==b],'D--',color=COL['Blend'],ms=7,label='CFD blend alone')
axs[0].set_xlabel('Aspect ratio H/W');axs[0].set_ylabel('Vector RMSE (m/s)');axs[0].set_title('Accuracy across all 16 geometries (band = min–max over 3 seeds)',fontsize=12);axs[0].legend(frameon=False,loc='center left',bbox_to_anchor=(0,.6))
axs[0].text(1.0,0.044,'training range',ha='center',color='#2a5d9e');axs[0].text(1.64,0.044,'held-out',ha='center',color='#4b3aa0')
axs[1].set_xlabel('Aspect ratio H/W');axs[1].set_ylabel('Divergence RMS (1/s)');axs[1].set_title('Mass conservation (lower is more physical), 3-seed mean',fontsize=12);axs[1].set_ylim(bottom=0)
fig.savefig('viz/4_across_geometries.png',facecolor='white');plt.close()
# ---- 5. what the hybrid's physics correction does
fig,axs=plt.subplots(2,3,figsize=(12.5,12))
for i,g in enumerate([1.5,1.8]):
  q=ref(g);P=q[['x','y','H_W']].values;Y=q[['u','v']].values.reshape(80,80,2)
  b=BL(P)[:,:2].reshape(80,80,2);hy=F[g]['Hybrid'];c=hy-b
  for j,(t,f,cm) in enumerate([('Blend error |blend − CFD|',np.sqrt(((b-Y)**2).sum(-1)),'magma'),('Physics correction |network|',np.sqrt((c**2).sum(-1)),'magma'),('Hybrid error |hybrid − CFD|',np.sqrt(((hy-Y)**2).sum(-1)),'magma')]):
    ax=axs[i,j];im=ax.pcolormesh(xs,xs*g,f,cmap=cm,vmin=0,vmax=.1,shading='auto');ax.set_aspect('equal')
    ax.set_title(f'{t}\nRMS {np.sqrt((f**2).mean()):.4f} m/s',fontsize=11.5)
    if j==0: ax.set_ylabel(f'H/W = {g}\ny (m)')
cb=fig.colorbar(im,ax=axs,fraction=.025,pad=.02);cb.set_label('m/s, capped at 0.1')
fig.savefig('viz/5_hybrid_correction.png',facecolor='white');plt.close()
# ---- 6. centerlines at 1.5 and 1.8
fig,axs=plt.subplots(1,4,figsize=(17,4.8))
for c0,g in [(0,1.5),(2,1.8)]:
  for k in ['OpenFOAM','MLP','PINN A','Hybrid']:
    uv=F[g][k];s=xs;u=(uv[:,39,0]+uv[:,40,0])/2;v=(uv[39,:,1]+uv[40,:,1])/2
    st=dict(color=COL[k],lw=2,label={'OpenFOAM':'OpenFOAM'}.get(k,k))
    if k=='OpenFOAM': st.update(lw=4,alpha=.35)
    axs[c0].plot(u,s,**st);axs[c0+1].plot(s,v,**st)
  axs[c0].set_title(f'H/W = {g}: u at x/W = 0.5',fontsize=12);axs[c0].set_xlabel('u (m/s)');axs[c0].set_ylabel('y / H')
  axs[c0+1].set_title(f'H/W = {g}: v at y/H = 0.5',fontsize=12);axs[c0+1].set_xlabel('x / W');axs[c0+1].set_ylabel('v (m/s)')
for ax in axs: ax.grid(alpha=.3)
axs[0].legend(frameon=False,fontsize=10)
fig.tight_layout();fig.savefig('viz/6_centerlines.png',facecolor='white');plt.close()
print('ok')
