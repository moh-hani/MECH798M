import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import numpy as np,pandas as pd,json,time,argparse
from pathlib import Path
from scipy.io import savemat
p=argparse.ArgumentParser();p.add_argument('csv');p.add_argument('output');p.add_argument('--steps',type=int,default=6000);p.add_argument('--seed',type=int,default=0);p.add_argument('--phys_lo',type=float,default=None);p.add_argument('--phys_hi',type=float,default=None);p.add_argument('--exclude',type=float,default=0.0);p.add_argument('--plateau',action='store_true');p.add_argument('--lr0',type=float,default=1e-3);p.add_argument('--lr_min',type=float,default=2e-5);p.add_argument('--reduce_patience',type=int,default=1500);p.add_argument('--stop_patience',type=int,default=4000);p.add_argument('--models',default='MLP,PINN');p.add_argument('--corner_excl',type=float,default=0.0);p.add_argument('--corner_soft',type=float,default=0.0);p.add_argument('--phys_scale',type=float,default=1.0);p.add_argument('--hard_normal',action='store_true');p.add_argument('--fourier',type=int,default=0);p.add_argument('--width',type=int,default=64);p.add_argument('--depth',type=int,default=3);p.add_argument('--lower_share',type=float,default=0.0);p.add_argument('--w_rel',type=float,default=0.0);a=p.parse_args()
out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
d=pd.read_csv(a.csv);d=d[np.isclose(d.time_s,100)].copy()
assert not d.duplicated(['H_W','x','y']).any()
d.loc[d.H_W==1.5,'split']='regression'
train=d[d.split=='train'].copy();val=d[d.split=='validation'];test=d[d.split.isin(['regression','test'])]
assert len(train) and len(val) and len(test)
# Vorticity labels: centered finite differences on training grids, excluding edges.
vs=[]
for ar,g in train.groupby('H_W'):
 x=np.sort(g.x.unique());y=np.sort(g.y.unique());U=g.pivot(index='y',columns='x',values='u').values;V=g.pivot(index='y',columns='x',values='v').values
 omega=(V[1:-1,2:]-V[1:-1,:-2])/(2*(x[1]-x[0]))-(U[2:,1:-1]-U[:-2,1:-1])/(2*(y[1]-y[0]))
 xx,yy=np.meshgrid(x[1:-1],y[1:-1]);vs.append(np.c_[xx.ravel(),yy.ravel(),np.full(xx.size,ar),omega.ravel()])
vort=np.vstack(vs);X=train[['x','y','H_W']].values;Y=train[['u','v']].values;VX=val[['x','y','H_W']].values;VY=val[['u','v']].values;ars=train.H_W.unique()
LOW=(X[:,0]>.08)&(X[:,0]<.92)&(X[:,1]/X[:,2]>.035)&(X[:,1]/X[:,2]<.52)
_bot=X[:,1]<.25*X[:,2];LC=_bot&(X[:,0]<.25);RC=_bot&(X[:,0]>.75)
if a.lower_share>0:
 _wt=np.where(LOW|LC|RC,1.0,0.0);_wt=_wt/_wt.sum()*a.lower_share;PROB=(1-a.lower_share)/len(X)+_wt;PROB/=PROB.sum()
else: PROB=None
RELW=1/((Y**2).sum(1)+.05**2)
def samp_ar(r,n):
 out=np.empty(0)
 while out.size<n:
  c=r.uniform(a.phys_lo,a.phys_hi,2*n)
  if a.exclude>0: c=c[np.min(np.abs(c[:,None]-np.array([1.5,1.6,1.8])[None]),1)>a.exclude]
  out=np.r_[out,c]
 return out[:n]
def S(x):
 # hard no-penetration: u = 4x(1-x) N_u (x=x/W, W=1), v = 4 eta(1-eta) N_v (eta=y/H); p unchanged
 if not a.hard_normal: return np.ones((len(x),3))
 eta=x[:,1]/x[:,2];return np.c_[4*x[:,0]*(1-x[:,0]),4*eta*(1-eta),np.ones(len(x))]
FREQ=np.pi*2.0**np.arange(a.fourier)  # friend's Fourier features: pi*[1,2,4,8,16] for 5 octaves
def feat(x):
 base=np.c_[2*x[:,0]-1,2*x[:,1]/x[:,2]-1,(x[:,2]-1)/.2]
 if a.fourier==0: return base
 fx=x[:,0:1]*FREQ;fy=(x[:,1]/x[:,2])[:,None]*FREQ
 return np.c_[base,np.sin(fx),np.cos(fx),np.sin(fy),np.cos(fy)]
def forward(x,w,b):
 a=[feat(x)]
 for i in range(len(w)-1):a.append(np.tanh(a[-1]@w[i]+b[i]))
 a.append(a[-1]@w[-1]+b[-1]);return a
def back(a,e,w):
 gw=[];gb=[]
 for i in reversed(range(len(w))):
  gw.append(a[i].T@e);gb.append(e.sum(0))
  if i:e=(e@w[i].T)*(1-a[i]**2)
 return gw[::-1]+gb[::-1]
def train_model(physics):
 rng=np.random.default_rng(a.seed);dims=[3+4*a.fourier]+[a.width]*a.depth+[3];w=[rng.normal(0,np.sqrt(2/(i+j)),(i,j)) for i,j in zip(dims[:-1],dims[1:])];b=[np.zeros(n) for n in dims[1:]];params=w+b;m=[np.zeros_like(p) for p in params];v=[np.zeros_like(p) for p in params]
 h=.002;dx=np.array([h,0,0]);dy=np.array([0,h,0]);n=128;best=np.inf;hist=[];start=time.perf_counter()
 # Fixed prospective weights, do not tune using regression/test cases.
 lc,lb,lm,lw=.01,.1,.005,.002
 lc,lb,lm=lc*a.phys_scale,lb*a.phys_scale,lm*a.phys_scale
 lr_now=a.lr0;plat_best=np.inf;last_imp=0;last_red=0;stopped=a.steps
 for k in range(1,a.steps+1):
  ids=rng.choice(len(X),256,replace=False,p=PROB);xx=X[ids];yy=Y[ids];r=np.random.default_rng(a.seed*100000+k)
  if a.phys_lo is None: ar=r.choice(ars,n)
  else: ar=samp_ar(r,n)
  z=r.uniform(.005,.995,(n,2));z[:,1]*=ar
  # half collocation samples concentrate near bottom and sides.
  z[:n//4,0]=r.uniform(.005,.15,n//4);z[n//4:n//2,0]=r.uniform(.85,.995,n//4);z[:n//2,1]=r.uniform(.005,.25,n//2)*ar[:n//2]
  if a.corner_excl>0:
   for _ in range(50):
    bad=(np.hypot(z[:,0],ar-z[:,1])<a.corner_excl)|(np.hypot(1-z[:,0],ar-z[:,1])<a.corner_excl)
    if not bad.any():break
    z[bad,0]=r.uniform(.005,.995,bad.sum());z[bad,1]=r.uniform(.005,.995,bad.sum())*ar[bad]
  c=np.c_[z,ar];ar2=r.choice(ars,n) if a.phys_lo is None else samp_ar(r,n);t=r.uniform(.012,.988,n);side=r.integers(0,4,n);bd=np.c_[np.where(side==0,0,np.where(side==1,1,t)),np.where(side==2,0,np.where(side==3,ar2,t*ar2)),ar2];target=np.c_[side==3,np.zeros(n)]
  if a.corner_excl>0:
   for _ in range(50):
    bad=(np.hypot(bd[:,0],bd[:,2]-bd[:,1])<a.corner_excl)|(np.hypot(1-bd[:,0],bd[:,2]-bd[:,1])<a.corner_excl)
    if not bad.any():break
    t[bad]=r.uniform(.012,.988,bad.sum());bd=np.c_[np.where(side==0,0,np.where(side==1,1,t)),np.where(side==2,0,np.where(side==3,ar2,t*ar2)),ar2]
  vt=vort[r.choice(len(vort),n,replace=False)];zv=vt[:,:3]
  stencil=[c,c+dx,c-dx,c+dy,c-dy,zv+dx,zv-dx,zv+dy,zv-dy]
  pts=np.vstack([xx,bd]+stencil) if physics else xx;a0=forward(pts,w,b);SP=S(pts);o=a0[-1]*SP;g=np.zeros_like(o);g[:256,:2]=2*(o[:256,:2]-yy)/yy.size
  if a.w_rel>0:
   lmask=LOW[ids];nl=max(lmask.sum(),1);g[:256,:2]+=a.w_rel*2*(o[:256,:2]-yy)*(RELW[ids]*lmask)[:,None]/nl
  if physics:
   if a.corner_soft>0:
    dcb=np.minimum(np.hypot(bd[:,0],bd[:,2]-bd[:,1]),np.hypot(1-bd[:,0],bd[:,2]-bd[:,1]));bw=np.minimum(1,dcb/a.corner_soft)**2
    dcc=np.minimum(np.hypot(c[:,0],c[:,2]-c[:,1]),np.hypot(1-c[:,0],c[:,2]-c[:,1]));cw=np.minimum(1,dcc/a.corner_soft)**2
   else: bw=np.ones(n);cw=np.ones(n)
   g[256:256+n,:2]=lb*2*(o[256:256+n,:2]-target)/target.size*bw[:,None]
   C,P,M,Q,N,A,B,D,E=np.split(o[256+n:],9);gx=(P-M)/(2*h);gy=(Q-N)/(2*h);lap=(P+M+Q+N-4*C)/h**2
   u=C[:,0];vv=C[:,1];R=u[:,None]*gx[:,:2]+vv[:,None]*gy[:,:2]+np.c_[gx[:,2],gy[:,2]]-.01*lap[:,:2]
   div=gx[:,0]+gy[:,1];dr=2*lm*R/R.size*cw[:,None];dd=2*lc*div/n
   gc=np.zeros_like(C);gc[:,0]=(dr*gx[:,:2]).sum(1);gc[:,1]=(dr*gy[:,:2]).sum(1);gc[:,:2]+=dr*.04/h**2
   # Pressure gauge: fix mean pressure on sampled interior (only derivative is physical).
   gc[:,2]+=.0001*2*C[:,2].mean()/n
   gxg=np.zeros_like(C);gyg=np.zeros_like(C);gxg[:,:2]=dr*u[:,None];gyg[:,:2]=dr*vv[:,None];gxg[:,2]=dr[:,0];gyg[:,2]=dr[:,1];gxg[:,0]+=dd;gyg[:,1]+=dd
   lg=np.zeros_like(C);lg[:,:2]=-.01*dr/h**2
   om=(A[:,1]-B[:,1]-D[:,0]+E[:,0])/(2*h);og=2*lw*(om-vt[:,3])/n/(2*h)
   ga=np.zeros_like(C);gd=np.zeros_like(C);ga[:,1]=og;gd[:,0]=-og
   g[256+n:]=np.vstack([gc,gxg/(2*h)+lg,-gxg/(2*h)+lg,gyg/(2*h)+lg,-gyg/(2*h)+lg,ga,-ga,gd,-gd])
  grad=back(a0,g*SP,w);lr=lr_now if a.plateau else .0002+.0008*(1+np.cos(np.pi*k/a.steps))/2
  for j,(p,gg) in enumerate(zip(params,grad)):
   m[j]=.9*m[j]+.1*gg;v[j]=.999*v[j]+.001*gg**2;p-=lr*(m[j]/(1-.9**k))/(np.sqrt(v[j]/(1-.999**k))+1e-8)
  if k%100==0 or k==a.steps:
   score=np.mean(((forward(VX,w,b)[-1]*S(VX))[:,:2]-VY)**2);hist.append([k,float(score)])
   if score<best:best=score;bp=[p.copy() for p in params];step=k
   if a.plateau:
    if score<plat_best*(1-1e-3):plat_best=score;last_imp=k
    if k-last_imp>=a.reduce_patience and k-last_red>=a.reduce_patience:lr_now*=.5;last_red=k;hist[-1].append(lr_now)
    if lr_now<a.lr_min or k-step>=a.stop_patience:stopped=k;break
 name='V5_PINN' if physics else 'V5_MLP';w,b=bp[:len(bp)//2],bp[len(bp)//2:];elapsed=time.perf_counter()-start
 savemat(out/(name+'.mat'),{**{f'W{i+1}':p for i,p in enumerate(w)},**{f'b{i+1}':p for i,p in enumerate(b)}})
 pd.DataFrame([h[:2]+[h[2] if len(h)>2 else np.nan] for h in hist],columns=['step','validation_mse','lr_halved_to']).to_csv(out/(name+'_history.csv'),index=False)
 print(name,elapsed,'best',step,'stopped',stopped,best,flush=True);open(out/(name+'_stop.txt'),'w').write(f'best_step={step} stopped_at={stopped} best_val_mse={best} train_s={elapsed}\n');return w,b,elapsed,step
models={n:train_model(p) for n,p in [('MLP',False),('PINN',True)] if n in a.models.split(',')}
results=[];metrics=[]
for ar,g in test.groupby('H_W'):
 T=g[['x','y','H_W']].values;ref=g[['u','v']].values;g=g.copy()
 for name,(w,b,elapsed,step) in models.items():
  pred=forward(T,w,b)[-1]*S(T)
  times=[]
  for _ in range(21):
   start=time.perf_counter();forward(T,w,b);times.append(time.perf_counter()-start)
  h=.002;dx=np.array([h,0,0]);dy=np.array([0,h,0])
  P,M,Q,N=[forward(T+z,w,b)[-1]*S(T+z) for z in (dx,-dx,dy,-dy)]
  gx=(P-M)/(2*h);gy=(Q-N)/(2*h)
  div=gx[:,0]+gy[:,1]
  err=pred[:,:2]-ref;g[name+'_u']=pred[:,0];g[name+'_v']=pred[:,1]
  # Corner region: lower 25% and outer quarters in width.
  corner=(T[:,1]<.25*ar)&((T[:,0]<.25)|(T[:,0]>.75))
  metrics.append(dict(H_W=ar,split=g.split.iloc[0],model=name,vector_rmse=float(np.sqrt(np.mean(np.sum(err**2,1)))),corner_rmse=float(np.sqrt(np.mean(np.sum(err[corner]**2,1)))),relative_l2=float(100*np.linalg.norm(err)/np.linalg.norm(ref)),training_s=elapsed,checkpoint=step,seed=a.seed,inference_ms=1000*np.median(times[1:]),div_rms=float(np.sqrt(np.mean(div**2))),rmse_u=float(np.sqrt(np.mean(err[:,0]**2))),rmse_v=float(np.sqrt(np.mean(err[:,1]**2))),r2_u=float(1-np.sum(err[:,0]**2)/np.sum((ref[:,0]-ref[:,0].mean())**2)),r2_v=float(1-np.sum(err[:,1]**2)/np.sum((ref[:,1]-ref[:,1].mean())**2))))
 results.append(g)
pd.concat(results).to_csv(out/'predictions.csv',index=False);pd.DataFrame(metrics).to_csv(out/'metrics.csv',index=False)
print(pd.DataFrame(metrics).to_string(index=False))
