import numpy as np,pandas as pd
from scipy.io import loadmat
def load(p):
  m=loadmat(p);return [m[f'W{i}'] for i in range(1,5)],[m[f'b{i}'].ravel() for i in range(1,5)]
def feat(x):return np.c_[2*x[:,0]-1,2*x[:,1]/x[:,2]-1,(x[:,2]-1)/.2]
def fwd(x,w,b):
  a=feat(x)
  for i in range(3):a=np.tanh(a@w[i]+b[i])
  return a@w[3]+b[3]
w,b=load('runs/C_s0/V5_PINN.mat')
h=.002;dx=np.array([h,0,0]);dy=np.array([0,h,0])
lc,lb,lm,lw=.01,.1,.005,.002
def resid(c):
  C,P,M,Q,N=[fwd(c+z,w,b) for z in (0*dx,dx,-dx,dy,-dy)]
  gx=(P-M)/(2*h);gy=(Q-N)/(2*h);lap=(P+M+Q+N-4*C)/h**2
  u,v=C[:,0],C[:,1]
  R=u[:,None]*gx[:,:2]+v[:,None]*gy[:,:2]+np.c_[gx[:,2],gy[:,2]]-.01*lap[:,:2]
  return (R**2).sum(1),(gx[:,0]+gy[:,1])**2
r=np.random.default_rng(0);n=400000
ar=r.uniform(.7,2.0,n);z=r.uniform(.005,.995,(n,2));z[:,1]*=ar
q=n//4;z[:q,0]=r.uniform(.005,.15,q);z[q:2*q,0]=r.uniform(.85,.995,q);z[:2*q,1]=r.uniform(.005,.25,2*q)*ar[:2*q]
c=np.c_[z,ar];mom,div=resid(c)
x,y,H=c[:,0],c[:,1],c[:,2]
rad=0.05
lidc=((np.hypot(x,H-y)<rad)|(np.hypot(1-x,H-y)<rad))
lidband=(H-y<rad)&~lidc
botc=(y<0.25*H)&((x<.25)|(x>.75))
rest=~(lidc|lidband|botc)
tot_m=lm*mom.sum();tot_c=lc*div.sum()
print('physics loss share by region (sampling distribution of training, H/W 0.7-2.0)')
for nm,m in [('lid corners r<0.05',lidc),('lid band (top 0.05, no corners)',lidband),('bottom corners',botc),('rest of interior',rest)]:
  print(f'{nm:34s} points {m.mean()*100:5.2f}% | momentum loss {lm*mom[m].sum()/tot_m*100:6.2f}% | continuity loss {lc*div[m].sum()/tot_c*100:6.2f}% | median mom resid {np.sqrt(np.median(mom[m])):.3f}')
print('momentum vs continuity total weighted:',tot_m/n,tot_c/n)
# concentration: share from points with top 1% residual
s=np.sort(lm*mom)[::-1];print('top 1% of points carry',round(s[:n//100].sum()/s.sum()*100,1),'% of momentum loss')
# smaller radii
for rr in [0.01,0.02,0.05,0.1]:
  m=((np.hypot(x,H-y)<rr)|(np.hypot(1-x,H-y)<rr));print(f'radius {rr}: {m.mean()*100:.3f}% of points, {lm*mom[m].sum()/tot_m*100:.1f}% of momentum loss')
# boundary loss near corners
t=r.uniform(.012,.988,n);side=r.integers(0,4,n);ar2=r.uniform(.7,2.0,n)
bd=np.c_[np.where(side==0,0,np.where(side==1,1,t)),np.where(side==2,0,np.where(side==3,ar2,t*ar2)),ar2];tgt=np.c_[side==3,np.zeros(n)]
e=((fwd(bd,w,b)[:,:2]-tgt)**2).sum(1)
nearc=(np.hypot(bd[:,0],bd[:,2]-bd[:,1])<rad)|(np.hypot(1-bd[:,0],bd[:,2]-bd[:,1])<rad)
print(f'wall loss: {nearc.mean()*100:.1f}% of wall points within 0.05 of lid corners carry {e[nearc].sum()/e.sum()*100:.1f}% of the wall loss')
# CFD's own momentum residual (80x80, central differences) at a training geometry
d=pd.read_csv('snapshots.csv');
for g in [1.0,1.3]:
  s_=d[np.isclose(d.H_W,g)].sort_values(['y','x']);U=s_.u.values.reshape(80,80);V=s_.v.values.reshape(80,80);Pp=s_.p_kinematic.values.reshape(80,80)
  ddx=1/80;ddy=g/80
  def D(F,ax,dd): return np.gradient(F,dd,axis=ax)
  ux,uy,vx,vy,px,py=D(U,1,ddx),D(U,0,ddy),D(V,1,ddx),D(V,0,ddy),D(Pp,1,ddx),D(Pp,0,ddy)
  lap=lambda F:D(D(F,1,ddx),1,ddx)+D(D(F,0,ddy),0,ddy)
  Rx=U*ux+V*uy+px-.01*lap(U);Ry=U*vx+V*vy+py-.01*lap(V);RR=(Rx**2+Ry**2)[2:-2,2:-2]
  X,Y=np.meshgrid((np.arange(80)+.5)/80,(np.arange(80)+.5)/80*g);X=X[2:-2,2:-2];Y=Y[2:-2,2:-2]
  mc=(np.hypot(X,g-Y)<rad)|(np.hypot(1-X,g-Y)<rad)
  print(f'CFD itself H/W {g}: lid-corner zone = {mc.mean()*100:.2f}% of cells but {RR[mc].sum()/RR.sum()*100:.1f}% of its momentum residual; median residual corners {np.sqrt(np.median(RR[mc])):.2f} vs elsewhere {np.sqrt(np.median(RR[~mc])):.3f}')
# PINN data fit near lid corners vs elsewhere at a training geometry
for g in [1.0,1.3]:
  s_=d[np.isclose(d.H_W,g)];T=s_[['x','y','H_W']].values;err=((fwd(T,w,b)[:,:2]-s_[['u','v']].values)**2).sum(1)
  mc=(np.hypot(T[:,0],g-T[:,1])<rad)|(np.hypot(1-T[:,0],g-T[:,1])<rad)
  wm,bm=load('runs/C_s0/V5_MLP.mat');em=((fwd(T,wm,bm)[:,:2]-s_[['u','v']].values)**2).sum(1)
  print(f'train H/W {g}: data MSE PINN {err.mean():.2e} (corner zone {err[mc].sum()/err.sum()*100:.0f}% of it) | MLP {em.mean():.2e} (corner zone {em[mc].sum()/em.sum()*100:.0f}%) | outside corners PINN {err[~mc].mean():.2e} MLP {em[~mc].mean():.2e}')
