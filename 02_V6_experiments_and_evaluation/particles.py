"""Particle transport test (same algorithm as the HTML lab): evenly seeded particles advected through each
steady velocity field (bilinear on the 80x80 cell centres, midpoint steps dt = 0.05 s) for 100 s.
Unevenness = coefficient of variation of particle counts over a 10 x round(10 H/W) grid; emptied = share of
grid cells holding < 25 % of the mean count. OpenFOAM is the control."""
import numpy as np,pandas as pd
from final_compare import MODELS
from viz_common import d
N=2000;DT=.05;TEND=100.;NG=80
def seed(g):
  nx=max(4,round(np.sqrt(N/g)));ne=max(4,round(N/nx));r=12345;x=[];e=[]
  for j in range(ne):
    for i in range(nx):
      r=(r*1103515245+12345)%2147483648;a=r/2147483648;r=(r*1103515245+12345)%2147483648;b=r/2147483648
      x.append(min(max((i+a)/nx,.003),.997));e.append(min(max((j+b)/ne,.003),.997))
  return np.array(x),np.array(e)
def sampler(F):  # F: (80,80,2) rows = y
  def s(x,e):
    xx=np.clip(x*NG-.5,0,NG-1);yy=np.clip(e*NG-.5,0,NG-1);i=np.minimum(xx.astype(int),NG-2);j=np.minimum(yy.astype(int),NG-2);a=(xx-i)[:,None];b=(yy-j)[:,None]
    return (1-b)*((1-a)*F[j,i]+a*F[j,i+1])+b*((1-a)*F[j+1,i]+a*F[j+1,i+1])
  return s
def run(F,g,snap=(0,25,50,100)):
  s=sampler(F);x,e=seed(g);out={};hist=[];t=0.;k=0
  while True:
    if k%20==0: hist.append((round(t,2),*measure(x,e,g)))
    if any(abs(t-q)<1e-6 for q in snap): out[round(t)]=(x.copy(),e.copy())
    if t>=TEND-1e-9: break
    q=s(x,e);mx=np.clip(x+.5*DT*q[:,0],.0005,.9995);me=np.clip(e+.5*DT*q[:,1]/g,.0005,.9995);q2=s(mx,me)
    x=np.clip(x+DT*q2[:,0],.0005,.9995);e=np.clip(e+DT*q2[:,1]/g,.0005,.9995);t+=DT;k+=1
  return out,hist
def measure(x,e,g):
  bx=10;be=max(4,round(10*g));c=np.zeros((be,bx));np.add.at(c,(np.minimum(be-1,(e*be).astype(int)),np.minimum(bx-1,(x*bx).astype(int))),1)
  m=len(x)/c.size;return np.sqrt(((c-m)**2).mean())/m,(c<.25*m).mean()
def field(f,g):
  xs=(np.arange(NG)+.5)/NG;X,E=np.meshgrid(xs,xs);P=np.c_[X.ravel(),E.ravel()*g,np.full(X.size,g)];return f(P)[:,:2].reshape(NG,NG,2)
if __name__=='__main__':
  rows=[];H=[];snaps={}
  for g in [1.5,1.6,1.8]:
    q=d[np.isclose(d.H_W,g)].sort_values(['y','x']);Fc=q[['u','v']].values.reshape(NG,NG,2)
    o,h=run(Fc,g);snaps[('OpenFOAM',g,0)]=(Fc,o);rows.append(dict(model='OpenFOAM',H_W=g,seed=-1,unev=h[-1][1],empty=h[-1][2]));H+= [dict(model='OpenFOAM',H_W=g,seed=-1,t=a,unev=b,empty=c) for a,b,c in h]
    for name,mk in MODELS.items():
      for s in range(3):
        F=field(mk(s),g);o,h=run(F,g)
        if s==0: snaps[(name,g,s)]=(F,o)
        rows.append(dict(model=name,H_W=g,seed=s,unev=h[-1][1],empty=h[-1][2]));H+=[dict(model=name,H_W=g,seed=s,t=a,unev=b,empty=c) for a,b,c in h]
      print(g,name,'done',flush=True)
  R=pd.DataFrame(rows);R.to_csv('runs/particles.csv',index=False);pd.DataFrame(H).to_csv('runs/particles_history.csv',index=False)
  import pickle;pickle.dump(snaps,open('runs/particle_snaps.pkl','wb'))
  pd.set_option('display.width',200)
  print(R.groupby(['model','H_W'],sort=False).agg(unev=('unev','mean'),unev_min=('unev','min'),unev_max=('unev','max'),empty=('empty','mean')).round(3).to_string())
