import numpy as np,pandas as pd
from scipy.interpolate import RectBivariateSpline
class Blend:
  """CFD 'known model': cubic splines of u,v,p per training geometry in (x/W, y/H),
  linear interpolation in H/W between the two nearest training geometries,
  linear extrapolation outside [min, max] using the two end geometries."""
  def __init__(self,train_df,walls=False):
    self.ars=np.array(sorted(train_df.H_W.unique()));self.S=[]
    for ar in self.ars:
      g=train_df[np.isclose(train_df.H_W,ar)]
      xs=np.sort(g.x.unique());ys=np.sort(g.y.unique())/ar
      sp=[]
      for col in ['u','v','p_kinematic']:
        Z=g.pivot(index='x',columns='y',values=col).values  # shape (nx,ny)
        X_,Y_=xs,ys
        if walls:  # add the known wall values (boundary conditions) so the spline interpolates to the walls
          X_=np.r_[0,xs,1];Y_=np.r_[0,ys,1];Zw=np.zeros((len(X_),len(Y_)));Zw[1:-1,1:-1]=Z
          if col=='p_kinematic':  # zero normal gradient: copy nearest cell
            Zw[0,1:-1]=Z[0];Zw[-1,1:-1]=Z[-1];Zw[1:-1,0]=Z[:,0];Zw[1:-1,-1]=Z[:,-1]
            Zw[0,0]=Z[0,0];Zw[0,-1]=Z[0,-1];Zw[-1,0]=Z[-1,0];Zw[-1,-1]=Z[-1,-1]
          elif col=='u':
            Zw[1:-1,-1]=1.0;Zw[0,-1]=Zw[-1,-1]=0.5  # lid u=1; lid corners 0.5
          Z=Zw
        sp.append(RectBivariateSpline(X_,Y_,Z,bbox=[0,1,0,1],kx=3,ky=3,s=0))
      self.S.append(sp)
  def _ev(self,i,xn,yn): return np.stack([s.ev(xn,yn) for s in self.S[i]],1)
  def __call__(self,P):
    P=np.asarray(P,float);xn=np.clip(P[:,0],0,1);g=P[:,2];yn=np.clip(P[:,1]/g,0,1)
    k=np.clip(np.searchsorted(self.ars,g)-1,0,len(self.ars)-2)
    t=(g-self.ars[k])/(self.ars[k+1]-self.ars[k])
    out=np.zeros((len(P),3))
    for kk in np.unique(k):
      m=k==kk;out[m]=(1-t[m,None])*self._ev(kk,xn[m],yn[m])+t[m,None]*self._ev(kk+1,xn[m],yn[m])
    return out
if __name__=='__main__':
  import time
  d=pd.read_csv('snapshots.csv');d=d[np.isclose(d.time_s,100)]
  tr=d[d.split=='train'];B=Blend(tr)
  for g in [0.8,0.9,1.1,1.35,1.5,1.6,1.8]:
    q=d[np.isclose(d.H_W,g)];P=q[['x','y','H_W']].values;t0=time.perf_counter();b=B(P);dt=time.perf_counter()-t0
    e=((b[:,:2]-q[['u','v']].values)**2).sum(1);print(g,'blend RMSE %.5f'%np.sqrt(e.mean()),'eval %.1f ms for %d pts'%(dt*1e3,len(P)))
  # smoothness check: laplacian via h=0.002 stencil at random interior points vs CFD-like magnitudes
  r=np.random.default_rng(0);P=np.c_[r.uniform(.05,.95,5),r.uniform(.05,.95,5)*1.0,np.full(5,1.0)];h=.002
  L=(B(P+[h,0,0])+B(P-[h,0,0])+B(P+[0,h,0])+B(P-[0,h,0])-4*B(P))/h**2;print('laplacian u sample',L[:,0].round(2))
