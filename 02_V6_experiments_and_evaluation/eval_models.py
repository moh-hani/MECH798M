import numpy as np,pandas as pd,sys
exec(open('eval_hard.py').read().split("M=[")[0])
from friend_vortex_tools import grid_centers,region,lower_region,corner_masks
from scipy.io import loadmat
def mkgen(path,hard=True,fourier=0):
  m=loadmat(path);n=sum(1 for k in m if k.startswith('W'));W=[m[f'W{i}'] for i in range(1,n+1)];B=[m[f'b{i}'].ravel() for i in range(1,n+1)]
  F=np.pi*2.0**np.arange(fourier)
  def f(P):
    a=np.c_[2*P[:,0]-1,2*P[:,1]/P[:,2]-1,(P[:,2]-1)/.2]
    if fourier: fx=P[:,0:1]*F;fy=(P[:,1]/P[:,2])[:,None]*F;a=np.c_[a,np.sin(fx),np.cos(fx),np.sin(fy),np.cos(fy)]
    for i in range(n-1):a=np.tanh(a@W[i]+B[i])
    o=a@W[-1]+B[-1]
    return o*Sh(P) if hard else o
  return f
def run(cfg,geos=(0.9,1.1,1.35,1.5,1.6,1.8),tag='eval'):
  h=.002;rows=[];matches=[];REFC={}
  for g in geos:
    q=ref(g);x=np.sort(q.x.unique());y=np.sort(q.y.unique());REFC[g]=grid_centers(x,y,q[['u','v']].values.reshape(80,80,2))
  for nm,f in cfg:
    for g in geos:
      q=ref(g);P=q[['x','y','H_W']].values;Y=q[['u','v']].values;x=np.sort(q.x.unique());y=np.sort(q.y.unique())
      pr=f(P)[:,:2];e=((pr-Y)**2).sum(1)
      lidc=(np.hypot(P[:,0],g-P[:,1])<.05)|(np.hypot(1-P[:,0],g-P[:,1])<.05);wall=np.minimum.reduce([P[:,0],1-P[:,0],P[:,1]/g,1-P[:,1]/g])<0.03
      lowr=lower_region(P);lc,rc=corner_masks(P);sp=np.hypot(Y[:,0],Y[:,1]);slow=sp<0.01
      D=(f(P+[h,0,0])[:,0]-f(P-[h,0,0])[:,0]+f(P+[0,h,0])[:,1]-f(P-[0,h,0])[:,1])/(2*h)
      xs=(np.arange(400)+.5)/400;Q=[np.mean(f(np.c_[xs,np.full(400,yy*g),np.full(400,g)])[:,1]) for yy in np.linspace(.01,.99,99)]
      r=evaluate(f,g)
      found=grid_centers(x,y,pr.reshape(80,80,2));unused=set(range(len(found)));strict=0;loose=0
      for hh in REFC[g]:
        area=region(hh['x'],hh['y'],g);opts=[i for i in unused if found[i]['rotation']==hh['rotation'] and region(found[i]['x'],found[i]['y'],g)==area]
        dist=lambda i:np.hypot(found[i]['x']-hh['x'],found[i]['y']-hh['y'])
        i=min(opts,key=dist) if opts else None
        if i is not None: unused.remove(i);loose+=1;strict+=dist(i)<0.1
      rows.append(dict(model=nm,H_W=g,rmse=np.sqrt(e.mean()),nolid=np.sqrt(e[~lidc].mean()),lower=np.sqrt(e[lowr].mean()),corners=np.sqrt(e[lc|rc].mean()),slow=np.sqrt(e[slow].mean()),
        div_int=np.sqrt((D[~wall]**2).mean()),netflux=np.sqrt(np.mean(np.square(Q)))/0.104*100,topo=r['topo'],vort_ref=len(REFC[g]),matched=loose,strict=strict,extra=len(unused)))
  R=pd.DataFrame(rows);R.to_csv(f'runs/{tag}.csv',index=False);return R
if __name__=='__main__':
  cfg=[('MLP hard',mkgen('runs/N_MLP_s0/V5_MLP.mat')),('MLP hard+Fourier',mkgen('runs/F_MLP_s0/V5_MLP.mat',fourier=5)),('MLP hard+lower',mkgen('runs/LS_MLP_s0/V5_MLP.mat')),
       ('PINN hard',mkgen('runs/N_PINN_s0/V5_PINN.mat')),('PINN hard+Fourier',mkgen('runs/F_PINN_s0/V5_PINN.mat',fourier=5)),('PINN hard+lower',mkgen('runs/LS_PINN_s0/V5_PINN.mat'))]
  R=run(cfg,tag='friend_ideas_s0');pd.set_option('display.width',250)
  print(R.round(4).to_string(index=False))
