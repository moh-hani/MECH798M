"""Compare OpenFOAM vs MLP, PINN A, PINN A + hard walls, Hybrid and the friend's V6 stream-function PINN
on all 16 geometries (3 seeds each). Metrics as in our V6 steps + the friend's vortex-centre matching."""
import sys,glob,numpy as np,pandas as pd
exec(open('eval_hard.py').read().split("M=[")[0])          # load, fwd, model(), evaluate(), Sh, mk
from friend_vortex_tools import grid_centers,region,lower_region,corner_masks
from streamnet_np import StreamNetNP
friend_root=sys.argv[1] if len(sys.argv)>1 else None
cfg={'MLP':lambda s:mk(f'runs/C_s{s}/V5_MLP.mat',0),'PINN A':lambda s:mk(f'runs/C_s{s}/V5_PINN.mat',0),
     'PINN A + hard walls':lambda s:mk(f'runs/N_PINN_s{s}/V5_PINN.mat',1),'Hybrid':lambda s:model('Hybrid',s)}
seeds={k:[0,1,2] for k in cfg}
if friend_root:
  fs=sorted(glob.glob(f'{friend_root}/seed*/V6_PINN_weights.npz'))+sorted(glob.glob(f'{friend_root}/V6_PINN_weights.npz'))
  nets=[StreamNetNP(f) for f in fs];cfg['Friend V6']=lambda s:nets[s];seeds['Friend V6']=list(range(len(nets)))
  print('friend models:',fs,[n.meta['step'] for n in nets])
h=.002;GEOS=[0.9,1.1,1.35,1.5,1.6,1.8]
rows=[];matches=[]
REFC={}
for g in GEOS:
  q=ref(g);x=np.sort(q.x.unique());y=np.sort(q.y.unique());REFC[g]=grid_centers(x,y,q[['u','v']].values.reshape(80,80,2))
for nm,mkf in cfg.items():
  for s in seeds[nm]:
    f=mkf(s)
    for g in GEOS:
      q=ref(g);P=q[['x','y','H_W']].values;Y=q[['u','v']].values;x=np.sort(q.x.unique());y=np.sort(q.y.unique())
      pr=f(P)[:,:2];e=((pr-Y)**2).sum(1)
      lidc=(np.hypot(P[:,0],g-P[:,1])<.05)|(np.hypot(1-P[:,0],g-P[:,1])<.05);wall=np.minimum.reduce([P[:,0],1-P[:,0],P[:,1]/g,1-P[:,1]/g])<0.03
      lowr=lower_region(P);lc,rc=corner_masks(P);sp=np.hypot(Y[:,0],Y[:,1]);slow=sp<0.01
      D=(f(P+[h,0,0])[:,0]-f(P-[h,0,0])[:,0]+f(P+[0,h,0])[:,1]-f(P-[0,h,0])[:,1])/(2*h)
      xs=(np.arange(400)+.5)/400;Q=[np.mean(f(np.c_[xs,np.full(400,yy*g),np.full(400,g)])[:,1]) for yy in np.linspace(.01,.99,99)]
      r=evaluate(f,g)
      rows.append(dict(model=nm,seed=s,H_W=g,rmse=np.sqrt(e.mean()),rmse_nolid=np.sqrt(e[~lidc].mean()),lower=np.sqrt(e[lowr].mean()),corner_L=np.sqrt(e[lc].mean()),corner_R=np.sqrt(e[rc].mean()),slow=np.sqrt(e[slow].mean()),
                       div_int=np.sqrt((D[~wall]**2).mean()),netflux=np.sqrt(np.mean(np.square(Q)))/0.104*100,topo=r['topo']))
      found=grid_centers(x,y,pr.reshape(80,80,2));unused=set(range(len(found)))
      for hh in REFC[g]:
        area=region(hh['x'],hh['y'],g)
        opts=[i for i in unused if found[i]['rotation']==hh['rotation'] and region(found[i]['x'],found[i]['y'],g)==area]
        dist=lambda i:np.hypot(found[i]['x']-hh['x'],found[i]['y']-hh['y'])
        i=min(opts,key=dist) if opts else None
        if i is not None: unused.remove(i)
        matches.append(dict(model=nm,seed=s,H_W=g,region=area,status='matched' if i is not None else 'missing',err=dist(i) if i is not None else np.nan))
      for i in unused: matches.append(dict(model=nm,seed=s,H_W=g,region=region(found[i]['x'],found[i]['y'],g),status='extra',err=np.nan))
R=pd.DataFrame(rows);Mt=pd.DataFrame(matches);R.to_csv('runs/compare_all.csv',index=False);Mt.to_csv('runs/compare_vortex_matches.csv',index=False)
pd.set_option('display.width',260)
A=R.groupby(['H_W','model'],sort=False).agg(rmse=('rmse','mean'),sd=('rmse','std'),nolid=('rmse_nolid','mean'),lower=('lower','mean'),cL=('corner_L','mean'),cR=('corner_R','mean'),slow=('slow','mean'),div_int=('div_int','mean'),netflux=('netflux','mean'),topo=('topo','mean'))
print(A.round(4).to_string())
C=Mt.groupby(['H_W','model','status'],sort=False).size().unstack(fill_value=0)
n=Mt.groupby(['H_W','model'],sort=False).seed.nunique();C=C.div(n,axis=0).round(1)
C['centre_err_m']=Mt[Mt.status=='matched'].groupby(['H_W','model'],sort=False).err.mean().round(3)
print('\nvortex centres per model (mean per seed):');print(C.to_string())
print('\nreference centres:',{g:len(v) for g,v in REFC.items()})
