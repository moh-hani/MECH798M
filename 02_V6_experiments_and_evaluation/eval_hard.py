import numpy as np,pandas as pd
exec(open('viz_common.py').read())
exec(open('eval_corner.py').read().split("if __name__")[0].split("exec(open('viz_common.py').read())")[1])
def Sh(P):eta=P[:,1]/P[:,2];return np.c_[4*P[:,0]*(1-P[:,0]),4*eta*(1-eta),np.ones(len(P))]
def mk(path,hard):
  wb=load(path);return (lambda P:fwd(P,wb)*Sh(P)) if hard else (lambda P:fwd(P,wb))
M=[('MLP',mk('runs/C_s0/V5_MLP.mat',0)),('MLP hard',mk('runs/N_MLP_s0/V5_MLP.mat',1)),('PINN A',mk('runs/C_s0/V5_PINN.mat',0)),('PINN A hard',mk('runs/N_PINN_s0/V5_PINN.mat',1))]
h=.002;s=np.linspace(0.002,0.998,400)
rows=[]
for g in [0.9,1.35,1.5,1.6,1.8]:
  q=ref(g);P=q[['x','y','H_W']].values;Y=q[['u','v']].values
  lidc=(np.hypot(P[:,0],g-P[:,1])<.05)|(np.hypot(1-P[:,0],g-P[:,1])<.05)
  for nm,f in M:
    r=evaluate(f,g);pr=f(P)[:,:2];e=((pr-Y)**2).sum(1)
    D=(f(P+[h,0,0])[:,0]-f(P-[h,0,0])[:,0]+f(P+[0,h,0])[:,1]-f(P-[0,h,0])[:,1])/(2*h)
    # net vertical flux across 200 horizontal lines, % of CFD vortex flux (psi_min ~0.104)
    xs=(np.arange(400)+.5)/400;Q=[np.mean(f(np.c_[xs,np.full(400,yy*g),np.full(400,g)])[:,1]) for yy in np.linspace(.01,.99,99)]
    # wall errors: through-wall (normal) and along-wall (tangential)
    walls={'side':(np.r_[0*s,1+0*s],np.r_[s,s]*g,0,1),'floor':(s,0*s,1,0),'lid':(s,g+0*s,1,0)}
    nrm=[];tan=[]
    for wn,(xw,yw,ni,ti) in walls.items():
      o=f(np.c_[xw,yw,np.full(len(xw),g)]);tgt=np.zeros(len(xw)) if wn!='lid' else np.ones(len(xw))
      inner=(xw>0.05)&(xw<0.95) if wn=='lid' else np.ones(len(xw),bool)
      nrm.append(o[:,ni]);tan.append((o[:,ti]-tgt)[inner])
    rows.append(dict(H_W=g,model=nm,rmse=r['rmse'],rmse_nolid=np.sqrt(e[~lidc].mean()),lidzone=np.sqrt(e[lidc].mean()),corner=r['corner'],slow=r['slow_rmse'],topo=r['topo'],div=np.sqrt((D**2).mean()),netflux=np.sqrt(np.mean(np.square(Q)))/0.104*100,wall_normal=np.sqrt(np.mean(np.square(np.concatenate(nrm)))),wall_tangent=np.sqrt(np.mean(np.square(np.concatenate(tan))))))
R=pd.DataFrame(rows);pd.set_option('display.width',250)
print(R.round(4).to_string(index=False));R.to_csv('runs/summary_hard_s0.csv',index=False)
