import numpy as np,pandas as pd,sys
exec(open('viz_common.py').read())
def psi(U,g): dy=g/80;return np.cumsum(U,0)*dy-0.5*U*dy
def evaluate(f,g):
  q=ref(g);P=q[['x','y','H_W']].values;Y=q[['u','v']].values;pr=f(P)[:,:2]
  e=np.sqrt(((pr-Y)**2).sum(1));sp=np.hypot(Y[:,0],Y[:,1])
  X=P[:,0];yh=P[:,1]/g
  pc=psi(Y[:,0].reshape(80,80),g);pm=psi(pr[:,0].reshape(80,80),g)
  low=(np.arange(80)[:,None]+.5)/80*np.ones((1,80))<0.6
  topo=(np.sign(pc)==np.sign(pm))[low].mean()*100
  # lower cells: max positive psi in left/right halves of lower 35% (interior, 0.03 margin)
  xs=(np.arange(80)+.5)/80;XX,YY=np.meshgrid(xs,xs)
  out={}
  for side,mx in [('L',XX<0.5),('R',XX>=0.5)]:
    m=mx&(YY<0.35)&(XX>0.03)&(XX<0.97)&(YY>0.02)
    for nm,pp in [('cfd',pc),('mod',pm)]:
      a=np.where(m,pp,-9);j=np.unravel_index(np.argmax(a),a.shape);out[f'{side}_{nm}']=(round(xs[j[1]],2),round(xs[j[0]],2),pp[j])
  bc=(yh<.25)&((X<.25)|(X>.75));slow=sp<0.01
  return dict(rmse=np.sqrt((e**2).mean()),corner=np.sqrt((e[bc]**2).mean()),slow_rmse=np.sqrt((e[slow]**2).mean()),slow_rel=np.median(e[slow]/sp[slow]),topo=topo,**out)
if __name__=='__main__':
  cfg=[(n,f) for n,f in eval(sys.argv[1])]
  for g in [0.9,1.35,1.5,1.6,1.8]:
    print('== H/W',g)
    for nm,f in cfg:
      r=evaluate(f,g)
      lc=f"L-vortex CFD {r['L_cfd'][:2]} model {r['L_mod'][:2]} psi {r['L_mod'][2]/max(r['L_cfd'][2],1e-9):.1f}x | R-vortex CFD {r['R_cfd'][:2]} model {r['R_mod'][:2]} psi {r['R_mod'][2]/max(r['R_cfd'][2],1e-9):.1f}x"
      print(f"{nm:16s} RMSE {r['rmse']:.4f} | bottom-corner {r['corner']:.4f} | slow-region RMSE {r['slow_rmse']:.4f} (median rel err {r['slow_rel']:.1f}) | topology {r['topo']:.0f}% | {lc if g>=1.5 else ''}")
