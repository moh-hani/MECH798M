"""Build the JSON payload for the V6 interactive lab (weights, blend grids, CFD fields, metrics)."""
import sys,json,base64,numpy as np,pandas as pd
sys.path.insert(0,'.')
from scipy.io import loadmat
from final_compare import MODELS
from viz_common import BL,d
from streamnet_np import StreamNetNP
MODELS["Friend's V6 (ψ-PINN, original)"]=lambda s:StreamNetNP(f'psi_runs/final_s{s}/V6_PINN_weights.npz')
b64=lambda a:base64.b64encode(np.ascontiguousarray(a,dtype=np.float32).tobytes()).decode()
def mat_layers(path,big0=False):
  m=loadmat(path)
  if big0: W=[m[f'W{i}'] for i in range(1,5)]+[m['b1']];B=[m[f'b{i}'].ravel() for i in range(2,7)]
  else:
    n=sum(1 for k in m if k.startswith('W'));W=[m[f'W{i}'] for i in range(1,n+1)];B=[m[f'b{i}'].ravel() for i in range(1,n+1)]
  return [(w,b) for w,b in zip(W,B)]
def npz_layers(path):
  z=np.load(path);keys=sorted({k.rsplit('_',1)[0] for k in z.files if k!='meta'},key=lambda k:int(k.split('_')[1]))
  return [(z[k+'_weight'].T.astype(np.float64),z[k+'_bias'].astype(np.float64)) for k in keys]
SPEC={ # key: (label, short, kind, hard, loader)
 'mlp64':("MLP 3×64","MLP 3×64",'mlp',False,lambda s:mat_layers(f'runs/C_s{s}/V5_MLP.mat')),
 'mlp96':("MLP 4×96 + hard walls","MLP 4×96",'mlp',True,lambda s:mat_layers(f'runs/BIG_MLP_s{s}/V5_MLP.mat',big0=(s==0))),
 'pinn64':("PINN 3×64 + hard walls","PINN 3×64",'mlp',True,lambda s:mat_layers(f'runs/N_PINN_s{s}/V5_PINN.mat')),
 'pinn96':("PINN 4×96 + hard walls λ×0.3","PINN 4×96",'mlp',True,lambda s:mat_layers(f'runs/BIGL0.3_PINN_s{s}/V5_PINN.mat')),
 'hybrid':("Hybrid (CFD blend + PINN)","Hybrid",'hybrid',False,lambda s:mat_layers(f'runs/H2_s{s}/V5_PINN.mat')),
 'psi':("ψ-PINN (stream function)","ψ-PINN",'psi',True,lambda s:npz_layers(f'psi_runs/final_s{s}/V6_PINN_weights.npz'))}
NAMEMAP={'mlp64':'MLP 3×64','mlp96':'MLP 4×96 + hard walls','pinn64':'PINN 3×64 + hard walls','pinn96':'PINN 4×96 + hard walls λ×0.3','hybrid':'Hybrid (CFD blend + PINN)','psi':"Friend's V6 (ψ-PINN, original)"}
# --- blend grids (walls=True version used by the hybrid)
NB=80;xn=(np.arange(NB)+.5)/NB   # blend stored at the 80x80 cell centres (exact where the lab evaluates fields)
BG=[]
for i,ar in enumerate(BL.ars):
  X,Yn=np.meshgrid(xn,xn)  # rows = y
  BG.append(np.stack([BL.S[i][0].ev(X.ravel(),Yn.ravel()),BL.S[i][1].ev(X.ravel(),Yn.ravel())],1).reshape(NB,NB,2))
BG=np.array(BG)
def blend_np(P):
  x=np.clip(P[:,0],0,1);g=P[:,2];y=np.clip(P[:,1]/g,0,1);ars=BL.ars
  k=np.clip(np.searchsorted(ars,g)-1,0,len(ars)-2);t=(g-ars[k])/(ars[k+1]-ars[k])
  fx=np.clip(x*NB-.5,0,NB-1);fy=np.clip(y*NB-.5,0,NB-1);i=np.minimum(fx.astype(int),NB-2);j=np.minimum(fy.astype(int),NB-2);a=fx-i;b=fy-j
  def bil(K):
    return ((1-a)*(1-b))[:,None]*BG[K,j,i]+(a*(1-b))[:,None]*BG[K,j,i+1]+((1-a)*b)[:,None]*BG[K,j+1,i]+(a*b)[:,None]*BG[K,j+1,i+1]
  return (1-t)[:,None]*bil(k)+t[:,None]*bil(k+1)
def feats(P,kind):
  x,y,g=P.T;eta=y/g;z=np.c_[2*x-1,2*eta-1,(g-1)/.2]
  if kind=='psi': F=np.pi*np.array([1,2,4,8,16.]);z=np.c_[z,np.sin(x[:,None]*F),np.cos(x[:,None]*F),np.sin(eta[:,None]*F),np.cos(eta[:,None]*F)]
  return z
def np_model(key,L):  # numpy re-implementation of exactly what the JS does (float32 weights)
  kind=SPEC[key][2];hard=SPEC[key][3];L=[(w.astype(np.float32).astype(np.float64),b.astype(np.float32).astype(np.float64)) for w,b in L]
  if kind=='psi':
    from streamnet_np import StreamNetNP
    class S(StreamNetNP):
      def __init__(s): s.L=[(w.T,b) for w,b in L];s.hard=True;s.F=np.pi*2.0**np.arange((L[0][0].shape[0]-3)//4)
    return S()
  def f(P):
    a=feats(P,kind)
    for w,b in L[:-1]: a=np.tanh(a@w+b)
    o=(a@L[-1][0]+L[-1][1])[:,:2]
    if hard: eta=P[:,1]/P[:,2];o=o*np.c_[4*P[:,0]*(1-P[:,0]),4*eta*(1-eta)]
    if kind=='hybrid': o=o+blend_np(P)
    return o
  return f
KEEP=['mlp96','pinn96','psi'];SPEC={k:SPEC[k] for k in KEEP}
# --- verify against the evaluation code
geos=[.9,1.35,1.5,1.8];payload={'models':{},'blend':{},'refs':{},'metrics':[]}
for key,(label,short,kind,hard,loader) in SPEC.items():
  seeds=[]
  for s in range(3):
    L=loader(s);ref=MODELS[NAMEMAP[key]](s);mine=np_model(key,L);err=0
    for g in geos:
      q=d[np.isclose(d.H_W,g)];P=q[['x','y','H_W']].values;err=max(err,np.abs(ref(P)[:,:2]-mine(P)[:,:2]).max())
    print(f'{key} s{s} max|diff| vs evaluation code: {err:.2e}');seeds.append([{'i':w.shape[0],'o':w.shape[1],'w':b64(w),'b':b64(b)} for w,b in L])
  payload['models'][key]={'label':label,'short':short,'kind':kind,'hard':hard,'seeds':seeds}

for g,q in d[d.H_W.isin([1.5,1.6,1.8])].groupby('H_W'):
  q=q.sort_values(['y','x']);payload['refs'][f'{g:g}']={'split':q.split.iloc[0] if g!=1.5 else 'regression','uv':b64(q[['u','v']].values)}
R=pd.read_csv('runs/final_compare.csv');inv={v:k for k,v in NAMEMAP.items()}
PE=pd.read_csv('runs/psi_eval_final_s0_final_s1_final_s2_control_s0.csv');PE=PE[PE.model.str.startswith('final')].copy();PE['seed']=PE.model.str[-1].astype(int);PE['model']=NAMEMAP['psi']
R=pd.concat([R[R.model!=NAMEMAP['psi']],PE[R.columns.intersection(PE.columns)]],ignore_index=True)
for r in R[R.model.isin([NAMEMAP[k] for k in KEEP])].itertuples(): payload['metrics'].append({'m':inv[r.model],'g':r.H_W,'s':int(r.seed),'rmse':r.rmse,'lower':r.lower,'corners':r.corners,'slow':r.slow,'div':r.div_int,'flux':r.netflux,'strict':int(r.strict),'extra':int(r.extra)})
PT=pd.read_csv('runs/particles.csv');PT=PT[PT.model.isin([NAMEMAP[k] for k in KEEP]+['OpenFOAM'])]
PP=PE[PE.unev.notna()].copy();PT=pd.concat([PT[PT.model!=NAMEMAP['psi']],PP[['model','H_W','seed','unev','empty']]],ignore_index=True)
payload['particles']=[{'m':('cfd' if r.model=='OpenFOAM' else inv[r.model]),'g':r.H_W,'s':int(r.seed),'unev':r.unev,'empty':r.empty} for r in PT.itertuples()]
json.dump(payload,open('lab/payload_pres2.json','w'),separators=(',',':'))
# test vectors for the JS port
rng=np.random.default_rng(1);g=rng.choice([.7,1.0,1.37,1.6,1.95],40);P=np.c_[rng.uniform(.01,.99,40),rng.uniform(.01,.99,40)*g,g]
T={'P':P.tolist()}
for key in SPEC: T[key]=[np_model(key,SPEC[key][4](s))(P)[:,:2].tolist() for s in range(3)]
json.dump(T,open('lab/testvec_pres2.json','w'))
import os;print('payload MB',os.path.getsize('lab/payload_pres2.json')/1e6)
