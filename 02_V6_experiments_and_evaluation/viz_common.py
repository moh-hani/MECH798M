import numpy as np,pandas as pd
from scipy.io import loadmat
from blend import Blend
d=pd.read_csv('snapshots.csv');d=d[np.isclose(d.time_s,100)]
BL=Blend(d[d.split=='train'],walls=True);BL0=Blend(d[d.split=='train'])
def load(p):
  m=loadmat(p);return [m[f'W{i}'] for i in range(1,5)],[m[f'b{i}'].ravel() for i in range(1,5)]
def fwd(P,wb):
  w,b=wb;a=np.c_[2*P[:,0]-1,2*P[:,1]/P[:,2]-1,(P[:,2]-1)/.2]
  for i in range(3):a=np.tanh(a@w[i]+b[i])
  return a@w[3]+b[3]
def model(name,seed):
  if name=='MLP': wb=load(f'runs/C_s{seed}/V5_MLP.mat');return lambda P:fwd(P,wb)
  if name=='PINN A': wb=load(f'runs/C_s{seed}/V5_PINN.mat');return lambda P:fwd(P,wb)
  if name=='Hybrid': wb=load(f'runs/H2_s{seed}/V5_PINN.mat');return lambda P:BL(P)+fwd(P,wb)
  if name=='Blend': return lambda P:BL(P)
def ref(g):
  q=d[np.isclose(d.H_W,g)].sort_values(['y','x']);return q
