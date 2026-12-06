import pandas as pd,numpy as np
from scipy.io import loadmat
exec(open('eval_models.py').read().split("if __name__")[0])
def mkbig(path):
  # files saved before the fix: W1..W4 = hidden layers, b1 = output-layer weights (W5), b2..b6 = biases b1..b5
  m=loadmat(path);W=[m[f'W{i}'] for i in range(1,5)]+[m['b1']];B=[m[f'b{i}'].ravel() for i in range(2,7)]
  def f(P):
    a=np.c_[2*P[:,0]-1,2*P[:,1]/P[:,2]-1,(P[:,2]-1)/.2]
    for i in range(4):a=np.tanh(a@W[i]+B[i])
    return (a@W[4]+B[4])*Sh(P)
  return f
cfg=[('MLP hard',mkgen('runs/N_MLP_s0/V5_MLP.mat')),('MLP hard 4x96',mkbig('runs/BIG_MLP_s0/V5_MLP.mat')),('PINN hard',mkgen('runs/N_PINN_s0/V5_PINN.mat')),('PINN hard 4x96',mkbig('runs/BIG_PINN_s0/V5_PINN.mat'))]
# sanity: validation MSE of remapped PINN should equal the logged best 1.69e-5
d=pd.read_csv('snapshots.csv');v=d[d.split=='validation'];e=cfg[3][1](v[['x','y','H_W']].values)[:,:2]-v[['u','v']].values;print('val mse check',(e**2).mean())
R=run(cfg,tag='bignet_s0');pd.set_option('display.width',250)
print(R.round(4).to_string(index=False))
