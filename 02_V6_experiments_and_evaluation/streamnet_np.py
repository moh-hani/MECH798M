"""NumPy port of the friend's StreamNet (V6_CFD_Match/train_v6.py) with exact first derivatives
(forward-mode chain rule) so u = dpsi/dy, v = -dpsi/dx match PyTorch autograd."""
import numpy as np,json
FREQS=np.pi*np.array([1.,2.,4.,8.,16.])
class StreamNetNP:
  def __init__(self,npz):
    z=np.load(npz,allow_pickle=False);self.meta=json.loads(str(z['meta']))
    keys=sorted({k.rsplit('_',1)[0] for k in z.files if k!='meta'},key=lambda k:int(k.split('_')[1]))
    self.L=[(z[k+'_weight'].astype(np.float64),z[k+'_bias'].astype(np.float64)) for k in keys]
    self.hard=self.meta['cfg']['hard_bc'];self.F=np.pi*2.0**np.arange(self.meta['cfg'].get('fourier',5))  # final runs may use fourier=0
  def psi_grad(self,P):
    x,y,g=P[:,0],P[:,1],P[:,2];eta=y/g
    F=self.F;fx=x[:,None]*F;fy=eta[:,None]*F
    z=np.c_[2*x-1,2*eta-1,(g-1)/.2,np.sin(fx),np.cos(fx),np.sin(fy),np.cos(fy)]
    one=np.ones_like(x);zero=np.zeros_like(x)
    # dz/dx and dz/dy (y physical: d eta/dy = 1/g)
    dzx=np.c_[2*one,zero,zero,np.cos(fx)*F,-np.sin(fx)*F,0*fy,0*fy]
    dzy=np.c_[zero,2/g,zero,0*fx,0*fx,np.cos(fy)*F/g[:,None],-np.sin(fy)*F/g[:,None]]
    h,hx,hy=z,dzx,dzy
    for i,(W,b) in enumerate(self.L):
      a=h@W.T+b;ax=hx@W.T;ay=hy@W.T
      if i<len(self.L)-1:
        t=np.tanh(a);s=1-t**2;h,hx,hy=t,s*ax,s*ay
      else: h,hx,hy=a[:,0],ax[:,0],ay[:,0]
    N,Nx,Ny=h,hx,hy
    if not self.hard: return N,Nx,Ny
    f=16*x*(1-x)*eta*(1-eta);fx_=16*(1-2*x)*eta*(1-eta);fy_=16*x*(1-x)*(1-2*eta)/g
    return f*N,fx_*N+f*Nx,fy_*N+f*Ny
  def __call__(self,P):
    _,px,py=self.psi_grad(np.asarray(P,float));return np.c_[py,-px,np.zeros(len(P))]
