import numpy as np,pandas as pd,matplotlib,subprocess
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.interpolate import RegularGridInterpolator
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from PIL import Image,ImageDraw
from pathlib import Path
p=Path(__file__).parent;d=pd.read_csv(p/'seed0/predictions.csv')
for ar in [1.6,1.8]:
 g=d[d.H_W==ar];x=np.sort(g.x.unique());y=np.sort(g.y.unique());fig,ax=plt.subplots(1,3,figsize=(12.8,7.2),dpi=100,facecolor='#101b2b')
 fig.subplots_adjust(left=.06,right=.89,bottom=.13,top=.78,wspace=.35)
 fig.text(.04,.94,f'INDEPENDENT GEOMETRY TEST  |  H/W = {ar:g}',color='white',fontsize=23,fontweight='bold')
 fig.text(.04,.88,'OpenFOAM  •  Full-momentum PINN  •  Data-only MLP',color='#b8cfdf',fontsize=13)
 fig.text(.04,.045,'Re = 100  |  80 × 80 cells  |  steady-field tracer visualization  |  seed 0',color='#b8cfdf',fontsize=11)
 rng=np.random.default_rng(42);seed=np.c_[rng.uniform(x[0]+.01,x[-1]-.01,190),rng.uniform(y[0]+.01,y[-1]-.01,190)]
 states=[]
 for a,(name,uk,vk) in zip(ax,[('OpenFOAM','u','v'),('PINN','PINN_u','PINN_v'),('MLP','MLP_u','MLP_v')]):
  U=g.pivot(index='y',columns='x',values=uk).values;V=g.pivot(index='y',columns='x',values=vk).values
  a.pcolormesh(x,y,np.hypot(U,V),cmap='viridis',vmin=0,vmax=1,shading='auto');a.streamplot(x,y,U,V,color='#b5dae9',density=1,linewidth=.5,arrowsize=.65)
  a.set(xlim=(0,1),ylim=(0,ar),aspect='equal',xlabel='x (m)',ylabel='y (m)',title=name);a.tick_params(colors='white');a.title.set_color('white');a.xaxis.label.set_color('white');a.yaxis.label.set_color('white')
  states.append([seed.copy(),RegularGridInterpolator((y,x),np.stack([U,V],axis=-1),bounds_error=False,fill_value=np.nan),a])
 cb=fig.colorbar(ScalarMappable(norm=Normalize(0,1),cmap='viridis'),cax=fig.add_axes([.93,.25,.013,.44]));cb.set_label('Speed (m/s)',color='white');cb.ax.tick_params(colors='white')
 fig.canvas.draw();base=Image.fromarray(np.asarray(fig.canvas.buffer_rgba()).copy()[:,:,:3])
 ff=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1280x720','-r','30','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-crf','18','-movflags','+faststart',str(p/f'Animation_AR{ar:g}.mp4')],stdin=subprocess.PIPE)
 for i in range(300):
  frame=base.copy();draw=ImageDraw.Draw(frame)
  for st in states:
   z,f,a=st;dt=1/30;k=f(z[:,::-1]);z=z+dt*f((z+dt*k/2)[:,::-1]);bad=~np.isfinite(z).all(1)|(z[:,0]<x[0])|(z[:,0]>x[-1])|(z[:,1]<y[0])|(z[:,1]>y[-1]);z[bad]=seed[bad];st[0]=z
   for xx,yy in a.transData.transform(z):
    yy=720-yy;draw.ellipse((xx-1.6,yy-1.6,xx+1.6,yy+1.6),fill='white')
  ff.stdin.write(frame.tobytes())
 ff.stdin.close();assert ff.wait()==0;plt.close(fig)
