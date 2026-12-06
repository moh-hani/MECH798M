import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.cm import ScalarMappable
from matplotlib.ticker import MultipleLocator
src=Path(sys.argv[1] if len(sys.argv)>1 else 'all.csv')
out=Path(sys.argv[2] if len(sys.argv)>2 else 'figures'); out.mkdir(parents=True,exist_ok=True)
d=pd.read_csv(src)
assert np.allclose(d.time_s,100) and np.isfinite(d[['x','y','u','v','speed']]).all().all()
resolution=int(d.nx.iloc[0]); assert d.nx.eq(resolution).all() and d.ny.eq(resolution).all()
assert np.allclose(d.speed,np.hypot(d.u,d.v))
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':120,'savefig.dpi':170,'font.family':'DejaVu Sans'})
groups=list(d.groupby('H_W'))
profiles=[]; stats=[]; grids={}
for ar,g in groups:
    assert len(g)==resolution**2
    x=np.sort(g.x.unique()); y=np.sort(g.y.unique()); assert len(x)==len(y)==resolution
    def arr(c): return g.pivot(index='y',columns='x',values=c).to_numpy()
    U,V,S=map(arr,['u','v','speed'])
    grids[ar]=(x,y,U,V,S)
    uc=np.array([np.interp(.5,x,row) for row in U]); vc=np.array([np.interp(ar/2,y,col) for col in V.T])
    for yy,val in zip(y,uc): profiles.append([ar,'u at x/W=0.5',yy/ar,val])
    for xx,val in zip(x,vc): profiles.append([ar,'v at y/H=0.5',xx,val])
    stats.append([ar,len(g),S.max(),S.mean(),U.min(),U.max(),V.min(),V.max()])
pd.DataFrame(profiles,columns=['H_W','profile','normalized_position','velocity_m_s']).to_csv(out/'centerline_profiles.csv',index=False)
summary=pd.DataFrame(stats,columns=['H_W','cells','max_speed','mean_speed','min_u','max_u','min_v','max_v']);summary.to_csv(out/'summary.csv',index=False)
norm=Normalize(0,1); uvnorm=TwoSlopeNorm(vmin=-max(abs(d.u.min()),abs(d.v.min())),vcenter=0,vmax=1)
def geom(ax,ar):
    ax.set(xlim=(0,1),ylim=(0,ar),xlabel='x (m)',ylabel='y (m)',aspect='equal')
    ax.spines[['top','right']].set_visible(True)
def speed(ax,ar,stream=False):
    x,y,U,V,S=grids[ar]
    ax.pcolormesh(np.linspace(0,1,resolution+1),np.linspace(0,ar,resolution+1),S,cmap='viridis',norm=norm,shading='flat')
    if stream: ax.streamplot(x,y,U,V,color='white',linewidth=.65,density=1.3,arrowsize=.75)
    geom(ax,ar); ax.set_title(f'H/W = {ar:.2f}')
def title(fig,t,sub):
    fig.suptitle(t,fontsize=19,fontweight='bold',x=.05,ha='left',y=.985)
    fig.text(.05,.943,sub,fontsize=10,color='#475569')
def save(fig,name,pdf):
    fig.savefig(out/(name+'.png'),bbox_inches='tight',facecolor='white')
    pdf.savefig(fig,bbox_inches='tight'); plt.close(fig)
with PdfPages(out/'OpenFOAM_Scientific_Figures.pdf') as pdf:
    for st in (False,True):
        cols=min(4,len(groups)); rows=int(np.ceil(len(groups)/cols))
        fig,axs=plt.subplots(rows,cols,figsize=(3.3*cols,4*rows+1),layout='constrained',squeeze=False)
        for ax in list(axs.flat)[len(groups):]: ax.set_visible(False)
        fig.get_layout_engine().set(rect=(.03,.025,.95,.89))
        for ax,(ar,_) in zip(axs.flat,groups): speed(ax,ar,st)
        fig.colorbar(ScalarMappable(norm=norm,cmap='viridis'),ax=axs,label='Velocity magnitude (m/s)',shrink=.73)
        title(fig,'Velocity magnitude and streamlines' if st else 'Velocity magnitude across cavity geometries',f'OpenFOAM | Re = 100 | Final saved field | {resolution} × {resolution} cells per case')
        save(fig,'02_streamlines_all' if st else '01_velocity_contours_all',pdf)
    fig,axs=plt.subplots(1,2,figsize=(11,6),layout='constrained');fig.get_layout_engine().set(rect=(.03,.04,.94,.83))
    for ar,(x,y,U,V,S) in grids.items():
        axs[0].plot([np.interp(.5,x,row) for row in U],y/ar,label=f'{ar:.2f}',lw=1.7)
        axs[1].plot(x,[np.interp(ar/2,y,col) for col in V.T],label=f'{ar:.2f}',lw=1.7)
    axs[0].set(xlabel='u (m/s)',ylabel='y/H',title='Vertical centerline • x/W = 0.5')
    axs[1].set(xlabel='x/W',ylabel='v (m/s)',title='Horizontal centerline • y/H = 0.5')
    for ax in axs: ax.grid(alpha=.25);ax.axhline(0,color='gray',lw=.6)
    axs[1].legend(title='H/W',ncol=2,loc='best',fontsize=8)
    title(fig,'Centerline velocity comparison','Linear interpolation between adjacent cell centers; no extrapolation to walls.')
    save(fig,'03_centerline_comparison',pdf)
    for ar,(x,y,U,V,S) in grids.items():
        fig,ax=plt.subplots(2,3,figsize=(12,9),layout='constrained');fig.get_layout_engine().set(rect=(.03,.03,.95,.88))
        speed(ax[0,0],ar);ax[0,0].set_title('Velocity magnitude')
        speed(ax[0,1],ar,True);ax[0,1].set_title('Streamlines + magnitude')
        cb=fig.colorbar(ScalarMappable(norm=norm,cmap='viridis'),ax=ax[0,:2],shrink=.7);cb.set_label('m/s')
        for a,A,label in [(ax[0,2],U,'Horizontal velocity u'),(ax[1,0],V,'Vertical velocity v')]:
            m=a.pcolormesh(np.linspace(0,1,resolution+1),np.linspace(0,ar,resolution+1),A,cmap='RdBu_r',norm=uvnorm);geom(a,ar);a.set_title(label);fig.colorbar(m,ax=a,shrink=.65,label='m/s')
        ax[1,1].plot([np.interp(.5,x,row) for row in U],y/ar,color='#007a78');ax[1,1].set(xlabel='u (m/s)',ylabel='y/H',title='Vertical centerline')
        ax[1,2].plot(x,[np.interp(ar/2,y,col) for col in V.T],color='#007a78');ax[1,2].set(xlabel='x/W',ylabel='v (m/s)',title='Horizontal centerline')
        for a in ax[1,1:]:a.grid(alpha=.25)
        title(fig,f'Cavity H/W = {ar:.2f}','OpenFOAM • Re = 100 • U_lid = 1 m/s • t = 100 s • cell-centered solution')
        save(fig,f'case_AR_{ar:.2f}',pdf)
print(summary.to_string(index=False))
