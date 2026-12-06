"use strict";
const $=id=>document.getElementById(id),DATA=JSON.parse($('payload').textContent);$('payload').remove();
const dec=b=>{const s=atob(b),a=new Uint8Array(s.length);for(let i=0;i<s.length;i++)a[i]=s.charCodeAt(i);return new Float32Array(a.buffer)};
const clamp=(x,a,b)=>Math.max(a,Math.min(b,x)),mean=a=>a.reduce((s,x)=>s+x,0)/a.length;
const KEYS=['mlp96','pinn96','psi'],NAME={cfd:'OpenFOAM',mlp96:'MLP',pinn96:'PINN',psi:'ψ-PINN'},COL={cfd:'#13293D',mlp96:'#355F8D',pinn96:'#037E80',psi:'#7B4FA0'};
const M={};for(const k of KEYS){const m=DATA.models[k];M[k]={kind:m.kind,hard:m.hard,seeds:m.seeds.map(L=>L.map(l=>({i:l.i,o:l.o,w:dec(l.w),b:dec(l.b)})))}}
const REF={};for(const [k,v] of Object.entries(DATA.refs))REF[(+k).toFixed(2)]=dec(v.uv);
const NG=80,G=[1.5,1.6,1.8];

/* ---------------- networks ---------------- */
const BUF=[...Array(8)].map(()=>new Float64Array(128)),BX=[...Array(8)].map(()=>new Float64Array(128)),BY=[...Array(8)].map(()=>new Float64Array(128)),A0=new Float64Array(3),FQA=[1,2,4,8,16].map(f=>f*Math.PI);
function mlpOut(L,a0){let a=a0;for(let k=0;k<L.length;k++){const l=L[k],o=BUF[k];for(let j=0;j<l.o;j++)o[j]=l.b[j];for(let i=0;i<l.i;i++){const ai=a[i],off=i*l.o;for(let j=0;j<l.o;j++)o[j]+=ai*l.w[off+j]}if(k<L.length-1)for(let j=0;j<l.o;j++)o[j]=Math.tanh(o[j]);a=o}return a}
function psiUV(L,x,e,g){const FQ=FQA.slice(0,(L[0].i-3)/4),z=BX[7],zx=BY[7],zy=BUF[7];let n=0;const put=(v,dx,dy)=>{z[n]=v;zx[n]=dx;zy[n]=dy;n++};
 put(2*x-1,2,0);put(2*e-1,0,2/g);put((g-1)/.2,0,0);for(const f of FQ)put(Math.sin(f*x),Math.cos(f*x)*f,0);for(const f of FQ)put(Math.cos(f*x),-Math.sin(f*x)*f,0);for(const f of FQ)put(Math.sin(f*e),0,Math.cos(f*e)*f/g);for(const f of FQ)put(Math.cos(f*e),0,-Math.sin(f*e)*f/g);
 let h=z,hx=zx,hy=zy;for(let k=0;k<L.length;k++){const l=L[k],o=BUF[k],ox=BX[k],oy=BY[k];for(let j=0;j<l.o;j++){o[j]=l.b[j];ox[j]=0;oy[j]=0}
  for(let i=0;i<l.i;i++){const hi=h[i],hxi=hx[i],hyi=hy[i],off=i*l.o;for(let j=0;j<l.o;j++){const w=l.w[off+j];o[j]+=hi*w;ox[j]+=hxi*w;oy[j]+=hyi*w}}
  if(k<L.length-1)for(let j=0;j<l.o;j++){const t=Math.tanh(o[j]),s=1-t*t;o[j]=t;ox[j]*=s;oy[j]*=s}h=o;hx=ox;hy=oy}
 const N=h[0],Nx=hx[0],Ny=hy[0],f=16*x*(1-x)*e*(1-e),fx=16*(1-2*x)*e*(1-e),fy=16*x*(1-x)*(1-2*e)/g;return [fy*N+f*Ny,-(fx*N+f*Nx)]}
function predict(key,x,e,g,seed){const m=M[key],L=m.seeds[seed];if(m.kind==='psi')return psiUV(L,x,e,g);A0[0]=2*x-1;A0[1]=2*e-1;A0[2]=(g-1)/.2;const o=mlpOut(L,A0);let u=o[0],v=o[1];if(m.hard){u*=4*x*(1-x);v*=4*e*(1-e)}return [u,v]}
const FC={};
function field(key,g,seed){const id=key+g+'_'+seed;if(FC[id])return FC[id];let uv;if(key==='cfd')uv=REF[g.toFixed(2)];else{uv=new Float32Array(NG*NG*2);for(let j=0;j<NG;j++)for(let i=0;i<NG;i++){const q=predict(key,(i+.5)/NG,(j+.5)/NG,g,seed),k=2*(j*NG+i);uv[k]=q[0];uv[k+1]=q[1]}}
 const f={n:NG,g,uv};f.centres=centres(f);if(key!=='cfd'){const r=REF[g.toFixed(2)];let a=0,s=0,ns=0,lo=0,nl=0;for(let j=0;j<NG;j++)for(let i=0;i<NG;i++){const k=2*(j*NG+i),er=(uv[k]-r[k])**2+(uv[k+1]-r[k+1])**2,x=(i+.5)/NG,e=(j+.5)/NG;a+=er;if(Math.hypot(r[k],r[k+1])<.01){s+=er;ns++}if(x>.08&&x<.92&&e>.035&&e<.52){lo+=er;nl++}}f.rmse=Math.sqrt(a/NG/NG);f.slow=Math.sqrt(s/ns);f.lower=Math.sqrt(lo/nl)}
 return FC[id]=f}
function sample(f,x,e){const n=f.n,xx=clamp(x*n-.5,0,n-1),yy=clamp(e*n-.5,0,n-1),i=Math.min(Math.floor(xx),n-2),j=Math.min(Math.floor(yy),n-2),a=xx-i,b=yy-j,U=f.uv,k00=2*(j*n+i),k10=k00+2,k01=k00+2*n,k11=k01+2;
 return [(1-b)*((1-a)*U[k00]+a*U[k10])+b*((1-a)*U[k01]+a*U[k11]),(1-b)*((1-a)*U[k00+1]+a*U[k10+1])+b*((1-a)*U[k01+1]+a*U[k11+1])]}
function centres(f){const n=f.n,g=f.g,out=[],U=(i,j)=>f.uv[2*(j*n+i)],V=(i,j)=>f.uv[2*(j*n+i)+1],dx=1/n,dy=g/n;
 for(let j=0;j<n-1;j++)for(let i=0;i<n-1;i++){const u=[U(i,j),U(i+1,j),U(i,j+1),U(i+1,j+1)],v=[V(i,j),V(i+1,j),V(i,j+1),V(i+1,j+1)];
  if(Math.min(...u)>0||Math.max(...u)<0||Math.min(...v)>0||Math.max(...v)<0)continue;
  const F=(s,t,c)=>(1-s)*(1-t)*c[0]+s*(1-t)*c[1]+(1-s)*t*c[2]+s*t*c[3];let s=.5,t=.5,ok=false;
  for(let it=0;it<30;it++){const fu=F(s,t,u),fv=F(s,t,v),us=(1-t)*(u[1]-u[0])+t*(u[3]-u[2]),ut=(1-s)*(u[2]-u[0])+s*(u[3]-u[1]),vs=(1-t)*(v[1]-v[0])+t*(v[3]-v[2]),vt=(1-s)*(v[2]-v[0])+s*(v[3]-v[1]),det=us*vt-ut*vs;if(Math.abs(det)<1e-30)break;const ds=(fu*vt-ut*fv)/det,dt=(us*fv-fu*vs)/det;s-=ds;t-=dt;if(Math.abs(ds)+Math.abs(dt)<1e-12){ok=true;break}}
  if(!ok||s<-1e-8||s>1+1e-8||t<-1e-8||t>1+1e-8)continue;
  const ux=((1-t)*(u[1]-u[0])+t*(u[3]-u[2]))/dx,uy=((1-s)*(u[2]-u[0])+s*(u[3]-u[1]))/dy,vx=((1-t)*(v[1]-v[0])+t*(v[3]-v[2]))/dx,vy=((1-s)*(v[2]-v[0])+s*(v[3]-v[1]))/dy,tr=ux+vy,d2=ux*vy-uy*vx;
  if(tr*tr-4*d2>=0)continue;const cx=(i+.5+s)/n,ce=(j+.5+t)/n;if(out.some(p=>Math.hypot(p.x-cx,p.e-ce)<1e-6))continue;out.push({x:cx,e:ce})}
 return out}

/* ---------------- drawing helpers ---------------- */
const CIV=[[0,32,77],[64,77,107],[124,123,120],[188,175,111],[253,231,55]],ERR=[[255,255,255],[252,203,150],[244,126,53],[173,56,99],[60,15,80]];
function color(v,lo,hi,cs){const a=clamp((v-lo)/(hi-lo),0,1)*(cs.length-1),k=Math.min(cs.length-2,Math.floor(a)),t=a-k;return cs[k].map((x,c)=>Math.round(x+(cs[k+1][c]-x)*t))}
function canvas(c){const r=c.getBoundingClientRect(),sc=r.width/c.offsetWidth||1,d=Math.min((devicePixelRatio||1)*sc,3),w=c.offsetWidth,h=c.offsetHeight;if(c.width!==Math.round(w*d)||c.height!==Math.round(h*d)){c.width=Math.round(w*d);c.height=Math.round(h*d)}const ctx=c.getContext('2d');ctx.setTransform(d,0,0,d,0,0);ctx.clearRect(0,0,w,h);return {ctx,w,h,d}}
function text(ctx,t,x,y,al='left',sz=14,fill='#485D6E',wt=''){ctx.font=wt+' '+sz+'px Segoe UI, Arial';ctx.fillStyle=fill;ctx.textAlign=al;ctx.textBaseline='middle';ctx.fillText(t,x,y)}
function trace(f,x,e,g,sign,e0,e1){const P=[];for(let k=0;k<300;k++){if(x<=.006||x>=.994||e<=Math.max(.006,e0)||e>=Math.min(.994,e1))break;P.push([x,e]);const q=sample(f,x,e),m=Math.hypot(q[0],q[1]);if(m<1e-7)break;const ds=.01*(e1-e0+.5)/1.5,mx=x+q[0]/m*ds*.5*sign,me=e+q[1]/m*ds*.5*sign/g,q2=sample(f,mx,me),m2=Math.hypot(q2[0],q2[1]);if(m2<1e-7)break;x+=q2[0]/m2*ds*sign;e+=q2[1]/m2*ds*sign/g;if(k>25&&Math.hypot(x-P[0][0],(e-P[0][1])*g)<2.2*ds)break}return P}
/* draw a field panel; opts: {lower, mode:'speed'|'err', streams, centres, refC, dim} returns rect */
function drawField(c,f,o){const {ctx,w,h}=canvas(c),g=f.g,e0=0,e1=o.lower?.5:1,asp=g*(e1-e0),m={l:6,r:6,t:6,b:6},pw=Math.min(w-m.l-m.r,(h-m.t-m.b)/asp),ph=pw*asp,left=(w-pw)/2,top=(h-ph)/2,n=f.n;
 const j0=Math.floor(e0*n),j1=Math.round(e1*n),img=document.createElement('canvas');img.width=n;img.height=j1-j0;const ic=img.getContext('2d'),id=ic.createImageData(n,j1-j0),r=o.ref;
 for(let j=j0;j<j1;j++)for(let i=0;i<n;i++){const k=2*(j*n+i);let rgb;if(o.mode==='err'){if(!r){rgb=[240,244,246]}else{const v=Math.log10(Math.max(Math.hypot(f.uv[k]-r[k],f.uv[k+1]-r[k+1]),1e-6));rgb=color(v,-3.3,-1,ERR)}}else{const v=Math.log10(Math.max(Math.hypot(f.uv[k],f.uv[k+1]),1e-6));rgb=color(v,-4,0,CIV)}
  if(o.dim)rgb=rgb.map(c=>Math.round(c*.55+255*.45));const p=4*((j1-1-j)*n+i);id.data[p]=rgb[0];id.data[p+1]=rgb[1];id.data[p+2]=rgb[2];id.data[p+3]=255}
 ic.putImageData(id,0,0);ctx.imageSmoothingEnabled=true;ctx.drawImage(img,left,top,pw,ph);
 const X=x=>left+x*pw,Y=e=>top+(e1-e)/(e1-e0)*ph;ctx.save();ctx.beginPath();ctx.rect(left,top,pw,ph);ctx.clip();
 if(o.streams){ctx.lineWidth=.8;ctx.strokeStyle=o.mode==='err'?'rgba(19,41,61,.45)':'rgba(255,255,255,.6)';const ny=o.lower?4:7;for(let j=1;j<=ny;j++)for(let i=1;i<=6;i++){const x=i/7,e=e0+(e1-e0)*j/(ny+1),fw=trace(f,x,e,g,1,e0,e1),cl=fw.length>25&&fw.length<300&&Math.hypot(fw[fw.length-1][0]-x,(fw[fw.length-1][1]-e)*g)<.03,P=cl?fw:trace(f,x,e,g,-1,e0,e1).reverse().concat(fw);if(P.length<3)continue;ctx.beginPath();P.forEach((p,k)=>k?ctx.lineTo(X(p[0]),Y(p[1])):ctx.moveTo(X(p[0]),Y(p[1])));ctx.stroke()}}
 if(o.centres){for(const p of o.refC||[]){if(p.e<e0||p.e>e1)continue;ctx.strokeStyle='#fff';ctx.lineWidth=2;ctx.beginPath();ctx.arc(X(p.x),Y(p.e),7,0,7);ctx.stroke()}
  if(o.own)for(const p of f.centres){if(p.e<e0||p.e>e1)continue;ctx.strokeStyle='#FF3B3B';ctx.lineWidth=3;ctx.beginPath();ctx.moveTo(X(p.x)-7,Y(p.e));ctx.lineTo(X(p.x)+7,Y(p.e));ctx.moveTo(X(p.x),Y(p.e)-7);ctx.lineTo(X(p.x),Y(p.e)+7);ctx.stroke()}}
 ctx.restore();ctx.strokeStyle='#13293D';ctx.lineWidth=1.2;ctx.strokeRect(left,top,pw,ph);if(!o.lower){ctx.strokeStyle='#D9822B';ctx.lineWidth=4;ctx.beginPath();ctx.moveTo(left,top);ctx.lineTo(left+pw,top);ctx.stroke()}
 return {left,top,pw,ph,e0,e1}}
/* bar chart: groups (x labels), series [{name,color,v:[..],lo:[..],hi:[..]}], opts {ylab,log,ymax,ref:[..] (black line per group),fmt} */
function bars(c,groups,series,o={}){const {ctx,w,h}=canvas(c),p={l:70,r:16,t:o.ref?56:38,b:44},ns=series.length,gw=(w-p.l-p.r)/groups.length,bw=Math.min(52,gw*.8/ns);
 const all=series.flatMap(s=>(s.hi||s.v)).concat(o.ref||[]);let ymin=o.log?Math.floor(Math.log10(Math.min(...series.flatMap(s=>s.lo||s.v),...(o.ref||[1e9])))):0,ymax=o.ymax??Math.max(...all)*1.12,step=0;if(o.log)ymax=Math.ceil(Math.log10(Math.max(...all)));else{const raw=ymax/5,p10=10**Math.floor(Math.log10(raw));step=[1,2,2.5,5,10].map(m=>m*p10).find(v=>v>=raw);ymax=Math.ceil(ymax/step-1e-9)*step}
 const Y=v=>{const t=o.log?(Math.log10(Math.max(v,1e-9))-ymin)/(ymax-ymin):(v-ymin)/(ymax-ymin);return h-p.b-t*(h-p.t-p.b)};
 ctx.strokeStyle='#CCD9DF';ctx.lineWidth=1;const ticks=o.log?[...Array(ymax-ymin+1)].map((_,i)=>10**(ymin+i)):[...Array(Math.round(ymax/step)+1)].map((_,i)=>i*step);
 for(const tv of ticks){ctx.beginPath();ctx.moveTo(p.l,Y(tv));ctx.lineTo(w-p.r,Y(tv));ctx.stroke();text(ctx,o.log?(tv>=1?tv.toFixed(0):tv.toExponential(0)):(o.tfmt?o.tfmt(tv):(step<1?tv.toFixed(step<.1?2:1):tv.toFixed(0))),p.l-8,Y(tv),'right',13)}
 ctx.save();ctx.translate(16,(h-p.b+p.t)/2);ctx.rotate(-Math.PI/2);text(ctx,o.ylab||'',0,0,'center',14,'#13293D');ctx.restore();
 groups.forEach((gl,gi)=>{const cx=p.l+gw*(gi+.5);text(ctx,gl,cx,h-p.b+20,'center',15,'#13293D','600');
  series.forEach((s,si)=>{const x=cx+(si-(ns-1)/2)*bw*1.08-bw/2,v=s.v[gi],y=Y(v);ctx.fillStyle=s.color;ctx.fillRect(x,y,bw,h-p.b-y);
   if(s.lo){ctx.strokeStyle='#13293D';ctx.lineWidth=1.3;const xm=x+bw/2;ctx.beginPath();ctx.moveTo(xm,Y(s.lo[gi]));ctx.lineTo(xm,Y(s.hi[gi]));ctx.moveTo(xm-5,Y(s.lo[gi]));ctx.lineTo(xm+5,Y(s.lo[gi]));ctx.moveTo(xm-5,Y(s.hi[gi]));ctx.lineTo(xm+5,Y(s.hi[gi]));ctx.stroke()}
   if(o.vlab)text(ctx,o.fmt?o.fmt(v):v.toFixed(1),x+bw/2,Math.min(y,s.hi?Y(s.hi[gi]):y)-11,'center',13,'#13293D','600')});
  if(o.ref){ctx.strokeStyle='#13293D';ctx.lineWidth=3;const half=ns*bw*.6;ctx.beginPath();ctx.moveTo(cx-half,Y(o.ref[gi]));ctx.lineTo(cx+half,Y(o.ref[gi]));ctx.stroke()}});
 let lx=p.l+4,ly=p.t-19;ctx.font='14px Segoe UI, Arial';for(const s of series.concat(o.ref?[{name:o.refName||'OpenFOAM',color:'#13293D',line:1}]:[])){const tw=ctx.measureText(s.name).width;if(lx+tw+24>w){lx=p.l+4;ly+=20}ctx.fillStyle=s.color;if(s.line)ctx.fillRect(lx,ly-2,16,4);else ctx.fillRect(lx,ly-7,14,14);text(ctx,s.name,lx+20,ly,'left',14,'#13293D');lx+=tw+40}
 if(o.title)text(ctx,o.title,w-p.r,p.t-19,'right',15,'#13293D','700')}
const MET=(m,g,f)=>DATA.metrics.filter(r=>r.m===m&&Math.abs(r.g-g)<1e-6).map(r=>r[f]);
const PAR=(m,g)=>DATA.particles.filter(r=>r.m===m&&Math.abs(r.g-g)<1e-6);
const ser=(f,unit=1,gs=G)=>KEYS.map(k=>({name:NAME[k],color:COL[k],v:gs.map(g=>mean(MET(k,g,f))*unit),lo:gs.map(g=>Math.min(...MET(k,g,f))*unit),hi:gs.map(g=>Math.max(...MET(k,g,f))*unit)}));

