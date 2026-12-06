/* ================= new deck code ================= */
const INK='#1B2430',MUTED='#5B6878',GRID='#E6EAEE',ACC='#B4530F';
const FONT='"Segoe UI", system-ui, Arial';
function tx(ctx,t,x,y,al='left',sz=14,fill=MUTED,wt=''){ctx.font=`${wt} ${sz}px ${FONT}`;ctx.fillStyle=fill;ctx.textAlign=al;ctx.textBaseline='middle';ctx.fillText(t,x,y)}
const TIP=$('tip');
function hook(c){if(c._hooked)return;c._hooked=1;c.addEventListener('mousemove',ev=>{const r=c.getBoundingClientRect(),sx=c.offsetWidth/r.width,x=(ev.clientX-r.left)*sx,y=(ev.clientY-r.top)*sx;const h=(c._hits||[]).find(b=>x>=b.x-3&&x<=b.x+b.w+3&&y>=b.y-6&&y<=b.y1+2);if(h){TIP.innerHTML=h.t;TIP.style.display='block';TIP.style.left=(ev.clientX+14)+'px';TIP.style.top=(ev.clientY-10)+'px'}else TIP.style.display='none'});c.addEventListener('mouseleave',()=>TIP.style.display='none')}
/* grouped bars with min-max whiskers; o:{ylab,ymax,ref,refName,fmt,log,unit} */
function barChart(c,groups,series,o={}){const {ctx,w,h}=canvas(c);hook(c);c._hits=[];const p={l:78,r:18,t:56,b:52},ns=series.length,gw=(w-p.l-p.r)/groups.length,bw=Math.min(64,gw*.74/ns),gap=bw*.14,fmt=o.fmt||(v=>v.toFixed(1));
 const all=series.flatMap(s=>s.hi||s.v).concat(o.ref||[]);let ymin=0,ymax,step,ticks;
 if(o.log){ymin=Math.floor(Math.log10(Math.min(...series.flatMap(s=>s.lo||s.v))));ymax=Math.ceil(Math.log10(Math.max(...all)*1.5));ticks=[...Array(ymax-ymin+1)].map((_,i)=>10**(ymin+i))}
 else{ymax=o.ymax??Math.max(...all)*1.15;const raw=ymax/5,p10=10**Math.floor(Math.log10(raw));step=[1,2,2.5,5,10].map(m=>m*p10).find(v=>v>=raw);ymax=Math.ceil(ymax/step-1e-9)*step;ticks=[...Array(Math.round(ymax/step)+1)].map((_,i)=>i*step)}
 const Y=v=>{const t=o.log?(Math.log10(Math.max(v,1e-12))-ymin)/(ymax-ymin):(v-ymin)/(ymax-ymin);return h-p.b-t*(h-p.t-p.b)};
 ctx.lineWidth=1;for(const tv of ticks){ctx.strokeStyle=tv===0?'#AEB8C2':GRID;ctx.beginPath();ctx.moveTo(p.l,Y(tv));ctx.lineTo(w-p.r,Y(tv));ctx.stroke();tx(ctx,o.log?(tv>=1?tv.toFixed(0):tv>=1e-3?String(+tv.toFixed(3)):tv.toExponential(0)):(step<1?tv.toFixed(step<.1?2:1):tv.toFixed(0)),p.l-10,Y(tv),'right',14)}
 ctx.save();ctx.translate(20,(h-p.b+p.t)/2);ctx.rotate(-Math.PI/2);tx(ctx,o.ylab||'',0,0,'center',15,INK);ctx.restore();
 groups.forEach((gl,gi)=>{const cx=p.l+gw*(gi+.5),tot=ns*bw+(ns-1)*gap;tx(ctx,gl,cx,h-p.b+24,'center',17,INK,'600');
  series.forEach((s,si)=>{const x=cx-tot/2+si*(bw+gap),v=s.v[gi],y=Y(v),y0=Y(o.log?10**ymin:0);ctx.fillStyle=s.color;ctx.beginPath();if(ctx.roundRect)ctx.roundRect(x,y,bw,y0-y,[4,4,0,0]);else ctx.rect(x,y,bw,y0-y);ctx.fill();
   let top=y;if(s.lo){const xm=x+bw/2;ctx.strokeStyle=INK;ctx.lineWidth=1.5;ctx.beginPath();ctx.moveTo(xm,Y(s.lo[gi]));ctx.lineTo(xm,Y(s.hi[gi]));ctx.moveTo(xm-6,Y(s.lo[gi]));ctx.lineTo(xm+6,Y(s.lo[gi]));ctx.moveTo(xm-6,Y(s.hi[gi]));ctx.lineTo(xm+6,Y(s.hi[gi]));ctx.stroke();top=Math.min(y,Y(s.hi[gi]))}
   tx(ctx,fmt(v),x+bw/2,top-12,'center',14,INK,'700');
   c._hits.push({x,w:bw,y:top-20,y1:y0,t:`<b>${s.name}</b> · ${gl}<br>mean ${fmt(v)}${o.unit||''}`+(s.lo?`<br>seeds ${fmt(s.lo[gi])} – ${fmt(s.hi[gi])}`:'')})});
  if(o.ref){const half=tot/2+10;ctx.strokeStyle=INK;ctx.lineWidth=2.5;ctx.setLineDash([7,5]);ctx.beginPath();ctx.moveTo(cx-half,Y(o.ref[gi]));ctx.lineTo(cx+half,Y(o.ref[gi]));ctx.stroke();ctx.setLineDash([])}});
 let lx=p.l,ly=18;for(const s of series.concat(o.ref?[{name:o.refName||'OpenFOAM',color:INK,line:1}]:[])){ctx.font=`15px ${FONT}`;const tw=ctx.measureText(s.name).width;if(lx+tw+30>w){lx=p.l;ly+=22}ctx.fillStyle=s.color;if(s.line){ctx.strokeStyle=INK;ctx.lineWidth=2.5;ctx.setLineDash([7,5]);ctx.beginPath();ctx.moveTo(lx,ly);ctx.lineTo(lx+20,ly);ctx.stroke();ctx.setLineDash([])}else{ctx.beginPath();if(ctx.roundRect)ctx.roundRect(lx,ly-7,14,14,3);else ctx.rect(lx,ly-7,14,14);ctx.fill()}tx(ctx,s.name,lx+(s.line?27:21),ly,'left',15,INK);lx+=tw+(s.line?60:52)}}
const sd=a=>{const m=mean(a);return Math.sqrt(a.reduce((s,x)=>s+(x-m)**2,0)/(a.length-1))};

/* ---------- static SVG figures ---------- */
function shapesSVG(){const el=$('shapesSvg');if(el.innerHTML)return;const S=112,base=330,W=112;let s='',x=10;
 const items=[[0.7,'t'],[1.0,'t'],[1.3,'t'],[1.5,'x'],[1.6,'x'],[1.8,'x']],pos=[];
 items.forEach(([g,r],i)=>{if(i===3)x+=48;pos.push(x);const hgt=g*S,y=base-hgt;
  if(r==='t')s+=`<rect x="${x}" y="${y}" width="${W}" height="${hgt}" fill="#E7EFF9" stroke="#2F6DB5" stroke-width="2.5"/>`;
  else s+=`<rect x="${x}" y="${y}" width="${W}" height="${hgt}" fill="#fff" stroke="#C0392B" stroke-width="2.5" stroke-dasharray="7 5"/><text x="${x+W/2}" y="${y+hgt/2+12}" text-anchor="middle" font-size="40" fill="#C0392B" font-family="Georgia">?</text>`;
  s+=`<line x1="${x}" y1="${y}" x2="${x+W}" y2="${y}" stroke="#B4530F" stroke-width="6"/><text x="${x+W/2}" y="${base+24}" text-anchor="middle" font-size="17" fill="#1B2430" font-weight="600">${g.toFixed(1)}</text>`;x+=W+22});
 s+=`<text x="${pos[0]}" y="22" font-size="17" fill="#2F6DB5" font-weight="700">Training data: 10 shapes, H/W 0.7 – 1.3</text>`;
 s+=`<text x="${pos[3]}" y="22" font-size="17" fill="#C0392B" font-weight="700">Unseen test shapes</text><text x="${pos[3]}" y="44" font-size="15" fill="#5B6878">up to 38 % taller than any training shape</text>`;
 s+=`<line x1="${pos[3]-34}" y1="60" x2="${pos[3]-34}" y2="${base}" stroke="#C9D2DB" stroke-dasharray="4 6" stroke-width="2"/><text x="${(pos[0]+pos[5]+W)/2}" y="${base+50}" text-anchor="middle" font-size="15" fill="#5B6878">H/W (cavity height ÷ width), drawn to scale; orange = moving lid</text>`;
 el.innerHTML=s}
function hwSVG(){const el=$('hwSvg');if(el.innerHTML)return;const X=g=>40+(g-.6)/1.45*920;let s='';
 s+=`<rect x="${X(.7)}" y="104" width="${X(2.0)-X(.7)}" height="12" rx="6" fill="#EADFF5"/><text x="${X(2.0)}" y="138" text-anchor="end" font-size="15" fill="#7A4FB0" font-weight="600">physics points of PINN and ψ-PINN: H/W 0.7 – 2.0 (no CFD data needed)</text>`;
 s+=`<line x1="${X(.6)}" y1="70" x2="${X(2.05)}" y2="70" stroke="#5B6878" stroke-width="2"/>`;
 for(let g=.6;g<=2.001;g+=.1)s+=`<line x1="${X(g)}" y1="64" x2="${X(g)}" y2="76" stroke="#5B6878"/><text x="${X(g)}" y="96" text-anchor="middle" font-size="15" fill="#5B6878">${g.toFixed(1)}</text>`;
 for(const g of [.7,.8,.85,.95,1,1.05,1.15,1.2,1.25,1.3])s+=`<circle cx="${X(g)}" cy="70" r="9" fill="#2F6DB5"/>`;
 for(const g of [.9,1.1,1.35])s+=`<circle cx="${X(g)}" cy="70" r="9" fill="#E3B23C" stroke="#B7860B" stroke-width="2"/>`;
 for(const g of [1.5,1.6,1.8])s+=`<rect x="${X(g)-10}" y="60" width="20" height="20" fill="#C0392B" transform="rotate(45 ${X(g)} 70)"/>`;
 s+=`<circle cx="50" cy="22" r="8" fill="#2F6DB5"/><text x="64" y="27" font-size="16" fill="#1B2430">training</text><circle cx="170" cy="22" r="8" fill="#E3B23C" stroke="#B7860B" stroke-width="2"/><text x="184" y="27" font-size="16" fill="#1B2430">validation</text><rect x="303" y="14" width="15" height="15" fill="#C0392B" transform="rotate(45 310 22)"/><text x="324" y="27" font-size="16" fill="#1B2430">test (unseen)</text><text x="${X(2.05)}" y="27" text-anchor="end" font-size="16" fill="#5B6878">H/W</text>`;
 el.innerHTML=s}
function netSVG(){const el=$('netSvg');if(el.innerHTML)return;const B=[[0,175,'inputs','x, y, H/W'],[235,300,'scaled to about ±1','z = (2x−1, 2y/H−1, (H/W−1)/0.2)'],[600,230,'network','4 layers × 96, tanh'],[895,155,'raw outputs','N_u, N_v (, p)'],[1115,335,'hard walls','u = 4x(1−x)·N_u,  v = 4η(1−η)·N_v']];let s='<defs><marker id="an" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" orient="auto"><path d="M0,0L10,5L0,10z" fill="#5B6878"/></marker></defs>';
 B.forEach(([x,w,a,b],i)=>{s+=`<rect x="${x}" y="30" width="${w}" height="92" rx="12" fill="${i===2?'#EEF1F5':'#F4F6F8'}" stroke="#D5DCE3"/><text x="${x+w/2}" y="64" text-anchor="middle" font-size="18" font-weight="700" fill="#1B2430">${a}</text><text x="${x+w/2}" y="96" text-anchor="middle" font-size="17" fill="#1B2430" font-family="Cambria Math,Cambria,serif">${b.replace(/_u/g,'<tspan baseline-shift="sub" font-size="12">u</tspan>').replace(/_v/g,'<tspan baseline-shift="sub" font-size="12">v</tspan>')}</text>`;if(i<B.length-1)s+=`<line x1="${x+w+6}" y1="76" x2="${B[i+1][0]-6}" y2="76" stroke="#5B6878" stroke-width="2" marker-end="url(#an)"/>`});
 s+=`<text x="1282" y="148" text-anchor="middle" font-size="15" fill="#B4530F" font-weight="600">η = y/H · zero normal velocity on every wall</text><text x="87" y="148" text-anchor="middle" font-size="15" fill="#5B6878">the shape is an input</text>`;
 el.innerHTML=s}

/* ---------- background flow slide ---------- */
function drawCbar(){const c=$('cbar'),{ctx,w,h}=canvas(c),L=250,R=w-250,y=10,hh=14;for(let i=0;i<R-L;i++){const v=-4+4*i/(R-L),rgb=color(v,-4,0,CIV);ctx.fillStyle=`rgb(${rgb})`;ctx.fillRect(L+i,y,1.5,hh)}
 ctx.strokeStyle='#AEB8C2';ctx.strokeRect(L,y,R-L,hh);[['0.1 mm/s',-4],['1 mm/s',-3],['1 cm/s',-2],['10 cm/s',-1],['1 m/s',0]].forEach(([t,v])=>tx(ctx,t,L+(v+4)/4*(R-L),y+hh+13,'center',14,INK));tx(ctx,'speed |u| (log scale)',L-14,y+hh/2,'right',14,INK,'600')}
function drawBg(){const el=$('bgPanels');if(!el.innerHTML)el.innerHTML=G.map(g=>`<div class="panel"><div class="ph">H/W ${g}</div><canvas id="BG_${g*10}"></canvas><div class="pf" id="BGf_${g*10}"></div></div>`).join('');
 for(const g of G){const f=field('cfd',g,0);drawField($('BG_'+g*10),f,{lower:false,mode:'speed',streams:true,centres:true,refC:f.centres,own:false});const lc=f.centres.filter(p=>p.e<.5).sort((a,b)=>b.e-a.e)[0];$('BGf_'+g*10).innerHTML=`lower vortex centre at y = <b>${(lc.e*g).toFixed(2)} m</b>`}drawCbar()}

/* ---------- charts ---------- */
const GL=['H/W 1.5','H/W 1.6','H/W 1.8'];
function drawRmse(){barChart($('cRmse'),GL,ser('rmse',1000),{ylab:'velocity RMSE (mm/s)',unit:' mm/s'})}
function drawVal(){const V=[.9,1.1,1.35,1.8];barChart($('cVal'),['val 0.9','val 1.1','val 1.35','test 1.8'],ser('rmse',1000,V),{ylab:'velocity RMSE (mm/s)',unit:' mm/s'})}
let lowMetric='slow';
function drawLow(){const L={slow:'error where |u| < 1 cm/s (mm/s)',corners:'error in the bottom corners (mm/s)',lower:'error in the whole lower-cavity box (mm/s)'};barChart($('cLow'),GL,ser(lowMetric,1000),{ylab:L[lowMetric],unit:' mm/s'});
 $('lowCtl').innerHTML='Region: '+Object.entries({slow:'Slow flow (|u| < 1 cm/s)',corners:'Bottom corners',lower:'Whole lower-cavity box'}).map(([k,l])=>`<button class="btn${k===lowMetric?' on':''}" data-k="${k}">${l}</button>`).join('');$('lowCtl').querySelectorAll('button').forEach(b=>b.onclick=()=>{lowMetric=b.dataset.k;drawLow()});
 const dv=KEYS.map(k=>mean(G.flatMap(g=>MET(k,g,'div'))));$('divMlp').textContent=dv[0].toFixed(3);$('divPinn').textContent=dv[1].toFixed(3);$('divPsi').textContent=dv[2].toFixed(4)}
function drawPart(){const s=KEYS.map(k=>({name:NAME[k],color:COL[k],v:G.map(g=>mean(PAR(k,g).map(r=>r.unev))),lo:G.map(g=>Math.min(...PAR(k,g).map(r=>r.unev))),hi:G.map(g=>Math.max(...PAR(k,g).map(r=>r.unev)))}));
 barChart($('cPart'),['1.5','1.6','1.8'],s,{ylab:'particle unevenness after 100 s',ref:G.map(g=>PAR('cfd',g)[0].unev),refName:'OpenFOAM',fmt:x=>x.toFixed(2)})}
const LVF={mlp96:0,pinn96:1,psi:7};
function score(){const cols=[
 ['RMSE 1.5<br>(mm/s)',k=>mean(MET(k,1.5,'rmse'))*1000,1,'lo'],['RMSE 1.6',k=>mean(MET(k,1.6,'rmse'))*1000,1,'lo'],['RMSE 1.8',k=>mean(MET(k,1.8,'rmse'))*1000,1,'lo'],
 ['Slow flow<br>(mm/s)',k=>mean(G.flatMap(g=>MET(k,g,'slow')))*1000,1,'lo'],['Corners<br>(mm/s)',k=>mean(G.flatMap(g=>MET(k,g,'corners')))*1000,1,'lo'],
 ['Lower vortex<br>found',k=>LVF[k],0,'hi','/9'],['Divergence<br>(1/s)',k=>mean(G.flatMap(g=>MET(k,g,'div'))),4,'lo'],
 ['Particles<br>(OpenFOAM ≈ 0.5)',k=>mean(G.flatMap(g=>PAR(k,g).map(r=>r.unev))),2,'half'],['Seed spread<br>RMSE 1.8 (mm/s)',k=>sd(MET(k,1.8,'rmse').map(x=>x*1000)),1,'lo']];
 const V=KEYS.map(k=>cols.map(c=>c[1](k))),bad=(j,v)=>cols[j][3]==='hi'?-v:cols[j][3]==='half'?Math.abs(v-.5):v;
 let h='<tr><th>Model</th>'+cols.map(c=>`<th>${c[0]}</th>`).join('')+'</tr>';
 KEYS.forEach((k,i)=>{h+=`<tr><td><span class="chip ch-${k==='mlp96'?'mlp':k==='pinn96'?'pinn':'psi'}">${NAME[k]}</span></td>`;cols.forEach((c,j)=>{const rank=V.filter(r=>bad(j,r[j])<bad(j,V[i][j])-1e-12).length,bg=['#F6E3D2','#FBF3EC','#fff'][rank];h+=`<td style="background:${bg};font-weight:${rank?400:800};color:${rank?'#2A3441':INK}">${V[i][j].toFixed(c[2])}${c[4]||''}</td>`});h+='</tr>'});$('score').innerHTML=h}

/* ---------- live fields ---------- */
const FS={g:1.6,seed:0,mode:'speed'};
function mkPanels(el,pre,keys){el.innerHTML=keys.map(k=>`<div class="panel"><div class="ph"><i style="background:${COL[k]}"></i>${NAME[k]}${k==='cfd'?' <span style="font-weight:400;color:#5B6878;font-size:14px">(reference)</span>':''}</div><canvas id="${pre}_${k}"></canvas><div class="pf" id="${pre}f_${k}"></div></div>`).join('')}
function fCtl(){const b=(k,v,l)=>`<button class="btn${FS[k]===v?' on':''}" data-k="${k}" data-v="${v}">${l}</button>`;
 $('fCtl').innerHTML='Shape '+G.map(g=>b('g',g,'H/W '+g)).join('')+'<span class="sep"></span>Seed '+[0,1,2].map(s=>b('seed',s,s)).join('')+'<span class="sep"></span>Colour '+b('mode','speed','speed')+b('mode','err','error vs OpenFOAM')+'<span class="sep"></span><span>'+(FS.mode==='err'?'colour = |u − u<sub>CFD</sub>|: white &lt; 0.5 mm/s, dark purple &gt; 10 cm/s':'lower half of the cavity, computed live from the trained networks')+'</span>';
 $('fCtl').querySelectorAll('button').forEach(x=>x.onclick=()=>{const k=x.dataset.k;FS[k]=k==='mode'?x.dataset.v:+x.dataset.v;fCtl();drawFields()})}
function drawFields(){const cf=field('cfd',FS.g,0),lc=cf.centres.filter(p=>p.e<.5).sort((a,b)=>b.e-a.e)[0];
 for(const k of ['cfd',...KEYS]){const f=k==='cfd'?cf:field(k,FS.g,FS.seed);drawField($('F_'+k),f,{lower:true,mode:FS.mode,ref:k==='cfd'?null:cf.uv,streams:true,centres:true,refC:cf.centres,own:k!=='cfd'});
  if(k==='cfd'){$('Ff_'+k).innerHTML=`lower vortex at (${lc.x.toFixed(2)}, ${(lc.e*FS.g).toFixed(2)}) m`;continue}
  const ds=f.centres.filter(p=>p.e<.5).map(p=>Math.hypot(p.x-lc.x,(p.e-lc.e)*FS.g)),dm=ds.length?Math.min(...ds):null;
  $('Ff_'+k).innerHTML=`lower-box error <b>${(f.lower*1000).toFixed(1)}</b> mm/s<br>nearest centre: ${dm===null?'<b style="color:#C0392B">no lower vortex</b>':`<b style="color:${dm<=.1?'#047857':'#C0392B'}">${dm.toFixed(2)} m off</b>`}`}}

/* ---------- particles ---------- */
const PS={g:1.8,seed:0,on:false,t:0,pos:{},base:{},rect:{},last:0,frame:0};const PK=['cfd',...KEYS];
function pCtl(){$('pCtl').innerHTML='Shape '+G.map(g=>`<button class="btn${PS.g===g?' on':''}" data-g="${g}">H/W ${g}</button>`).join('')+'<span class="sep"></span>Seed '+[0,1,2].map(s=>`<button class="btn${PS.seed===s?' on':''}" data-s="${s}">${s}</button>`).join('')+`<span class="sep"></span><button class="btn go" id="pPlay">${PS.on?'❚❚ Pause':PS.t>=100?'✓ 100 s done':PS.t>0?'▶ Resume':'▶ Release 2 000 particles'}</button> <button class="btn" id="pReset">Reset</button><span id="pT" style="font-size:20px;font-weight:700;color:#1B2430;margin-left:14px">t = ${PS.t.toFixed(0)} s</span>`;
 $('pCtl').querySelectorAll('button[data-g]').forEach(b=>b.onclick=()=>{PS.g=+b.dataset.g;resetP();pCtl()});$('pCtl').querySelectorAll('button[data-s]').forEach(b=>b.onclick=()=>{PS.seed=+b.dataset.s;resetP();pCtl()});
 $('pPlay').onclick=()=>{if(PS.t>=100)return;PS.on=!PS.on;PS.last=0;pCtl();if(PS.on)requestAnimationFrame(tickP)};$('pReset').onclick=()=>{resetP();pCtl()}}
function seedP(){const N=2000,g=PS.g,nx=Math.round(Math.sqrt(N/g)),ne=Math.round(N/nx);let r=12345;const rnd=()=>{r=(r*1103515245+12345)%2147483648;return r/2147483648};const x=new Float32Array(nx*ne),e=new Float32Array(nx*ne);let k=0;
 for(let j=0;j<ne;j++)for(let i=0;i<nx;i++){x[k]=clamp((i+rnd())/nx,.003,.997);e[k]=clamp((j+rnd())/ne,.003,.997);k++}for(const key of PK)PS.pos[key]={x:x.slice(),e:e.slice()}}
function resetP(){PS.on=false;PS.t=0;seedP();drawPBase();drawParticles();measureP()}
function drawPBase(){const cf=field('cfd',PS.g,0);for(const k of PK){const c=$('P_'+k),f=k==='cfd'?cf:field(k,PS.g,PS.seed);PS.rect[k]=drawField(c,f,{lower:false,mode:'speed',dim:true});const b=PS.base[k]||(PS.base[k]=document.createElement('canvas'));b.width=c.width;b.height=c.height;const bc=b.getContext('2d');bc.clearRect(0,0,b.width,b.height);bc.drawImage(c,0,0)}}
function advP(dt){const g=PS.g;for(const k of PK){const f=field(k,PS.g,k==='cfd'?0:PS.seed),p=PS.pos[k],X=p.x,E=p.e;for(let i=0;i<X.length;i++){const x=X[i],e=E[i],q=sample(f,x,e),mx=clamp(x+.5*dt*q[0],.0005,.9995),me=clamp(e+.5*dt*q[1]/g,.0005,.9995),q2=sample(f,mx,me);X[i]=clamp(x+dt*q2[0],.0005,.9995);E[i]=clamp(e+dt*q2[1]/g,.0005,.9995)}}PS.t+=dt}
function drawParticles(){for(const k of PK){const c=$('P_'+k),b=PS.base[k],r=PS.rect[k];if(!b||!r)continue;const ctx=c.getContext('2d'),d=c.width/c.offsetWidth;ctx.setTransform(1,0,0,1,0,0);ctx.clearRect(0,0,c.width,c.height);ctx.drawImage(b,0,0);ctx.setTransform(d,0,0,d,0,0);ctx.fillStyle=INK;const p=PS.pos[k];for(let i=0;i<p.x.length;i++)ctx.fillRect(r.left+p.x[i]*r.pw-1,r.top+(1-p.e[i])*r.ph-1,2.2,2.2)}}
function measureP(){const g=PS.g,bx=10,be=Math.round(10*g);for(const k of PK){const p=PS.pos[k],c=new Float32Array(bx*be);for(let i=0;i<p.x.length;i++)c[Math.min(be-1,Math.floor(p.e[i]*be))*bx+Math.min(bx-1,Math.floor(p.x[i]*bx))]++;const m=p.x.length/c.length;let v=0,em=0;for(const z of c){v+=(z-m)**2;if(z<.25*m)em++}
 $('Pf_'+k).innerHTML=`unevenness <b>${(Math.sqrt(v/c.length)/m).toFixed(2)}</b><br>emptied <b>${Math.round(100*em/c.length)} %</b> of the cavity`}}
let PSL=-1;
function tickP(now){if(!PS.on||cur!==PSL)return;const el=Math.min((now-(PS.last||now))/1000,.05);PS.last=now;const dt=el*12,n=Math.max(1,Math.ceil(dt/.05));for(let i=0;i<n;i++)advP(dt/n);drawParticles();if(++PS.frame%8===0){measureP();const t=$('pT');if(t)t.textContent='t = '+PS.t.toFixed(0)+' s'}
 if(PS.t>=100){PS.t=100;PS.on=false;measureP();pCtl();return}requestAnimationFrame(tickP)}

/* ---------- title animation ---------- */
const TA={pts:null,f:null};
function titleAnim(){const c=$('titleCanvas');if(!TA.f){TA.f={n:NG,g:1.5,uv:REF['1.50']};TA.pts=[...Array(1100)].map(()=>[Math.random(),Math.random()])}
 if(c.width!==640){c.width=640;c.height=900}const ctx=c.getContext('2d');ctx.fillStyle='rgba(20,32,44,.13)';ctx.fillRect(0,0,640,900);const g=1.5,ph=780,sc=ph/g,left=(640-sc)/2,top=(900-ph)/2;
 ctx.fillStyle='rgba(243,179,126,.9)';for(const p of TA.pts){const q=sample(TA.f,p[0],p[1]);p[0]=clamp(p[0]+q[0]*.03,0,1);p[1]=clamp(p[1]+q[1]*.03/g,0,1);if(Math.random()<.004){p[0]=Math.random();p[1]=Math.random()}ctx.fillRect(left+p[0]*sc,top+(1-p[1])*ph,2,2)}
 if(cur===0)requestAnimationFrame(titleAnim)}

/* ---------- deck navigation ---------- */
const slides=[...document.querySelectorAll('.slide')];let cur=0;const SECS=['Question','Background','Setup','Methods','Results','Analysis','Outlook'];
PSL=slides.findIndex(s=>s.querySelector('#pPanels'));const FSL=slides.findIndex(s=>s.querySelector('#fPanels'));
slides.forEach((s,i)=>{if(s.classList.contains('dark'))return;s.insertAdjacentHTML('afterbegin',`<div class="track">${SECS.map(x=>`<span class="${x===s.dataset.sec?'on':''}">${x}</span>`).join('')}</div>`);s.insertAdjacentHTML('beforeend',`<div class="foot"><span>MECH 798M · Physics-informed networks for unseen cavity shapes</span><span>${i+1} / ${slides.length}</span></div>`)});
const INIT={};let notesOn=false;
function showNotes(){const n=$('notes'),a=slides[cur].querySelector('aside.notes');n.style.display=notesOn?'block':'none';n.innerHTML=a?a.innerHTML:'<p>No notes.</p>'}
function enter(i){const s=slides[i];
 if(s.querySelector('#titleCanvas'))requestAnimationFrame(titleAnim);
 if(s.querySelector('#shapesSvg'))shapesSVG();
 if(s.querySelector('#hwSvg'))hwSVG();
 if(s.querySelector('#netSvg'))netSVG();
 if(s.querySelector('#bgPanels'))setTimeout(drawBg,20);
 if(s.querySelector('#cRmse'))drawRmse();
 if(s.querySelector('#cVal'))drawVal();
 if(s.querySelector('#cLow'))drawLow();
 if(s.querySelector('#score'))score();
 if(i===FSL){if(!INIT.f){mkPanels($('fPanels'),'F',['cfd',...KEYS]);INIT.f=1}fCtl();setTimeout(drawFields,30)}
 if(i===PSL){if(!INIT.p){mkPanels($('pPanels'),'P',PK);INIT.p=1;setTimeout(()=>{resetP();pCtl();drawPart()},30)}else setTimeout(()=>{drawPBase();drawParticles();measureP();drawPart();pCtl()},30)}
 showNotes()}
function show(i){cur=clamp(i,0,slides.length-1);slides.forEach((s,k)=>s.classList.toggle('active',k===cur));$('cnt').textContent=(cur+1)+' / '+slides.length;$('bar').style.width=(100*(cur+1)/slides.length)+'%';try{history.replaceState(null,'','#'+(cur+1))}catch(e){}TIP.style.display='none';enter(cur)}
function fit(){const s=Math.min(innerWidth/1600,innerHeight/900);$('stage').style.transform=`translate(-50%,-50%) scale(${s})`;enter(cur)}
addEventListener('resize',()=>{clearTimeout(window._rt);window._rt=setTimeout(fit,150)});
addEventListener('keydown',e=>{if(['ArrowRight','PageDown',' '].includes(e.key)){e.preventDefault();show(cur+1)}else if(['ArrowLeft','PageUp'].includes(e.key)){e.preventDefault();show(cur-1)}else if(e.key==='Home')show(0);else if(e.key==='End')show(slides.length-1);else if(e.key==='f'||e.key==='F'){document.fullscreenElement?document.exitFullscreen():document.documentElement.requestFullscreen?.()}else if(e.key==='n'||e.key==='N'){notesOn=!notesOn;showNotes()}});
$('prev').onclick=()=>show(cur-1);$('next').onclick=()=>show(cur+1);$('nb').onclick=()=>{notesOn=!notesOn;showNotes()};$('fs').onclick=()=>document.fullscreenElement?document.exitFullscreen():document.documentElement.requestFullscreen?.();
fit();show(Math.max(0,(parseInt(location.hash.slice(1))||1)-1));
window.PRES={show,FS,PS,field,notes:()=>{notesOn=!notesOn;showNotes()}};
