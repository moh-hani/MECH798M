const fs=require('fs');const html=fs.readFileSync('template_final.html','utf8');
const DATA=JSON.parse(fs.readFileSync('payload_final2.json','utf8'));const T=JSON.parse(fs.readFileSync('testvec_final2.json','utf8'));
const dec=b=>{const buf=Buffer.from(b,'base64');return new Float32Array(buf.buffer.slice(buf.byteOffset,buf.byteOffset+buf.length))};
const clamp=(x,a,b)=>Math.max(a,Math.min(b,x));const ORDER=['mlp96','pinn96','psi','hybrid'];
const M={};for(const k of ORDER){const m=DATA.models[k];M[k]={kind:m.kind,hard:m.hard,seeds:m.seeds.map(L=>L.map(l=>({i:l.i,o:l.o,w:dec(l.w),b:dec(l.b)})))}}
const BL={ars:DATA.blend.ars,n:DATA.blend.n,uv:dec(DATA.blend.uv)};let S={seed:0};
eval(html.slice(html.indexOf('/* ---------- networks'),html.indexOf('function grid(')));
for(const k of ORDER)for(let s=0;s<3;s++){let e=0;T.P.forEach((p,i)=>{const g=p[2],q=predict(k,p[0],p[1]/g,g,s);e=Math.max(e,Math.abs(q[0]-T[k][s][i][0]),Math.abs(q[1]-T[k][s][i][1]))});console.log(k,s,e.toExponential(2))}
