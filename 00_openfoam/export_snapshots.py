import argparse,csv,json,re,math
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('root');p.add_argument('out');p.add_argument('--final-only',action='store_true');a=p.parse_args()
def field(path,vector,n):
 s=path.read_text()
 m=re.search(r'internalField\s+nonuniform\s+List<\w+>\s+(\d+)\s*\((.*?)\)\s*;',s,re.S)
 if m:
  vals=[tuple(map(float,v.split())) for v in re.findall(r'\(([^()]+)\)',m[2])] if vector else list(map(float,m[2].split()))
  if len(vals)!=n or int(m[1])!=n:raise ValueError(path)
  return vals
 m=re.search(r'internalField\s+uniform\s+([^;]+);',s)
 if not m:raise ValueError(path)
 return [tuple(map(float,m[1].strip('() ').split())) if vector else float(m[1])]*n
out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
header=['case','split','H_W','x','y','u','v','speed','p_kinematic','time_s','nx','ny']
with (out/'snapshots.csv').open('w',newline='') as f,(out/'convergence.csv').open('w',newline='') as qc:
 w=csv.writer(f);w.writerow(header);q=csv.writer(qc);q.writerow(['case','cells','final_time_s','velocity_rms_change_m_s','steady_check'])
 for c in sorted(Path(a.root).glob('AR_*')):
  m=json.loads((c/'case.json').read_text());n=m['nx']*m['ny'];H=m['H']
  times=sorted([d for d in c.iterdir() if d.is_dir() and re.fullmatch(r'\d+(?:\.\d+)?',d.name) and (d/'U').exists()],key=lambda d:float(d.name))
  if len(times)<2 or float(times[-1].name)<99.999:raise RuntimeError(f'Incomplete {c}')
  coords=field(times[-1]/'C',True,n)
  last=field(times[-1]/'U',True,n);old=field(times[-2]/'U',True,n)
  delta=math.sqrt(sum((v[0]-u[0])**2+(v[1]-u[1])**2 for v,u in zip(last,old))/n)
  q.writerow([c.name,n,float(times[-1].name),delta,'PASS' if delta<1e-5 else 'REVIEW'])
  for t in times[-1:] if a.final_only else times:
   uv=field(t/'U',True,n);pr=field(t/'p',False,n)
   for (x,y,z),(u,v,wz),prr in zip(coords,uv,pr):
    if not all(map(math.isfinite,(x,y,u,v,prr))):raise ValueError(f'Nonfinite {c}/{t.name}')
    w.writerow([c.name,m['split'],H,x,y,u,v,math.hypot(u,v),prr,float(t.name),m['nx'],m['ny']])
  print(c.name,len(times),'snapshots',flush=True)
