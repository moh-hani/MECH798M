from pathlib import Path
import argparse,csv,json,re,math
p=argparse.ArgumentParser()
p.add_argument('--root',default='cases')
p.add_argument('--output',default='results')
a=p.parse_args()
out=Path(a.output);out.mkdir(exist_ok=True,parents=True)
def field(path,vector,n):
    s=path.read_text()
    m=re.search(r'internalField\s+nonuniform\s+List<\w+>\s+(\d+)\s*\((.*?)\)\s*;',s,re.S)
    if m:
        vals=[tuple(map(float,v.split())) for v in re.findall(r'\(([^()]+)\)',m[2])] if vector else list(map(float,m[2].split()))
        if len(vals)!=n or int(m[1])!=n: raise ValueError(path)
        return vals
    m=re.search(r'internalField\s+uniform\s+([^;]+);',s)
    if not m: raise ValueError(path)
    return [tuple(map(float,m[1].strip('() ').split())) if vector else float(m[1])]*n
header=['case','split','H_W','x','y','x_W','y_H','u','v','speed','p_kinematic','time_s']
allrows=[]; quality=[]
for c in sorted(Path(a.root).glob('AR_*')):
    m=json.loads((c/'case.json').read_text()); n=m['nx']*m['ny']
    times=sorted((d for d in c.iterdir() if d.is_dir() and re.fullmatch(r'\d+(?:\.\d+)?',d.name) and (d/'U').exists()),key=lambda d:float(d.name))
    if len(times)<2 or float(times[-1].name)<99.999: raise RuntimeError(f'Incomplete run {c}')
    t=times[-1]; u=field(t/'U',True,n); old=field(times[-2]/'U',True,n); coords=field(t/'C',True,n); pres=field(t/'p',False,n)
    change=math.sqrt(sum((v[0]-w[0])**2+(v[1]-w[1])**2 for v,w in zip(u,old))/n)
    rows=[[c.name,m['split'],m['H']/m['W'],x,y,x/m['W'],y/m['H'],v[0],v[1],math.hypot(v[0],v[1]),pr,float(t.name)] for (x,y,z),v,pr in zip(coords,u,pres)]
    if not all(math.isfinite(v) for row in rows for v in row[2:]): raise ValueError('Non-finite result')
    rows.sort(key=lambda r:(r[4],r[3]))
    with (out/f'{c.name}.csv').open('w',newline='') as f: csv.writer(f).writerows([header]+rows)
    allrows+=rows;quality.append([c.name,n,float(t.name),change,'PASS' if change<1e-5 else 'REVIEW'])
if len(quality)!=6: raise RuntimeError('Expected six cases')
for split in ['all','train','validation','test']:
    with (out/f'{split}.csv').open('w',newline='') as f: csv.writer(f).writerows([header]+[r for r in allrows if split=='all' or r[1]==split])
with (out/'convergence.csv').open('w',newline='') as f: csv.writer(f).writerows([['case','cells','final_time_s','velocity_rms_change_m_s','steady_check']]+quality)
print('Exported',len(allrows),'cell-center records. Review convergence.csv before training.')
