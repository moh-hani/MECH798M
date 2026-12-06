"""Compare OpenFOAM, the V5 lower-region PINN and the V6 stream-function PINN on held-out geometries.

python evaluate_v6_plus.py data/snapshots.csv --v6 runs_plus [--v5 <folder with seed*/V5_PINN.mat>] [--geometries 1.5 1.6 1.8]
Each of --v6/--v5 holds seed0, seed1, ... sub-folders (V6_PINN.pt resp. V5_PINN.mat).
"""
import os
os.environ['OMP_NUM_THREADS'] = '2'
import argparse
from pathlib import Path
import numpy as np, pandas as pd, torch
from scipy.io import loadmat
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from vortex_tools import grid_centers, region, lower_region, corner_masks, predict_v5
from train_v6_plus import StreamNet, predict_uv

p = argparse.ArgumentParser()
p.add_argument('snapshots', type=Path); p.add_argument('--v6', type=Path, required=True)
p.add_argument('--v5', type=Path, default=None); p.add_argument('--geometries', type=float, nargs='*', default=[1.5, 1.6, 1.8])
p.add_argument('--out', type=Path, default=Path(__file__).resolve().parent / 'results'); a = p.parse_args()
a.out.mkdir(exist_ok=True, parents=True)


def load_v6(path):
    ck = torch.load(path, map_location='cpu', weights_only=False); m = StreamNet(**ck['cfg']); m.load_state_dict(ck['state']); return m.eval()


models = []   # (name, seed, callable(points)->velocity)
for seed_dir in sorted(a.v6.glob('seed*')):
    m = load_v6(seed_dir / 'V6_PINN.pt')
    models.append(('V6 PINN', int(seed_dir.name[4:]), lambda pts, m=m: predict_uv(m, torch.tensor(pts, dtype=torch.float32)).numpy()))
if a.v5:
    for seed_dir in sorted(a.v5.glob('seed*')):
        if (seed_dir / 'V5_PINN.mat').exists():
            w = loadmat(seed_dir / 'V5_PINN.mat')
            models.append(('V5 PINN', int(seed_dir.name[4:]), lambda pts, w=w: predict_v5(pts, w)[:, :2]))


def fd_div(fn, pts, h=.002):
    dx, dy = np.array([h, 0, 0]), np.array([0, h, 0])
    return (fn(pts + dx)[:, 0] - fn(pts - dx)[:, 0] + fn(pts + dy)[:, 1] - fn(pts - dy)[:, 1]) / (2 * h)


d = pd.read_csv(a.snapshots); d = d[np.isclose(d.time_s, 100) & d.H_W.isin(a.geometries)]
records, matches, centers = [], [], []
for g, df in d.groupby('H_W'):
    df = df.sort_values(['y', 'x']); x, y = df.x.unique(), df.y.unique(); shape = (len(y), len(x), 2)
    pts = df[['x', 'y', 'H_W']].to_numpy(); ref = df[['u', 'v']].to_numpy()
    lower = lower_region(pts); left, right = corner_masks(pts)
    ref_c = grid_centers(x, y, ref.reshape(shape)); fields = [('OpenFOAM', ref, ref_c)]
    for h in ref_c: centers.append(dict(H_W=g, model='OpenFOAM', seed=-1, region=region(h['x'], h['y'], g), **h))
    for name, seed, fn in models:
        vel = fn(pts); err = ((vel - ref) ** 2).sum(1)
        records.append(dict(H_W=g, model=name, seed=seed, vector_rmse=np.sqrt(err.mean()), lower_region_rmse=np.sqrt(err[lower].mean()),
                            left_corner_rmse=np.sqrt(err[left].mean()), right_corner_rmse=np.sqrt(err[right].mean()),
                            rel_l2_pct=100 * np.linalg.norm(vel - ref) / np.linalg.norm(ref), div_rms=np.sqrt(np.mean(fd_div(fn, pts) ** 2))))
        found = grid_centers(x, y, vel.reshape(shape))
        for h in found: centers.append(dict(H_W=g, model=name, seed=seed, region=region(h['x'], h['y'], g), **h))
        if seed == 0: fields.append((name, vel, found))
        unused = set(range(len(found)))
        for h in ref_c:
            area = region(h['x'], h['y'], g)
            opts = [i for i in unused if found[i]['rotation'] == h['rotation'] and region(found[i]['x'], found[i]['y'], g) == area]
            dist = lambda i: np.hypot(found[i]['x'] - h['x'], found[i]['y'] - h['y'])
            i = min(opts, key=dist) if opts else None
            if i is not None: unused.remove(i)
            matches.append(dict(H_W=g, model=name, seed=seed, region=area, rotation=h['rotation'], status='matched' if i is not None else 'missing',
                                center_error_m=dist(i) if i is not None else np.nan))
        for i in unused:
            matches.append(dict(H_W=g, model=name, seed=seed, region=region(found[i]['x'], found[i]['y'], g), rotation=found[i]['rotation'], status='extra'))
    fig, axes = plt.subplots(1, len(fields), figsize=(3.6 * len(fields), 6), layout='constrained')
    for ax, (name, vel, hits) in zip(axes, fields):
        z = vel.reshape(shape)
        r = ax.pcolormesh(x, y, np.linalg.norm(z, axis=2), vmin=0, vmax=.4, cmap='viridis', shading='auto')
        ax.streamplot(x, y, z[:, :, 0], z[:, :, 1], color='white', linewidth=.6, density=1.3, arrowsize=.7)
        for h in hits: ax.scatter(h['x'], h['y'], marker='+', s=65, c='#ffbb55')
        ax.set(title=name, aspect='equal', xlim=(0, 1), ylim=(0, g), xlabel='x (m)', ylabel='y (m)')
    fig.colorbar(r, ax=axes, label='Speed (m/s), saturated above 0.4', shrink=.68)
    fig.suptitle(f'H/W = {g:g} | Seed 0 | + = detected rotation centres'); fig.savefig(a.out / f'Vortex_Comparison_AR{g:g}.png', dpi=160); plt.close(fig)

t = pd.DataFrame(records); t.to_csv(a.out / 'per_seed_metrics.csv', index=False)
s = t.groupby(['H_W', 'model']).agg(['mean', 'std']).drop(columns='seed'); s.columns = ['_'.join(c) for c in s.columns]; s.to_csv(a.out / 'summary_metrics.csv')
m = pd.DataFrame(matches); m.to_csv(a.out / 'vortex_matches.csv', index=False); pd.DataFrame(centers).to_csv(a.out / 'vortex_centers.csv', index=False)
pd.set_option('display.width', 200)
print(s[['vector_rmse_mean', 'lower_region_rmse_mean', 'left_corner_rmse_mean', 'right_corner_rmse_mean', 'div_rms_mean']].to_string(float_format='%.4f'))
cnt = m.groupby(['model', 'H_W', 'status']).size().unstack(fill_value=0)
for c in ['matched', 'missing', 'extra']:
    if c not in cnt: cnt[c] = 0
print(cnt[['matched', 'missing', 'extra']].to_string())
print('mean centre error [m] (matched):'); print(m[m.status == 'matched'].groupby('model').center_error_m.mean().to_string())
