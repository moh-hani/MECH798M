import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.colors import SymLogNorm
from train_v6_plus import StreamNet, predict_uv
from time import perf_counter
import sys
from pathlib import Path

def _load_pinn(path):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    model = StreamNet(**checkpoint['cfg'])
    model.load_state_dict(checkpoint['state'])
    return model.eval()
from vortex_tools import grid_centers, lower_region

torch.set_num_threads(2)
g = float(sys.argv[1])
frame = pd.read_csv('data/V5A_reference_predictions.csv')
frame = frame[np.isclose(frame.H_W, g)].sort_values(['y', 'x'])
reference = pd.read_csv('data/snapshots.csv')
reference = reference[np.isclose(reference.H_W, g)].sort_values(['y', 'x'])
pts = reference[['x', 'y', 'H_W']].to_numpy()
np.testing.assert_allclose(frame[['x', 'y', 'H_W']], pts)
np.testing.assert_allclose(frame[['u', 'v']], reference[['u', 'v']])
x, y = reference.x.unique(), reference.y.unique()
shape = (len(y), len(x), 2)
ref = reference[['u', 'v']].to_numpy()
model = _load_pinn('runs/seed0/V6_PINN.pt')
inputs = torch.tensor(pts, dtype=torch.float32)
predict_uv(model, inputs)
timings = []
for _ in range(15):
    start = perf_counter()
    pred = predict_uv(model, inputs).numpy()
    timings.append(perf_counter() - start)
print(f'Median inference on {len(inputs)} points: {1000*np.median(timings):.2f} ms', flush=True)
previous = frame[['V5A_u', 'V5A_v']].to_numpy()
low = lower_region(pts)
crop = y < .52 * g

fig, axes = plt.subplots(2, 3, figsize=(11.4, 10.2), height_ratios=[1.85, 1],
                         layout='constrained')
for col, (name, uv) in enumerate(zip(
        ('OpenFOAM CFD', 'Previous V5A PINN', 'V6+ Streamfunction PINN'), (ref, previous, pred))):
    uv2 = uv.reshape(shape)
    hits = grid_centers(x, y, uv2)
    error = np.linalg.norm(uv-ref, axis=1)
    full_rmse = np.sqrt(np.mean(error**2))
    low_rmse = np.sqrt(np.mean(error[low]**2))
    print(name, full_rmse, low_rmse, hits, flush=True)
    for row, mask in enumerate((np.ones(len(y), dtype=bool), crop)):
        ax = axes[row, col]
        qu = uv2[mask]
        yy = y[mask]
        norm = (None if row == 0 else
                SymLogNorm(linthresh=0.001, vmin=0, vmax=0.06))
        if row == 0:
            im0 = ax.pcolormesh(x, yy, np.linalg.norm(qu, axis=2), vmin=0, vmax=1,
                                shading='nearest', cmap='viridis')
        else:
            im1 = ax.pcolormesh(x, yy, np.linalg.norm(qu, axis=2), norm=norm,
                                shading='nearest', cmap='viridis')
        ax.streamplot(x, yy, qu[...,0], qu[...,1], color='white', density=1.25,
                      linewidth=.55, arrowsize=.7)
        for h in hits:
            if h['y'] <= (g if row == 0 else .52*g):
                ax.scatter(h['x'], h['y'], marker='+', s=40, color='#ffbc54', linewidth=1.5, zorder=5)
        ax.set(xlim=(0,1), ylim=(0,g if row == 0 else .52*g), aspect='equal',
               ylabel='y (m)' if col == 0 else '', xlabel='x (m)' if row == 1 else '')
        if row == 0:
            ax.set_title(name + ('\n80 × 80 CFD reference' if col == 0 else
                         f'\nVector RMSE = {full_rmse:.4f} m/s'), fontsize=12)
        else:
            ax.set_title('Lower cavity detail' if col == 0 else
                         f'Lower-region RMSE = {low_rmse:.4f} m/s', fontsize=10)
fig.colorbar(im0, ax=axes[0], label='Speed (m/s)', shrink=.74, pad=.025)
fig.colorbar(im1, ax=axes[1], label='Speed (m/s), symmetric log scale', shrink=.85,
             pad=.025, extend='max', ticks=[0,.001,.01,.06])
fig.suptitle(f'Lid-driven cavity at H/W = {g:g}   |   t = 100 s\n'
             'Velocity magnitude and streamlines   ·   + detected rotation center',
             fontsize=15, fontweight='semibold')
fig.savefig(Path('results/figures') / f'Velocity_Streamlines_AR{g:g}.png', dpi=240)
