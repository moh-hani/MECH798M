"""Generate cell-center-interpolated velocity profiles at the cavity midlines."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

data = pd.read_csv('results/predictions_evaluation_cases.csv')
fig, axes = plt.subplots(3, 2, figsize=(9, 10), layout='constrained')
for row, (aspect, frame) in enumerate(data.groupby('H_W')):
    x = np.sort(frame.x.unique())
    y = np.sort(frame.y.unique())
    for prefix, label, style in (
        ('', 'OpenFOAM', '-'), ('V5A_', 'V5A PINN', '--'), ('V6_plus_', 'V6+ PINN', '-.')
    ):
        u = frame.pivot(index='y', columns='x', values=prefix+'u').to_numpy()
        v = frame.pivot(index='y', columns='x', values=prefix+'v').to_numpy()
        u_mid = np.array([np.interp(.5, x, line) for line in u])
        v_mid = np.array([np.interp(aspect/2, y, line) for line in v.T])
        axes[row, 0].plot(u_mid, y/aspect, style, label=label)
        axes[row, 1].plot(x, v_mid, style, label=label)
    axes[row, 0].set(xlabel='u (m/s)', ylabel='y/H', title=f'H/W = {aspect:g} · x/W = 0.5')
    axes[row, 1].set(xlabel='x/W', ylabel='v (m/s)', title=f'H/W = {aspect:g} · y/H = 0.5')
for ax in axes.flat:
    ax.grid(alpha=.25)
axes[0, 0].legend()
fig.suptitle('Centerline velocity profiles at t = 100 s')
fig.savefig(Path('results/figures/Centerline_Comparison.png'), dpi=220)
