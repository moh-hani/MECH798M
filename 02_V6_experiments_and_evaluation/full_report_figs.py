"""Figures for the full project report: final MLP / PINN / final psi-PINN vs OpenFOAM (seed 0 unless stated)."""
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from final_compare import MODELS
from viz_common import d
from streamnet_np import StreamNetNP
from friend_vortex_tools import grid_centers
import particles as PA

OUT = 'figs_report/'
import os; os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
COL = {'cfd': '#1B2430', 'mlp': '#2F6DB5', 'pinn': '#12877A', 'psi': '#7A4FB0'}
NAME = {'cfd': 'OpenFOAM', 'mlp': 'MLP', 'pinn': 'PINN', 'psi': 'ψ-PINN'}
MOD = {'mlp': lambda s: MODELS['MLP 4×96 + hard walls'](s),
       'pinn': lambda s: MODELS['PINN 4×96 + hard walls λ×0.3'](s),
       'psi': lambda s: StreamNetNP(f'psi_runs/final_s{s}/V6_PINN_weights.npz')}
K = ['mlp', 'pinn', 'psi']

def ref(g):
    q = d[np.isclose(d.H_W, g)].sort_values(['y', 'x'])
    x = np.sort(q.x.unique()); y = np.sort(q.y.unique())
    return q, x, y, q[['u', 'v']].values.reshape(80, 80, 2)

def pred(k, s, q):
    return MOD[k](s)(q[['x', 'y', 'H_W']].values)[:, :2].reshape(80, 80, 2)

def panel(ax, x, y, F, g, Fref=None, lower=False, title='', err=False, cref=None):
    sp = np.hypot(F[..., 0], F[..., 1])
    if err:
        e = np.hypot(*(F - Fref).transpose(2, 0, 1))
        im = ax.pcolormesh(x, y, np.maximum(e, 1e-4), norm=LogNorm(5e-4, 1e-1), cmap='magma_r', shading='auto')
    else:
        im = ax.pcolormesh(x, y, np.maximum(sp, 1e-4), norm=LogNorm(1e-4, 1), cmap='cividis', shading='auto')
    ax.streamplot(x, y, F[..., 0], F[..., 1], color=('#1B2430' if err else 'white'), linewidth=.5, density=1.3, arrowsize=.5)
    for c in (cref or []):
        ax.plot(c['x'], c['y'], 'o', mfc='none', mec='white' if not err else '#1B2430', mew=1.6, ms=8)
    if Fref is not None:
        for c in grid_centers(x, y, F):
            ax.plot(c['x'], c['y'], '+', color='#E0322D', mew=2, ms=9)
    ax.set_xlim(0, 1); ax.set_ylim(0, g / 2 if lower else g); ax.set_aspect('equal')
    ax.set_title(title, fontsize=10); ax.set_xticks([0, .5, 1])
    return im

# ---------- FR1: full fields at 1.8 ----------
g = 1.8; q, x, y, R = ref(g); cr = grid_centers(x, y, R)
fig, axs = plt.subplots(1, 4, figsize=(12, 5.6), constrained_layout=True)
im = panel(axs[0], x, y, R, g, title='OpenFOAM (reference)', cref=cr)
for a, k in zip(axs[1:], K):
    F = pred(k, 0, q); rm = 1000 * np.sqrt(((F - R) ** 2).sum(-1).mean())
    panel(a, x, y, F, g, Fref=R, title=f'{NAME[k]}  (RMSE {rm:.1f} mm/s)', cref=cr)
fig.colorbar(im, ax=axs, shrink=.8, label='speed |u| (m/s)')
fig.suptitle('H/W = 1.8 (held out), seed 0: speed, streamlines, vortex centres (○ OpenFOAM, + model)', fontsize=11)
fig.savefig(OUT + 'FR1_fields_1.8.png', dpi=170); plt.close()

# ---------- FR2: lower half at 1.5/1.6/1.8 ----------
fig, axs = plt.subplots(3, 4, figsize=(12, 9.2), constrained_layout=True)
for r, g in enumerate([1.5, 1.6, 1.8]):
    q, x, y, R = ref(g); cr = [c for c in grid_centers(x, y, R) if c['y'] < g / 2]
    im = panel(axs[r, 0], x, y, R, g, lower=True, title=f'OpenFOAM, H/W {g}', cref=cr)
    for c, k in enumerate(K, 1):
        F = pred(k, 0, q); lo = (np.arange(80)[:, None] + .5) / 80 < .5
        lr = 1000 * np.sqrt(((F - R) ** 2).sum(-1)[np.broadcast_to(lo, (80, 80))].mean())
        panel(axs[r, c], x, y, F, g, Fref=R, lower=True, title=f'{NAME[k]}, lower-half RMSE {lr:.1f} mm/s', cref=cr)
fig.colorbar(im, ax=axs, shrink=.6, label='speed |u| (m/s)')
fig.suptitle('Lower half of the cavity, seed 0 (○ OpenFOAM centres, + model centres)', fontsize=11)
fig.savefig(OUT + 'FR2_lower.png', dpi=160); plt.close()

# ---------- FR3: metrics ----------
P = json.load(open('lab/payload_pres2.json')); M = pd.DataFrame(P['metrics']); T = pd.DataFrame(P['particles'])
KM = {'mlp': 'mlp96', 'pinn': 'pinn96', 'psi': 'psi'}; G = [1.5, 1.6, 1.8]
def bars(ax, f, unit, title, data=M, ref=None):
    w = .26
    for i, k in enumerate(K):
        v = [data[(data.m == KM[k]) & np.isclose(data.g, g)][f].values * unit for g in G]
        m = [a.mean() for a in v]; lo = [m_ - a.min() for m_, a in zip(m, v)]; hi = [a.max() - m_ for m_, a in zip(m, v)]
        ax.bar(np.arange(3) + (i - 1) * w, m, w * .92, color=COL[k], label=NAME[k], yerr=[lo, hi], capsize=3, error_kw={'lw': 1})
    if ref is not None:
        for j, r in enumerate(ref): ax.plot([j - .45, j + .45], [r, r], 'k--', lw=1.6, label='OpenFOAM' if j == 0 else None)
    ax.set_xticks(range(3)); ax.set_xticklabels([f'H/W {g}' for g in G]); ax.set_title(title, fontsize=10)
fig, axs = plt.subplots(1, 4, figsize=(14, 3.6), constrained_layout=True)
bars(axs[0], 'rmse', 1000, 'velocity RMSE (mm/s)')
bars(axs[1], 'slow', 1000, 'slow-flow error, |u|<1 cm/s (mm/s)')
bars(axs[2], 'corners', 1000, 'bottom-corner error (mm/s)')
bars(axs[3], 'unev', 1, 'particle unevenness after 100 s', data=T, ref=[T[(T.m == 'cfd') & np.isclose(T.g, g)].unev.values[0] for g in G])
axs[0].legend(frameon=False, fontsize=9); axs[3].legend(frameon=False, fontsize=8)
fig.savefig(OUT + 'FR3_metrics.png', dpi=180); plt.close()

# ---------- FR4: particles at 1.8 ----------
g = 1.8; q, x, y, R = ref(g)
fig, axs = plt.subplots(1, 4, figsize=(12, 5.6), constrained_layout=True)
fields = {'cfd': R, **{k: pred(k, 0, q) for k in K}}
for a, (k, F) in zip(axs, fields.items()):
    out, hist = PA.run(F, g, snap=(100,)); px, pe = out[100]
    sp = np.hypot(F[..., 0], F[..., 1])
    a.pcolormesh(x, y, np.maximum(sp, 1e-4), norm=LogNorm(1e-4, 1), cmap='Greys', alpha=.35, shading='auto')
    a.plot(px, pe * g, '.', ms=1.6, color=COL[k])
    a.set_xlim(0, 1); a.set_ylim(0, g); a.set_aspect('equal')
    a.set_title(f'{NAME[k]}: unevenness {hist[-1][1]:.2f}, emptied {100*hist[-1][2]:.0f} %', fontsize=9.5)
fig.suptitle('2 000 particles after 100 s at H/W = 1.8 (seed 0): only a mass-conserving field keeps them spread', fontsize=11)
fig.savefig(OUT + 'FR4_particles_1.8.png', dpi=170); plt.close()

# ---------- FR5: validation vs test ----------
fig, ax = plt.subplots(figsize=(7.5, 3.4), constrained_layout=True)
GG = [.9, 1.1, 1.35, 1.5, 1.6, 1.8]; w = .26
for i, k in enumerate(K):
    v = [M[(M.m == KM[k]) & np.isclose(M.g, g)].rmse.values * 1000 for g in GG]
    ax.bar(np.arange(6) + (i - 1) * w, [a.mean() for a in v], w * .92, color=COL[k], label=NAME[k])
ax.set_ylim(0, 22); ax.axvspan(2.5, 5.5, color='#C0392B', alpha=.06); ax.text(4, 20.5, 'test (unseen, taller)', ha='center', color='#C0392B')
ax.text(1, 20.5, 'validation (inside range)', ha='center', color='#8a6d00')
ax.set_xticks(range(6)); ax.set_xticklabels([f'{g}' for g in GG]); ax.set_xlabel('H/W'); ax.set_ylabel('velocity RMSE (mm/s)'); ax.legend(frameon=False, loc='upper left', bbox_to_anchor=(0, .85))
fig.savefig(OUT + 'FR5_val_vs_test.png', dpi=180); plt.close()
print('done')
