"""Final stream-function PINN (copy of train_v6_plus.py). Keeps what the V6 experiments showed to help and
switches off what they showed not to help. Every change has a switch, so the V6-plus / original behaviour can be recovered:
  kept     --pde-mode range (physics over H/W 0.7-2.0), --schedule plateau (train to convergence), --corner-soft 0.1
  removed  Fourier features            --fourier 0       (original: --fourier 5)
           lower-cavity batch share    --lower-share 0   (original: 0.5)
           relative lower-cavity loss  --w-rel 0         (original: 0.1)
           L-BFGS polishing            --lbfgs-steps 0   (original: 200)
  new      --device auto (GPU when available); the best checkpoint is written to disk whenever it improves,
           so a run that is interrupted still leaves its best model behind.

Original docstring:
V6: stream-function PINN tuned to reproduce the OpenFOAM cavity fields, including the small corner eddies.

What changed w.r.t. V5 (see README):
  1. Network predicts a stream function psi(x,y,H/W); u=dpsi/dy, v=-dpsi/dx  -> divergence-free exactly.
  2. psi=0 on all walls is imposed by construction (hard boundary condition).
  3. Fourier features of (x, y/H) let a small tanh MLP resolve the thin corner vortices.
  4. Exact autograd derivatives (no 0.002 finite-difference stencil) for vorticity / PDE terms.
  5. Steady vorticity-transport residual u*w_x+v*w_y = nu*lap(w) (pressure-free), ramped in after a warm-up.
  6. Data sampling and a relative-error loss emphasise the lower cavity where the secondary vortices live.
  7. Adam (cosine LR) followed by L-BFGS polishing; checkpoint = minimum global validation MSE (as in V5).
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '2')
import argparse, math, time
from pathlib import Path
import json
import numpy as np, pandas as pd, torch, torch.nn as nn
from vortex_tools import lower_region, corner_masks
from plus_utils import sample_ar, lid_corner_weight, PlateauSchedule

NU = .01
class StreamNet(nn.Module):
    def __init__(self, width=96, depth=4, hard_bc=True, fourier=0):
        super().__init__()
        self.freqs = math.pi * 2.0 ** torch.arange(fourier, dtype=torch.float32)   # fourier=5 -> pi*[1,2,4,8,16] (original)
        d_in = 3 + 4 * fourier
        layers, n = [], d_in
        for _ in range(depth):
            layers += [nn.Linear(n, width), nn.Tanh()]; n = width
        layers.append(nn.Linear(n, 1))
        self.net = nn.Sequential(*layers); self.hard_bc = hard_bc
        self.cfg = dict(width=width, depth=depth, hard_bc=hard_bc, fourier=fourier)
        for m in self.net:
            if isinstance(m, nn.Linear): nn.init.xavier_normal_(m.weight); nn.init.zeros_(m.bias)

    def forward(self, x, y, g):
        eta = y / g
        z = [2 * x[:, None] - 1, 2 * eta[:, None] - 1, (g[:, None] - 1) / .2]
        if len(self.freqs):
            f = self.freqs.to(device=x.device, dtype=x.dtype)
            fx, fy = x[:, None] * f, eta[:, None] * f
            z += [torch.sin(fx), torch.cos(fx), torch.sin(fy), torch.cos(fy)]
        z = torch.cat(z, 1)
        psi = self.net(z)[:, 0]
        if self.hard_bc: psi = 16 * x * (1 - x) * eta * (1 - eta) * psi
        return psi


def d(f, v, create=True):
    return torch.autograd.grad(f.sum(), v, create_graph=create)[0]


def velocity(model, x, y, g):
    x = x.clone().requires_grad_(True); y = y.clone().requires_grad_(True)
    psi = model(x, y, g)
    return x, y, d(psi, y), -d(psi, x)


def vorticity(x, y, u, v):
    return d(v, x) - d(u, y)


def pde_residual(model, x, y, g):
    x, y, u, v = velocity(model, x, y, g)
    w = vorticity(x, y, u, v)
    wx, wy = d(w, x), d(w, y)
    return u * wx + v * wy - NU * (d(wx, x) + d(wy, y))


def predict_uv(model, pts, chunk=8192):
    out = []
    for i in range(0, len(pts), chunk):
        p = pts[i:i + chunk]
        _, _, u, v = velocity(model, p[:, 0], p[:, 1], p[:, 2])
        out.append(torch.stack([u, v], 1).detach())
    return torch.cat(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('csv'); p.add_argument('output')
    p.add_argument('--steps', type=int, default=6000)
    p.add_argument('--lbfgs-steps', type=int, default=0)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--width', type=int, default=96); p.add_argument('--depth', type=int, default=4)
    p.add_argument('--lr', type=float, default=3e-3)
    p.add_argument('--batch', type=int, default=1024); p.add_argument('--n-pde', type=int, default=384)
    p.add_argument('--w-pde', type=float, default=2e-4, help='weight of mean squared vorticity-transport residual')
    p.add_argument('--w-bc', type=float, default=1.0)
    p.add_argument('--w-vort', type=float, default=.05)
    p.add_argument('--w-rel', type=float, default=0., help='relative velocity error in the lower cavity')
    p.add_argument('--lower-share', type=float, default=0., help='fraction of data batch drawn from lower cavity/corners')
    p.add_argument('--pde-warmup', type=float, default=.2, help='fraction of Adam steps before PDE term reaches full weight')
    p.add_argument('--extra-pde-ar', type=float, nargs='*', default=[],
                   help='optional aspect ratios used for collocation ONLY (no CFD labels), e.g. target geometries')
    p.add_argument('--no-hard-bc', action='store_true')
    p.add_argument('--threads', type=int, default=2)
    # ---- V6-plus options (defaults = recommended settings; see README_for_friend.md) ----
    p.add_argument('--pde-mode', choices=['range', 'train'], default='range',
                   help="range: H/W of collocation AND wall points uniform on [--pde-lo, --pde-hi] (no CFD labels used); train: original")
    p.add_argument('--pde-lo', type=float, default=0.7); p.add_argument('--pde-hi', type=float, default=2.0)
    p.add_argument('--pde-exclude', type=float, default=0.0,
                   help='strict control: skip H/W within +- this value of 1.5, 1.6, 1.8 in range mode (e.g. 0.05)')
    p.add_argument('--schedule', choices=['plateau', 'cosine'], default='plateau',
                   help='plateau: halve lr when validation stops improving, early stop (up to --max-steps); cosine: original')
    p.add_argument('--max-steps', type=int, default=30000)
    p.add_argument('--val-every', type=int, default=250)
    p.add_argument('--reduce-patience', type=int, default=1500); p.add_argument('--stop-patience', type=int, default=4000)
    p.add_argument('--lr-min', type=float, default=2e-5)
    p.add_argument('--pde-warmup-steps', type=int, default=1200, help='plateau mode: steps for the PDE weight ramp')
    p.add_argument('--corner-soft', type=float, default=0.1,
                   help='scale PDE and wall penalties by min(1, d/L)^2, d = distance to nearest lid corner; 0 = off')
    p.add_argument('--device', default='auto', help="'auto' (GPU if available), 'cuda' or 'cpu'")
    p.add_argument('--fourier', type=int, default=0, help='number of Fourier octaves of (x, y/H); 0 = off (final), 5 = original V6')
    a = p.parse_args()
    if a.device == 'auto': a.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('device:', a.device, torch.cuda.get_device_name(0) if a.device == 'cuda' else f'{a.threads} CPU threads', flush=True)
    torch.set_num_threads(a.threads); torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    out = Path(a.output); out.mkdir(parents=True, exist_ok=True)

    d_ = pd.read_csv(a.csv); d_ = d_[np.isclose(d_.time_s, 100)].copy()
    assert not d_.duplicated(['H_W', 'x', 'y']).any()
    d_.loc[d_.H_W == 1.5, 'split'] = 'regression'
    train, val = d_[d_.split == 'train'], d_[d_.split == 'validation']
    assert len(train) and len(val)
    ars = np.sort(train.H_W.unique())
    X = train[['x', 'y', 'H_W']].to_numpy(); Y = train[['u', 'v']].to_numpy()
    VXn = val[['x', 'y', 'H_W']].to_numpy()
    VX = torch.tensor(VXn, dtype=torch.float32, device=torch.device(a.device))
    VY = torch.tensor(val[['u', 'v']].to_numpy(), dtype=torch.float32, device=torch.device(a.device))
    vmasks = [torch.tensor(m, device=torch.device(a.device)) for m in corner_masks(VXn)]
    # vorticity labels (centred differences on training grids, as in V5)
    vs = []
    for ar, gr in train.groupby('H_W'):
        x = np.sort(gr.x.unique()); y = np.sort(gr.y.unique())
        U = gr.pivot(index='y', columns='x', values='u').values; V = gr.pivot(index='y', columns='x', values='v').values
        om = (V[1:-1, 2:] - V[1:-1, :-2]) / (2 * (x[1] - x[0])) - (U[2:, 1:-1] - U[:-2, 1:-1]) / (2 * (y[1] - y[0]))
        xx, yy = np.meshgrid(x[1:-1], y[1:-1]); vs.append(np.c_[xx.ravel(), yy.ravel(), np.full(xx.size, ar), om.ravel()])
    vort = np.vstack(vs)
    low = lower_region(X); lc, rc = corner_masks(X)
    prob = 1 + 0 * low.astype(float)
    wt = np.where(low | lc | rc, 1.0, 0.0); wt = wt / wt.sum() * a.lower_share
    prob = (1 - a.lower_share) / len(X) + wt
    prob /= prob.sum()
    dev = torch.device(a.device)
    T = lambda z: torch.tensor(np.asarray(z, dtype=np.float32), device=dev)
    pde_ars = np.r_[ars, a.extra_pde_ar]
    sample_g = lambda n: sample_ar(rng, n, a.pde_mode, ars, a.pde_lo, a.pde_hi, a.pde_exclude, a.extra_pde_ar)

    model = StreamNet(a.width, a.depth, not a.no_hard_bc, a.fourier).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    best = dict(score=np.inf, step=0, state=None); hist = []; t0 = time.perf_counter()

    def val_score(k):
        pred = predict_uv(model, VX); e = pred - VY
        s = float((e ** 2).mean())
        hist.append([k, s] + [float(torch.sqrt((e[m] ** 2).sum(1).mean())) for m in vmasks])
        if s < best['score']:
            best.update(score=s, step=k, state={n: t.clone() for n, t in model.state_dict().items()})
            save(out / 'V6_PINN.pt')
        return s

    def save(path):
        cpu_state = {n: t.detach().cpu() for n, t in best['state'].items()}
        torch.save(dict(state=cpu_state, cfg=model.cfg, step=best['step'], val_mse=best['score'], args=vars(a)), path)

    def sample_boundary(n):
        g = sample_g(n); t = rng.uniform(.0, 1., n); side = rng.integers(0, 4, n)
        x = np.where(side == 0, 0., np.where(side == 1, 1., t)); y = np.where(side == 2, 0., np.where(side == 3, g, t * g))
        return T(x), T(y), T(g), T(side == 3), T(lid_corner_weight(x, y, g, a.corner_soft))

    def loss_terms(idx, vidx, bnd, pde_pts, w_pde):
        pts = T(X[idx]); tgt = T(Y[idx])
        x, y, u, v = velocity(model, pts[:, 0], pts[:, 1], pts[:, 2])
        err = torch.stack([u, v], 1) - tgt
        L = {'data': (err ** 2).mean()}
        lw = T(low[idx])
        rel = (err ** 2).sum(1) / ((tgt ** 2).sum(1) + .05 ** 2)
        L['rel'] = a.w_rel * (rel * lw).sum() / lw.sum().clamp(min=1)
        vp = T(vort[vidx])
        xv, yv, uv, vv = velocity(model, vp[:, 0], vp[:, 1], vp[:, 2])
        wv = vorticity(xv, yv, uv, vv)
        L['vort'] = a.w_vort * (((wv - vp[:, 3]) / (.3 + vp[:, 3].abs())) ** 2).mean()
        bx, by, bg, lid, bw = bnd
        _, _, bu, bv = velocity(model, bx, by, bg)
        L['bc'] = a.w_bc * (bw * ((bu - lid.float()) ** 2 + bv ** 2)).mean()
        if w_pde > 0:
            r = pde_residual(model, pde_pts[0], pde_pts[1], pde_pts[2])
            L['pde'] = w_pde * (pde_pts[3] * r ** 2).mean()
        return L

    def pde_sample(n):
        g = sample_g(n); x = rng.uniform(.003, .997, n); y = rng.uniform(.003, .997, n)
        k = n // 3                      # a third of the points concentrate in the bottom 25% (corner eddies)
        y[:k] = rng.uniform(.003, .25, k); x[:k // 2] = rng.uniform(.003, .2, k // 2); x[k // 2:k] = rng.uniform(.8, .997, k - k // 2)
        return T(x), T(y * g), T(g), T(lid_corner_weight(x, y * g, g, a.corner_soft))

    sched = PlateauSchedule(a.lr, a.lr_min, a.reduce_patience, a.stop_patience) if a.schedule == 'plateau' else None
    n_steps = a.max_steps if sched else a.steps
    stop_info = dict(schedule=a.schedule, max_steps=n_steps)
    for k in range(1, n_steps + 1):
        lr = sched.lr if sched else 1e-4 + (a.lr - 1e-4) * (1 + math.cos(math.pi * k / a.steps)) / 2
        for gr in opt.param_groups: gr['lr'] = lr
        w_pde = a.w_pde * min(1., k / max(1, a.pde_warmup_steps if sched else a.pde_warmup * a.steps))
        idx = rng.choice(len(X), a.batch, p=prob); vidx = rng.choice(len(vort), a.batch // 2, replace=False)
        L = loss_terms(idx, vidx, sample_boundary(256), pde_sample(a.n_pde), w_pde)
        loss = sum(L.values()); opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.); opt.step()
        if k % a.val_every == 0 or k == n_steps:
            s = val_score(k)
            print(f'step {k} loss {loss.item():.3e} ' + ' '.join(f'{n}={v.item():.2e}' for n, v in L.items())
                  + f' | val_mse {s:.3e} best@{best["step"]} {time.perf_counter()-t0:.0f}s', flush=True)
            if sched and sched.step(k, s):
                print(f'early stop at step {k} (best@{best["step"]}, lr {sched.lr:.2e})', flush=True); break
    stop_info.update(adam_steps_run=k, best_step_adam=best['step'], best_val_adam=best['score'],
                     lr_halvings=(sched.halvings if sched else []), adam_seconds=time.perf_counter() - t0)

    if a.lbfgs_steps > 0:   # polish with L-BFGS on one fixed batch, starting from the best Adam checkpoint
        model.load_state_dict(best['state'])
        idx = rng.choice(len(X), 8192, p=prob); vidx = rng.choice(len(vort), 4096, replace=False)
        bnd = sample_boundary(512); pp = pde_sample(a.n_pde)
        lbfgs = torch.optim.LBFGS(model.parameters(), lr=.5, max_iter=20, history_size=30, line_search_fn='strong_wolfe')
        def closure():
            lbfgs.zero_grad(); l = sum(loss_terms(idx, vidx, bnd, pp, a.w_pde).values()); l.backward(); return l
        for j in range(a.lbfgs_steps // 20):
            lbfgs.step(closure)
            s = val_score(k + 20 * (j + 1))
        print(f'L-BFGS done, val_mse {s:.3e}, best@{best["step"]}', flush=True)

    save(out / 'V6_PINN.pt')
    stop_info.update(final_best_step=best['step'], final_best_val=best['score'], total_seconds=time.perf_counter() - t0)
    (out / 'run_info.json').write_text(json.dumps(dict(stop_info=stop_info, args=vars(a)), indent=1, default=str))
    pd.DataFrame(hist, columns=['step', 'validation_mse', 'validation_left_rmse', 'validation_right_rmse']).to_csv(out / 'V6_PINN_history.csv', index=False)
    print('V6_PINN', time.perf_counter() - t0, best['step'], best['score'], flush=True)


if __name__ == '__main__':
    main()
