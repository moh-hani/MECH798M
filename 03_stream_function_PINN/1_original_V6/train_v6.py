"""V6: stream-function PINN tuned to reproduce the OpenFOAM cavity fields, including the small corner eddies.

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
import numpy as np, pandas as pd, torch, torch.nn as nn
from vortex_tools import lower_region, corner_masks

NU = .01
FREQS = math.pi * torch.tensor([1., 2., 4., 8., 16.])


class StreamNet(nn.Module):
    def __init__(self, width=96, depth=4, hard_bc=True):
        super().__init__()
        d_in = 3 + 4 * len(FREQS)
        layers, n = [], d_in
        for _ in range(depth):
            layers += [nn.Linear(n, width), nn.Tanh()]; n = width
        layers.append(nn.Linear(n, 1))
        self.net = nn.Sequential(*layers); self.hard_bc = hard_bc
        self.cfg = dict(width=width, depth=depth, hard_bc=hard_bc)
        for m in self.net:
            if isinstance(m, nn.Linear): nn.init.xavier_normal_(m.weight); nn.init.zeros_(m.bias)

    def forward(self, x, y, g):
        eta = y / g
        f = FREQS.to(x.dtype)
        fx, fy = x[:, None] * f, eta[:, None] * f
        z = torch.cat([2 * x[:, None] - 1, 2 * eta[:, None] - 1, (g[:, None] - 1) / .2,
                       torch.sin(fx), torch.cos(fx), torch.sin(fy), torch.cos(fy)], 1)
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
    p.add_argument('--lbfgs-steps', type=int, default=200)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--width', type=int, default=96); p.add_argument('--depth', type=int, default=4)
    p.add_argument('--lr', type=float, default=3e-3)
    p.add_argument('--batch', type=int, default=1024); p.add_argument('--n-pde', type=int, default=384)
    p.add_argument('--w-pde', type=float, default=2e-4, help='weight of mean squared vorticity-transport residual')
    p.add_argument('--w-bc', type=float, default=1.0)
    p.add_argument('--w-vort', type=float, default=.05)
    p.add_argument('--w-rel', type=float, default=.1, help='relative velocity error in the lower cavity')
    p.add_argument('--lower-share', type=float, default=.5, help='fraction of data batch drawn from lower cavity/corners')
    p.add_argument('--pde-warmup', type=float, default=.2, help='fraction of Adam steps before PDE term reaches full weight')
    p.add_argument('--extra-pde-ar', type=float, nargs='*', default=[],
                   help='optional aspect ratios used for collocation ONLY (no CFD labels), e.g. target geometries')
    p.add_argument('--no-hard-bc', action='store_true')
    p.add_argument('--threads', type=int, default=2)
    a = p.parse_args()
    torch.set_num_threads(a.threads); torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    out = Path(a.output); out.mkdir(parents=True, exist_ok=True)

    d_ = pd.read_csv(a.csv); d_ = d_[np.isclose(d_.time_s, 100)].copy()
    assert not d_.duplicated(['H_W', 'x', 'y']).any()
    d_.loc[d_.H_W == 1.5, 'split'] = 'regression'
    train, val = d_[d_.split == 'train'], d_[d_.split == 'validation']
    assert len(train) and len(val)
    ars = np.sort(train.H_W.unique())
    X = train[['x', 'y', 'H_W']].to_numpy(); Y = train[['u', 'v']].to_numpy()
    VX = torch.tensor(val[['x', 'y', 'H_W']].to_numpy(), dtype=torch.float32)
    VY = torch.tensor(val[['u', 'v']].to_numpy(), dtype=torch.float32)
    vmasks = [torch.tensor(m) for m in corner_masks(VX.numpy())]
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
    T = lambda z: torch.tensor(z, dtype=torch.float32)
    pde_ars = np.r_[ars, a.extra_pde_ar]

    model = StreamNet(a.width, a.depth, not a.no_hard_bc)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    best = dict(score=np.inf, step=0, state=None); hist = []; t0 = time.perf_counter()

    def val_score(k):
        pred = predict_uv(model, VX); e = pred - VY
        s = float((e ** 2).mean())
        hist.append([k, s] + [float(torch.sqrt((e[m] ** 2).sum(1).mean())) for m in vmasks])
        if s < best['score']:
            best.update(score=s, step=k, state={n: t.clone() for n, t in model.state_dict().items()})
        return s

    def sample_boundary(n):
        g = rng.choice(ars, n); t = rng.uniform(.0, 1., n); side = rng.integers(0, 4, n)
        x = np.where(side == 0, 0., np.where(side == 1, 1., t)); y = np.where(side == 2, 0., np.where(side == 3, g, t * g))
        return T(x), T(y), T(g), T(side == 3)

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
        bx, by, bg, lid = bnd
        _, _, bu, bv = velocity(model, bx, by, bg)
        L['bc'] = a.w_bc * ((bu - lid.float()) ** 2 + bv ** 2).mean()
        if w_pde > 0:
            r = pde_residual(model, pde_pts[0], pde_pts[1], pde_pts[2])
            L['pde'] = w_pde * (r ** 2).mean()
        return L

    def pde_sample(n):
        g = rng.choice(pde_ars, n); x = rng.uniform(.003, .997, n); y = rng.uniform(.003, .997, n)
        k = n // 3                      # a third of the points concentrate in the bottom 25% (corner eddies)
        y[:k] = rng.uniform(.003, .25, k); x[:k // 2] = rng.uniform(.003, .2, k // 2); x[k // 2:k] = rng.uniform(.8, .997, k - k // 2)
        return T(x), T(y * g), T(g)

    for k in range(1, a.steps + 1):
        lr = 1e-4 + (a.lr - 1e-4) * (1 + math.cos(math.pi * k / a.steps)) / 2
        for gr in opt.param_groups: gr['lr'] = lr
        w_pde = a.w_pde * min(1., k / max(1, a.pde_warmup * a.steps))
        idx = rng.choice(len(X), a.batch, p=prob); vidx = rng.choice(len(vort), a.batch // 2, replace=False)
        L = loss_terms(idx, vidx, sample_boundary(256), pde_sample(a.n_pde), w_pde)
        loss = sum(L.values()); opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.); opt.step()
        if k % 250 == 0 or k == a.steps:
            s = val_score(k)
            print(f'step {k} loss {loss.item():.3e} ' + ' '.join(f'{n}={v.item():.2e}' for n, v in L.items())
                  + f' | val_mse {s:.3e} best@{best["step"]} {time.perf_counter()-t0:.0f}s', flush=True)

    if a.lbfgs_steps > 0:   # polish with L-BFGS on one fixed batch
        idx = rng.choice(len(X), 8192, p=prob); vidx = rng.choice(len(vort), 4096, replace=False)
        bnd = sample_boundary(512); pp = pde_sample(a.n_pde)
        lbfgs = torch.optim.LBFGS(model.parameters(), lr=.5, max_iter=20, history_size=30, line_search_fn='strong_wolfe')
        def closure():
            lbfgs.zero_grad(); l = sum(loss_terms(idx, vidx, bnd, pp, a.w_pde).values()); l.backward(); return l
        for j in range(a.lbfgs_steps // 20):
            lbfgs.step(closure)
            s = val_score(a.steps + 20 * (j + 1))
        print(f'L-BFGS done, val_mse {s:.3e}, best@{best["step"]}', flush=True)

    torch.save(dict(state=best['state'], cfg=model.cfg, step=best['step'], val_mse=best['score'], args=vars(a)), out / 'V6_PINN.pt')
    pd.DataFrame(hist, columns=['step', 'validation_mse', 'validation_left_rmse', 'validation_right_rmse']).to_csv(out / 'V6_PINN_history.csv', index=False)
    print('V6_PINN', time.perf_counter() - t0, best['step'], best['score'], flush=True)


if __name__ == '__main__':
    main()
