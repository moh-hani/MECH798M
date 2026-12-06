"""Shared helpers: vortex-centre detection on the sampled grid, region labels, V5 numpy network."""
import numpy as np
from scipy.optimize import root
from scipy.interpolate import RegularGridInterpolator


def region(x, y, g):
    if y < .25 * g and x < .25: return 'lower-left'
    if y < .25 * g and x > .75: return 'lower-right'
    if .08 < x < .92 and .035 < y / g < .52: return 'secondary-vortex region'
    return 'upper/interior'


def lower_region(points):
    x, y, g = points.T
    return (x > .08) & (x < .92) & (y / g > .035) & (y / g < .52)


def corner_masks(points):
    bottom = points[:, 1] < .25 * points[:, 2]
    return bottom & (points[:, 0] < .25), bottom & (points[:, 0] > .75)


def predict_v5(points, weights):
    """Original V5 tanh MLP stored in a .mat file."""
    x, y, g = points.T
    z = np.c_[2 * x - 1, 2 * y / g - 1, (g - 1) / .2]
    for i in range(1, 5):
        z = z @ weights[f'W{i}'] + weights[f'b{i}']
        if i < 4: z = np.tanh(z)
    return z


def grid_centers(x, y, field):
    """Interpolated zeros of the velocity whose Jacobian has complex eigenvalues (rotation centres)."""
    hits = []
    xy_interp = RegularGridInterpolator((y, x), field, bounds_error=False, fill_value=np.nan)
    u, v = field[:, :, 0], field[:, :, 1]

    def possible(z):
        c = np.stack([z[:-1, :-1], z[:-1, 1:], z[1:, :-1], z[1:, 1:]])
        return (c.min(0) <= 0) & (c.max(0) >= 0)

    for j, i in np.argwhere(possible(u) & possible(v)):
        f00, f10, f01, f11 = field[j, i], field[j, i + 1], field[j + 1, i], field[j + 1, i + 1]

        def bilinear(st):
            s, t = st
            return (1 - s) * (1 - t) * f00 + s * (1 - t) * f10 + (1 - s) * t * f01 + s * t * f11
        sol = root(bilinear, [.5, .5], tol=1e-10)
        s, t = sol.x
        if np.linalg.norm(bilinear(sol.x)) > 1e-9 or not (-1e-8 <= s <= 1 + 1e-8 and -1e-8 <= t <= 1 + 1e-8):
            continue
        dx, dy = x[i + 1] - x[i], y[j + 1] - y[j]
        cx, cy = x[i] + s * dx, y[j] + t * dy
        a = ((1 - t) * (f10 - f00) + t * (f11 - f01)) / dx
        b = ((1 - s) * (f01 - f00) + s * (f11 - f10)) / dy
        if not np.any(np.abs(np.linalg.eigvals(np.column_stack([a, b])).imag) > 1e-7):
            continue
        if any(np.hypot(cx - r['x'], cy - r['y']) < 1e-7 for r in hits):
            continue
        omega = a[1] - b[0]
        theta = np.arange(128) * 2 * np.pi / 128
        circle = np.c_[cy + .02 * np.sin(theta), cx + .02 * np.cos(theta)]
        st = xy_interp(circle)
        gamma = (2 * np.pi * .02 / 128) * np.sum(-st[:, 0] * np.sin(theta) + st[:, 1] * np.cos(theta))
        hits.append(dict(x=cx, y=cy, rotation='CCW' if omega > 0 else 'CW',
                         local_vorticity=omega, circulation_r_0p02=gamma))
    return hits
