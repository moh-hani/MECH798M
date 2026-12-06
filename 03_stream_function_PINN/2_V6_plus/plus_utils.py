"""NumPy-only helpers for train_v6_plus.py (kept separate so they can be tested without PyTorch).

Changes relative to the original train_v6.py, all backed by experiments on the real OpenFOAM data
(see README_for_friend.md):
  * sample_ar          - H/W of collocation and wall points drawn continuously over a range (e.g. 0.7-2.0)
                         instead of only the training geometries (physics needs no CFD labels).
  * lid_corner_weight  - soft down-weighting of the physics / lid penalties near the two singular lid corners.
  * PlateauSchedule    - train until the validation error stops improving (halve lr on plateau, early stop).
"""
import numpy as np

HELD_OUT = np.array([1.5, 1.6, 1.8])


def sample_ar(rng, n, mode, train_ars, lo=0.7, hi=2.0, exclude=0.0, extra=()):
    """H/W values for label-free points.
    mode='train': original behaviour (training geometries + optional --extra-pde-ar values).
    mode='range': uniform on [lo, hi]; if exclude > 0, values within +-exclude of 1.5/1.6/1.8 are rejected
                  (strict control showing the gain does not come from the exact test geometries)."""
    if mode == 'train':
        return rng.choice(np.r_[np.asarray(train_ars, float), np.asarray(extra, float)], n)
    out = np.empty(0)
    while out.size < n:
        c = rng.uniform(lo, hi, 2 * n)
        if exclude > 0:
            c = c[np.min(np.abs(c[:, None] - HELD_OUT[None]), 1) > exclude]
        out = np.r_[out, c]
    return out[:n]


def lid_corner_weight(x, y, g, length):
    """min(1, d/length)^2 with d = distance to the nearest lid corner (0, H) or (1, H); 1 everywhere if length <= 0.
    x, y in metres with W = 1, g = H/W."""
    x, y, g = (np.asarray(v, float) for v in (x, y, g))
    if length <= 0:
        return np.ones_like(x)
    dist = np.minimum(np.hypot(x, g - y), np.hypot(1 - x, g - y))
    return np.minimum(1.0, dist / length) ** 2


class PlateauSchedule:
    """Learning-rate halving on validation plateaus + early stopping (same rule as our NumPy V6 runs).
    Call step(k, score) after each validation; returns True when training should stop."""

    def __init__(self, lr0, lr_min=2e-5, reduce_patience=1500, stop_patience=4000, rel_tol=1e-3):
        self.lr, self.lr_min = lr0, lr_min
        self.reduce_patience, self.stop_patience, self.rel_tol = reduce_patience, stop_patience, rel_tol
        self.best = np.inf; self.best_step = 0; self.plat_best = np.inf; self.last_imp = 0; self.last_red = 0
        self.stopped_at = None; self.halvings = []

    def step(self, k, score):
        if score < self.best:
            self.best, self.best_step = score, k
        if score < self.plat_best * (1 - self.rel_tol):
            self.plat_best, self.last_imp = score, k
        if k - self.last_imp >= self.reduce_patience and k - self.last_red >= self.reduce_patience:
            self.lr *= 0.5; self.last_red = k; self.halvings.append((k, self.lr))
        if self.lr < self.lr_min or k - self.best_step >= self.stop_patience:
            self.stopped_at = k
            return True
        return False
