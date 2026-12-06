# V6 – PINN tuned to reproduce the OpenFOAM cavity fields

Drop this folder next to `V5_Lower_Vortex/` and `V5_15000/` (it reads `../V5_15000/snapshots.csv`). Needs `torch numpy pandas scipy matplotlib`.

## What changed vs V5 (and why)
V5 diagnosis from your own `results/`: the corner/lower-vortex centres were *missing* for all seeds, divergence RMS was 0.09–0.16, and lower-region error was 2–3× the global error.

| # | Change | Effect |
|---|---|---|
| 1 | Network outputs a stream function ψ; u=ψ_y, v=−ψ_x | continuity satisfied exactly (div ≈ 0) |
| 2 | ψ=0 on walls by construction | no-penetration is exact |
| 3 | Fourier features of (x, y/H), 5 octaves | resolves thin corner eddies a 64×3 tanh MLP cannot |
| 4 | Autograd derivatives instead of a 0.002 finite-difference stencil | clean vorticity / PDE terms |
| 5 | Steady vorticity-transport residual (pressure-free), ramped in after 20 % of steps | physics regulariser |
| 6 | Half of each data batch drawn from lower cavity/corners + relative-error loss there | stagnant-region flow is not swamped by the fast lid flow |
| 7 | Adam (cosine) then L-BFGS polish; checkpoint = min global validation MSE (V5 rule) | |

## Run
```
python train_v6.py ../V5_15000/snapshots.csv ../V6_runs/seed0 --seed 0     # repeat for seeds 1, 2
python evaluate_v6.py ../V5_15000/snapshots.csv --v6 ../V6_runs --v5 ../V5_Lower_Vortex
```
`evaluate_v6.py` writes the same tables/plots as V5 (RMSE, lower/corner RMSE, divergence, vortex-centre matching) for OpenFOAM vs V5 vs V6.

Knobs: `--w-pde` (physics weight, default 2e-4), `--extra-pde-ar 1.5 1.6 1.8` (collocation points at target aspect ratios; uses NO CFD labels, but departs from V5's "training geometries only" protocol), `--lower-share`, `--w-rel`, `--no-hard-bc`.

## IMPORTANT: how this was tested
`snapshots.csv` was **not** in the zip, so V6 was **not run on your OpenFOAM data**. I generated a stand-in dataset (Re=100 lid-driven cavities, ψ-ω finite-difference solver, 80×80 cell-centre samples, same columns/splits; train up to H/W 1.4, tests 1.5/1.6/1.8) and trained V5 and V6 on it. Numbers are in `results_standin_data/`; they show the method works, not what you will get on OpenFOAM. Single seed, so differences between variants are indicative only.

| H/W | model | global RMSE | lower-region RMSE | corner RMSE (L/R) | div RMS |
|---|---|---|---|---|---|
| 1.5 | V5 | .0171 | .0112 | .0121 / .0096 | .085 |
| 1.5 | V6 | .0180 | .0027 | .0008 / .0010 | .0017 |
| 1.6 | V5 | .0240 | .0178 | .0178 / .0132 | .098 |
| 1.6 | V6 | .0241 | .0034 | .0009 / .0014 | .0014 |
| 1.8 | V5 | .0459 | .0343 | .0287 / .0241 | .125 |
| 1.8 | V6 | .0389 | .0049 | .0023 / .0023 | .0009 |

Vortex detection: V6 found every reference centre (0 missing; V5 missed 3–4 per geometry) but also reported 7–11 *extra* weak centres in the near-stagnant bottom region (speeds ~1e-3) – noise-level eddies. Raising `--w-pde` to 2e-3 cut extras to 1–2 but raised errors (val MSE 1.1e-4 vs 5.8e-5) and missed some centres at 5000 steps; adding `--extra-pde-ar` gave a clean H/W 1.6 result but worse global RMSE. Global RMSE is dominated by the lid region at the tallest geometries and did not improve much. Expect to tune `--w-pde` on your validation geometries and use 3 seeds.
