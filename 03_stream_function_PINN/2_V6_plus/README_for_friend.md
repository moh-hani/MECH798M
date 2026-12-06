# V6-plus — your stream-function PINN + three changes tested on the real OpenFOAM data

This folder is self-contained: your V6 code (unchanged in spirit) with three additions that made
a large difference in our experiments on the **real OpenFOAM data** (`data/snapshots.csv`, which
was missing from the zip you had). Your original `train_v6.py` is not modified — this is a copy,
`train_v6_plus.py`, and every addition can be switched off.

## What is in the folder
| File | |
|---|---|
| `train_v6_plus.py` | Your `train_v6.py` + the three changes below (all with switches) |
| `plus_utils.py` | The new helpers (NumPy only): H/W sampling over a range, lid-corner weights, plateau schedule |
| `vortex_tools.py` | Yours, unchanged |
| `evaluate_v6_plus.py` | Your `evaluate_v6.py`, importing `train_v6_plus` instead of `train_v6` |
| `export_weights.py` | Converts each `V6_PINN.pt` to `V6_PINN_weights.npz` so we can evaluate without PyTorch |
| `data/snapshots.csv` | The real OpenFOAM data: 16 geometries, 80 × 80, t = 100 s (train 0.7–1.3, validation 0.9 / 1.1 / 1.35, held-out 1.5, tests 1.6 / 1.8) |

## The three changes and why
All numbers are from our NumPy version of the V5 PINN on the real data (3 seeds, vector RMSE in m/s).

1. **Physics over the whole geometry range** — `--pde-mode range` (default), `--pde-lo 0.7 --pde-hi 2.0`.
   The H/W of every collocation point *and* wall point is drawn uniformly from 0.7–2.0 instead of only
   the 10 training geometries. The physics needs no CFD labels, so this adds no data — it forces the
   network to be a valid flow at shapes it has no data for.
   Our result: RMSE at H/W 1.8 went from 0.0620 (physics at training geometries only) to 0.0427
   (−31 %), beating the matched MLP by 23 %. With `--pde-exclude 0.05` (no physics within ±0.05 of
   1.5 / 1.6 / 1.8) the result was the same, so the gain does not come from the test geometries.

2. **Train to convergence** — `--schedule plateau` (default), `--max-steps 20000`.
   The learning rate (start `--lr 3e-3`) is halved when the validation MSE has not improved by 0.1 %
   for 1,500 steps; training stops when lr < 2e-5 or 4,000 steps after the best checkpoint, then your
   L-BFGS polish starts **from the best checkpoint**. The PDE weight ramps in over the first 1,200 steps.
   Why: the original V5 (6,000 steps) was far from converged — longer training cut the MLP and PINN
   errors 2–3 ×, and it changed which model wins. Your stand-in logs also had the best checkpoint at
   the very last step. (Note: validation geometries are 0.9 / 1.1 / 1.35, i.e. interpolation — test
   geometries are never used for any decision.)

3. **Soft lid-corner weighting** — `--corner-soft 0.1` (default).
   PDE residual and wall penalties are multiplied by min(1, d/0.1)², d = distance to the nearest lid
   corner (0 at the corner, 0.25 at 0.05 m, 1 beyond 0.1 m). Why: at the two lid corners the velocity
   jumps from 1 to 0 (singular); in our runs 0.11 % of the collocation points (within 0.05 m) carried
   43 % of the momentum loss and 3.4 % of the wall points carried 77 % of the wall loss, and this
   conflict was the main thing limiting the PINN's accuracy. OpenFOAM itself is uncertain there:
   80 × 80 vs 160 × 160 differ by ≈ 0.05 m/s within 0.05 m of the lid corners (≈ 0.0015 elsewhere).

Kept from your design (and consistent with our results): stream function with ψ = 0 on the walls
(our "hard no-penetration walls" gave −40 % error at H/W 1.8 vs the MLP), Fourier features, exact
autograd derivatives, lower-cavity sampling + relative loss, L-BFGS.

## How to run
```
python -m pip install torch numpy pandas scipy matplotlib
cd V6_plus
```
**1. Smoke test (≈ 1 min)** — checks everything works:
```
python train_v6_plus.py data/snapshots.csv runs_test --seed 0 --max-steps 250 --lbfgs-steps 20 --threads 4
```
**2. Main runs: V6-plus, 3 seeds** (one per terminal if you have ≥ 12 cores):
```
python train_v6_plus.py data/snapshots.csv runs_plus/seed0 --seed 0 --threads 4
python train_v6_plus.py data/snapshots.csv runs_plus/seed1 --seed 1 --threads 4
python train_v6_plus.py data/snapshots.csv runs_plus/seed2 --seed 2 --threads 4
```
**3. Ablations, seed 0 only** (each switches off one change; in order of priority):
```
python train_v6_plus.py data/snapshots.csv runs_abl_no_range/seed0  --seed 0 --threads 4 --pde-mode train
python train_v6_plus.py data/snapshots.csv runs_abl_no_corner/seed0 --seed 0 --threads 4 --corner-soft 0
python train_v6_plus.py data/snapshots.csv runs_abl_strict/seed0    --seed 0 --threads 4 --pde-exclude 0.05
```
(Your original model on the real data — `train_v6.py`, 3 seeds, 6,000 steps — is already being run
on our side as the baseline, so you don't need to repeat it.)

**4. Export and (optionally) look at the results yourself:**
```
python export_weights.py runs_plus
python export_weights.py runs_abl_no_range
python export_weights.py runs_abl_no_corner
python export_weights.py runs_abl_strict
python evaluate_v6_plus.py data/snapshots.csv --v6 runs_plus --out results_plus
```

**Timing:** on a 12-core PC with `--threads 4`, one step takes ≈ 0.2 s, so a run takes up to
≈ 70 min if it uses all 20,000 steps (less if it stops early). Each run writes `run_info.json`
(when it stopped, best step, learning-rate halvings, time) next to `V6_PINN.pt`.
`--device cuda` is available if you have an NVIDIA GPU, but that path has not been tested.

## What to send back
The `runs_plus` and `runs_abl_*` folders (each `seedN` folder has `V6_PINN.pt`,
`V6_PINN_weights.npz`, `V6_PINN_history.csv`, `run_info.json`) and the console logs if possible.
We will evaluate everything with the same metrics as our models (overall, corner, lower-cavity and
slow-region RMSE, interior divergence, net mass flux, flow topology, and your vortex-centre matching
with an extra strict version that only counts a match within 0.1 m of the reference centre).
