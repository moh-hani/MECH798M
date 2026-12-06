# Final stream-function PINN

`train_psi_final.py` is a copy of `V6_CFD_Match/V6_plus/train_v6_plus.py` with the settings chosen from the V6 experiments.

| | Setting | Why |
|---|---|---|
| kept | stream function ψ, ψ = 0 on all walls | exact mass conservation (particle test: moves fluid like OpenFOAM) |
| kept | physics over H/W 0.7–2.0 (`--pde-mode range`) | the main reason physics helps at unseen geometries |
| kept | train to convergence (`--schedule plateau`, up to 30 000 steps) | the original 6 000 steps were far from converged |
| kept | soft lid-corner weighting (`--corner-soft 0.1`) | the two singular lid corners dominate the physics loss |
| kept | 4 × 96 network | capacity was the main limit of the data-fit; costs almost nothing extra on a GPU |
| removed | Fourier features (`--fourier 0`, original 5) | hurt extrapolation (+43 % at H/W 1.8) and added spurious eddies |
| removed | lower-cavity batch share and relative loss (`--lower-share 0 --w-rel 0`) | cost 1.5–1.8× in overall accuracy |
| removed | L-BFGS polishing (`--lbfgs-steps 0`) | did not improve the validation error in the original runs |

The control run `control_fourier_lower_s0` switches the removed features back on, to check the choice.

## Option A — Google Colab (recommended, free T4 GPU)
Upload `V6_psi_final.zip` to *My Drive*, open `run_colab.ipynb` in Colab, select a T4 GPU and run the cells in order.

## Option B — this PC (CPU)
```
cd 03_stream_function_PINN\3_final
python train_psi_final.py data\snapshots.csv runs_test --seed 0 --max-steps 100 --val-every 50 --threads 3 --device cpu
for %s in (0 1 2) do start "psi final s%s" cmd /k python train_psi_final.py data\snapshots.csv runs\final_s%s --seed %s --threads 3 --device cpu
start "psi control" cmd /k python train_psi_final.py data\snapshots.csv runs\control_fourier_lower_s0 --seed 0 --threads 3 --device cpu --fourier 5 --lower-share 0.5 --w-rel 0.1
```
(the first line is a short speed test; the others start four windows that train in parallel.)

Each run folder contains `V6_PINN.pt` (best checkpoint, updated during training), `V6_PINN_history.csv` and `run_info.json`.
