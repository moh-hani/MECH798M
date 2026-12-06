# Stage V5: first MLP vs PINN comparison

16 OpenFOAM geometries, 3 × 64 tanh networks, 6 000 Adam steps (cosine learning rate), seeds 0–2.
The PINN uses continuity, wall, momentum and vorticity penalties with finite-difference derivatives.

| File | Content |
|---|---|
| `train_v5.py` | Trains the MLP and the PINN: `python train_v5.py ../data/snapshots.csv runs/seed0 --seed 0` |
| `fine_reference.py` | Evaluation against the 160 × 160 reference at H/W 1.5 (needs `fine160.csv`, not included) |
| `plot_v5.py`, `animate_v5.py`, `make_addendum.py` | Figures, tracer animations and the V5 research update |
| `run_in_MATLAB.m` | Loads the saved `.mat` networks in MATLAB |
| `runs/seed0-2/` | Trained weights (`V5_MLP.mat`, `V5_PINN.mat`), training histories and metrics |
| `*.csv` | V5 metrics: per seed, summary, convergence, mesh comparison |

Result (vector RMSE, m/s, 3 seeds): MLP 0.0383 / 0.0504 / 0.0833 and PINN 0.0318 / 0.0433 / 0.0744 at H/W 1.5 / 1.6 / 1.8.
Stage V6 later showed that this PINN advantage was mainly a convergence-speed effect (see the iteration log, Appendix A of the paper in `05_reports/paper`).
