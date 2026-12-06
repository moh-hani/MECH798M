# Physics-informed neural networks for flow in unseen lid-driven cavity geometries

**MECH 798M, American University of Beirut, December 2026**
Rami Hassbini and Mohammad Hani Alwaw

Paper: [`05_reports/paper/MECH798M_paper.pdf`](05_reports/paper/MECH798M_paper.pdf), *When Low Velocity Error Hides the Wrong Vortex: Geometry Extrapolation in Lid-Driven Cavity Flow*. Appendix A of the paper is the full research iteration log.

Can a neural network trained on CFD solutions for some cavity shapes predict the flow in shapes it has never seen, and does physics help it do so? We train on OpenFOAM solutions of the 2-D lid-driven cavity at Re = 100 for aspect ratios H/W = 0.7–1.3 and test on taller cavities, H/W = 1.5, 1.6 and 1.8. Three models are compared with the same data, the same 4 × 96 tanh network and the same stopping rule (3 random seeds each):

| Model | Physics |
|---|---|
| **MLP** | none (data only); no flow through the walls is built in |
| **PINN** | continuity, momentum, wall and vorticity terms as **penalties** in the loss |
| **ψ-PINN** | the network predicts a stream function ψ, u = ∂ψ/∂y, v = −∂ψ/∂x: mass conservation is **built in**; vorticity-transport residual in the loss |

## Main result (3-seed means on the held-out shapes)

| | RMSE 1.5 / 1.6 / 1.8 (mm/s) | Slow-flow error (mm/s) | Divergence (1/s) | Lower vortex within 0.1 m | Particle unevenness (OpenFOAM 0.50) |
|---|---|---|---|---|---|
| MLP | **5.4** / **8.4** / 18.2 | 5.9 | 0.078 | 0 of 9 | 1.83 |
| PINN | 8.8 / 11.4 / 18.0 | 5.0 | 0.048 | 1 of 9 | 1.15 |
| ψ-PINN | 7.3 / 9.2 / **13.3** | **2.0** | **≈ 0** | **7 of 9** | **0.50** |

By RMSE alone the data-only MLP wins near the training data. The slow-flow, vortex and particle-transport tests show that the ψ-PINN is the only model that reproduces the slow lower flow and moves fluid like OpenFOAM.

## Repository structure

```
data/                                   OpenFOAM results (CSV): 16-geometry 80 x 80 campaign, mesh study, original 40 x 40 campaign
00_openfoam/                            OpenFOAM case generators, case dictionaries, run and export scripts, CFD plots
01_V5_baseline/                         Stage V5: first MLP vs PINN comparison (3x64 networks, 6 000 steps, 3 seeds)
02_V6_experiments_and_evaluation/       Stage V6 experiments, final MLP/PINN training, all evaluation and figures
   train_v6a.py ... train_v6f.py        V6 training scripts (each adds one option to the previous one)
   final_compare.py, particles.py,      metrics, particle test, evaluation of the stream-function PINN
   psi_eval.py, streamnet_np.py
   runs/                                trained weights (.mat) of the models in the final comparison + result tables
   psi_runs/, friend_runs/              final and original (first-branch) stream-function PINN weights (.npz)
   lab/                                 builders of the interactive lab and the presentation
03_stream_function_PINN/                PyTorch code of the stream-function PINN
   1_original_V6/                       first version (Fourier features, lower-cavity emphasis, L-BFGS)
   2_V6_plus/                           + physics over H/W 0.7-2.0, train to convergence, lid-corner weighting
   3_final/                             final version, Colab notebook, trained checkpoints (.pt) and logs
04_interactive_lab_and_presentation/    ready-to-open HTML files (no installation needed)
05_reports/                             the paper (PDF + LaTeX source) and a one-page derivation
```

Each folder has its own README with the exact commands.

## Quick start

**Look at the results without installing anything:** open the two HTML files in `04_interactive_lab_and_presentation/` in a browser. All predictions are computed live in the page from the trained weights.

**Re-run the evaluation** (Python 3.10+):

```bash
pip install -r requirements.txt
cd 02_V6_experiments_and_evaluation
cp ../data/snapshots.csv .            # the scripts read snapshots.csv from the current folder (Windows: copy ..\data\snapshots.csv .)
python final_compare.py               # all metrics for MLP, PINN, hybrid, original ψ-PINN -> runs/final_compare.csv
python psi_eval.py final_s0=psi_runs/final_s0/V6_PINN_weights.npz final_s1=psi_runs/final_s1/V6_PINN_weights.npz final_s2=psi_runs/final_s2/V6_PINN_weights.npz control_s0=psi_runs/control_s0/V6_PINN_weights.npz
python particles.py                   # particle transport test -> runs/particles.csv
```

**Retrain:** see `02_V6_experiments_and_evaluation/README.md` (MLP and PINN, NumPy, CPU) and `03_stream_function_PINN/3_final/README.md` (ψ-PINN, PyTorch; a free Colab GPU is recommended).

**Re-run the CFD:** see `00_openfoam/README.md` (OpenFOAM icoFoam on Ubuntu/WSL).

## Data

`data/snapshots.csv` (102 400 rows) holds the OpenFOAM (icoFoam) solution at t = 100 s for 16 aspect ratios on an 80 × 80 mesh. W = 1 m, lid speed U = 1 m/s, ν = 0.01 m²/s, Re = 100. See `data/README.md` for all files and columns.

| split | H/W | use |
|---|---|---|
| train | 0.7, 0.8, 0.85, 0.95, 1.0, 1.05, 1.15, 1.2, 1.25, 1.3 | fitting |
| validation | 0.9, 1.1, 1.35 | early stopping and checkpoint choice |
| regression | 1.5 | held out (inspected in earlier stages) |
| test | 1.6, 1.8 | held out |

The held-out shapes were never used for training or checkpoint selection, but several development steps were judged at them (documented in the paper's iteration log), so the evaluation is a development benchmark rather than a blind test.

## Notes

- Only the weights of the models used in the final comparison are included; the run archives of all intermediate V6 experiments (about 65 MB, with predictions) are not.
- The PyTorch checkpoints (`.pt`) can be converted to NumPy (`.npz`) without PyTorch: `python pt_to_npz.py path/to/V6_PINN.pt` in `02_V6_experiments_and_evaluation`.
- An LLM assistant (Claude) was used for parts of the code, experiment suggestions and editing; every consultation is logged in Appendix A.13 of the paper.
- **Licence:** none. All rights reserved by the authors. The code and data may be viewed; please contact the authors before reusing them.
