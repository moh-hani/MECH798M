# Stream-function PINN (PyTorch)

The network predicts a stream function ψ = 16x(1−x)η(1−η)·N(x, y, H/W), with η = y/H, and the velocity is
u = ∂ψ/∂y, v = −∂ψ/∂x. Mass conservation (∇·u = 0) and no flow through the walls therefore hold exactly for any weights.
The physics loss is the pressure-free vorticity-transport residual u·∇ω − ν∇²ω, with derivatives by automatic differentiation.

| Folder | Version |
|---|---|
| `1_original_V6/` | First version: Fourier features, half of each batch from the lower cavity, physics only at the training shapes, Adam (6 000 steps) + L-BFGS |
| `2_V6_plus/` | + physics and wall points over H/W 0.7–2.0, plateau schedule to convergence, soft lid-corner weighting (results of a short 1 500-step CPU run in `results/`) |
| `3_final/` | **Final model**: V6-plus without Fourier features, lower-cavity emphasis and L-BFGS; trained on a free Colab T4 GPU, seeds 0–2, plus a control run |

## Train the final model

```bash
cd 3_final
python train_psi_final.py ../../data/snapshots.csv runs/final_s0 --seed 0      # repeat with --seed 1, 2
```
On Google Colab: upload this folder and the data to Drive, open `run_colab.ipynb`, select a T4 GPU and run the cells.
`3_final/runs/` holds the trained checkpoints (`V6_PINN.pt`) and training logs. The same weights in NumPy format
(`.npz`), used for all evaluation, are in `../02_V6_experiments_and_evaluation/psi_runs/`.

The README files inside each folder are the original notes written at the time; some paths in them refer to the
original project folder.
