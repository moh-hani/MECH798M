# V6+ lid-driven cavity results

This package reproduces the CPU run used for the H/W = 1.8 comparison. It adds H/W = 1.5 and 1.6 comparisons, centerline profiles, and cellwise CSV exports. All results use the saved OpenFOAM field at 100 s, with a width of 1 m and an 80 × 80 mesh for each geometry. The PINN gives a steady velocity field.

## Main files

| File | Contents |
|---|---|
| data/snapshots.csv | Original OpenFOAM data and train/validation/regression/test labels for 16 geometries |
| data/V5A_reference_predictions.csv | Previous V5A seed-0 prediction data for the three evaluation geometries |
| runs/seed0/V6_PINN.pt | Trained V6+ checkpoint |
| runs/seed0/run_info.json | Exact run arguments, training time, and checkpoint selection |
| results/predictions_all_cases.csv | 102,400 cell centers with CFD and V6+ velocity, speed and vector-error magnitude |
| results/predictions_evaluation_cases.csv | 19,200 matched cell centers with all three velocity fields |
| results/V5A_V6_Plus_metrics.csv | Full and local vector RMSE and relative L2 error for V5A and V6+ |
| results/vortex_centers.csv and results/vortex_matches.csv | V6+ and OpenFOAM rotation centers, match status, and displacement |
| results/figures/ | Three-panel contours and streamlines, lower-cavity zooms, and centerline velocity profiles |

## Findings

H/W = 1.5 is a regression check. H/W = 1.6 and 1.8 are held-out tests. All three were withheld from labeled training and excluded from physics sampling within ±0.025 in H/W.

For H/W = 1.8, V6+ detects four centers matching OpenFOAM by region and rotation direction. The lower secondary center is displaced by 0.062 m. Lower-interior vector RMSE fell from 0.02376 to 0.01741 m/s compared with V5A. Full-field RMSE rose from 0.02976 to 0.08008 m/s, and both bottom-corner RMSEs rose. For H/W = 1.5 and 1.6, V6+ has higher full and lower-interior RMSE than the saved V5A run.

Vector RMSE is sqrt(mean((u_pred-u_CFD)^2+(v_pred-v_CFD)^2)). The lower-interior mask is 0.08 < x/W < 0.92 and 0.035 < y/H < 0.52. The two corner masks use y/H < 0.25 and x/W < 0.25 or x/W > 0.75. Center matches indicate compatible rotation and region and can still have substantial position error. The comparison uses one seed per model and different training budgets.

## Reproduce from the saved checkpoint

From this folder with Python, PyTorch, NumPy, pandas, SciPy and Matplotlib installed:

```text
python export_predictions.py
python evaluate_v6_plus.py data/snapshots.csv --v6 runs --out results
python plot_comparison.py 1.5
python plot_comparison.py 1.6
python plot_comparison.py 1.8
python plot_centerlines.py
```

## Retrain

```text
python train_v6_plus.py data/snapshots.csv retrained/seed0 --schedule plateau --max-steps 1500 --pde-mode range --pde-exclude .025 --lbfgs-steps 0 --batch 256 --n-pde 64 --val-every 250
```

The original run took 165.5 s wall time including startup and I/O. Warm prediction for 6,400 cells took a median 16.67 ms over 15 repetitions on two CPU threads. The original H/W = 1.8 plotting command took 7.24 s including loading, prediction timing and PNG export.
