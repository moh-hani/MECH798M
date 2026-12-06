# Data (OpenFOAM icoFoam results)

All files: W = 1 m, H = (H/W) m, lid speed 1 m/s, ν = 0.01 m²/s (Re = 100), cell-centre values.
Columns: `case, split, H_W, x, y, u, v, speed, p_kinematic, time_s, nx, ny` (velocities in m/s, kinematic pressure in m²/s²).

| File | Rows | Content | Used in |
|---|---|---|---|
| `snapshots.csv` | 102 400 | 16 geometries, 80 × 80, t = 100 s (steady state) | V5, V6, final models |
| `mesh80_final.csv` | 12 800 | H/W = 1.0 and 1.5, 80 × 80, t = 100 s | mesh study (V2) |
| `mesh160_final.csv` | 51 200 | H/W = 1.0 and 1.5, 160 × 160, t = 100 s | mesh study (V2), fine-grid check (V5) |
| `original40_final.csv` | 9 600 | 6 geometries (0.8–1.5), 40 × 40, t = 100 s | V1, V3 |
| `original40_transient.csv` | 105 600 | same 6 geometries, t = 0, 10, …, 100 s | V4 (transient) |

The split column of `snapshots.csv` gives the fixed geometry split (train / validation / regression / test).
How the cases were generated and run: `../00_openfoam/README.md`.
