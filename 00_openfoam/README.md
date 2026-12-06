# OpenFOAM lid-driven cavity cases
Rami Hassbini and Mohammad Hani Alwaw, MECH 798M (AUB)

This folder generates and runs every CFD case used in the project. Sections 1–7 describe the original six-case
campaign on a 40 × 40 grid (stages V1–V4, case dictionaries in `cases/`). Section 8 describes the 16-geometry
80 × 80 campaign used for V5, V6 and the final comparison, and the mesh study.

## 1. Windows installation
Open PowerShell as administrator:
```powershell
wsl --list --verbose
wsl --install -d Ubuntu-22.04
```
If already installed, skip installation. Restart if prompted, launch Ubuntu 22.04
from Start, create a Linux username/password. Confirm WSL version 2 using
`wsl -l -v` in PowerShell.

In Ubuntu (not PowerShell):
```bash
sudo apt update
sudo apt install -y openfoam paraview python3 unzip
source /usr/share/openfoam/etc/bashrc
command -v icoFoam
command -v blockMesh
```
If the package is unavailable, enable Ubuntu's universe repository using
`sudo add-apt-repository universe` then repeat apt update/install.
If bashrc is not found, locate it with `dpkg -L openfoam | grep bashrc`.
This package targets Ubuntu's OpenFOAM v1912 family with icoFoam, not the
new Foundation modular solvers; do not mix installations.

## 2. Run the cases
Download the ZIP and extract it into Windows Downloads. From Ubuntu, copy
the extracted folder to Linux (replace YOUR_WINDOWS_USERNAME):
```bash
cp -r "/mnt/c/Users/YOUR_WINDOWS_USERNAME/Downloads/MECH798M-Cavity-PINN/00_openfoam" ~/cavity_openfoam
cd ~/cavity_openfoam
bash run_all.sh
```
All six cases run sequentially. Each case has blockMesh, checkMesh, icoFoam,
and postProcess logs. Run time depends on hardware. Monitor in a second terminal:
`tail -f ~/cavity_openfoam/cases/AR_0.8/log.icoFoam`.
Do not run two campaigns in the same case directory.

## 3. Numerical setup
2D finite volume mesh: 40 x 40 x 1 cells; z thickness 0.01 m, empty front/back.
Width 1 m, height H = aspect ratio in metres. Lid speed 1 m/s in +x;
other walls no slip; pressure zero gradient with a reference cell.
Incompressible constant viscosity, laminar, transient PISO (icoFoam),
Euler time integration, central spatial interpolation, fixed timestep
computed for each grid; end time 100 s; snapshots every 10 s.
nu = 0.01 m²/s; Re based on width = 100. This is a benchmark fluid
with artificially elevated viscosity, NOT realistic atmospheric air.
A physical-air case needs a separate Reynolds number and model assessment.
Pressure p is kinematic pressure, m²/s², not Pa.

| H/W | Split | Cells |
| --- | --- | --- |
| 0.8 | train | 1600 |
| 0.9 | validation | 1600 |
| 1.0 | train | 1600 |
| 1.1 | validation | 1600 |
| 1.2 | train | 1600 |
| 1.5 | test | 1600 |

## 4. Outputs
results/all.csv (9600 cell-center rows), train.csv (4800), validation.csv
(3200), test.csv (1600), six per-case CSV files, convergence.csv,
run_environment.txt. CSVs are generated only by actual solver runs.
Columns: case, split, H_W, x, y, x_W, y_H, u, v, speed, p_kinematic, time_s.
The MATLAB grid may have 41 x 41 nodal samples; these 40 x 40 finite-volume
cell-center values are NOT collocated with nodes. Interpolate the MATLAB
prediction at CFD cell-center coordinates or evaluate the PINN directly there.
Avoid interpolating across different aspect-ratio cases.
Keep the held-out test geometry out of training and hyperparameter selection.

## 5. Visualize
In Ubuntu: `paraview cases/AR_1.0/cavity.foam`.
Click Apply, select the final time, choose U Magnitude for coloring.
Set view normal to XY, use Glyph for velocity vectors, Stream Tracer
with seeds inside the cavity for streamlines. If WSL graphics fail,
install Windows ParaView and open the case via the WSL filesystem path
(access via Windows Explorer: `\\wsl.localhost\Ubuntu-22.04\home`).

## 6. Quality gate and mesh refinement
Mesh OK and solver End are necessary but insufficient. convergence.csv checks
RMS velocity change between 90 and 100 s (threshold 1e-5 m/s, provisional).
Review solver logs, continuity errors, Courant numbers, and temporal change.
If not steady, extend simulation and adapt the exporter end-time check.
Do not train on failed/unverified cases.
Generate independent refined cases:
```bash
python3 generate_cases.py --nx 80 --root cases80
bash run_all.sh cases80 results80
python3 generate_cases.py --nx 160 --root cases160
bash run_all.sh cases160 results160
```
Compare interpolated centerline profiles and vortex locations; quantify mesh
sensitivity rather than assuming the coarsest mesh is adequate.
Reference benchmark: Ghia, Ghia & Shin (1982), JCP 48, 387–411,
doi:10.1016/0021-9991(82)90058-4. Compare u(x=0.5,y) and v(x,y=0.5)
for the square cavity at Re=100; use appropriate interpolation.

## 7. MATLAB
```matlab
T = readtable('results/train.csv');
X = [T.x, T.y, T.H_W];
Y = [T.u, T.v];
V = readtable('results/validation.csv');
S = readtable('results/test.csv');
```
Normalize using training statistics only if needed. Use the same coordinates
and physical parameters for CFD, MLP and PINN comparisons.

## 8. Expanded 80 × 80 campaign and mesh study (V2, V5, V6, final models)
The 16 geometries of the final study (train 0.7, 0.8, 0.85, 0.95, 1.0, 1.05, 1.15, 1.2, 1.25, 1.3; validation 0.9, 1.1, 1.35;
held out 1.5, 1.6, 1.8) are generated with `generate_expanded_cases.py`, which saves a snapshot every second:
```bash
python3 generate_expanded_cases.py --nx 80 --root cases_expanded80 --campaign expanded
bash run_all.sh cases_expanded80 results_expanded80
python3 export_snapshots.py cases_expanded80 snapshots.csv --final-only
```
The mesh study re-runs H/W = 1.0 and 1.5 on finer grids:
```bash
python3 generate_expanded_cases.py --nx 160 --root cases_mesh160 --campaign mesh
bash run_all.sh cases_mesh160 results_mesh160
python3 export_snapshots.py cases_mesh160 mesh160_final.csv --final-only
# repeat with --nx 80 for mesh80_final.csv, then compare the grids (arguments: three CSV files and an output folder)
python3 mesh_compare.py <40x40.csv> mesh80_final.csv mesh160_final.csv mesh_out
```
All 16 expanded cases met the 1e-5 m/s convergence criterion at t = 100 s. The exported results are in `../data/`
(`snapshots.csv` = 80 × 80 campaign, `mesh80_final.csv` / `mesh160_final.csv` = mesh study,
`original40_final.csv` / `original40_transient.csv` = original 40 × 40 campaign).
`plots/plot_openfoam.py` and `plots/plot_transient.py` draw contours, streamlines and centrelines from these CSV files;
`plots/mesh_figures/` holds the centreline overlays of the mesh study.
