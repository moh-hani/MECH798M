# V6 experiments — lid-driven cavity, MLP vs PINN (2 Dec 2026)

All runs use the V5 data (`snapshots.csv`, 16 geometries, 80 × 80, t = 100 s) and the V5 network
(3 × 64 tanh, inputs x/W, y/H, H/W). Test geometries H/W = 1.5, 1.6, 1.8 were not used for training or checkpoint selection (some steps below were nevertheless judged at them; see the iteration log in the paper); checkpoints are selected on the validation geometries 0.9, 1.1, 1.35.
Metrics = vector RMSE (m/s), corner RMSE (lower 25 % × outer quarters), divergence RMS (1/s),
"topology" = % of the lower 60 % of the cavity where sign(ψ) matches OpenFOAM.

## Files
| File | What it is |
|---|---|
| `train_v6a.py` | Copy of `train_v5.py`. New options `--phys_lo/--phys_hi` draw the H/W of collocation and wall points continuously from that range (instead of only the 10 training geometries); `--exclude d` skips H/W within ±d of 1.5, 1.6, 1.8. Without these options it is identical to V5. |
| `train_v6b.py` | `train_v6a.py` + `--plateau`: learning rate starts at 1e-3, halves after 1,500 steps without a 0.1 % validation improvement, stops when lr < 2e-5 or 4,000 steps after the best checkpoint (cap `--steps`). Writes `*_stop.txt`. |
| `train_v6c.py` | `train_v6b.py` + `--corner_excl r`: no collocation or wall points within r of the two lid corners (CFD data there is kept). |
| `train_v6d.py` | `train_v6c.py` + `--corner_soft L`: momentum and wall penalties multiplied by min(1, d/L)², d = distance to the nearest lid corner (continuity kept at full weight). |
| `train_v6e.py` | `train_v6d.py` + `--phys_scale s`: multiplies the continuity, momentum and wall weights (vorticity-label weight unchanged). |
| `blend.py` | The "known model": cubic splines of OpenFOAM u, v, p for each *training* geometry in (x/W, y/H), linear in H/W between the two nearest training geometries, linear extrapolation beyond (1.25 → 1.3 trend). `walls=True` adds the boundary-condition values at the walls before fitting. |
| `train_v6h.py` | Hybrid: prediction = blend + network correction (`--hybrid`); last layer starts at zero; `--select_last` keeps the final weights (fixed budget chosen in advance, because validation geometries always prefer the blend); `--blend_walls`; `--soft_cont` also applies the soft lid-corner weight to continuity. |
| `viz_common.py`, `viz_make.py` | Comparison figures in `figures/` (MLP vs PINN A vs Hybrid vs OpenFOAM; median seed per model: MLP s1, PINN A s0, Hybrid s0). |
| `train_v6w.py` | `train_v6e.py` + `--rel_eps ε`: speed-relative data loss, weight 1/(|u|²+ε²) normalized to mean 1; early stopping uses the same weighted validation error. |
| `eval_corner.py` | Overall / bottom-corner / slow-region (|u| < 1 cm/s) RMSE and lower-cavity ψ-sign topology. |
| `train_v6n.py` | `train_v6e.py` + `--hard_normal`: u = 4x(1−x)·N_u, v = 4η(1−η)·N_v (η = y/H) — no flow through any wall by construction; the wall loss then only acts on the along-wall conditions. |
| `eval_hard.py`, `eval_hard3.py` | Hard-BC evaluation (net flux, wall errors, interior divergence), seed 0 and 3 seeds (`runs/summary_hard_3seeds.csv`). |
| `train_v6f.py` | `train_v6n.py` + ideas from the stream-function branch: `--fourier K` (sin/cos of x and y/H at π·2^j, j < K), `--width/--depth`, `--lower_share s --w_rel w` (share of each data batch from the lower cavity/corners + relative loss there). |
| `eval_models.py`, `viz_lower.py` | Evaluation incl. the branch's vortex-centre matching (loose and strict ≤ 0.1 m) and lower-cavity figures `figures/L1–L4`. |
| `streamnet_np.py`, `compare_all.py`, `friend_vortex_tools.py` | NumPy port of the original stream-function network (exact derivatives; matches the PyTorch validation MSE to 1e-9) and the full comparison pipeline for the branch's runs. |
| `eval_big.py`, `eval_big3.py`, `viz_big.py` | Bigger-network evaluation (3 seeds) and figures `figures/B1–B4`. `eval_big.py` also reads the seed-0 4×96 files saved before the save-line fix (see Step 11). |
| `analyze_runs.py` | Summary tables and the ψ-sign topology metric. |
| `c1_diag.py` | Where the converged PINN's physics loss and data error come from (lid corners vs rest). |
| `summarize3.py` | 3-seed summary incl. RMSE with and without the lid-corner cells. |
| `runs_v6.tgz` | All run folders (metrics, histories, `.mat` weights, predictions). |

## Step 0 — reproduction
`train_v5.py --seed 0` reproduced the saved V5 seed-0 metrics exactly (PINN 0.028364, MLP 0.038022 at H/W 1.5).

## Step 1 — the V5 networks were under-trained (`runs/s10k_s0`, `runs/s15k_s*`)
Unchanged script, more steps. Mean ± SD over seeds 0–2 at 15k steps:

| H/W | MLP 15k | PINN (V5 physics) 15k | V5 result (6k) |
|---|---|---|---|
| 1.5 | 0.0222 ± 0.0006 | 0.0229 ± 0.0010 | PINN −17 % |
| 1.6 | 0.0313 ± 0.0006 | 0.0337 ± 0.0024 | PINN −14 % |
| 1.8 | 0.0552 ± 0.0036 | 0.0620 ± 0.0067 | PINN −11 % |

The V5 PINN advantage came mostly from faster convergence; with physics only at training
geometries it disappears (or reverses) when both models are trained longer.

## Step 2 — physics across the geometry range, "PINN A" (`runs/A_s*`, `runs/Ax_s0`)
`train_v6a.py --steps 15000 --phys_lo 0.7 --phys_hi 2.0`. Only the H/W of the label-free
collocation/wall points changes; CFD data and vorticity labels stay on the training geometries.

| H/W | MLP 15k | PINN A 15k | A vs MLP | Strict control (±0.05 excluded), seed 0 |
|---|---|---|---|---|
| 1.5 | 0.0222 ± 0.0006 | 0.0212 ± 0.0008 | −5 % | 0.0213 |
| 1.6 | 0.0313 ± 0.0006 | 0.0276 ± 0.0013 | −12 % | 0.0276 |
| 1.8 | 0.0552 ± 0.0036 | 0.0427 ± 0.0018 | −23 % | 0.0414 |

Corner RMSE 2–3 × lower and divergence 2.3–2.9 × lower than the MLP. At 1.6 and 1.8 every
PINN A seed beats every MLP seed. The strict control shows the gain does not depend on
enforcing physics at the exact test geometries.

## Step 3 — both models trained to convergence (`runs/C_s*`)
`train_v6b.py --steps 40000 --plateau --phys_lo 0.7 --phys_hi 2.0`, seeds 0–2.

| H/W | MLP converged | PINN A converged | Corner RMSE MLP / PINN | Divergence MLP / PINN | Topology MLP / PINN |
|---|---|---|---|---|---|
| 1.5 | 0.0115 ± 0.0014 | 0.0158 ± 0.0008 | 0.0068 / 0.0049 | 0.157 / 0.053 | 73 % / 73 % |
| 1.6 | 0.0174 ± 0.0019 | 0.0211 ± 0.0011 | 0.0104 / 0.0054 | 0.175 / 0.053 | 70 % / 71 % |
| 1.8 | 0.0332 ± 0.0039 | 0.0335 ± 0.0009 | 0.0202 / 0.0070 | 0.214 / 0.054 | 63 % / 71 % |

The PINN plateaus at about 23–26k steps (best validation MSE ≈ 3.5e-5); the MLP keeps
improving to the 40k cap for 2 of 3 seeds (≈ 1.1–1.9e-5).

## Step 4 — the lid corners (`runs/D05_s0`, `runs/S10_s*`, `c1_diag.py`)
**Diagnosis (converged PINN A, seed 0).** Within 0.05 m of the two lid corners, 0.11 % of the
collocation points carry 43 % of the momentum loss (within 0.1 m: 0.55 % → 70 %); 3.4 % of the
wall points carry 77 % of the wall loss. Away from the lid corners the PINN fits the training
geometries as well as the MLP (MSE 2.18e-5 vs 2.17e-5 at H/W 1.0); 64–69 % of its data error sits
in the corner zones (MLP: 28–32 %).

**CFD reliability at the lid corners (fine160.csv vs 80 × 80, block-averaged).** Mesh
difference within 0.05 m of the lid corners: 0.047 m/s (H/W 1.0) and 0.053 m/s (H/W 1.5), versus
0.0012–0.0019 m/s elsewhere; these 0.25–0.4 % of cells produce 67–85 % of all mesh disagreement.
Bottom-corner vortices are mesh-converged (difference ≈ 0.00007 m/s). We therefore also report
RMSE excluding the cells within 0.05 m of the lid corners.

**Fixes tried.** Hard exclusion (r = 0.05, seed 0 only) and soft down-weighting (L = 0.1, 3 seeds),
both converged with physics over H/W 0.7–2.0:

| H/W | MLP | PINN A | PINN A + soft 0.1 |
|---|---|---|---|
| 0.9 / 1.1 / 1.35 (val) | 0.0054 / 0.0049 / 0.0062 | 0.0077 / 0.0073 / 0.0101 | 0.0061 / 0.0059 / 0.0085 |
| 1.5 all cells | 0.0115 ± 0.0014 | 0.0158 ± 0.0008 | 0.0147 ± 0.0006 |
| 1.6 all cells | 0.0174 ± 0.0019 | 0.0211 ± 0.0011 | 0.0208 ± 0.0011 |
| 1.8 all cells | 0.0332 ± 0.0039 | 0.0335 ± 0.0009 | 0.0356 ± 0.0027 |
| 1.5 / 1.6 / 1.8 without lid corners | 0.0110 / 0.0168 / 0.0326 | 0.0121 / 0.0173 / 0.0296 | 0.0120 / 0.0178 / 0.0321 |
| Bottom-corner RMSE at 1.8 | 0.020 | 0.007 | 0.007 |
| Divergence RMS at 1.8 | 0.214 | 0.054 | 0.047 |

Soft weighting helps modestly near the training range (≈ 20 % on validation, 7 % at 1.5) but not at
1.8. Seed 0 alone suggested the soft-weighted PINN beat the MLP everywhere outside the lid corners;
over 3 seeds this does not hold. The PINN's lid-corner error (0.17–0.34 m/s) remains 3–6 × the CFD
mesh uncertainty there.

## Step 5 — physics-weight sensitivity (`runs/L0.3_s0`, `runs/L3_s0`, seed 0, converged, PINN A setup)
`train_v6e.py --phys_scale s` multiplies the continuity, momentum and wall weights.

| H/W | MLP (no physics) | λ × 0.3 | λ × 1 | λ × 3 |
|---|---|---|---|---|
| 0.9 / 1.1 / 1.35 (val) | 0.0060 / 0.0055 / 0.0069 | 0.0070 / 0.0065 / 0.0091 | 0.0083 / 0.0074 / 0.0098 | 0.0101 / 0.0096 / 0.0122 |
| 1.5 | 0.0129 | 0.0163 | 0.0159 | 0.0176 |
| 1.6 | 0.0191 | 0.0236 | 0.0215 | 0.0224 |
| 1.8 | 0.0351 | 0.0406 | 0.0329 | 0.0322 |
| Divergence RMS | 0.14–0.19 | ≈ 0.07 | ≈ 0.05 | ≈ 0.04 |
| Best validation MSE | 1.9e-5 | 2.9e-5 | 3.7e-5 | 5.7e-5 |

Stronger physics → better extrapolation and physics, worse fit near the training data. No λ beats
the MLP at 1.5/1.6. Selecting λ on the validation geometries (all inside or at the edge of the
training range) would choose λ × 0.3, the worst at the test geometries: interpolation-only
validation cannot select a PINN for extrapolation. The original λ was a sensible choice.

## Step 6 — hybrid model: CFD blend + physics-informed correction (`runs/H_s0`, `runs/H2_s*`)
Prediction = blend(x/W, y/H, H/W) + network(x/W, y/H, H/W). Data, wall, continuity and momentum
losses act on the combined field; physics collocation over H/W 0.7–2.0. 15k steps (cosine), final weights.

* First attempt (`runs/H_s0`, no corner weighting): the correction stayed tiny (0.002–0.008 m/s) and
  improved the blend by only 4–6 %. Cause: the blend's continuity residual at the two lid corners
  (≈ 8–9 1/s within 0.05 m, vs ≈ 0.03 in the interior) dominated the physics loss.
* Fixed version (`runs/H2_s*`: `--blend_walls --corner_soft 0.1 --soft_cont`), 3 seeds:

| H/W | Blend alone | Hybrid PINN | Gain from physics | MLP converged | PINN A converged |
|---|---|---|---|---|---|
| 0.9 / 1.1 / 1.35 (val) | 0.0008 / 0.0006 / 0.0010 | ≈ 0.0012–0.0016 (seed 0) | — | 0.0054 / 0.0049 / 0.0062 | 0.0077 / 0.0073 / 0.0101 |
| 1.5 | 0.0097 | **0.0086 ± 0.0009** | −11 % | 0.0115 ± 0.0014 | 0.0158 ± 0.0008 |
| 1.6 | 0.0193 | **0.0168 ± 0.0017** | −13 % | 0.0174 ± 0.0019 | 0.0211 ± 0.0011 |
| 1.8 | 0.0454 | 0.0389 ± 0.0039 | −14 % | **0.0332 ± 0.0039** | 0.0335 ± 0.0009 |
| Divergence RMS (1/s), test | — | 0.14–0.15 | | 0.16–0.21 | ≈ 0.05 |

The correction uses no extra data: it removes 11–14 % of the blend's extrapolation error purely
through the equations (correction RMS ≈ 5, 9, 19 mm/s at 1.5, 1.6, 1.8 for seed 0). The hybrid is
the most accurate model at 1.5 (every seed beats every MLP seed), ties the MLP at 1.6, and is
≈ 17 % worse than the pure networks at 1.8, where the two-geometry linear extrapolation of the
blend is too crude a starting point. Seed 1 gained much less than seeds 0 and 2.

## Step 7 — visual comparison of the three approaches (`figures/`)
1. `1_fields.png` — all three capture the primary vortex; lower cavity differs: MLP has no closed
   lower vortex at 1.6/1.8 (crossing streamlines = mass not conserved); PINN A forms a closed lower
   vortex at 1.8 close to OpenFOAM's (≈ (0.56, 0.48) vs (0.55, 0.41)); the Hybrid forms a smooth lower
   vortex but too high (≈ y 0.72 at 1.8), inherited from the blend's extrapolation.
2. `2_errors.png` — complementary error patterns: PINN A's error sits almost only at the two lid
   corners (cleanest interior); the Hybrid is clean at the lid corners but has large diagonal
   interior lobes at 1.6/1.8 (blend extrapolation); the MLP's error is spread everywhere.
3. `3_lower_cavity.png` (log speed) — no model reproduces the two separate corner vortices at 1.5.
4. `4_across_geometries.png` — Hybrid ≈ blend inside the training range (≈ 0.001 m/s, 5–7 × better
   than the networks), crosses above both networks near H/W 1.65–1.7; PINN A has the flattest error
   growth, narrowest seed band and low, flat divergence (the Hybrid's high divergence comes almost
   entirely from the lid-corner cells; interior ≈ 0.03 1/s).
5. `5_hybrid_correction.png` — the physics correction acts mainly around the primary vortex and
   leaves the lower diagonal error lobes almost untouched.
6. `6_centerlines.png` — all agree at 1.5; at 1.8, v across the mid-height separates them: PINN A
   has the right shape, the MLP is shifted, the Hybrid is badly wrong on the right side.

## Step 8 — corner-aware (speed-relative) data loss (`runs/W05_*_s0`, seed 0, converged, ε = 0.05 m/s)
Data error weighted by 1/(|u|²+ε²) for both models (MLP = control), PINN A setup otherwise.

| H/W | MLP → MLP weighted (RMSE / slow-region RMSE / topology) | PINN A → PINN A weighted |
|---|---|---|
| 1.35 | 0.0069→0.0197 / 0.0042→0.0019 / 78→87 % | 0.0098→0.0192 / 0.0035→0.0039 / 87→84 % |
| 1.5 | 0.0129→0.0260 / 0.0100→0.0060 / 62→71 % | 0.0159→0.0261 / 0.0045→0.0049 / 72→68 % |
| 1.6 | 0.0191→0.0327 / 0.0154→0.0109 / 62→58 % | 0.0215→0.0314 / 0.0053→0.0062 / 71→65 % |
| 1.8 | 0.0351→0.0521 / 0.0273→0.0264 / 61→42 % | 0.0329→0.0423 / 0.0071→0.0097 / 86→70 % |

Negative result. The overall error rises 1.5–3 × for both models (the fast flow loses ≈ 96 % of
its weight). The MLP gains in the slow regions only near the training data (1.35–1.5); the PINN
gains nothing, because PINN A was already 2–4 × better than the MLP in the slow regions and the
reweighting upsets its data/physics balance. The remaining lower-cavity errors are an
extrapolation problem, not a loss-scaling one.

## Step 9 — hard no-penetration boundary conditions (from the stream-function branch) (`runs/N_*_s*`)
u = 4x(1−x)·N_u, v = 4η(1−η)·N_v (η = y/H): u = 0 on the side walls and v = 0 on floor and lid
exactly. Applied to both MLP and PINN A (matched); converged, physics over 0.7–2.0, 3 seeds.

| H/W | MLP | MLP + hard | PINN A | **PINN A + hard** | Hybrid |
|---|---|---|---|---|---|
| 0.9 / 1.1 / 1.35 | 0.0054 / 0.0049 / 0.0062 | 0.0064 / 0.0054 / 0.0058 | 0.0077 / 0.0073 / 0.0101 | 0.0084 / 0.0071 / 0.0088 | **0.0012 / 0.0012 / 0.0016** |
| 1.5 | 0.0115 ± 0.0014 | 0.0104 ± 0.0001 | 0.0158 ± 0.0008 | 0.0118 ± 0.0017 | **0.0086 ± 0.0009** |
| 1.6 | 0.0174 ± 0.0019 | 0.0163 ± 0.0013 | 0.0211 ± 0.0011 | **0.0143 ± 0.0021** | 0.0168 ± 0.0017 |
| 1.8 | 0.0332 ± 0.0039 | 0.0335 ± 0.0059 | 0.0335 ± 0.0009 | **0.0201 ± 0.0021** | 0.0389 ± 0.0039 |
| Net flux at 1.5 / 1.6 / 1.8 (% of vortex flux) | 2.5 / 3.9 / 8.1 | 2.5 / 4.6 / 10.3 | 1.3 / 1.8 / 3.2 | 1.1 / 1.1 / 1.8 | 0.4 / 0.5 / 0.9 |
| Interior divergence 1.5–1.8 (1/s) | 0.09–0.15 | 0.10–0.17 | ≈ 0.037 | ≈ 0.055 | 0.02–0.08 |
| Topology at 1.8 | 63 % | 47 % | 71 % | 63 % | 58 % |

* PINN A + hard BC is the most accurate model far from the data: at 1.8 its error is 40 % below the
  MLP and PINN A, and every one of its seeds (≤ 0.0224) beats the best seed of every other model
  (≥ 0.0277). At 1.6 it is best on average (seed ranges overlap with MLP + hard).
* The hard constraint alone helps the MLP only a little (≈ 10 % at 1.5/1.6, none at 1.8); with
  physics the gain is 25–40 %: the constraint and the physics losses reinforce each other.
* Costs: divergence and along-wall error grow at the two lid corners (u is forced to 0 there while
  the lid moves at 1 m/s); interior divergence rises from ≈ 0.037 to ≈ 0.055 1/s; the lower-cavity
  topology at 1.8 drops (71 → 63 %). Seed 0 flattered the 1.5 result (0.0100 vs mean 0.0118).

## Step 10 — ideas from the stream-function branch added to PINN + hard walls (seed 0, converged; `runs/F_*`, `runs/LS_*`)
| H/W | PINN hard | + Fourier (5 octaves) | + lower-cavity emphasis (50 % batch, w_rel 0.1) |
|---|---|---|---|
| val 0.9 / 1.1 / 1.35 | 0.0078 / 0.0068 / 0.0077 | 0.0061 / 0.0046 / 0.0060 | 0.0126 / 0.0119 / 0.0141 |
| 1.5 overall / lower cavity / corners | 0.0100 / 0.0069 / 0.0041 | 0.0106 / 0.0096 / 0.0045 | 0.0182 / 0.0045 / 0.0019 |
| 1.6 overall / lower cavity / corners | 0.0124 / 0.0091 / 0.0045 | 0.0152 / 0.0130 / 0.0062 | 0.0214 / 0.0065 / 0.0026 |
| 1.8 overall / lower cavity / corners | 0.0184 / 0.0138 / 0.0054 | 0.0263 / 0.0195 / 0.0097 | 0.0283 / 0.0107 / 0.0045 |

* Fourier features improve interpolation (validation −20–30 %, lower interior divergence) but
  hurt extrapolation (+43 % at 1.8) and add spurious eddies; same pattern for the MLP control.
* Lower-cavity emphasis improves the lower cavity (−20–35 %, corners and slow flow ≈ halved; the
  only model to capture OpenFOAM's left corner vortex at 1.5, lower cell much closer at 1.8) but
  costs 1.5–1.8 × overall accuracy and adds several weak spurious eddies (not converged at 40k steps).
  Judged not better overall.

## Step 11 — bigger network, 4 × 96 instead of 3 × 64 (size of the stream-function branch), hard walls, converged, 3 seeds (`runs/BIG_*`)
| H/W | MLP 3×64 | **MLP 4×96** | PINN 3×64 | PINN 4×96 | Hybrid |
|---|---|---|---|---|---|
| 0.9 / 1.1 / 1.35 | 0.0064 / 0.0054 / 0.0058 | 0.0042 / 0.0032 / 0.0032 | 0.0084 / 0.0071 / 0.0088 | 0.0070 / 0.0057 / 0.0073 | **0.0012 / 0.0012 / 0.0016** |
| 1.5 | 0.0104 ± 0.0001 | **0.0054 ± 0.0006** | 0.0118 ± 0.0017 | 0.0108 ± 0.0041 | 0.0086 ± 0.0009 |
| 1.6 | 0.0163 ± 0.0013 | **0.0084 ± 0.0010** | 0.0143 ± 0.0021 | 0.0137 ± 0.0052 | 0.0168 ± 0.0017 |
| 1.8 | 0.0335 ± 0.0059 | **0.0182 ± 0.0016** | 0.0201 ± 0.0021 | 0.0203 ± 0.0084 | 0.0389 ± 0.0039 |
| Lower-cavity RMSE 1.5 / 1.6 / 1.8 | 0.0089 / 0.0153 / 0.0327 | **0.0032 / 0.0052 / 0.0110** | 0.0085 / 0.0103 / 0.0135 | 0.0082 / 0.0102 / 0.0137 | 0.0089 / 0.0174 / 0.0396 |
| Interior divergence 1.5–1.8 | 0.10–0.17 | 0.06–0.11 | ≈ 0.055 | ≈ 0.037 | 0.02–0.08 |
| Net flux 1.5 / 1.6 / 1.8 (%) | 2.5 / 4.6 / 10.3 | 1.3 / 2.5 / 6.5 | 1.1 / 1.1 / 1.8 | 1.4 / 1.8 / 2.7 | 0.4 / 0.5 / 0.9 |

* The 4×96 MLP is the most accurate model at every test geometry (3 seeds): −54 % / −41 % / −9 %
  vs the 3×64 PINN with hard walls at 1.5 / 1.6 / 1.8 (at 1.8 the seed ranges overlap), and
  −37 % / −50 % / −53 % vs the hybrid. Network capacity, not physics, was the main limit of the
  data-only model; its lower-cavity error is also the lowest.
* The 4×96 PINN is better than the 3×64 PINN inside the training range but not outside on average,
  and is very seed-sensitive (H/W 1.8: 0.0108–0.0265; its best seed is the best single model at 1.8).
  The physics weights were chosen for the small network and were not re-tuned.
* PINNs keep the clearly better physics (divergence, net flux); the hybrid stays best on the
  validation geometries.
* Caveat on the ψ-sign "topology" metric: it rated the 4×96 PINN's lower cavity highest, but the
  figures (B2) show its lower vortex in the wrong place at 1.6–1.8; use vortex positions / lower-cavity
  RMSE instead.
* Bug note: the weight-save line inherited from V5 assumed 4 weight matrices; for the seed-0 4×96
  runs it stored the output layer under `b1` (training and checkpoint selection were unaffected; the
  test metrics printed at the end of those two logs are wrong). Fixed in `train_v6f.py`; `eval_big.py`
  reads the affected files with the corrected layout (validation MSE reproduces the logged value exactly).

## Step 12 — re-balancing the physics for the 4×96 PINN (`runs/BIGL*`, 3 seeds, λ scales fixed in advance)
`train_v6f.py --width 96 --depth 4 --phys_scale s` (continuity, momentum, wall weights × s).

| H/W | MLP 4×96 | PINN 4×96 λ×1 | PINN 4×96 λ×0.3 | PINN 4×96 λ×0.1 |
|---|---|---|---|---|
| 0.9 / 1.1 / 1.35 | **0.0042 / 0.0032 / 0.0032** | 0.0070 / 0.0057 / 0.0073 | 0.0057 / 0.0051 / 0.0060 | 0.0049 / 0.0043 / 0.0053 |
| 1.5 | **0.0054 ± 0.0006** | 0.0108 ± 0.0041 | 0.0088 ± 0.0010 | 0.0085 ± 0.0012 |
| 1.6 | **0.0084 ± 0.0010** | 0.0137 ± 0.0052 | 0.0114 ± 0.0011 | 0.0114 ± 0.0018 |
| 1.8 | 0.0182 ± 0.0016 | 0.0203 ± 0.0084 | **0.0180 ± 0.0012** | 0.0184 ± 0.0028 |
| Interior divergence 1.5 / 1.6 / 1.8 | 0.057 / 0.071 / 0.105 | 0.036 / 0.036 / 0.040 | 0.046 / 0.046 / 0.051 | 0.057 / 0.059 / 0.065 |
| Net flux 1.5 / 1.6 / 1.8 (%) | 1.3 / 2.5 / 6.5 | 1.4 / 1.8 / 2.7 | 1.6 / 2.3 / 4.0 | 1.7 / 2.4 / 4.3 |
| Best validation MSE (seeds) | 6.3–6.4e-6 | 1.4–4.1e-5 | 1.3–2.1e-5 | 1.0–1.3e-5 |

* Weaker physics makes the 4×96 PINN much more stable across seeds (SD at 1.8: 0.0084 → 0.0012)
  and more accurate on average (−20 % at 1.5, −17 % at 1.6, −11 % at 1.8).
* Validation would select λ×0.1; λ×0.3 and λ×0.1 are equivalent at the test geometries.
* The 4×96 MLP remains clearly more accurate at 1.5 / 1.6 (≈ 35 % / 26 %); at 1.8 the tuned PINN
  ties it (0.0180 vs 0.0182) while keeping ≈ 2 × lower interior divergence and better mass balance.

## Current conclusion
Physics constraints (with collocation over the whole geometry range) make the PINN learn
faster and produce far more physical fields: 3–4 × lower divergence, lower corner error,
better lower-cavity topology at H/W 1.8 and 4 × less seed sensitivity at 1.8. At full
convergence, however, the data-only MLP is more accurate near the training range
(1.5, 1.6) and ties at 1.8. The PINN appears to hit an accuracy floor, most likely because
its physics penalty conflicts with the data at the singular lid corners (confirmed in Step 4);
corner exclusion / soft weighting reduce but do not remove the gap. λ sensitivity (Step 5) shows a
trade-off rather than a better setting. Combining the known model with physics (Step 6) gives the
best accuracy close to the data (H/W ≤ 1.5); a PINN with physics across the geometry range and
hard no-penetration walls (Step 9) is the most accurate model far from it (1.6–1.8), with a 40 %
lower error than the data-only MLP at 1.8. **Updated by Step 11:** with a larger network (4×96) the data-only MLP becomes
the most accurate model at all test geometries; the physics-informed models keep the better
physical consistency (divergence, mass balance) and the 3×64 PINN is the most seed-robust at 1.8.

Note: the stages infographic lists the V5 MLP RMSE at H/W 1.5 as 0.03030; the correct value is 0.03830.
