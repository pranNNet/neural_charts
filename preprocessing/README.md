# Rising-bubble preprocessing

This folder turns the downloaded **xc7ts/rising_bubble** files (one HDF5 per case) into one **training file** with the same layout as `preprocessing_riemann2d`, so `neural-chart-2d/train/dataset.py` needs only small changes (section 4). It runs no simulations.

```
data/raw/bubble_*.hdf5 + train_val_test.json  ──►  python -m preprocessing.build_dataset  ──►  data/rising_bubble.h5
```

## 1. Running it

All commands run from `neural-chart-2d-multiphase/`. Every setting is in `configs/preprocessing_config.yaml` (the default `--config`; its paths are relative to that file).

1. **Download** (about 5 GB, 153 files): `huggingface-cli download xc7ts/rising_bubble --repo-type dataset --local-dir data/raw`. Hugging Face is blocked from the Claude environment, so this step runs on your machine or cluster.
2. **Inspect one file first**: `python -m preprocessing.inspect_raw` (or pass a path). The dataset card gives the keys but not the shapes, the axis order or the channel names, and `normalization.json` lists 6 channels where the card says 4. The inspect step prints the keys and shapes, each channel's name, unit and range, how the layout was resolved, which phase α = 1 marks, whether p includes the hydrostatic part, and the wall velocities. If a field name isn't matched, put its index under `channels:` in the config.
3. **Build**: `python -m preprocessing.build_dataset` (`--max_cases 3` for a quick run on 3 cases per split). Memory: about 0.3 GB per worker (`workers: 2` by default, `1` runs without subprocesses), and at most `workers` finished cases wait in memory for writing.
4. **Synthetic check** (no download needed): `python -m tests.check_preprocessing`. It writes fake files in three different layouts and checks that all three give the same training file.

| File | What it does |
|---|---|
| `raw.py` | Reads one raw file. Finds the time and channel axes, which spatial axis is x (from `xy`) and each field by name, and returns [T, X, Y] arrays with both axes ascending. |
| `labels.py` | Jump flags at the α = 0.5 crossings, region classes, the α orientation test, and the per-case checks. |
| `build_dataset.py` | Splits, the steps in section 2, writing the file, and a printed check per case. |
| `inspect_raw.py` | The look inside one raw file (step 2). |

## 2. What it does to the raw data

**The raw files** (from inspecting `bubble_000`): `snapshots` [61, 256, 128, 4] float32, laid out as [t, y, x, channel]; `xy` [256, 128, 2]; channels `alpha.phase1` (dimensionless), `p_rgh` (Pa), `U` and `V` (m/s); `logvis` [2]; `time` 0 to 3 s, every 0.05 s.

1. **Layout.** The time axis of `snapshots` is the one with length len(`time`), and the channel axis the one with length len(`channel_names`). Which of the other two axes is x comes from `xy`: the code accepts [A, B, 2], [2, A, B], [B, A, 2] or a flat [A·B, 2] in either order. A descending axis is flipped. The output is `W[n, i, j]` at x = `grid/x[i]`, y = `grid/y[j]`, so X = 128 and Y = 256, and Lx = 1 and Ly = 2 are stored as attributes.
2. **Fields by name.** α, p, u and v are matched against the alias lists in the config, case-insensitively. A missing or ambiguous match stops the build with the list of channel names.
3. **Snapshots.** Times up to `t_end` = 3 s are kept. Every case must then have the same times, spaced `dt` = 0.05 s apart. A file with extra snapshots is cut to the common length and noted (`bubble_900` is 12 KB larger than the others, which may be why).
4. **Gas fraction.** α is clipped to [0, 1] (the raw range is −4e−10 to 1.0000036). With `alpha_is_gas: auto`, the t = 0 mean of α decides which phase it marks: the bubble covers π·0.25²/2 ≈ 9.8% of the domain. The stored `alpha` is always the **gas** fraction.
5. **Primitives** W = (ρ, u, v, p + `p_offset`), float32, [T, X, Y, 4]:
   - ρ = α_gas·ρ_gas + (1 − α_gas)·ρ_liq, with ρ_liq = 1000 and ρ_gas = 1, so W[..., 0] is ρ as in the Riemann file. Since α is a cell average and ρ is linear in α, this ρ is the exact cell-average density.
   - p: the files store **p_rgh** (channel `p_rgh`), which jumps by about (ρ_liq − ρ_gas)·g·y across the interface. It is converted to the real pressure p = p_rgh − ρ·g·(y − h_ref), with h_ref = 0 as in interFoam and ρ from α. That p is continuous across the interface up to σκ (about 8 Pa), which is what a [p] = 0 or [p] = σκ jump rule needs. `pressure: auto` decides from the channel name. Then `p_offset` = 4000 Pa is added so p stays positive for the softplus head (p reaches about −3100). The build stops if any value is ≤ 0. `inspect_raw` prints the dp/dy slope in the liquid before and after the conversion: it should be about 0 before and about 1 after.
   - u and v are as stored, in m/s. Nothing is rescaled.
6. **Jump flags** along x and y: 1 on the faces whose two cells lie on different sides of α_gas = 0.5, else 0. A crossing face is unique per crossing along a grid line, so no band thinning is needed. Snapshots with t < `t_min` get −1 (none by default).
7. **Classes:** 1 gas (α_gas ≥ 0.5), 0 liquid. A cell gets −1 if it lies within `flag_margin` = 2 cells of a flagged face along x or y (the smeared VOF band), or if its snapshot is flagged −1. Satellite bubbles after a breakup stay class 1, which gives one gas region with K = 2.
8. **Splits.** train, val and test start from `train_val_test.json` (102 / 26 / 25). The provided test set is a sweep inside the training range, so it only tests interpolation. An OOD band is carved out on top of it: by default, the top 15% of log₁₀ ν₁ over train + val. Every case in that band goes to `test_ood`, test cases included. The rest of test becomes `test_id`. You can change the parameter, the side, the quantile or a fixed edge in the config.

**The check it prints**, per case: split, log₁₀ ν₁ and log₁₀ ν₂, the number of gas components of at least `min_bubble_cells` = 4 cells (largest over time and at the end) and of smaller specks, the time of the first breakup, the gas-volume drift (marked above 2%), the centroid rise, the p slope (dp/dy of the converted p in the liquid at t = 0, over −ρ_liq·g: about 1 means the p_rgh conversion worked), the min of the stored p, and the −1 fraction. The breakup column answers the open question of how many cases pinch off.

## 3. The output file

| Path | Shape | Type | What it is |
|---|---|---|---|
| `/grid/x`, `/grid/y` | [128], [256] | float64 | cell-centre coordinates (m) |
| `/grid/t` | [61] | float64 | snapshot times 0, 0.05, …, 3 (s) |
| `/splits/train`, `val`, `test_id`, `test_ood` | [n] | int | simulation ids (the number in `bubble_%03i`) |
| `/cases/<id>/W` | [61, 128, 256, 4] | float32 | (ρ, u, v, p + p_offset) cell averages; p is the real pressure (from p_rgh) |
| `/cases/<id>/alpha` | [61, 128, 256] | float32 | gas volume fraction (the cell average of the gas indicator) |
| `/cases/<id>/jump_flags_x` | [61, 127, 256] | int8 | faces normal to x: 1 interface, 0 none, −1 ignore |
| `/cases/<id>/jump_flags_y` | [61, 128, 255] | int8 | faces normal to y: same |
| `/cases/<id>/classes` | [61, 128, 256] | int8 | 0 liquid, 1 gas, −1 ignore |

Case groups are named by simulation id (`000` to `127`, `900` to `924`), so `f'{i:03d}'` on a split entry finds the group, as in the Riemann file. Case attributes: `split`, `logvis` [2] (log₁₀ ν₁, log₁₀ ν₂), `sim_id`, `source_file`, and the printed checks (`n_bubbles_max`, `n_bubbles_end`, `n_specks_max`, `t_breakup_idx` (−1 for never), `vol_drift`, `rise`, `p_slope`, `p_min`, `ignored`). File attributes: `class_table` (`liquid`, `gas`), `variables`, `raw_channel_names`, `raw_channel_units`, `alpha_is_gas`, `raw_pressure` (`p_rgh`), `p_offset`, `dt`, `T_train` (3.0 s: the full run, so breakup is in training; no held-out time band), `rho_liquid`, `rho_gas`, `g`, `sigma`, `gas_area_frac`, `Lx`, `Ly`, `ood_param`, `ood_edge`, `preprocessing_config`.

Each case is about 48 MB in memory (W 32 MB, alpha 8 MB, labels 8 MB). Train is about 87 cases, so about 4 GB.

## 4. What the training loader needs (for the model thread)

`neural-chart-2d/train/dataset.py` reads this file almost as it is. These are the differences:
- **Non-square grid.** `_normalize` maps x to [−1, 1] over Lx = 1 and y to [−1, 1] over Ly = 2, which stretches y by 2 relative to x. If you want equal scales, map both by the same length. `xy_cell` is [128·256, 2]. The encoder's `N_grid` and the `dx` in `neural_chart.py` assume a square grid.
- **`r`.** The loader reads the case attribute `p_ratio`. Read `logvis` [2] here instead. These are the two log-ν input channels, broadcast as constant fields at the encoder input if you want them as channels.
- **`T_train`** = 3.0 s (the full run, so breakup is trained on) and `dt` = 0.05 s instead of 0.2 and 0.005. Set `t0` (rollout start) to 0.05 or 0: there's no wave-separation delay.
- **`alpha`** is a new dataset, for the cell-average α loss.
- The Riemann loader's `flags_x[:, 0, 0] >= 0` "used snapshot" test still works (flags are 0 or 1 when `t_min` = 0).