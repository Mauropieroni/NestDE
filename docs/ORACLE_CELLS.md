# Oracle-partition experiment: per-cell nested sampling with DE restricted to the cell

Question: if we KNEW the mode partition (oracle), would grouping the live points into cells,
each an independent nested-sampling run with DE donors and clones restricted to the cell,
beat the global sampler (`denest.sampler`) or is it dead weight?  Code:
`benchmarks/oracle_cells.py` (runner: `python benchmarks/oracle_cells.py --exp <name>`),
raw tables in `results/oracle/*.json`.  Design follows `docs/CLUSTERING_SURVEY.md`, option 1.

## Verdict (short)

**Conditional gain, small, and not free.** With the true partition, on 16 well separated
modes in d = 20:

* mode-weight error (TV) drops from 0.25 to 0.19 at equal total nlive = 3200, m = 60 (0.29 -> 0.19
  at 2000, m = 80; 0.42 -> 0.30 at 1000, m = 60), but at **6400 live points both samplers give the same
  TV, 0.125**.  The floor for the same number of independent samples is ~ 0.01; neither
  gets near it.
* the evidence of the cell version is **biased high** at small live counts per cell
  (+3.4 nats at N_c = 62, +0.76 at 200, +0.21 at 400; global: +0.01 to +0.07 with the
  same steps), because a cell with a small pool of clones/donors mixes worse per step.
* acceptance rises from 0.31 to 0.44 (0.12 -> 0.56 on the egg-box), but at a fixed number
  of steps this does not lower the evaluations (the cell run stops earlier only where cells
  are worthless, as in the egg-box: -47% evaluations).
* the "donor restriction only" control (global threshold, donors from the clone's cell) has
  higher acceptance (0.46) and **no** mode-weight gain (TV 0.296 vs 0.291) and a **large
  positive bias** (+2.5 nats, z = +18): dead weight, do not use.

The dominant limit is not drift but the per-mode volume noise: a mode with N_c live points
has a relative error ~ sqrt(H_c / N_c) on its own evidence (H_c ~ 40 nats here), i.e. ~ 45 %
at N_c = 200, which gives TV ~ 0.18 whatever the cell scheme.  Cells remove the accumulating
multinomial drift but cannot remove this.  To get TV ~ 0.05 one needs N_c of order 10^4 per
mode with this information content.

## Method

* `label(x)`: cell of a point.  Oracle: Euclidean Voronoi cell of the true mode centres;
  egg-box: a product grid with cell edges at 0.1, 0.3, ..., 0.9 (peaks sit at multiples of
  0.2, so every cell contains at most one peak; 6 x 6 = 36 cells, half of them saddle cells
  with negligible mass).
* Prior masses `p_c`: Monte Carlo of the label function (4e6 prior draws, no likelihood
  calls); relative error <= 0.25 % for the mixture cells (`p_c` between 0.045 and 0.086, i.e.
  nearly equal, so "allocation proportional to p_c" would be within a factor 1.9 of the
  equal allocation used here and was not run separately).
* Each cell is an independent nested-sampling run, all vmapped in lockstep (static shapes,
  leading axis C): N_c live points drawn uniformly in the cell (rejection from the cube
  prior; no likelihood calls for rejected points), K_c = N_c/2 deletions per iteration,
  its own threshold L*_c and shrinkage counts n_j = N_c - j + 1, its own dead buffer and
  final flush, and its own stopping test: a cell is active while its remaining mass
  `p_c * mean(L) * X_c` can move the running total evidence by more than `dlogz / C`
  (`dlogz = 0.1`).  Finished cells are masked (they still cost compute under `vmap`: the
  column "lockstep" counts what a GPU would pay).
* DE moves as in `denest.sampler` (frozen survivors, half-split clone/donor pools, log-uniform
  gamma, crossover 0.9, gamma = 1 jumps 10 %, jitter 1e-4); donors and clones only from the
  same cell, and a proposal is accepted iff inside the cube AND `label(x') == c` AND
  `L(x') > L*_c`.
* `Z = sum_c p_c Z_c`; posterior weights of the cell-c dead points `p_c L dX_c`.  Error bar: shrinkage
  sampled independently in every cell (the Monte Carlo error of `p_c` is not included).
* Controls: global `denest.sampler` at the same total nlive, same batch fraction (0.5) and
  same steps per walker; and `make_restricted_sampler` (global threshold and global clones,
  donors from the clone's own cell, cross-cell proposals rejected, no clone/donor half-split).
* Every table: 8 seeds (6 for N = 6400), mean +- standard deviation over seeds.  `dz` =
  logZ - exact, `z` = dz / reported error, `tv` = total-variation distance of the recovered
  mode weights (20000 resampled posterior points assigned to the mode with the largest
  responsibility) to the exact weights, `tv_floor` = expected TV of iid draws with the same ESS,
  `tv_cells` = TV read directly off the cell evidences (cell = mode), `acc` = accepted DE
  moves / proposals, `evals` = likelihood evaluations of active cells excluding the initial
  live points, `niter` = iterations (max over cells).  Times were measured on a shared, loaded
  12-core CPU and are indicative only.

## Results

### 1. 16-mode mixture, d = 20 (oracle Voronoi cells = the modes)

`hard_suite.mixture(d=20, m=16)`: anisotropic modes sigma in [0.03, 0.08], weights over two
decades (0.005 to 0.17), exact logZ ~ 0.  Steps per walker m = 60 (3d) or 80 (4d).
"global" rows: one run with N points; "cells" rows: 16 cells with N_c = N/16.

| config | dz | z | reported err | TV | TV floor | acc | evals |
|---|---|---|---|---|---|---|---|
| global N=1000 m=60 | +0.03 +- 0.42 | +0.06 | 0.21 | 0.42 +- 0.09 | 0.015 | 0.33 | 1.6e6 |
| cells N_c=62 m=60 | **+3.42 +- 0.30** | +9.9 | 0.35 | 0.30 +- 0.08 | 0.026 | 0.46 | 1.4e6 |
| global N=1000 m=80 | -0.04 +- 0.22 | -0.20 | 0.20 | 0.39 +- 0.09 | 0.015 | 0.32 | 2.2e6 |
| cells N_c=62 m=80 | +2.49 +- 0.33 | +6.8 | 0.37 | 0.35 +- 0.09 | 0.028 | 0.45 | 1.8e6 |
| global N=2000 m=60 | +0.12 +- 0.41 | +0.78 | 0.14 | 0.28 +- 0.07 | 0.011 | 0.31 | 3.3e6 |
| cells N_c=125 m=60 | +1.06 +- 0.11 | +4.7 | 0.23 | 0.21 +- 0.06 | 0.017 | 0.44 | 3.0e6 |
| global N=2000 m=80 | -0.10 +- 0.30 | -0.72 | 0.14 | 0.29 +- 0.06 | 0.011 | 0.31 | 4.3e6 |
| cells N_c=125 m=80 | +0.76 +- 0.21 | +3.4 | 0.22 | 0.19 +- 0.06 | 0.016 | 0.44 | 4.0e6 |
| global N=3200 m=60 | +0.07 +- 0.28 | +0.62 | 0.115 | 0.25 +- 0.04 | 0.008 | 0.31 | 5.2e6 |
| cells N_c=200 m=60 | +0.76 +- 0.21 | +4.1 | 0.18 | 0.19 +- 0.06 | 0.013 | 0.44 | 4.8e6 |
| global N=3200 m=80 | +0.01 +- 0.15 | +0.03 | 0.115 | 0.21 +- 0.06 | 0.008 | 0.31 | 6.9e6 |
| cells N_c=200 m=80 | +0.44 +- 0.20 | +2.4 | 0.18 | 0.18 +- 0.04 | 0.013 | 0.44 | 6.4e6 |
| global N=6400 m=80 | +0.06 +- 0.13 | +0.73 | 0.079 | **0.125 +- 0.044** | 0.006 | 0.31 | 1.4e7 |
| cells N_c=400 m=80 | +0.21 +- 0.12 | +1.8 | 0.116 | **0.125 +- 0.025** | 0.009 | 0.44 | 1.3e7 |
| global N=200 m=80 | -0.03 +- 0.75 | -0.03 | 0.44 | 0.66 +- 0.07 | 0.033 | 0.34 | 4.3e5 |

Findings:

* Mode weights: the cell version is better by about 0.06-0.1 in TV for N = 1000-3200 and
  equal at 6400.  Both are 15-30 times above the iid floor.  The TV measured from the
  samples and the TV read off the cell evidences (`tv_cells`) are identical, as they must be
  for cells = modes.
* Evidence: global is unbiased at every setting (|z| < 1); cells are biased high, the bias
  falling with N_c (62 -> 200 -> 400: +3.4/+2.5 -> +0.76/+0.44 -> +0.21) and with steps.  With
  N_c = 62 < 2d the donor half has only 15 points, fewer than the dimension, so DE cannot
  explore all directions.  We read this as under-mixing of a small clone/donor pool, not as a
  failure of the exactness argument (see experiment 4), but it is a real cost of the scheme.
* Evaluations: 0.84-0.93 x the global count at equal total N and steps; the lockstep cost on
  a GPU is 1.0-1.06 x global because finished cells are masked, not skipped.
* Acceptance: 0.44 (cells) vs 0.31 (global): +40 %.  It buys nothing at fixed `nsteps`.

### 2. Multi-scale mixture, d = 5 (6 modes, widths 0.02-0.08, weights 0.05-0.3)

Cells = Voronoi cells of the 6 centres (10 of 16 label slots empty, dropped).  N is the total.

| config | dz | z | TV | TV floor | acc | evals |
|---|---|---|---|---|---|---|
| global N=600 m=20 | -0.20 +- 0.28 | -1.8 | 0.26 +- 0.10 | 0.012 | 0.39 | 1.2e5 |
| cells N_c=100 m=20 | -0.25 +- 0.19 | -1.5 | 0.27 +- 0.10 | 0.023 | 0.49 | 8.3e4 |
| global N=600 m=40 | -0.10 +- 0.29 | -0.85 | 0.20 +- 0.08 | 0.012 | 0.39 | 2.5e5 |
| cells N_c=100 m=40 | -0.20 +- 0.21 | -1.2 | 0.28 +- 0.08 | 0.024 | 0.48 | 1.6e5 |
| global N=1200 m=20 | -0.12 +- 0.26 | -1.4 | 0.16 +- 0.10 | 0.008 | 0.39 | 2.6e5 |
| cells N_c=200 m=20 | -0.16 +- 0.22 | -1.4 | 0.19 +- 0.11 | 0.015 | 0.48 | 1.8e5 |
| global N=1200 m=40 | -0.19 +- 0.31 | -2.2 | 0.19 +- 0.11 | 0.008 | 0.40 | 5.0e5 |
| cells N_c=200 m=40 | -0.12 +- 0.21 | -1.0 | 0.21 +- 0.11 | 0.016 | 0.48 | 3.7e5 |

No gain in mode weights (TV within noise, cells slightly worse); the evidence agrees; acceptance
up (0.39 -> 0.48) and evaluations down by 27-35 % only because the cells finish earlier
(each cell needs fewer iterations for its own mass).  The residual TV (0.16-0.28 vs floor
0.01-0.02) is again the per-mode volume noise, not drift.  (The evidence z-scores are
slightly negative for both, a property of the truncation at `dlogz = 0.1`.)

### 3. Egg-box, d = 2, oracle 6 x 6 grid (18 peak cells, 18 saddle cells)

Exact logZ = 235.856 (grid quadrature, unit-cube prior).

| config | dz | z | reported err | acc | evals | lockstep evals |
|---|---|---|---|---|---|---|
| global N=1000 m=8 | +0.03 +- 0.29 | +0.3 | 0.093 | 0.12 | 5.7e4 | - |
| cells N_c=27 m=8 | +0.31 +- 0.17 | +2.2 | 0.142 | 0.57 | 3.0e4 | 5.9e4 |
| global N=1000 m=16 | +0.04 +- 0.09 | +0.4 | 0.093 | 0.10 | 1.1e5 | - |
| cells N_c=27 m=16 | +0.22 +- 0.18 | +1.6 | 0.145 | 0.56 | 6.0e4 | 1.2e5 |
| global N=2000 m=8 | +0.03 +- 0.13 | +0.5 | 0.065 | 0.11 | 1.1e5 | - |
| cells N_c=55 m=8 | +0.07 +- 0.12 | +0.7 | 0.10 | 0.56 | 6.0e4 | 1.2e5 |
| global N=2000 m=16 | +0.03 +- 0.09 | +0.5 | 0.065 | 0.10 | 2.2e5 | - |
| cells N_c=55 m=16 | +0.15 +- 0.09 | +1.5 | 0.10 | 0.56 | 1.2e5 | 2.3e5 |

The egg-box is well handled by the global sampler already (|z| < 1).  The cells save ~47 %
evaluations only in the "active-cell" count; on a GPU under lockstep vmap the cost is the same
(lockstep evals equal the global count), because the 18 saddle cells stay in the batch until
the peak cells finish.  The reported error is larger for cells (0.14 vs 0.09) and the evidence
carries a positive bias (+0.07 to +0.31) that shrinks with N_c, as in experiment 1.  (No
posterior-shape metric was computed for the egg-box: all 18 peak cells hold a peak by construction.)

### 4. Mismatched partitions (exactness check), mixture d = 20, N = 3200, m = 80

| partition | cells x N_c | dz | z | TV | acc |
|---|---|---|---|---|---|
| global (no partition) | 1 x 3200 | +0.01 +- 0.15 | +0.03 | 0.21 +- 0.06 | 0.31 |
| oracle Voronoi (= the modes) | 16 x 200 | +0.44 +- 0.20 | +2.4 | 0.18 +- 0.04 | 0.44 |
| random centres (unrelated to the modes, 16 cells) | 16 x 200 | +0.54 +- 0.18 | +2.9 | 0.25 +- 0.07 | 0.36 |
| two cells cutting through modes | 2 x 1600 | **-0.08 +- 0.10** | -0.7 | 0.20 +- 0.06 | 0.31 |

The partition does not need to match the modes for the evidence: random cells give the same
bias as the oracle (+0.5 vs +0.4; set by N_c, not by alignment) and the coarse two-cell split,
with 1600 live points per cell, is unbiased.  So the small-N_c bias comes from the
per-cell pool size, not from the partition being wrong, consistent with the survey's claim
that the decomposition Z = sum p_c Z_c is exact for any fixed partition.  TV is not improved by
misaligned cells (0.25 for random centres vs 0.18 aligned): alignment matters for the weights.

### 5. Control: donor restriction only (global threshold)

Mixture d = 20, m = 80, oracle Voronoi cells for the restriction.

| config | dz | z | TV | acc | evals |
|---|---|---|---|---|---|
| global N=2000 | -0.10 +- 0.30 | -0.7 | 0.29 +- 0.06 | 0.31 | 4.3e6 |
| restricted N=2000 | **+2.48 +- 0.24** | +17.8 | 0.30 +- 0.03 | 0.46 | 4.2e6 |
| global N=3200 | +0.01 +- 0.15 | +0.03 | 0.21 +- 0.06 | 0.31 | 6.9e6 |
| restricted N=3200 | **+1.61 +- 0.14** | +14.4 | 0.30 +- 0.02 | 0.45 | 6.8e6 |

Acceptance rises by ~50 % (0.31 -> 0.46), TV does not improve (0.30 vs 0.21-0.29: cloning is
still global, so drift is untouched) and the evidence is biased high by 1.6-2.5 nats with a
small error bar.  The survey warned of a subtle bias when a single global threshold is combined
with restricted proposals; our implementation (without the clone/donor half-split) shows it.  The
bias may partly come from that simplification (a walker's donor pool contains its own origin)
and was not investigated further.  Whatever the cause, this control has no benefit.

## What the numbers say about the idea

1. **Acceptance is not the bottleneck.**  Cells raise acceptance by 40-370 % (mixture 0.31 ->
   0.44; egg-box 0.12 -> 0.56) but the number of steps needed for a given bias does not
   fall: the bias at fixed steps is worse per cell because each cell has fewer clones and
   donors.  The evaluation count is proportional to steps x iterations, not to acceptance.
2. **Mode weights improve only when live points are scarce.**  The exact per-cell
   bookkeeping removes multinomial drift, but each cell's volume is still known only to
   ~ sqrt(H_c / N_c).  Beyond ~ 6400 total points (N_c = 400) the global sampler catches up
   (TV 0.125 both).  At 1000-3200 points cells are 0.06-0.12 better in TV.
3. **Cost of the scheme:** N_c must exceed ~ 5-10 d for DE to work, so C cells need C x 10 d live
   points: 3200 for 16 modes at d = 20.  Below that the evidence is biased high (+3.4 at
   N_c = 62).  Under lockstep `vmap`, finished cells are not skipped, so the GPU cost is the
   full C x N_c x K x m evaluations.
4. **Exactness holds for any partition** (random cells and 2 cells): the evidence does not
   depend on the cells matching the modes; only efficiency and weight accuracy do.
5. **Where it could matter more** (not tested here): (a) many more modes than live points
   per mode could afford globally (there the global sampler loses whole modes; the drift
   floor was TV ~ 0.96 for 64 modes at d = 100 in the hard suite); (b) posteriors where
   cross-mode donor pairs waste most proposals AND steps are the bottleneck; (c) allocations
   N_c proportional to the posterior mass (~ w^(2/3) minimises the sum of weight errors) rather
   than equal, which the static-shape lockstep implementation does not support yet.

## What a real (non-oracle) version would still have to achieve

* A pilot or online detector that recovers the partition well enough: exactness needs a FIXED
  partition independent of the final run's samples (a pilot run is fine); misaligned cells
  cost weight accuracy (TV 0.25 vs 0.18).  Detection by nearest-neighbour or friends-of-friends
  linkage in d = 20 with N ~ 1000 was not tested and is the main open risk; in high d distances
  concentrate.
* Cell prior masses `p_c` without an oracle: Monte Carlo of the label function is cheap (4e6
  draws, no likelihood calls, relative error < 0.3 %) as long as the label function is a
  fixed function of position (Voronoi cells around stored pilot points are).
* Enough live points per cell (>= 10 d each) and a stopping rule that stops peak-free cells at
  once (egg-box saddle cells: masked by the `active` test, but not free under lockstep).
* A GPU implementation that does not pay for finished cells (e.g. compacting active cells) if
  the number of modes is large.

## Caveats

* Oracle Voronoi cells use Euclidean distance while the modes have unequal widths; a cell can
  cut a wide mode near a narrow neighbour (multi-scale case).  The evidence stays exact; the
  weight error can be affected.
* 8 seeds (6 at N = 6400); standard deviations are over seeds, differences below ~ 0.05 in TV
  or ~ 0.3 in dz are within noise.
* The reported error bar (shrinkage sampling) does not include the `p_c` Monte Carlo error
  (< 0.3 % relative here) or the bias from under-mixing (the z-scores of +2 to +10 for the cell
  version show the bar is too small at low N_c).
* CPU timing is not informative (shared machine); no GPU run was made.
* The restricted control deviates from `denest.sampler` in that it has no clone/donor
  half-split.
* The mixture experiments use one problem instance (seed 0, d = 20, 16 modes); the egg-box is d = 2.
