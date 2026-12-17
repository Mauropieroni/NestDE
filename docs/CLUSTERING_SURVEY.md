# Clustering / subpopulations in nested sampling: survey for NestDE

Scope: how existing codes group live points into modes, what that does to the evidence, and what we
should copy in a JAX batch-deletion sampler (K worst of N removed, clones of survivors moved by
constrained DE, everything static-shape on GPU). Sources were read directly (arXiv PDFs, docs, code
excerpts). Anything not read is marked **unverified**.

## 1. Summary table

| Method | Detection | What clusters are used for | Evidence / weights with clusters | Mode-weight drift control | GPU / static shape |
|---|---|---|---|---|---|
| MultiNest (Feroz-Hobson 08, 09; INS 13) | Recursive 2-means (k-means, x-means variant) + volume test -> overlapping ellipsoids; modes = connected components of intersecting ellipsoids | Proposals only: pick ellipsoid with prob ~ volume, reject with prob 1-1/n_e for overlaps | ONE global live set and one global X_i = exp(-i/N) (or N varying); cluster ("mode") local evidences are computed afterwards from group memberships | None needed for global Z (global shrinkage), N can be lowered as modes die; sub-runs were the original idea (FH08) | Poor: dynamic number of ellipsoids, exact ellipsoid-overlap tests, data-dependent loops |
| PolyChord (Handley 15) | Iterative k-nearest-neighbour graph (Jarvis-Patrick-like), k=2,3,... until decomposition is stable; recursed into sub-clusters; every ~O(nlive) iterations | Local whitening (covariance of the cluster's live points) for slice sampling; choose the seed live point by cluster | Semi-independent: per-cluster volume X_p, local Z_p, Z_p^2, cross terms tracked with recursions (App. C); at a split Xi = (n_i/n) X_p, Zi = (n_i/n) Z_p (Dirichlet(n_i) posterior for volumes) | Spawn into cluster ~ estimated cluster VOLUME, not live count (paper says count-proportional spawning does a random walk and biases Z or kills clusters) | Poor: ragged clusters, dynamic recursion |
| UltraNest (Buchner 19, 21) | MLFriends: live points within a (bootstrap-calibrated) Mahalanobis radius of each other are linked; clusters = connected components; metric re-learned after co-centring clusters | Region (union of balls) for rejection and for pre-filtering step-sampler proposals; enforces `cluster_num_live_points` per cluster | Single tree with variable width (live count). Cluster count only raises the minimum width: `minimal_width = max(min_num_live_points, cluster_num_live_points * nclusters)` | Extra live points injected when a cluster is thin; region reconstruction only accepted if clustering "sensible" (enough points per cluster) | Poor (data-dependent, O(N^2) distance work is fine but tree/reactive logic is not) |
| dynesty (Speagle 20) | Same recursive 2-means + ellipsoid volume test as MultiNest/nestle; deliberately more conservative to avoid "shredding"; alternatives: overlapping balls/cubes (no explicit clusters) | Bounds for uniform sampling; MCMC samplers (rwalk/slice) only use bounds/covariance | One global live set, standard shrinkage; dynamic NS varies N | None per mode. Conservative splitting because over-splitting biases Z (Buchner 2016, cited by Speagle) | Poor (CPU, dynamic) |
| Nautilus (Lange 23) | Non-overlapping ellipsoids around the live set -> separate "volumes/modes"; per-mode neural-net boundary | Sample from union of NN bounds | Importance nested sampling: Z and posterior from ALL points with weight L*prior/(bound density); no shrinkage bookkeeping | Not needed for Z (weights are explicit densities); posterior mildly biased without resampling | Medium (sklearn MLP per bound, CPU) |
| JAXNS (Albert 20) | MultiNest-style recursive 2-means with fixed max depth (max 2^depth ellipsoids, unused = zero volume; bit-coded static recursion) | Bounding ellipsoids only set slice-sampling bracket; explicitly does NOT track modes, no whitening, no phantom points | Global live set | Mode "evaporation" handled by using more live points; slices may tunnel between modes | Yes: this is the one static-shape clustering implementation |
| blackjax NSS (Yallup, Kroupa, Handley 26) | None ("discarding clustering heuristics" is a stated contribution) | - | Global live set, batch deletion k of m; k deaths unrolled with live counts m, m-1, ..., m-k+1 | Only long hit-and-run slice chains (p ~ several d steps) from cloned survivors | Yes |
| Diffusive NS (Brewer 11) | None; mixture over nested levels lets a walker backtrack to broad levels and hop modes | - | Level volumes ratio e^-1 estimated by sampling; weights from level occupancy | Mode weights come from MCMC mixing across levels (no live-point drift) | Medium (one MCMC walker, ordering of levels dynamic) |
| Niching DE (crowding / speciation / NBC / ring / neighbourhood) | Speciation: seeds by sorted fitness + radius r_s; NBC: nearest-better clustering; crowding and ring: implicit (nearest neighbour / index neighbours) | Donors from same species / k nearest neighbours; crowding replaces nearest parent | None: goal is to LOCATE optima, not to weight them | n/a (elitist replacement keeps niches, but there is no measure) | Crowding needs N x N distances (fine on GPU); species with variable sizes are awkward |
| DE-MC / DREAM(ZS) | None | gamma = 1 every 10th generation allows mode jumps (ter Braak 06); DREAM(ZS) draws donors from a past-state archive | Exact MCMC: detailed balance | Mode weights are right only if jumps are frequent enough | Yes, but jumps between well-separated modes in d = 20 are essentially never accepted |

## 2. Per-code notes

### 2.1 MultiNest
- Algorithm 1 (FH08/F09 Sec. 5.2): bound live points by one ellipsoid; split with 2-means initialised
  on the ellipsoid, accept split if V(E1)+V(E2) < V(E) (or the point set is far from ellipsoidal),
  recurse; at least D+1 points per sub-cluster; enlargement factor f; repartition when the summed
  volume grows by more than a factor h = 1.1. Sampling: choose ellipsoid k with prob V_k/V_tot, draw
  uniformly, accept with prob 1/n_e where n_e is the number of ellipsoids containing the point.
  This is the point-in-union uniform sampler; it is unbiased for the union.
- Mode identification (Sec. 5.6): pick a subset, collect all ellipsoids that intersect it
  (Alfano-Greer exact test) transitively; if some ellipsoids remain outside, the set splits into
  "groups"; groups become "modes"; local evidences are computed afterwards (Sec. 5.7). The
  ellipsoid decomposition is tied to the GLOBAL X_i = exp(-i/N); the modes are book-keeping.
- N can be lowered as modes disappear (eq. 24) because the volume shrink factor is adapted.
- Importance nested sampling (Feroz et al. 2013, arXiv:1306.2144): all points get weight
  L*pi/g where g is a pseudo-importance density built from the ellipsoid volumes over iterations.
  Overlap volumes are estimated approximately, and the paper notes the variance estimate is not
  strictly valid because g depends on the samples ("pseudo").
- Reported failures: Gaussian shells test up to D = 50; without INS log Z is inaccurate for D >= 30
  ("inadequate numbers of live points"); constant-efficiency mode is worse. Egg-box (2d, 1000
  live points, f = 0.5) works: log Z = 235.84 +- 0.01 vs 235.856. 16D 4-Gaussian mixture with 300
  live points works. Efficiency drops steeply above ~30 dimensions because of ellipsoid volume
  overshoot (shell-dominated volume).
- Sources read: Feroz, Hobson, Bridges 2009 (MultiNest, https://arxiv.org/abs/0809.3437, Sec. 5) and
  INS https://arxiv.org/abs/1306.2144. Feroz & Hobson 2008 (https://arxiv.org/abs/0704.3704) and
  Shaw et al. 2007 not read directly (**unverified**; described via the 2009 paper and Buchner's review).

### 2.2 PolyChord
- Detection (Sec. 5.3.1 of arXiv:1506.00171): two live points are in the same cluster if each is in
  the other's k-nearest neighbours; iterate k from 2 upward until the decomposition stops changing;
  recurse into sub-clusters; checked every ~O(nlive) iterations (prior has compressed only by e).
  The authors argue live points are good for clustering because they have uniform density
  within the contour and no noise points. Cost is one kNN graph, O(N^2 d) dense.
- Evolution (5.3.2): the global lowest-L point dies; whitening uses the cluster's covariance; the
  seed live point is chosen in proportion to the cluster's estimated VOLUME, not its live count,
  because count-proportional spawning "exhibits random-walk like behaviour, and can lead to
  biases in evidence calculations, or worse, cluster death". New points are assigned to the
  nearest cluster. "It does not matter if clusters are identified too soon; the evidence
  calculation will remain consistent."
- Appendix C: tracks X_p, Z, Z^2, local Z_p, Z_p^2, Z X_p, Z_p X_p, X_p^2, X_p X_q. When a point
  dies from cluster p (n_p live points) X_p -> n_p/(n_p+1) X_p (recursions C17-C20). At a split
  into clusters with n_i of n points: posterior of volumes is Dirichlet(n_i) under a log prior, so
  E[X_i] = (n_i/n) X_p, E[X_i X_j] = n_i n_j / (n(n+1)) X_p^2 (volumes correlated), and local Z
  is split the same way (C23-C29). So local evidences sum to the total "within the error".
- Not stated in the text I read (**unverified**): how a cluster with very few live points is
  treated, and how clusters are re-merged (I saw no merge step; clusters only split).
- Source: https://arxiv.org/abs/1506.00171 (long paper), https://arxiv.org/abs/1502.01856 (short).

### 2.3 UltraNest / MLFriends
- MLFriends (Buchner 2019, https://arxiv.org/abs/1707.04476 and docs
  https://johannesbuchner.github.io/UltraNest/method.html): every live point gets a Mahalanobis
  ball; radius chosen by leave-one-out/bootstrap so left-out points are recovered; "points within
  each other's ellipsoids belong to the same cluster" (single-linkage / friends-of-friends);
  metric (covariance) iteratively re-learned after shifting clusters on top of each other. No
  dedicated clustering algorithm, the region itself is the cluster structure. Cost O(N^2 d) per
  region rebuild, done every few iterations.
- Live points: one nested-sampling tree with variable width. Code (integrator.py, via fetch):
  `minimal_width_clusters = cluster_num_live_points * nclusters`, `nclusters` counts clusters with
  more than one member. A new region is accepted only if the clustering is "sensible". So the
  clusters do not get separate volumes; they just get a floor on live points. (Buchner review,
  arXiv:2101.09675, Sec. 6.2: FH08 proposed independent sub-runs per cluster; "the problem and
  prevention loss of modes is not clearly demonstrated, and no test problem examples in the
  literature are known to be prone to this issue".)
- Step samplers (slice, HARM) use the region only to pre-filter/orient proposals
  (`region_oriented_direction`, transform layer); they start from a random live point.
- Insertion-rank ("shuffling") test (Fowlie, Handley, Su 2020): if replacements are exact draws from
  the constrained prior, their rank among live points is uniform on 0..N-1; KS test every N
  iterations. Detects mode loss / poor mixing. Very relevant for us as a diagnostic that our
  weights are wrong; with batch deletion the rank should be computed per replacement against
  survivors. (Read via the Buchner review, not the original paper; **original unverified**.)
- Reported behaviour: MLFriends works well in low dimension and with multiple clusters; a single
  ellipsoid is better for Gaussian-like high d; Lange 2023 could not run UltraNest-MLFriends at
  d = 30 (LogGamma) because of run time. Dynesty paper: L-shaped contours favour MultiNest.
  Buchner's docs recommend `region_class=RobustEllipsoidRegion`/slice steps in high d.

### 2.4 dynesty
- Multi-ellipsoid bounds as in MultiNest (Speagle 2020, arXiv:1904.02180 Sec. 4.1.3), but "By default,
  dynesty tries to be substantially more conservative when decomposing live points ... in order to
  avoid 'shredding' the posterior into many tiny islands ... that behavior can lead to biases in
  the estimated evidence and posterior (Buchner 2016)". Alternative bounds (overlapping balls /
  cubes, Buchner 16, 17) have no explicit clustering and few tuning parameters. Bootstrapping sets
  the enlargement. Live count and evidence: standard global N (or dynamic NS variable N).
  Egg-box 2d: works, efficiency 20-40 %.
- Default sampler switches with dimension: uniform for D < 10, rwalk for 10-20, slice for > 20.
- Source: https://arxiv.org/abs/1904.02180. Buchner 2016 (arXiv:1407.5459) **not read**.

### 2.4b JAXNS
- arXiv:2012.15286. Static-shape recursive 2-means with `depth` (max 2^depth ellipsoids);
  splits that do not happen are zero-volume ellipsoids. Ellipsoids only set the slice bracket
  (ray/ellipsoid intersection), no whitening, no mode tracking, no phantom points. Justification:
  whitening needs Cholesky per iteration, and is wrong for non-convex modes (Gaussian shell).
  Mode evaporation is countered by more live points. States that Neal's slice validity does not
  depend on choosing the start point by mode volume (i.e. they rely on exact slice + enough N).

### 2.5 Nautilus
- arXiv:2306.16923. Boundaries are neural-network regressors for likelihood score on the unit
  cube; "we draw multiple ellipsoids around the live set if those ellipsoids do not overlap.
  ... then perform subsequent steps for each volume or mode separately". Z and posterior come from
  importance weights over all draws (no live-point shrinkage). Handles 30d LogGamma (multimodal)
  and is compared against dynesty/UltraNest; posterior slightly biased without a final
  resampling because the importance function is pseudo.

### 2.6 blackjax nested slice sampling (Handley lab)
- arXiv:2601.23252 (TMLR 2026). Does not cluster. Batch deletion of k of m; replacement is a
  clone of a random survivor evolved by hit-and-run slice chains (p ~ d steps); k deaths unrolled
  with live counts m..m-k+1 for X. It states clustering heuristics are poorly suited to
  accelerators, and that they were "removed". Numbers (their Table 7, d = 10, 5 well-separated
  Gaussians): NSS ln Z = -45.97 +- 0.11 (truth -46.05) but MMD 0.19 vs truth 0.036 and W2 9.56 vs
  4.70; SMC-SS did better (0.044, 5.43). So mode WEIGHTS are only approximately right, which is
  in line with our observation; evidence is right. 2d 40-mode MoG is recovered. Their text
  admits exact evidence for highly multimodal targets "is challenging for any method".
  (Companion GW kernel paper arXiv:2509.04336; not read for clustering.)

### 2.7 Diffusive nested sampling
- arXiv:0912.2380. No clustering. A single MCMC walker explores a mixture of nested-level
  distributions with weights that let it backtrack to broad levels; therefore mode hopping is
  possible and mode weights come from level occupancy. Level volumes ratios ~ e^-1 are estimated
  from sampling statistics (biased-but-refined estimates). Good on phase transitions/multimodal
  low dimension; walker-based, so adds a sequential dependence, less GPU friendly. Not tested by
  me on high-d mixtures (**unverified**).

### 2.8 DE niching (evolutionary computation)
- Review: https://arxiv.org/abs/2504.00717 (read text). Speciation (Li 2005): sort by fitness;
  a point becomes a seed if farther than r_s from every current seed; DE runs independently
  inside each species (donors from same species). Needs r_s (problem dependent) and O(N x S)
  distances. Nearest-better clustering (NBC) removes r_s but has a minimum-species-size rule
  (NBC-Minsize). Crowding DE (Thomsen 2004): offspring competes with NEAREST parent, needs N x N
  distances; keeps diversity. Neighbourhood/ring mutation (Qu, Suganthan, Das 2012): donors
  come from the m nearest neighbours (or index-ring neighbours) so difference vectors stay
  local; no explicit clusters. All target locating peaks, not weighting them: no measure.
- Lessons that transfer: (i) local donors (k nearest neighbours in whitened space) give an
  implicit cluster structure without a cluster count; (ii) minimum species size; (iii) species
  radius selection is the fragile parameter.

### 2.9 DE-MC / DREAM
- ter Braak 2006 (https://edepot.wur.nl/39477, read): detailed balance holds for any symmetric
  e; with mixture 1/3 N(-5,1) + 2/3 N(5,1) in d = 10 default gamma = 2.38/sqrt(2d) cannot cross
  modes; setting gamma = 1 every 10th generation makes jumps possible (a jump lands in mode B if
  one donor is in B and the other is close to x_i). "if the initial population covers just a
  single modal region, there is no chance that other modes ... can be reached". Advice
  gamma = 0.98 to increase distinct trial vectors. DREAM(ZS) samples donors from an archive of
  past states, so aberrant chains can jump directly to the modal region (Laloy & Vrugt 2012,
  https://agupubs.onlinelibrary.wiley.com/doi/full/10.1029/2011WR010608; only snippet read).
- Relevance: these are equilibrium-MCMC arguments. In NS the mode-weight problem is different:
  the constraint sampler is not required to hop, only to keep each mode's live count right.

## 3. Cross-cutting answers

### 3.1 Detection: cost, dimension limits, failure modes
- k-means/ellipsoid split (MultiNest, dynesty, JAXNS): O(N K d^2) with covariance/Cholesky; needs
  >= D+1 points per sub-cluster, so with N = 500-1000 live points and d = 20 at most 20-40
  ellipsoids; ellipsoid volume shells make it inefficient above ~30d. False splits ("shredding")
  bias Z (Buchner 16 via dynesty); missed splits waste efficiency but not correctness.
- kNN / friends-of-friends (PolyChord, MLFriends): O(N^2 d) dense; trivial on GPU for N <= 1e4.
  Works because live points are uniformly dense in the contour. In high d, the kNN distance in a
  mode of n points is ~ n^(-1/d) times its width (0.7 for n=1000, d=20), so a single-linkage
  threshold cannot resolve structure smaller than the mode itself; it separates modes whose gap
  exceeds their width. Failure modes: (a) false split of a sparse mode late in the run when
  the mode has few points; (b) missed split for modes that are close (merged until high L);
  (c) chaining through a few stray points. **Unverified for d=20, N=1000 for our case: test.**
- Fixed-partition detection (my proposal): no online detection needed; centres from a pilot.

### 3.2 Evidence and weights with clusters
- MultiNest/dynesty/UltraNest/JAXNS/NSS: global live set, single volume sequence. Clusters
  never change Z (except UltraNest's floor). The mode-weight error arises only through
  whether the live points in each mode are correctly proportioned to volume, which is guaranteed
  if the constrained sampler is perfect and otherwise drifts.
- PolyChord: per-cluster volumes, Dirichlet initialisation at a split, tracked recursions.
- Nautilus/INS: explicit importance weights, bookkeeping-free.
- Independent sub-runs (FH08 original proposal; PolyChord semi-independent variant): Z = sum Z_j
  with X_j per cluster. Split-time noise: the live fractions n_j/n are multinomial, so
  relative volume error at split ~ sqrt((1-w_j)/(n w_j)) (16 equal modes, n=1000: ~12 % per mode,
  TV of about 0.05 in weights). A dynamic split therefore CANNOT reach TV 0.03 for 16 modes
  with n=1000 unless n >~ 3000-4000. My arithmetic (unverified numerically); the fixed
  partition below has zero split noise.

### 3.3 Proposal restriction and acceptance vs weights
- Restricting donors to the same cluster raises acceptance (no cross-mode differences). It does
  not fix weights: clones still drift across modes if selection is global. Restricting BOTH the
  clone source and donors to the same cell (per-cell resampling of exactly k_j replacements) fixes
  drift, because n_j is then constant by construction.
- Detailed balance / validity: for DE with donors from a frozen set that excludes the mover, the
  proposal x -> x + gamma (x_a - x_b) is symmetric given the donor pair (swap a<->b), so
  acceptance iff (x' in cube AND L(x') > L* AND x' in cell) leaves the restricted constrained
  prior invariant. A cross-cell x' is simply rejected (this is what makes the cell boundary
  exact). Donors from the same cell are not required for validity, only for efficiency.
  (Donors drawn from a set that is itself a function of the moving points need the usual
  frozen-complement condition; our sampler already freezes survivors.)
- Fraction of benefit: acceptance is a "constant factor" issue (cross-mode donors probability
  1 - sum w^2); weights are the correctness issue. I have no published measurement of the split;
  UltraNest's docs and Buchner's review state the loss-of-modes problem "is not clearly
  demonstrated" in the literature. Our own numbers (TV 0.6 vs 0.03) suggest weights matter more.

### 3.4 Drift, small clusters, merging
- PolyChord: spawn by volume estimate; UltraNest: floor per cluster and injection of points;
  MultiNest: reduce N_active only; NSS/JAXNS: rely on chain length and N. Re-merging: none of the
  read sources re-merges clusters (PolyChord/MultiNest splits are one-way; UltraNest recomputes
  the region every time so clusters can re-merge only as connectivity). In a fixed partition,
  cells never merge; empty (dead) cells stop consuming compute.

### 3.5 GPU/static-shape
- Fixed partition + vmap over cells with static N_c per cell: perfectly static. Dead cells are
  masked. Cluster labels via an N x N distance matrix + connected components (fixed iteration
  label propagation, ~log N steps, or min-label propagation) also static: JAXNS demonstrates
  that recursive splitting can be made static by fixed depth.
- Anything with per-cluster variable live counts (PolyChord, UltraNest) needs masks and
  padded arrays; doable but more bookkeeping.

## 4. When does a FIXED partition of the prior give an exact evidence?

Let C_1..C_M be measurable sets partitioning the prior support, and pi the prior. Then

    Z = int L pi = sum_j int_{C_j} L pi = sum_j p_j Z_j,   p_j = pi(C_j),  Z_j = E_{pi|C_j}[L].

This is an identity. Each Z_j is a standard NS evidence for the "prior" pi_j = pi restricted to C_j and
renormalised, likelihood L. Posterior weights of cell j: P_j = p_j Z_j / Z. It is exact (in the same
sense as ordinary NS, i.e. consistent, with the usual O(1/N) bias in Z-hat, unbiased volume
shrinkage in expectation) if ALL of these hold:

1. **The partition is fixed independently of the runs**: chosen before, or from a pilot run
   whose random points are independent of the final run (conditioning on the partition is then
   legitimate). If cell boundaries are functions of the current live points of the same run
   (PolyChord/MultiNest online splitting), the boundary is a random variable correlated with the
   samples: not covered by the identity, hence the Dirichlet tricks in PolyChord App. C.
2. **The prior masses p_j are known** exactly or with independent error. For a cube prior with
   axis-aligned or Voronoi cells, p_j is a volume: exact for axis-aligned cells, or Monte Carlo
   with prior samples (no likelihood calls, 1e7 draws are cheap; the estimate is unbiased and
   independent of the NS runs, so p_hat_j Z_hat_j is unbiased if Z_hat_j is).
3. **Each cell run is a valid NS on pi_j**: the initial live points are iid draws from pi_j
   (rejection from the prior with cell test, or uniform in a cell), and the constrained
   replacement draws are (approximately) uniform on {x in C_j: L > L*}. With MCMC moves this
   means: reject any proposal outside the cell as well as outside L > L*. Cross-cell proposals must
   be rejected, NOT wrapped.
4. **Independence of the cell runs**: each cell uses its own live points, its own deletion
   threshold and its own shrinkage counts (n_j, K_j deaths per batch unrolled with live counts
   n_j, n_j-1, ..., n_j-K_j+1, the same rule as blackjax NSS). Then the sum of independent NS estimates
   is unbiased for Z as far as each is. Variance adds: Var(Z-hat) = sum p_j^2 Var(Z_hat_j).
5. **Termination per cell** with a remaining-evidence criterion (L_max X_j small relative to the
   running p_j Z_j), standard in NS; a cell whose L_max is far below the others can stop very
   early.

What is NOT required: cells aligned with modes, convexity, or cells containing exactly one mode.
Misaligned cells only cost efficiency and leave residual within-cell weight drift (a cell holding two
modes still has multinomial drift between them). Sharing one global threshold L* across cells with
per-cell counts (the "merged run" picture) is plausible but the batch-deletion version has an
extra subtlety: a cell not containing the global k-th worst point has a gap between its own
k_j-th smallest L and the global L*. I did not prove this is unbiased; **use independent per-cell
thresholds** (vmapped in lockstep) and avoid the issue.

Why this beats online splitting: the multinomial split noise (3.2) disappears (p_j exact), and there
is no merge/split state.
Cost: each cell descends from its own unit volume; compute is ~ sum_j N_c ln(1/X_j,final) versus
N ln(1/X_final) for one run, i.e. M x N_c live points in total. With N_c = N/M each mode has
the resolution a mode would have got from a well-behaved global run; with equal-weight modes
nothing is lost. For unequal weights a cell with tiny Z_j is cheap (stops early).

References: same decomposition is stratified/domain-decomposed evidence; for NS specifically see
independent-run merging in Higson et al. 2019 (arXiv:1704.03459, **unverified**; it merges threads
from the SAME prior, which is not our case; our sum over cells needs the p_j weights).

## 5. Recommendation for NestDE

Ranked options.

**A. Two-pass fixed Voronoi partition + independent per-cell NS (recommended).**
1. Pilot: existing NestDE run (cheap, low N or truncated at some likelihood level) or even a
   short broad DE/optimiser search; cluster the pilot's high-L samples (dead points above
   the level L_c, or the live set at L_c) with the friends-of-friends/kNN detector below; take
   cluster centres (weighted means) m_1..m_M plus a global metric (e.g. pilot covariance
   or identity in unit-cube units).
2. Final run: cells = Voronoi cells of the centres under the fixed metric; cell test is
   argmin_j ||x - m_j||_metric (O(M d)). p_j from prior Monte Carlo. Cell j has N_c live points,
   K_c deletions per batch, DE donors and clones from the same cell, proposals outside the cell
   rejected. vmap over cells. Z = sum p_j Z_j, weights p_j w_i / Z.
3. Pros: exact under Section 4; no split noise; mode weights fixed by construction (up to
   within-cell mixing); acceptance up; static shape. Cons: two passes; misses/merges of modes in the
   pilot only cost efficiency; cost scales with M x N_c; Voronoi in high d with a bad metric can cut
   a mode across cells (harmless for exactness).
   If the problem is periodic (egg-box) the cells can just be an axis-aligned grid with no pilot.

**B. Online detection + cell-local clones and donors, fixed n_j after split (PolyChord-like, but
static).** Label live points every ~N iterations with kNN/friends-of-friends; at a split assign
volume X_i = (n_i/n) X_p (Dirichlet mean) and thereafter treat cells as independent runs with
constant n_i. Pros: single pass; follows modes as they separate late. Cons: split-time
multinomial noise (~12 % per mode for 16 modes at n = 1000, so TV approx 0.05); false splits
bias; ragged sizes need padding; cells only ever split.

**C. Only restrict DE donors to a local neighbourhood (k nearest neighbours in whitened space
or same detected cluster), keep global cloning.** Pros: trivial, static, raises acceptance. Cons:
does not fix drift; weights remain wrong. Use as a cheap first experiment to separate the two
effects (acceptance vs weights).

**D. Stratified cloning only** (clone within the cell but the cell count is the multinomial).
Middle path: keep n_j equal to the number of survivors of cell j, fill k_j replacements from
cell survivors. Together with A/B this is the required ingredient.

**E. Copy NSS unchanged (no clustering), longer chains.** Their d=10 5-mode result (TV-like MMD
0.19 vs 0.036) suggests weights only approximately right; not enough for our 16-mode goal.

### Which detection method
Friends-of-friends on the live set with radius from leave-one-out nearest-neighbour distances
(MLFriends style, in a fixed whitened metric) or PolyChord kNN (k stability). Both are dense
N x N distance + label propagation: static-shape on GPU. Do NOT use k-means + ellipsoid volume
tests (needs d+1 points per group and shreds). For the pilot pass, Voronoi seeds from the
cluster medoids suffice.

### Tests to run first (in order)
1. Oracle test (no detection): egg-box and 16-mode d=20 Gaussian mixture with the TRUE partition
   (Voronoi of the known centres). Expect TV ~ sampling noise and log Z within error. This shows
   the upper bound of the idea and validates Section 4.
2. Same with an axis-aligned grid partition mismatched to modes (check exactness holds).
3. Pilot-detected partition (kNN/FoF) at several N_pilot; measure missed/false modes; compare
   TV and log Z.
4. Option C vs A to quantify acceptance vs weights.
5. Diagnostics: insertion-rank test per cell (Fowlie et al. 2020) and comparison of Z from
   per-cell vs global runs.
6. Sweeps of N_c and chain length for cells with two modes inside.

## 6. Unverified / not read
- Feroz & Hobson 2008 and Shaw et al. 2007 (only via the 2009 paper and Buchner's review).
- Buchner 2016 statistical test paper (shredding claim taken from Speagle).
- Fowlie et al. 2020 insertion-rank paper: read only through Buchner's review.
- PolyChord small-cluster / re-merge behaviour; UltraNest defaults for `cluster_num_live_points`.
- Any dimension threshold for kNN clustering (my reasoning above, not a citation).
- Higson et al. dynamic NS merging claim; Diffusive NS high-d multimodal performance; DREAM(ZS)
  multimodal details beyond snippet.
- The 12 % / TV 0.05 split-noise numbers are my own arithmetic, not from a paper.
