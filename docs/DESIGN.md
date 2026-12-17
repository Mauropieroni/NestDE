# DE nested sampling: analysis and design

Scope: critique of `de_nested.py` as written, and what to change or test next.
Notation: N = nlive, K = nbatch, S = N-K survivors, m = nsteps, d = ndim, L* = K-th lowest logL.

## 0. Summary and recommendation

- The core idea is sound, and the evidence bookkeeping is exactly right. Batch deletion with n_j = N-j+1 is the static N-point order statistic, not an approximation. The DE kernel is reversible for the constrained uniform prior.
- What is *not* proven is the quality of the replacement points. That is where NS samplers fail, through under-mixing (biased volumes, error bars too small), duplicated clones, and drift of mode weights. The design should therefore carry its own calibration diagnostics (§5) from day one.
- Concrete changes, in priority order:
  1. Split survivors into two halves: clone from A, donors from B, and vice versa (§1.1).
  2. Store birth logL per point. It is nearly free and unlocks the insertion-rank test, exact run merging and dynamic NS (§4.3).
  3. Use reflection instead of reject for out-of-cube proposals (§1.4).
  4. Set nsteps and gamma from the previous batch's statistics: MSD ratio and acceptance (§3.2).
  5. Cut `jump_prob` to about 2% or bandit it. Add kNN-edge donor pairs behind a flag (§2).
- Recommended path: get the calibration suite green on this kernel first. Then build the SMC/tempering variant on the same kernel module (§4.4) as the honest competitor. Do not claim "faster than everything" until §6 items 1-8 are done.

## 1. Correctness

### 1.1 Kernel validity with a frozen complement

The proposal is x' = x + mask·(γ(x_a - x_b) + ε) with (a, b, mask, γ) drawn independently of x, and ε symmetric. The reverse move uses (b, a) with the same mask and γ, and both are equally likely. The prior is uniform on the cube, so the MH ratio reduces to 1[inside]·1[L(x') > L*]. Conditional on the survivor set the kernel is therefore reversible on U(cube ∩ {L > L*}). That holds also for the mixture over γ, the mask and the jump.

Subtlety: the starting point x is itself a member of the donor set (`start` indexes `surv_u`, and `a`/`b` can equal `start`). Conditional on the set, x is not a fresh draw from the target, and the proposal geometry depends on x's own position relative to its donors. This is the usual issue that Goodman-Weare split ensembles avoid. The bias is probably tiny at S in the hundreds, but the fix is cheap:

- Split the survivors into two halves A and B. Half of the K walkers start in A with donors from B, the other half the reverse.
- Cost: one extra gather. Exactness argument restored.

Alternatively, exclude a == start and b == start from donor draws. That is not sufficient in general, but it is the minimal patch.

### 1.2 Cloning and duplicates

Walkers start as clones of survivors. A walker with zero accepted moves out of m produces an exact duplicate of a live point. Duplicates violate the "N independent uniform draws" assumption behind Beta(n,1) shrinkage. The evidence is then biased and the error bar is too small. Even moved walkers are correlated with their parent. Marginally this does not bias (parent ~ target and the kernel is invariant), but it makes the live set clumpy and the run's variance larger than √(H/N).

Diagnostics to log per batch (cheap, all already available in the carry):
- fraction of walkers with zero accepts (target ≈ 0);
- mean accept rate;
- MSD ratio = E|x_m - x_0|² / (2 tr Σ_surv). It equals about 1 for fully decorrelated walkers.

### 1.3 Batch deletion and the evidence formula

Removing the K lowest and refilling from {L > L*} gives the j-th death (ascending L) n_j = N-j+1 live points, because replacements only exist above L*, hence above every L_j with j ≤ K. The next batch then starts with N points all in L > L*, uniformly distributed if the replacements are. So the formula is exact for the idealised algorithm, and the final flush as one K = N batch is exact too.

Consequences:
- K does not change the number of likelihood evaluations. Total ≈ N·H·m, where H is the information in nats. It only sets the sequential depth, ≈ N·H·m/K. That is the whole point of batching on a vector machine, so choose K as large as accuracy allows (K ≤ N/2).
- The weight uses the rectangle rule (L_j at the lower end). This has an O(1/N) relative bias in logZ that standard NS shares. It is fine, and could be removed with the trapezoid rule if measured.
- Mean shrinkage E[log t] = -1/n gives the "mean" logZ. The simulated version (t = U^{1/n}) is what gives the error bar. Report only the simulated one.

### 1.4 Ties and plateaus

- Continuous L: ties have probability 0. Ignore.
- Plateaus (clipped or discretised likelihoods, float32 saturation): survivors with L == L* are "alive" but the constraint `lp > lstar` is strict. Walkers cloned from the plateau cannot move at all, which gives massive duplication. The volume assignment inside a cut tie group is also arbitrary.
- Fix if needed: use `>=` for moves and count live points by birth contours (§4.3). Until then, log the fraction of ties in the dead set and warn.
- Out-of-cube proposals currently waste an evaluation each (the clip still evaluates under vmap) and lower the accept rate near the edges. Fold proposals back into the cube by reflection (x' → |x'| mod 2 reflect). The reflection map is a measure-preserving involution, so q stays symmetric and detailed balance is kept. Better: choose the prior transform so the posterior is not glued to the cube walls.

### 1.5 Termination

`cond` stops when the live-set mean-based remaining evidence is < dlogz·Z. The standard conservative bound uses max L instead: logaddexp(logz, logL_max + logX) - logz. The mean is the unbiased estimate of what remains, but it can under-call for a narrow spike that no live point sits on. Use the max bound by default. The mean bound can be an option.

### 1.6 Bias sources, ranked

1. Insufficient m (under-mixing): the constrained region is sampled only near the parents. Regions connected through thin necks or far away are under-populated, so the next contour shrinks too fast. That means X is underestimated and logZ is too low, with a small reported error. This is the dominant real-world failure.
2. Missed modes: a needle mode with prior mass < 1/N is never seen. That is intrinsic to any NS. Fix by larger N or by the early-phase K = N.
3. Mode-weight drift (§2.1): specific to clone-based schemes.
4. Float32: logL accumulates rounding error in high d. Validate in x64, then measure whether float32 changes logZ.
5. Code hygiene: `key` is used both to draw `start` and, through `fold_in(key,1)`, to derive the next key. Split it properly. `neval` is int32 and overflows only at more than 2e9 evaluations; fine for now.

## 2. Multimodality

### 2.1 What DE does across modes

Donor differences across modes are huge in norm. For M comparable modes, a fraction 1 - 1/M of donor pairs are cross-mode, and for γ < 1 those are almost always rejected. So acceptance falls roughly as 1/M and the cost grows by the same factor, but correctness is not affected.

Mode weights are preserved by *cloning*, not by cross-mode moves: each mode gets a share of children equal to its share of survivors. Two consequences:

- `jump_prob` (γ = 1) is not needed for correctness. In high d, within a mode γ = 1 has near-zero acceptance (the step exceeds the shell thickness, see §3), so 10% of evaluations are burned. A cross-mode landing (x in A, a in B, b in A) works only if mode shapes are similar. Recommendation: 2% or a bandit over kernel weights, with the weights updated between batches from past acceptance only (adaptation from the past keeps each batch's kernel invariant).
- Hypothesis to test, and the biggest multimodal risk: with walkers not crossing modes, the count in mode i does a Wright-Fisher/Moran drift instead of being self-correcting as in exact NS (where new points are redrawn from the true constrained prior). The drift variance is about p(1-p)·H/N in the mode fraction, the same order as the ordinary NS error √(H/N), and a small mode can go extinct by drift. The Beta-shrinkage error bar does not model it. Test with a 1:3 two-mode target over many seeds: measure the variance of the recovered weight ratio and of logZ against the reported error.

### 2.2 Locality and mode-aware donors

Options in increasing invasiveness, and what each does to detailed balance:

1. **Pair gating / kNN-edge donors (recommended to try).** Precompute a symmetrised kNN graph among the frozen survivors and draw (a, b) uniformly from the edge list. The pair set depends only on the frozen set, not on x, and is symmetric under a ↔ b, so reversibility is untouched. This filters cross-mode pairs and yields *local* tangent directions, which also helps curved posteriors (Rosenbrock). Costs O(S²d) per batch, negligible against the likelihood. Caveat: neighbour differences are shorter than typical differences, so γ needs rescaling. Let the adaptive γ multiplier (§3.2) handle it. Keep a small fraction of ungated pairs.
2. **Donors chosen by x's neighbourhood (NOT valid as is).** If the donor set depends on x, the reverse move draws from the neighbourhood of x' and q is no longer symmetric. It is valid only with a correction, or when the move is rejected unless the neighbourhood assignment is unchanged.
3. **Frozen partition (clusters).** Label cells from a deterministic function of position (nearest-centroid or single-linkage on the frozen survivors). Draw donors from the cell of x and reject moves that change the cell. This is reversible inside each cell. It is the MultiNest/PolyChord analogue. It stops walkers crossing modes, so the drift issue of §2.1 gets worse unless clone starts are allocated by cell share (they already are, by uniform survivor choice). Only do this if experiment 5 shows gating is not enough. Refresh the partition every R batches, not every one.

## 3. High dimension

### 3.1 Scaling

The survivors are ≈ uniform on the constrained region, so donor differences self-scale to the contour with no covariance estimation. That is the main appeal.

For a ball-like region of radius r in high d, mass is in a shell of relative thickness ~1/d. A step with |Δ| ≈ √2·r keeps |x'|² = r²(1 + 2γ x·Δ/r² + γ²·2) inside the shell only if γ ≲ 1/√d. This matches the 2.38/√(2·d_eff) rule (d_eff = cr·d in the code), at accept ≈ 0.2-0.4.
Each accepted step then moves about r/√d, so decorrelating the walker over a distance r needs of order d accepted steps, i.e. **m ≈ c·d/accept with c ≈ 1-2**. The default 2d+8 is at the low end. Expect to need 3-5d for banana-like shapes. Suspect low m first when a test comes back biased.

The log-uniform γ range [2^-3, 2^1]·γ0 wastes proposals in high d: the top of the range (2γ0) mostly rejects and the bottom (γ0/8) barely moves. A narrower range, or a per-batch scale multiplier (§3.2), is better.

cr: with a crossover mask each step updates cr·d dims, so the gradient of γ0 should track the *actual* count of updated dims. Plausibly cr ~ 0.5 helps when the posterior is far narrower in a few dimensions than in others (the walker can move along the wide ones). Test cr ∈ {0.3, 0.6, 0.9, 1}.

### 3.2 Adaptation (between batches only)

A parameter that is a deterministic function of *earlier* batches leaves the current batch's kernel invariant; adapting inside the batch from the walkers' own outcomes does not.
- Scale multiplier s ← s·exp(η(acc - 0.25)), applied to γ.
- m from the previous batch's MSD ratio: shrink m if ratio > 1.2, grow if < 0.8. Use `lax.while_loop` over steps, or keep a static maximum with masked no-op steps. Do not use a stopping rule that reads the current walkers' positions.
- Rank/insertion statistic (§5) as an alarm, not as a controller.

## 4. Alternatives and extensions

### 4.1 Compared to what exists

- **Slice sampling (PolyChord):** dimension-robust but sequential and branchy per walker (bracket expansion, shrink loop). It vectorises poorly under `vmap` because of straggler divergence. DE moves are branch-free and give perfectly batched likelihood calls. DE is faster only if its accept rate and needed m are competitive per unit of decorrelation.
- **Ellipsoid/MultiNest:** accept efficiency collapses above about 15-20d and on curved shapes. Not a competitor for high d. It could serve as an independence proposal at low d.
- **DREAM:** the useful pieces are the adaptive per-dimension crossover and snooker moves. Adopt only cr adaptation if it shows a gain.

### 4.2 Batch size

K = N/4 by default. Early phase (prior-dominated, L cheap to beat): K up to N/2. Late phase and multimodal: smaller, since the pool S must resolve the contour. A crude controller: K ∝ acceptance. Do not tune before the calibration tests pass.

### 4.3 Birth contours, dynamic NS, run merging

Store logL_birth (the L* at the moment a point was created; initial points get -inf). Then n_j = #{i: Lb_i < L_j ≤ Ld_i}, computed from two sorted arrays and one `searchsorted` (as in anesthetic). This gives:
- exact handling of *any* variable-live-point scheme: dynamic NS (allocate extra live points in the posterior bulk between two contours, following Higson) and adaptive N;
- **exact merging of independent runs**: concatenate dead points, recompute n. That is the cheap parallelism path: one run per device/core with N/P points each, merged afterward;
- the insertion-index test (§5) and ties handling (§1.4).
Merging N/P-point runs is statistically a single N-point run, so it costs only a few flops in postprocess.

### 4.4 Alternative: SMC with tempering and DE moves

Same kernel, different outer loop: particles targeting π_β ∝ prior·L^β, adaptive β from an ESS criterion, resample, then m DE moves at each stage. It gives an unbiased evidence estimator from the incremental weights, and it is trivially parallel.
- Comparison. NS: evaluations ≈ N·H·m for error ≈ √(H/N). SMC: evaluations ≈ P·(stages)·m, error ≈ √(stages/P). If stages < H (typical in high d with large H), SMC needs fewer evaluations for the same error.
- Weaknesses of SMC: first-order phase transitions and plateaus (the tempering path can jump; ESS collapses), no natural nested posterior/level structure. That is precisely where NS is robust.
- Recommendation: do not switch. Build the kernel as a standalone function so an SMC variant can be benchmarked head-to-head. If it wins on the smooth high-d problems and loses on the multimodal ones, that is a finding worth stating.

## 5. Calibration diagnostics to build in

1. **Insertion-rank test** (Fowlie et al. 2020): for each replacement, the rank of its L among the S survivors' L (or, with births, among the live points at its birth) is uniform on {0..S}. Run a KS test per run. This is the primary unit test of "is the kernel sampling the constrained prior". It catches under-mixing before the evidence looks wrong.
2. **z-scores across seeds:** (logZ - logZ_true)/σ_reported must be ~ N(0,1) over ≥ 50 seeds. Check both the mean (bias) and the width (error bar honesty).
3. **Duplicate / zero-accept fraction** and MSD ratio per batch.
4. **Weight-ratio variance** for the multimodal target (§2.1).
5. Tie fraction in the dead set.

## 6. Prioritised experiments

1. d = 5 and d = 20 Gaussian in the cube (analytic logZ): z-scores and rank test, sweep m ∈ {d, 2d, 4d, 8d}. Establishes the minimal safe m per dimension.
2. Same, with the split-half fix vs. current code. Measures whether §1.1 matters at all.
3. Rosenbrock (d = 2, 10, 30): curved posterior. logZ from high-precision quadrature at d = 2, from a long reference run at higher d. Compare global vs. kNN-edge donors.
4. Gaussian shell / spike-and-slab (analytic): non-convex constrained regions; tests under-mixing bias.
5. Two- and eight-mode mixtures with unequal weights (analytic Z, known ratios), including well-separated (~10σ) and different widths: acceptance vs. M, weight-ratio variance, jump_prob ∈ {0, 0.02, 0.1}, kNN-edge gating, cell-restricted donors.
6. High d (50-100) Gaussian and a correlated Gaussian (ρ = 0.9): cr, γ range, adaptive m, float32 vs. float64.
7. Plateau likelihood (clipped Gaussian): ties behaviour with `>` vs. `>=`.
8. Timing after compile, in evaluations per unit of error (evals × σ²), against dynesty (rwalk/slice), UltraNest and PolyChord where installable, and against an SMC-DE prototype. Report evals *and* wall-clock, CPU and GPU.

## 7. On "faster than everything on the market"

What has to be shown before that is a fair statement: at equal *accuracy* (same |logZ error|, same coverage of z-scores, equal posterior quantile error), on a fixed benchmark suite that includes multimodal and high-d cases, with the competitors run at their recommended settings.
- Likelihood evaluations: expect roughly comparable to slice sampling and better than rejection/ellipsoid in high d. Not a large win by itself, since the counts are N·H·m for every NS.
- Wall-clock: the real advantage should come from the *batched, branch-free* structure (K·m independent evaluations per round, a fully jitted loop, no host round trips). That should win when the likelihood is JAX-native and cheap, or when it is vectorisable on GPU. If the likelihood is expensive and CPU-bound, evaluation count decides and the advantage is smaller.
- Any speed number without the z-score and rank-test results is meaningless: a sampler that under-mixes is always faster.

## 8. GPU / generation-parallel design

Numbers below are first-order estimates, meant to be checked by experiment 8 of §6.

### 8.1 What limits parallelism

- Within a step all K walkers (and all P candidates, R runs) are independent, so width is free. The **sequential depth** is iterations × nsteps, and it does not depend on N or K separately.
- One generation compresses the volume by E[log X] = Σ_{j≤K} 1/(N-j+1) ≈ ln(N/S), against K/N for K one-at-a-time replacements. So iterations ≈ H / ln(N/S): K = N/4 → 3.5·H, K = N/2 → 1.44·H, K = 0.9N → 0.43·H.
- Example, d = 20 Gaussian with σ = 0.05: H ≈ 32 nats. With m = 80 and K = N/2, depth ≈ 46 × 80 ≈ 3.7k steps. With K = N/4 it is about 8.9k.
- Total evaluations are iterations × K × m. Per nat that is (K/ln(N/S))·m: 0.72·N·m at K = N/2, against N·m for small K.
- Fewer evaluations per nat is offset by coarser resolution: n_j falls from N to S+1 inside a generation, so the variance per nat is roughly (1/S - 1/N)/ln(N/S) ≈ 1.44/N at K = N/2, against 1/N. The product (cost × variance) is about 1.04 at K = N/2 and about 1.5 at K = 0.9N. To first order, **K up to N/2 costs nothing at equal error and halves the depth or better**. Beyond that the cost grows, and mixing gets worse (below).
- Anything that adds a host round trip per iteration is fatal on GPU. The loop stays a single `lax.while_loop`, as it is now.

### 8.2 Statistics with large K

- **Shrinkage stays exact** for any K (§1.3). The error bar changes only through the smaller n_j above.
- **No stale pool.** The survivors are the previous batch's points above L*, so they are already uniform in the new target region. Walkers start inside it. Large K does not make the walkers relocate, they only have to decorrelate from their parent.
- **What degrades is decorrelation.** K children share S parents and the same frozen donor set. If K > S, children of one parent are correlated when mixing is incomplete, so the next live set is clumped in families. Effective independent draws per generation are bounded by about S, not K.
- **Pool size.** S needs to span the directions: S ≥ a few×d (say ≥ 5d) and ≥ ~500 for multimodal shapes. This, not K, is the practical floor on N, as N = K + S.
- **Two-stage refresh** (option): alternate halves A/B. Move half A with donors from B, then half B with the updated A, all above L*. It is exact by the split-ensemble argument (§1.1). It replaces the frozen pool by a fresh one after every stage, which removes the families problem. Cost: it moves the survivors too, so N walkers per step instead of K (2× at K = N/2). Survivors that move stay above L*, and the live set is still iid in the region.
- **Rank/insertion test with large K:** the ranks of the K replacements among the S survivors are exchangeable but not independent, since they share survivors and donors. A plain KS over the K ranks is over-powered. Use one of: (a) the effective sample size ≈ S; (b) a permutation p-value with generations as blocks; (c) pooling ranks over generations, which are close to independent. Its power grows with K, which is useful: a batch detects under-mixing faster.

### 8.3 P candidates per walker

- **Exact and useful: first-valid-candidate ("speculative rejection").** For a uniform target the acceptance is an indicator, so the chain is deterministic given the proposals: from x, all proposals up to the first valid one are rejected and the chain stays at x. Draw P candidates from x in parallel, take the first valid y_i, and advance a per-walker step counter by i (or by P if none is valid). This reproduces the sequential chain exactly. Depth is reduced by about min(P, 1/accept) per round, so it pays when acceptance is low (high d, late contours) and gives nothing when acceptance is high. Cost: P evaluations per round, most wasted. The counter makes rounds ragged, so run until all counters ≥ m, or a fixed number of rounds with a mask.
- **Exact, more expensive: multiple-try Metropolis (MTM).** Draw candidates y_1..y_P from q(x, ·). Choose y with probability ∝ w(y_i), where w = π·λ, λ symmetric. Draw P-1 *reference* points from q(y, ·) and add x. Accept with min(1, Σw(y_i) / Σw(x*_j)). Here w is the indicator, so the ratio is (#valid candidates)/(#valid references including x). The reference set costs P-1 extra evaluations, and it depends on y, so it is a second dependent round (depth 2, not 1). Cost 2P-1 evaluations per try. Rarely better than simply running more walkers.
- **NOT exact: draw P candidates, then jump to a random valid one, always accept.** Without the reverse-candidate correction the transition is not reversible. The stationary law is tilted by the local density of valid candidates (points with many valid neighbours are visited less often, or more, depending on the region), so the constrained-prior draws are biased. Do not use it.

### 8.4 Many independent runs, merged exactly

- Run R independent NS runs (`vmap` over runs, N_r points each). Every dead point, including the final flush, is stored with (L_birth, L_death). Points from the initial live set have L_birth = -inf.
- **Merge** (Skilling; Higson et al.; anesthetic): concatenate all points, sort by L_death, and set n_j = #{i : Lb_i < Ld_j ≤ Ld_i} using two sorted arrays and `searchsorted`. This equals Σ_r n_r(L) and is exactly the run with Σ N_r live points. It needs no other change. Runs that finish at different L need no special case, since their flushed points carry their own births and deaths.
- **Consequences:** birth L_birth is now required, not optional (§4.3). All runs need the same prior/likelihood and strict inequalities for ties.
- **Costs:** total evaluations are the same as a single N = ΣN_r run, but each run has only N_r points, so S_r ≥ 5d and the multimodal/mixing floor of §8.2 applies **per run**. Merging cannot repair a run that missed a mode or under-mixed; it only averages the errors and gives a sample variance across runs as a free check (cross-run spread vs. reported error). Under `vmap`, `while_loop` runs until the slowest run stops (finished runs are masked), so use a fixed number of iterations per run or accept the padding.
- Good use: fill the GPU when one run's K·m width is too small, and get a variance estimate from the spread of independent runs.

### 8.5 Multi-device sharding of the walker axis

- Shard the (N, d) live set and the K walkers along axis 0 (`NamedSharding`, or `shard_map` for the loop body).
- Per generation the only communication is: (1) all-gather of logL (N floats) for the sort/top-K, which is replicated and cheap; (2) all-gather of the survivor pool (S × d, e.g. 2000×100 floats ≈ 0.8 MB) so every device holds all donors; (3) gather of the K dead points for the buffer. The m steps run with no communication, walkers only read the replicated pool.
- Likelihood evaluation is the sharded part, so it scales linearly until the per-device width is too small. Evidence bookkeeping is replicated (length-N arrays).
- With two-stage refresh (§8.2) each stage needs one pool all-gather instead: m all-gathers per generation, still small next to the likelihood but not free.
- Use per-device RNG streams: `fold_in(key, device_index)`, or the partitionable threefry setting.
- Communication/compute ratio is ~ N·d per generation vs. K·m·(cost of L): fine unless L is trivial.

### 8.6 Recommended regime

- **Width first:** a GPU wants about 10^4-10^5 concurrent likelihood evaluations per step for a cheap analytic L, and far fewer for an expensive one. Width = K × R (× P).
- **K = N/2** (default), with S = N/2 ≥ max(5d, 500). Use a smaller K only if the rank test fails or the run is very multimodal.
- **N:** d = 20 → N ≈ 2000-4000 (S ≥ 1000-2000). This gives width 1-2k per run, so R = 8-16 independent runs gives ~10^4 and a merged Σ N_r ≈ 16-64k, i.e. ~25% error reduction per doubling of R vs. a single run with the same total evaluations.
- **nsteps:** start from m = 4d (d = 20 → 80), then adapt it from the previous generation's MSD ratio (§3.2) and check the rank test. Low acceptance (< ~10%) → add P = 4-8 first-valid candidates (§8.3), which is exact.
- **Depth budget:** ~ H·m / ln 2 ≈ 3.7k steps in the d = 20 example, i.e. a few seconds on a GPU if one step is ~1 ms.
- **Reasoning:** batching makes wall-clock ∝ depth and evaluations ∝ width × depth. K = N/2 gets the depth reduction at roughly equal accuracy per evaluation (§8.1); R independent runs and device sharding add width with no depth change and no statistical cost beyond the per-run S floor; P candidates reduce depth only when acceptance is low.
