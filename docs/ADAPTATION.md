# Adaptive DE steps for DE nested sampling: strategy and running log

Owner of the strategy: adaptation strategist. Implementer codes `de_nested_adaptive.py`
(copy of `de_nested.py`, same API, extra `adapt` config and a `diag` field) and reports numbers.
`de_nested.py` and `hard_*.py` stay untouched.

## 1. Objective (what "better" means)

For a problem with exact truth, a configuration passes when, over >= 8 seeds (>= 4 at d=100):
* evidence: mean z = (logZ - true)/err within +-1, |z| < 2 in >= 85% of seeds, and
  std(logZ over seeds) / mean(reported err) in [0.7, 1.5] (an error bar that is too small is
  the under-mixing signature, and is the failure to watch for);
* posterior: KL(truth || estimate) <= 1.5 x iid floor (Gaussian-type problems, egg-box pairs),
  mode-weight TV <= 1.5 x multinomial floor (mixtures), max site mean error / std <= 3 x iid
  expectation (Rosenbrock chain).

Score = total likelihood evaluations (N + neval) of the cheapest configuration that passes,
reported with sequential depth (sum over generations of steps taken). Adaptive settings are
compared with the best FIXED nsteps in {d, 2d, 4d, 8d} per problem (the "oracle-tuned" bar) and
with the default 2d+8. Success = adaptive passes on every problem without per-problem tuning and is
within 1.3x of the oracle-tuned bar, or beats the default by >= 2x on the problems where the default
passes. Problems: hard suite d=100 (ar1, mixture, rosenbrock_chain, eggbox_pairs; d=50 versions for
quick iterations) plus tests/cases (gauss5/20/50, rosenbrock, mixtures, shell, eggbox).

## 2. Validity rules

The constrained kernel for generation t may depend on anything from generations < t (and on the
survivor set only through fixed, state-independent random choices). Then generation t uses one fixed
symmetric kernel, so the stationary law is still uniform on {L > L*}. Hence:
* per-generation adaptation of gamma/cr arm probabilities, jitter scale and number of steps m_t
  from statistics measured in generation t-1: allowed;
* per-walker mixtures over arms drawn independently of the walker's state: allowed;
* per-walker early stopping once "it has moved enough": NOT allowed (stopping time depends on the
  path, biases toward regions where walkers move freely) and it saves no depth on a GPU anyway
  (lanes are synchronous, depth = slowest lane; masked lanes only save nothing). Rejected.

## 3. Diagnosis of the current kernel

* nsteps = 2d+8 fixed: wasteful at early generations (acceptance ~ 1, one or two steps already
  decorrelate) and possibly too small in the late, thin-region generations. Depth and evals both
  scale with it, so this is the largest lever.
* gamma multiplier 2^U(-3,1) is a hedge: a large fraction of proposals is at a poor scale
  (expected squared jump distance per evaluation is a smooth, unimodal function of log gamma).
* gamma0 = 2.38/sqrt(2 cr d) uses the expected mask size; with cr=0.9 on a strongly correlated
  posterior (AR(1), condition ~1e3) moving 90% of coordinates by a population difference while the
  other 10% stay put breaks the correlation structure; cr=1 (full-vector differences, which carry
  the population covariance) is right for Gaussian-like correlated posteriors and small cr is right
  for curved or nearly separable ones. cr should be learned.
* jump_prob = 0.1 wastes 10% of evaluations in high d (a gamma=1 step from a point in a d=100
  cloud is almost never accepted).
* sigma = 1e-4 is absolute: it should scale with the population size.

## 4. Strategies, ranked by expected gain per cost

### S1 (rank 1): generation-level adaptive nsteps from measured decorrelation
Needs: per-generation reference scale and walker displacement.
* Reference scale (start of generation t, from the current pools, no dependence on the walkers'
  future): take the first P = min(256, H) walker starts x0 (rows of clone[start]); ref2 = median over
  these of min_a ||x0 - donor_a||^2 (nearest donor; matmul form ||x||^2 + ||y||^2 - 2 x.y, cost
  P x H x d). This is the within-mode spread (nearest neighbour), so it is robust to multimodality
  where the total population variance is not. (Fallback ref2 = 2 tr Sigma_survivors is wrong for
  mixtures: walkers never traverse it.)
* Displacement: after the generation's m_t steps, R_t = mean_w ||x_w(m_t) - x_w(0)||^2 / ref2
  (one number, all K walkers, no per-step bookkeeping).
* Target: R* (default 1.0; sweep {0.5, 1, 2}). Independent draws from a Gaussian-like population
  give R ~ 1.2-1.5 because nn distances are ~0.75 of mean pair distances at d=100, so R* = 1 is
  ~ "75% decorrelated".
* Update for generation t+1: log m_{t+1} = log m_t + eta * clip(log(R*/R_t), -0.4, 0.4), eta = 0.7,
  then m_{t+1} = clip(round_up_to_chunk(exp(...)), m_min, m_max), m_min = chunk (8), m_max = 8 d
  (configurable). Initial m_0 = d (or 2d).
* Implementation: the steps of a generation are a lax.while_loop over chunks with dynamic count
  ceil(m_t / chunk) (chunk fixed, e.g. 8), reusing the existing chunked random draws. Whole-generation
  vectorised; no lane masks. Return m_t, R_t, acceptance per generation in `diag`.
* Also return the fraction of generations at m_max: if large, the sampler is under-mixed and must
  say so (warn).
Expected gain: 2-4x fewer evaluations on easy/early stages; and a real protection on hard problems
(m grows where needed) instead of a global constant.

### S2 (rank 2): joint (gamma multiplier, cr) bandit rewarding expected squared jump per evaluation
* Per-proposal gamma = mult * 2.38 / sqrt(2 * max(1, |mask|)) using the ACTUAL mask size |mask|
  (row sum of the crossover mask, including the forced coordinate), not cr*d.
* Arms: log2 mult in {-4,-3,-2,-1,0,1} x cr in {0.15, 0.4, 0.7, 1.0}: A = 24 arms. Each proposal
  draws an arm i.i.d. from p^{(t)} (categorical, shape (chunk, K)), independent of the state.
* Reward measured in generation t: for arm a, r_a = (sum over its proposals of ok * ||prop - x||^2)
  / (ref2 * n_a), ok = accepted; accumulated inside `step` with a one-hot (K, A) product
  (acc_disp += onehot^T (ok * dist2), acc_n += onehot.sum(0)); carry two (A,) arrays.
* Update after generation t: for arms with n_a >= 20, rew_a <- (1-lambda) rew_a + lambda r_a
  (lambda = 0.3; first observation initialises); p_a = (1-eps) * rew_a^kappa / sum rew^kappa + eps/A
  with kappa = 2, eps = 0.1. Uniform p in generation 0.
* jump_prob fixed at 0.02 (separate absolute gamma = 1 proposal, not an arm; sweep {0, 0.02, 0.1}
  on the mixtures and egg-box, where cross-mode hops matter).
* jitter sigma_t = 1e-3 * sqrt(ref2 / d) instead of the absolute 1e-4.
Ablations: S2a gamma-only (cr fixed 0.9), S2b cr-only, S2c Robbins-Monro (below).
Expected gain: 1.5-3x higher accepted-displacement per evaluation at d=100, hence smaller m needed
(S1 converts that into fewer steps automatically).

### S2c (ablation): acceptance-targeted global gamma (Robbins-Monro)
Window centre c_t on log2 gamma: log2 g = c_t + U(-w, w), w = 1.5, c_{t+1} = c_t + 0.5 (acc_t - a*),
a* = 0.25 (0.15 for d >= 50); cr fixed. This is the cheap alternative to the bandit; keep only if the
bandit does not beat it.

### S3 (rank 3, cheap): warm start and staged m
Skip the ref2/R measurement at generation 0 (start at high acceptance, m_0 = d/2), and freeze
adaptation (m and arm probs) for the flush generations; only matters for time-to-first-result.

### S4 (rank 4): preconditioned arm
Extra arm: x' = x + g * chol(Sigma_survivors) z, z ~ N(0, I). Symmetric. For Gaussian-like
populations a full-vector DE step (cr = 1) already has covariance 2 Sigma, so the gain is expected to
be small; only useful if the bandit puts most of its mass on cr = 1 for non-Gaussian problems.
Try last, only if a gap remains on Rosenbrock/mixtures.

### Rejected / deferred
* per-walker early stopping (section 2);
* adaptive batch size K: array shapes must be static under jit; on GPU larger K is simply better
  (fixed K = N/2 recommended); acceptance collapsing near the peak is handled by m (S1);
* DREAM outlier handling: donors are drawn from the frozen survivor set, so outlier chains cannot
  drift; not needed;
* bandit on jump_prob: cross-mode acceptance is too rare to estimate; use the sweep.

## 5. Experiment plan (rounds)

R0 baselines (implementer): fixed nsteps in {d, 2d, 4d, 8d} at nlive 1000 (2000 at d=100),
nbatch = nlive/2, on each problem; find per problem the smallest passing evals (the bar) and whether
the default passes. R1: S1 alone (gamma range and cr as default). R2: S2 alone. R3: S1 + S2. R4:
ablations (S2a/b/c, jump sweep, R* sweep, eta/lambda/kappa). R5: robustness (d in {20, 50, 100, 200},
bimodal/64-mode, nlive halved and doubled). R6: final defaults, repeated seeds (>= 8), report table.

Failure-mode watch list at each round: (a) evidence bias with a too-small error bar; (b) mode weights
drifting (compare with the multinomial floor); (c) m running at m_max; (d) rewards collapsing onto one
arm too early (probability entropy, eps floor); (e) ref2 misestimated for mixtures (compare with
half the median inter-mode distance / in-mode std).

## 6. Running log

(append below: round, change, numbers, verdict)

### Round 0 (from the parent's hard-suite run, default settings, d=100, nlive=2000, nbatch=1000, nsteps=2d=200, 3 seeds; not yet from the implementer)
| problem | evals | z (logZ) | posterior | verdict |
|---|---|---|---|---|
| gaussian_ar1 | 9.5e7 | +17.5..+19.9 (logZ ~ +9 nats too HIGH, err 0.5) | KL 0.34 vs iid floor 0.14-0.19; std ratio 0.97; mean err < 0.1 sd | FAIL, biased, error bar far too small |
| rosenbrock_chain | 8.8e7 | -28..-31 (logZ ~ 57 nats too LOW) | max site-mean error 24 sd, std ratio 0.1-1.9 | FAIL badly |
| mixture (64 modes, d=100) | 4.5e7 | +10..+13 | mode-weight TV 0.96 (floor 0.02); 12-28 of 64 modes found; 12-18 big modes missed | FAIL |
| eggbox_pairs | - | - | hard_bench.py crashed (`lq -= ...` on a read-only jax array in score_egg; fix: np.array(...) copy) | not run |

Readings:
1. The default (nsteps=2d) is far under-mixed at d=100: the error bar is 0.5 while the error is ~9-57 nats. This is exactly the failure mode the objective must catch. It reverses the earlier assumption that nsteps is mostly wasted: at d=100 it must go UP by a large factor, and only a measured-decorrelation rule (S1) can tell how much. The plateau value of nsteps is what R0 must find (extend the fixed grid to 16d and 32d at d=50 if 8d still fails).
2. AR(1) with rho=0.95: positive logZ bias means new points are too concentrated toward high L (clumping), the classic under-mixing sign. With cr=0.9 a step changes 90% of the coordinates by a population difference but not the other 10%, which is wrong for a strongly correlated Gaussian; expect cr=1 (S2) to matter here.
3. Mixture: mode weights are lost by GENETIC DRIFT, not by step size. Refilling half of the live set by cloning survivors resamples mode membership every generation (Wright-Fisher), and with random centres in d=100 no DE difference vector ever crosses between modes (gamma=1 hops are accepted with probability ~0). Modes holding ~1% of the mass (about 20 live points) go extinct within tens of generations. No gamma/cr/nsteps adaptation can fix this; it needs cross-mode moves (impossible here by construction), a larger nlive, or a smaller K (drift per generation scales with K/N; fixation time with N). Report it as a limitation and test the K/N and nlive dependence separately (R5). For fairness the same test should be run for the Handley blackjax baseline, which clones survivors identically.

### Added spec: in-run under-mixing diagnostic (cheap, jittable, no host sync) and cr near 1
D1 insertion-rank statistic (main). After the m_t steps of generation t, take the K endpoint
log-likelihoods ll_w and the sorted survivor log-likelihoods lsurv (S values, already sorted):
rank_w = searchsorted(lsurv, ll_w) / S in [0,1]. If the constrained-prior draws are correct, the
ranks are uniform on [0,1] (the walker is a fresh draw from the same law as the survivors above L*).
Under-mixed walkers stay near their clone and inherit a high-L neighbourhood, so the ranks pile up in
the wrong place (with clumping toward high L the mean rank is > 1/2, matching the observed positive
logZ bias). Carry a (16,) histogram of ranks (one-hot sum, K x 16) and per-generation mean rank.
Flag = KS distance of the pooled histogram from uniform against a threshold that accounts for
correlated children: effective sample size n_eff = min(K, S) / fam, fam = mean family size
= K / (number of distinct clone parents); use D > 1.36 / sqrt(n_eff_total) x 1.5. Ranks are exchangeable
but not independent, so use the flag as a warning, not a p-value. Return `diag.rank_hist`, `diag.ks`, `diag.under_mixed` (bool).
D2 stuck fraction: fraction of the K walkers with zero accepted moves in the generation (endpoint ==
start), needs a (K,) bool carry; flag if > 0.25 at m_max.
D3 displacement R_t (already in S1): flag if R_t < 0.5 R* while m_t = m_max.
Use D1 (validated against the exact-truth runs: it must fire on the failing default d=100 runs and stay
quiet on the passing ones); D2/D3 as cheap secondary flags. Report their true/false positive rates.

### cr near 1 and covariance-aware moves (coordinator hint, accepted)
Add cr = 1.0 as an explicit arm and as a single-flag baseline (R2b: cr = 1, bandit on gamma only);
for AR(1) (cond ~ 1e3) this is the first thing to test. If cr = 1 with the bandit still under-mixes,
S4 becomes rank 2: arm x' = x + g * L z with L = chol(Sigma_hat) from the survivors' covariance
(recomputed each generation, O(S d^2 + d^3), fine at d=100, prohibitive at d ~ 1e3; use the top-k
eigenpairs plus isotropic remainder there), z ~ N(0,I); symmetric because Sigma_hat is fixed inside
the generation.

### Round 0b (implementer, d=50, nlive 1000, nbatch 500, fixed nsteps, 4 seeds; machine loaded, timings inflated)
| problem | nsteps | logZ bias (nats) | z | std over seeds / reported err | evals |
|---|---|---|---|---|---|
| AR(1) d=50 | 50 (=d) | +8.67 | +18.9 | 1.9 | 5.9e6 |
| | 100 | +3.11 | 6.5 | 1.25 | 1.2e7 |
| | 200 | +0.68 | 1.4 | 1.66 | 2.5e7 |
| mixture d=50, m=32 | 50 | +7.05 | 22 | | |
| | 100 | +2.63 | 8.4 | | |
| | 200 | +0.35 | 1.0 | 2.7 | 1.3e7 |
Bias decays roughly like 1/nsteps (8.7 / 3.1 / 0.7 at m = d, 2d, 4d). The reported error bar is too small even where the mean z is fine (std/err 1.7-2.7).

**D1 (insertion ranks), D2 (stuck fraction) and D3 (Euclidean displacement R) are blind to this bias** (failing AR1 m=50 run: KS 0.0037 < thr 0.0084, stuck 1e-4, R_med 0.92). My spec was wrong on this point. Why: survivors are already slightly non-uniform, any valid kernel preserves uniformity only if it starts from uniform, and slow mixing just passes the same error from generation to generation, so new points and survivors are wrong in the SAME way and ranks stay uniform; R is dominated by the stiff directions, which decorrelate first. What is wrong is the memory of the clone position along slow variables.

### Revised controller (S1'): decorrelation measured on the observables that matter
The evidence depends on the law of L, and the posterior on the soft directions, so measure decorrelation on those:
* observables: (i) y_L = rank of L among the survivors above L*; (ii) y_k = projection on the top-k survivor principal directions (k = min(8, d), PCA of the survivors once per generation, O(S d^2)).
* rho_obs(t) = corr(y(x_0), y(x_t)) over the K walkers at checkpoints t in {m/4, m/2, m} (three checkpoints inside the chunk loop, each O(K log S) or O(K d k)).
* tau_obs from the log-linear fit rho(t) ~ exp(-t/tau) (use the checkpoints with rho > 0.02, else tau = m/4 lower bound); tau = max over observables.
* controller: m_{t+1} = clip(c * tau_hat, chunk, m_max), smoothed on log m (eta 0.5), c calibrated from the bias table (target: bias < 0.5 reported err; expect c ~ 3-5, i.e. rho(m) <= 0.05).
* validity: only measured from generation t to set generation t+1; unchanged.
Calibration experiment: bias and std/err vs measured rho and tau at fixed m in {d, 2d, 4d, 8d, 16d} on AR(1), mixture, Rosenbrock (d=50). If rho(m) does not predict bias across problems, fall back on a bias-driven rule (see below).
Fallback / complement (evidence-based, not kernel-based): run two half-generations with different m (m and 2m) on disjoint halves of the walkers and compare the mean L of the endpoints; if the difference exceeds its standard error the shorter chain is still biased, so increase m (a Richardson-type check; valid as an in-run warning, and as a steering signal it only changes later generations).
Error bar: independent of adaptation, note that the sampled-shrinkage error bar ignores the correlation between children; a cheap correction is to inflate by the measured std/err from repeated runs (run.batched with 4 independent runs gives the true spread at 4x cost); report the spread from run.batched instead of the single-run bar when the diagnostic warns.

### Round 1 (implementer, AR(1) d=50, nlive 1000, K=500, 2-4 seeds, bias in nats)
| config | bias | mean z | seed std / err | evals |
|---|---|---|---|---|
| fixed m=d | +8.67 | 18.9 | 1.9 | 5.9e6 |
| fixed 2d | +3.11 | 6.5 | 1.25 | 1.2e7 |
| fixed 4d | +0.68 | 1.4 | 1.66 | 2.5e7 |
| fixed 8d | -0.12 | -0.3 | 0.63 | 5.0e7 (KL 0.064-0.068 vs floor 0.07) |
| fixed 16d | z -0.6 (1 seed) | | | 9.9e7 |
| bandit (S2, 24 arms) m=2d | +0.39 | 0.8 | 0.43 | 1.2e7 |
| bandit m=4d | -0.34 | -0.7 | 1.31 | 2.5e7 |
| bandit, cr=1 only, m=2d | +1.98 | 4.1 | 0.99 | 1.2e7 |
* The full gamma x cr bandit at m=2d matches fixed-8d quality at ~1/4 of the evaluations (small sample). cr=1 alone is NOT the fix: small-cr arms matter on AR(1). Effective number of arms ~4-5 (entropy 1.45 of ln 24 = 3.18).
* Rank correlation rho(start,end) ~0.005-0.009 at every m: useless, the bias is a slow accumulation of a tiny per-generation shift. S1' as specified (rho-based tau) is dropped. R_med (nn-distance units) is a proxy for m, not for bias: 0.93/1.5/2.5/3.9 at m=50/100/200/400, so a passing target is R* ~ 4 on AR(1). Mean-rank drift between block m/2 and m (D5) is positive (1-5 sigma) on failing runs and ~0 on passing ones, ~50% detection at a 2-sigma threshold: usable as a warning, not an alarm.
Verdict: the bandit is the main lever so far. Steering m on R with R* ~ 3-6 is the remaining candidate.

### User proposal U1: shrink the step as the live points cluster (acceptance-targeted gamma), raise nsteps to compensate
Analysis before measurement:
* Scale tracking is already there: the proposal is gamma * (x_a - x_b) with donors from the survivors, so the step shrinks automatically with the cloud (that is why no step size had to be tuned). What U1 adds is the ACCEPTANCE-based correction of gamma within a shrinking, increasingly non-Gaussian region (thin curved contours, late generations), where the acceptance at the nominal gamma drops.
* For a Gaussian-like region random-walk theory gives the best acceptance ~0.23 (small d ~0.4) for the step that maximises squared displacement per evaluation; the gamma bandit optimises exactly that reward directly and also learns cr, so I expect Robbins-Monro on gamma (S2c) to match the gamma-only bandit and lose to the gamma x cr bandit wherever cr matters (AR(1): cr=1-only left a 2-nat bias).
* What breaks: msd per step ~ gamma^2 * acc, so below the optimum gamma every halving of gamma costs ~4x more steps for the same displacement (a higher acceptance does not pay for it). Raising nsteps to compensate is therefore not free: U1 helps only when the nominal gamma sits ABOVE the optimum (acceptance below target), which is when it should shrink; it must never shrink below the acceptance-optimal value, so use a target acceptance (0.15-0.3), not "raise acceptance".
* Validity: gamma centre updated between generations only (Robbins-Monro on log gamma from generation t-1 acceptance); inside a generation the mixture over gamma is state-independent.
Spec to test (variant V-RM): log2 g = c_t + U(-w, w) with w = 1.0 around the theory value log2(2.38/sqrt(2 |mask|)), c_{t+1} = c_t + 0.5 * (acc_t - a*), clip c in [-6, 1]; targets a* in {0.15, 0.25, 0.4}; cr fixed at 0.5 and at 0.9; jump 0.02; m from the R controller (R* ~ 4) so that "more steps" comes out of the measured displacement. Also V-RM+cr: same gamma control plus the cr-only bandit (4 arms). Compare per evaluation against the gamma x cr bandit and the fixed 4-arm mixture.

## Prior art (what our variants reproduce, what is new)
Verified by web search (only at the level stated); everything else is from memory and marked (?).
* **Displacement rule R\* (our S1)** ~ UltraNest step samplers. Verified: the UltraNest docs list `check_nsteps='move-distance'` (recommended), which checks that the distance between the start point and the final position exceeds the mean distance between points, and `adaptive_nsteps` accepting the same options, so `nsteps` is adapted from it. Our R = mean squared displacement / median nearest-donor squared distance with target R\* is the same idea (differences: we use nearest-neighbour rather than mean pair distance, a whole-generation mean rather than a per-walker check, and a smoothed log-m controller; UltraNest's other options such as `proposal-total-distances` were not confirmed by my search (?)). The insertion-rank test (Buchner 2016 shuffling test; Fowlie et al. 2020 order statistics (?)) is a known NS diagnostic; our data show it, like the displacement rule, is blind to the slow bias here (see Round 0b): a known limit, not a new finding.
* **CR bandit (our S2)** ~ DREAM / DREAM(ZS) (Vrugt). Verified: (MT-)DREAM(ZS) estimates the probabilities of several CR values during burn-in by maximising the squared jump distance between subsequent samples. Our arm-probability update with reward = accepted squared displacement per proposal is the same principle; new here: (i) the same reward jointly over gamma-scale arms and cr arms (24 arms) instead of CR only, (ii) reward per proposal in an NS constrained walk rather than an MCMC chain, (iii) gamma set from the actual crossover mask size (DREAM uses d', the number of crossed dimensions: same idea (?)). From memory (?): DREAM sets gamma = 2.38/sqrt(2 d') and uses gamma = 1 jumps about every fifth generation; our jump_prob is a random version and our data suggest ~0.02 is enough at moderate d.
* **Robbins-Monro on gamma with target acceptance (our U1 / S2c)** ~ adaptive Metropolis / dynesty rwalk-rslice scale tuning from the acceptance fraction (target ~0.5 in dynesty, from memory (?)); not novel. The new element is only its use with population difference vectors inside NS.
* **Fixed num_repeats ~ 5 d** (PolyChord, and 5 d in the Handley NSS blackjax paper (?)) is the fixed-nsteps baseline; our bias table (Round 0b, 1) is the empirical version of "how many steps are enough" for this kernel (bias ~ 1/nsteps; 4d-8d at d=50).
* **SMC literature** on adapting the number of MCMC moves from acceptance or expected squared jump distance (e.g. Buchholz et al. (?)) is the same reward as our bandit; not checked.
* **Not seen elsewhere (as far as I know; unverified):** differential evolution with a frozen survivor complement and a half-split clone/donor pool inside batch-deletion nested sampling; the joint gamma x cr bandit rewarded by expected squared jump per evaluation; the bias-versus-nsteps calibration used here.
Sources: UltraNest step sampler docs https://johannesbuchner.github.io/UltraNest/_modules/ultranest/stepsampler.html and repository https://github.com/JohannesBuchner/UltraNest/blob/master/ultranest/stepsampler.py; MT-DREAM(ZS) https://agupubs.onlinelibrary.wiley.com/doi/full/10.1029/2011WR010608 ; Nested Sampling Methods review https://arxiv.org/pdf/2101.09675 (listed in the search, content not read).

## Multimodal safety (audit of every adaptive quantity)

Setting: modes of unequal width (sigma ratio up to ~10) and unequal weight (up to ~100x). Every statistic below is computed over all K walkers or over the whole survivor pool, so it is a weight-average over modes and is dominated by the wide or the numerous mode, while the quantity that must be controlled is the WORST-mixing class.

| # | quantity (where) | how it fails with several modes | robust / local replacement |
|---|---|---|---|
| G1 | ref2 = median nearest-donor sq. distance over walker starts (S1) | median = scale of the most populated mode class; for a minority class the reference is wrong in either direction | per-walker local scale ref2_w = nearest-donor sq. distance of THAT walker's start (full K x H matmul at small N; random walker subset at large N, donors always the full pool); never pool across walkers |
| G2 | R = mean displacement / ref2 (S1 step controller) | mean of dx^2 is dominated by wide-mode walkers (large absolute dx^2) and hides narrow-mode walkers that are still stuck | r_w = ||x_w(m) - x_w(0)||^2 / ref2_w per walker, steer on a LOW QUANTILE (10-20%) of r_w so the slowest class sets m; log per-bucket quantiles in `diag` |
| G3 | mean acceptance (RM / U1, D-flags, diag) | narrow modes with acceptance ~0.02 average out against wide modes at 0.5 | per-walker acceptance (accepted / m), report and target the 10-25% quantile, or the per-context mean |
| G4 | bandit reward = accepted dx^2 / ref2, pooled (S2) | rewards come from wide-mode walkers, so arm probabilities are optimal for the wide mode only; narrow modes need other arms | contexts: arm probabilities p[context, arm] with context = bucket of the walker's cell (cell scale terciles), reward = accepted dx^2 / ref2_w (dimensionless, local), robust aggregate = per-arm median-of-ratios or clipped mean |
| G5 | donor differences x_a - x_b from the GLOBAL survivor pool | with M modes a random pair is cross-mode with probability 1 - sum w_j^2 (almost 1 for many modes): the difference vector has the inter-mode length, the step is huge and rejected; wasted evaluations, and the bandit is pushed to the smallest gamma arms, whose effective step gamma x (inter-mode distance) is unrelated to any mode width (can be out of the 2^-3..2^1 range altogether). Effective scale is set by inter-mode distances (the user's point) | cell-restricted donors (label-preserving, below) |
| G6 | jitter sigma = 1e-3 sqrt(ref2/d) | one global sigma | per-cell sigma_c from the cell's own ref2 |
| G7 | D5 rank drift warning | ranks over the pooled survivors mix modes of different height, and mode-weight drift (genetic drift from cloning) itself shifts the mean rank, so the alarm fires spuriously or is masked | ranks and KS within each cell (rank among the survivors of the same cell), report per cell |
| G8 | single m for all walkers | one number must serve every class | keep one m (GPU lockstep; depth is the max anyway) but set it from the low quantile of G2 |
| G9 | jump_prob gamma = 1 hops with global donors | fine as a state-independent extra kernel, but with random centres in d >= ~20 it is never accepted | keep as a small mixture component (0.02), valid as a separate symmetric kernel, do not count on it for mode weights |
Exact mode weights are not restored by any of this: cloning gives multinomial drift of mode occupancy (Round 0 note 3), which needs larger nlive / smaller K/N or true cross-mode moves.

### Which local scales keep the kernel valid (detailed balance)
Target of a generation: uniform on {L > L*}. A proposal is valid without a Metropolis ratio only if q(x'|x) = q(x|x') (with the accept test 1[in cube and L(x')>L*]).
1. Scale or donor choice that does NOT depend on x (only on the donor pair, e.g. gamma_pair = h(|x_a - x_b|), or a per-generation constant): q(x'|x) = p(x' - x) with p symmetric (swap a, b): VALID. This includes anything computed from the survivors before the generation starts, and bandit arms drawn independently of the state.
2. Scale or donor pool that depends on the CURRENT position x (nearest-neighbour donors of x, local cov at x, arm chosen by x): q(x'|x) and q(x|x') then use different scales/pools: NOT symmetric, biased unless a Metropolis-Hastings ratio q(x|x')/q(x'|x) is included. With population differences q is a sum over donor pairs (Gaussian mixture through the jitter), costs O(k^2 d) per proposal for k neighbours: exact but expensive; not recommended.
3. Scale from the START point x0 of the chain, held fixed for all m steps: each step is symmetric for that fixed scale, but the map x0 -> x_m is a kernel that depends on x0, so uniform is NOT invariant in general (flux between regions with different scales is unbalanced, e.g. scale 0 in region A and large in B lets B leak into A). The error is confined to walkers that cross between scale regions during a chain. Not exact; approximately safe when the regions are separated (chains do not cross them). Use only as a hedge.
4. EXACT local scales: label-preserving cells. Fix, before the generation, a partition of the cube into cells c(x) computed from the survivors (e.g. nearest of k centroids, a few Lloyd steps warm-started from the previous generation; any deterministic function of the survivors). The scale, the donor pool D_c (survivors of cell c) and the bandit context are functions of the cell label only. Rule: a proposal that changes the label (c(x') != c(x)) is rejected. Then q(x'|x) = q(x|x') on the accepted set (the same cell, the same pool, symmetric increment), so each cell has a reversible kernel with respect to uniform on cell and {L > L*}; K walkers are independent of each other. Consequences: (i) exact; (ii) no cross-cell mixing inside a generation, which is what happens anyway between separated modes; cross-cell mass is carried by cloning (occupancy proportional to survivor counts, so no bias in expectation; drift as before); (iii) if a cell boundary cuts through one mode the mode is split into two non-communicating pieces (still unbiased in expectation, but slower mixing near the cut and more drift), so cells must be coarse relative to modes: use few clusters (k <= 8-16), merge cells with fewer than max(8, 2 sqrt(S)) survivors into the global pool (label 0 with scale from the global pool), and keep the small global jump component for cross-cell hops; (iv) jittable and GPU friendly: sort survivors by label once, offsets/counts per cell, donor a = offset[c] + floor(u * count[c]) (one gather), no data-dependent shapes.
Other consequence: a cell-wise ref2_c, sigma_c, m-quantile and arm-probability table per context all become well defined.

### Test to add (multimodal, wide and narrow)
d = 10 and 20: 6 modes with sigma in {0.01, 0.01, 0.03, 0.03, 0.1, 0.1} per dimension and weights {0.3, 0.05, 0.3, 0.05, 0.25, 0.05} (exact logZ, weights, per-mode mean/var from the mixture); plus one banana-shaped wide mode (Rosenbrock-like) so a Voronoi cell can cut through a curved mode. Report per class (narrow / medium / wide): mean and variance error in units of the class std, mode-weight TV vs the multinomial floor, logZ bias and std/err over 8 seeds, m_t and its low-quantile r_w trajectory, per-class acceptance, arm mass per context, the fraction of proposals that are cross-cell rejections, and the false-alarm rate of the within-cell D5 warning. Compare: global statistics (current) vs quantile-based statistics + contexts vs cell-restricted donors, at equal evaluations.

## Revised (provisional) recommendation, pending the implementer's final table
1. Default for unimodal / mildly structured problems: gamma x cr bandit at m ~ 2-3d, nlive ~ 10d, plus the R* step controller (R* ~ 4) as a floor, jump 0.02. (AR(1) d=50: bandit m=2d matched fixed 8d at ~1/4 of the evaluations; 2-4 seeds only, to be confirmed with 8.)
2. All adaptive statistics become PER-WALKER and LOCAL (G1-G4, G6): r_w and acceptance per walker, steer m and the RM on the 10-25% quantile, bandit rewards normalised by the local ref2_w with arm tables per scale context. This costs one K x H distance matmul per generation and is valid because it only changes later generations (rule 1 above).
3. Local donors (rule 4, cell-restricted with label-preserving rejection) are the only exact way to get mode-wise scales inside a generation; adopt them only if the wide-and-narrow test shows global donors failing (expected when the number of modes is > ~3); do NOT use k-nearest-neighbour donors of the current position (rule 2) or start-point scales (rule 3) as exact methods.
4. Ranks, D5 and any drift statistic are computed within cells; mode-weight drift is reported separately (open issue).
5. Open for d = 100: whether m ~ 4-8d is enough, its cost (~4e8 evaluations), mode-weight drift with many modes, cell construction at large d (k-means quality), GPU timing.

# FINAL SUMMARY (supersedes the "provisional recommendation" above)

Scope: d <= 50, nlive = 10 d, 8 seeds per cell, CPU. d = 100 is deferred to a GPU. Source of all numbers: implementer's runs, `python consolidate.py E_ F_ G_`, JSON in `results/adaptive/`, code in `de_nested_adaptive.py` and `adapt_bench.py`. "pass" = |mean z| <= 1 and >= 85% of seeds with |z| < 2. Evaluations are totals including the initial live set.

## Recommendation
**Default: the 24-arm gamma x cr bandit at a fixed nsteps = 3 * ndim, nlive >= 10 d, nbatch = nlive / 2.** Do not steer nsteps on the displacement R (opt-in only, and then with the local/quantile version).

| AR(1) | config | evals | bias (nats) | verdict | KL / iid floor | seed std / err |
|---|---|---|---|---|---|---|
| d=20, nlive 200 | fixed 4d | 8.3e5 | +0.15 | pass | 0.124 / 0.076 | |
| | fixed 8d | 1.6e6 | +0.25 | pass | | |
| | **bandit 3d** | **6.1e5** | **+0.38** | **pass** | 0.105 / 0.076 | 1.2 |
| | bandit 2d | 4.1e5 | +0.59 | z-pass | 0.17 / 0.076 | |
| d=50, nlive 500 | fixed 4d | 1.23e7 | +1.22 | FAIL (62% \|z\|<2) | | |
| | fixed 8d | 2.47e7 | +0.24 | pass | | |
| | **bandit 3d** | **9.3e6** | **+0.32** | **pass** | 0.166 / 0.136 | 1.3 |
| | bandit 2d | 6.1e6 | +2.09 | FAIL | | |
The bandit at 3d costs 2.7x fewer evaluations than the cheapest fixed setting that passes at d=50 (fixed 8d) and 2.6x fewer than fixed 8d at d=20 (0.73x of fixed 4d, which is the cheapest passing fixed setting there). 2d is not enough at d=50; it is the sharp edge, so 3d is the recommended value, not a margin to trim.

## Why it wins, and what it learned
* Arm mass shifts during the run: early generations favour small cr, late generations cr = 1 with gamma multiplier 2^0 (0.6 of the mass) and 2^-1 (0.2). This is the DREAM-style CR adaptation with a jump-distance reward, extended to gamma.
* A hand-picked fixed 4-arm mixture (top arms from the early tables) FAILS at d=50 (bias +1.25 at 3d) and at d=20 2d (+1.36): the time-varying arm weights are what helps, not a particular fixed set.

## What did not help
* **Steering nsteps on R (S1):** not problem independent. AR(1) d=50 R stays at 1.9-2.7 nn-distance units for the first ~60 generations so m sits at its cap (1600) then drops to 250 (R*=3) or 930 (R*=6): mean m 540 / 1140, evaluations above fixed 8d. With several modes the global-mean version collapses m (multi-scale mixture d=5: 7.8e4 evals, z = -4.35, TV 0.29); the local/quantile version is better (z = -1.5, TV 0.20, 1.8e5) but still not better than the bandit. R3 (R + bandit) is not better than the bandit alone (d=20 bias +1.70 FAIL; d=50 marginal, 2.2e7).
* **Acceptance targeting / shrinking step with the clustering (user idea U1, V-RM):** with R as the m controller it passes only with cr fixed at 0.5 (or a* = 0.4) and costs 3e7-4.8e7 at d=50, worse than the bandit at 9.3e6; at fixed m = 3d it fails (bias +1.32). As predicted, shrinking gamma buys acceptance but the extra steps eat the gain. RM + cr bandit fails at d=20 (+1.88). The gamma trace c_t does shrink as the contour tightens, which is what the bandit also finds by reward.
* **cr = 1 only:** bias +1.98 at d=50 m=2d; small-cr arms matter on AR(1).
* **In-run under-mixing alarms:** the insertion-rank KS test, stuck fraction, displacement flag and rank-correlation all miss the bias; the block rank-drift statistic D5 has detection 3% at a 2-sigma threshold and 0% at 3 (89 failing runs), false positives 3% / 0%. Do NOT advertise an in-run alarm. The honest guard is to compare m and 2m (or two nlive) and look at the change in logZ.

## Open issues
* Error bar: seed std / reported err is 1.2-1.3 at passing m (should be ~1); with fewer steps it reaches 1.5-3.8. Report the spread from `run.batched` (several independent runs) when it matters.
* KL a little above the iid floor even where logZ passes (0.166 vs 0.136 at d=50).
* Not fixed by any variant: Rosenbrock chain d=20 (bias -2.3..-4.1, site errors 3-9 sd; d=50 nlive 4000 still -11.4; d=12 fine), egg-box 10 pairs (KL 40-1400 vs floor 0.44: mode coverage; only R3 with m up to 16d reaches KL 2.0 and passes logZ at 2.9e6 evals), mixtures: mode-weight TV 0.6 vs floor 0.03 for all configs (16 modes, d=20) and 0.14-0.29 vs 0.01 (6 modes, d=5) at nlive 1000: cloning drift.
* Multimodal safety: the local/quantile statistics are implemented as approximations (3 scale buckets, rule 3); the label-preserving cell scheme V-cell (exact, rule 4) and the wide/narrow test with a banana mode were NOT implemented or run (out of CPU/time), so their benefit is untested.
* Not shown: d = 100 (needs GPU): whether 3d suffices (the bias here decays ~1/nsteps and the fixed-8d bar was needed at d=50 for the fixed kernel), the cost, mode-weight drift with many modes.
* Sample sizes are 8 seeds; differences of ~0.3-0.5 nats at pass/fail boundaries (e.g. bandit 2d at d=20, +0.59 z-pass) are within noise.
