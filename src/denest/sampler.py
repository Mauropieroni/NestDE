"""Differential-evolution nested sampling, pure JAX.

Overview
--------
Nested sampling (NS) keeps N "live" points drawn from the prior (here the unit
hypercube).  Each iteration it deletes the worst points, records their
likelihoods, and replaces them by new prior draws that must beat the worst
deleted likelihood L*.  The likelihoods of the dead points, together with the
number of points alive when each died, give the evidence Z and the posterior
weights.  The hard part is drawing new points from "prior restricted to
L > L*".  Here that is done with differential-evolution (DE) moves: each
replacement is a clone of a surviving point that takes `nsteps` DE steps, and a
step is kept only if it stays in the cube and has L > L*.  All K = `nbatch`
replacements are advanced together, so a step is one (K, d) array operation and
one vmapped likelihood call.  The whole run is a single jitted `lax.while_loop`.

Where the differential evolution ideas are used
-----------------------------------------------
All of them live in `step` / `draw_chunk` inside `body` (in `make_sampler`).
* Donor difference vector gamma * (x_a - x_b): `dd = donor[ab]` and
  `g * (dd[0] - dd[1])` in `step`.  The indices `ab` are drawn in `draw_chunk`
  with b != a enforced: b = (a + 1 + r) % H with r in [0, H-1).
* Population = frozen survivors: `donor` (and `clone`) are taken from the L-sorted
  survivors once per iteration in `body` and never change while the K walkers
  move.  Walkers therefore never donate to each other or to themselves, so the
  proposal is a fixed symmetric kernel (reversible) rather than an interacting
  ensemble.
* Scale gamma0 = 2.38 / sqrt(2 d_eff), d_eff = max(1, cr * d): `gamma0` in
  `make_sampler` (the DE-MC optimal jump for a Gaussian target).  It is
  multiplied per proposal by 2**U(lo, hi) (`log2_gamma_range`): the log-uniform
  draw for `g` in `draw_chunk`.  A random mixture of symmetric kernels is still
  symmetric, and it removes any step-size tuning as the live cloud shrinks.
* Binomial crossover: `mask` in `draw_chunk`; each coordinate moves with
  probability `cr`, and dimension `force` (random per walker) always moves so a
  proposal is never the identity.
* Mode jumps: with probability `jump_prob`, `g` is set to exactly 1, so the walker
  lands on x + (x_a - x_b), which can hop between separated modes.
* Jitter: `eps = sigma * N(0, 1)`, added inside the crossover mask, keeps the
  chain from collapsing when donors coincide and makes the kernel ergodic.
* Half-split: `pool` interleaves the survivors as (H, 2); parity `p` (random per
  iteration) picks one column as `clone` (starting points) and the other as
  `donor`.  A walker's start and its donors are then disjoint sets, which is the
  ensemble-sampler condition for exact detailed balance.
* Selection replaced by the NS constraint: classic DE accepts a trial only if it
  is better than its parent (lower cost).  Here the accept test is
  `ok = inside & (lp > lstar)`: accept if the trial is in the cube and its
  likelihood exceeds the threshold L* = `lstar`.  The prior is uniform and the DE
  proposal is symmetric, so no Metropolis ratio is needed: "L > L*" is the whole
  target (uniform on {L > L*}).  So DE supplies the move that follows the shape
  of the constrained region, and NS supplies the rising threshold that
  replaces DE's greedy "better than parent" selection.

Where the nested-sampling ingredients are
-----------------------------------------
* Batch deletion: `body` sorts by logl, the K lowest are dead, L* is the largest
  of them (`lstar`), and the replacements overwrite them.
* Shrinkage n_j = N - j + 1: `ranks`; the j-th removal of a batch (ascending L)
  has N - j + 1 points alive, and X shrinks by exp(-1/n_j) on average
  (`_dlogx_and_logw`).
* Final flush: at the end of `core` the remaining live set is removed as one
  batch of N deletions (`n_live`), so its mass is counted.
* Evidence: online in `body` (`logz`, `logx`), stop when the live points can no
  longer change logZ by more than `dlogz` (`cond`); `evidence` recomputes it with
  sampled shrinkage to get an error bar.
* Posterior weights: `posterior` (weights from `_dlogx_and_logw`, then systematic
  resampling).
* Merge: `merge` combines independent runs exactly.

GPU / scaling notes
-------------------
* Sequential depth is (iterations x nsteps) with iterations ~ (N / K) * H, H the
  information in nats.  Nothing else scales with N or K in depth: every step moves
  all K walkers at once and evaluates K likelihoods in one vmap.  To cut depth,
  raise `nbatch` (up to ~ nlive / 2; the recommended regime) and lower `nsteps`.
* The live set is one dense (N, d) array.  Each iteration does one argsort and
  one row gather to put it in ascending-L order; then "dead" = the first K rows
  and "survivors" = the rest are static slices, and the new points are put back
  with a concatenate.  No nonzero, no scatter.
* Randoms are drawn a chunk of steps at a time (O(chunk K d) memory, capped).
  The dead-point buffer holds `max_dead` points (default 200 N), not
  `max_iter * K`.
* `run.batched(keys)` runs many independent runs under one vmap.  Multi-device:
  shard the walker axis of `x`/`ll` in `step` (e.g. `jax.lax.with_sharding_constraint(
  x, NamedSharding(mesh, P('w', None)))`) with the survivor pool replicated;
  untested here (CPU only).
"""

import warnings
from typing import Callable, NamedTuple, Optional

import jax
import jax.numpy as jnp
from jax import lax, random
from jax.scipy.special import logsumexp

from .progress import Progress


class Result(NamedTuple):
    """Dead points followed by the flushed live set, all in ascending logl."""

    u: jax.Array  # (M, d) dead + final live points, unit cube, ascending logl
    logl: jax.Array  # (M,)
    n: jax.Array  # (M,) points alive when each point died
    logz: jax.Array  # online (mean-shrinkage) evidence; nan after `merge`
    niter: jax.Array  # NS iterations (batches)
    nacc: jax.Array  # accepted DE moves
    neval: jax.Array  # likelihood evaluations (excluding the initial live set)


class _State(NamedTuple):
    """Loop carry of the while_loop; every field has a fixed shape."""

    key: jax.Array
    u: jax.Array  # (N, d) live points
    logl: jax.Array  # (N,) their log-likelihoods
    logx: jax.Array  # running mean log prior volume
    logz: jax.Array  # running log evidence of the dead points
    it: jax.Array  # iterations done
    nacc: jax.Array  # accepted DE moves so far
    dead_u: jax.Array  # (buf, d) preallocated dead-point storage,
    dead_logl: jax.Array  # filled K rows per iteration from row it * K
    dead_n: jax.Array


def _dlogx_and_logw(logl, n):
    """Log-volume steps and log-weights for points dying in ascending-L order.

    Args: logl (M,) log-likelihoods; n (M,) points alive at each death.
    Returns: (dlogx, logw), both (M,); logw is the log of L_j * (X_{j-1} - X_j)
    with X_0 = 1 at the first element.
    Caveat: uses the mean shrinkage E[log t] = -1/n, so for a batch inside the
    loop the caller must add the running `logx` to logw.
    """
    dlogx = -1.0 / n  # E[log t] for t ~ Beta(n, 1), the per-death volume shrinkage
    logx_prev = jnp.cumsum(dlogx) - dlogx  # exclusive cumsum: volume before death j
    return dlogx, logl + logx_prev + jnp.log(-jnp.expm1(dlogx))


def make_sampler(
    loglike: Callable,
    ndim: int,
    prior_transform: Optional[Callable] = None,
    nlive: int = 500,
    nbatch: Optional[int] = None,
    nsteps: Optional[int] = None,
    cr: float = 0.9,
    sigma: float = 1e-4,
    log2_gamma_range: tuple = (-3.0, 1.0),
    jump_prob: float = 0.1,
    dlogz: float = 0.1,
    max_iter: Optional[int] = None,
    max_dead: Optional[int] = None,
    unroll: int = 1,
    chunk: Optional[int] = None,
    progress: bool = False,
):
    """Build the sampler `run(key) -> Result` (also `run.batched(keys)`).

    Args: `loglike` maps one point (ndim,) to a scalar and is vmapped over
    walkers; `prior_transform` maps the unit cube to parameter space (identity if
    None); `nlive` live points; `nbatch` points replaced per iteration (default
    nlive // 4); `nsteps` DE moves per replacement (default 2*ndim + 8); `cr`
    crossover probability; `sigma` jitter; `log2_gamma_range` range of log2 of the
    gamma multiplier; `jump_prob` probability of a gamma = 1 move; `dlogz`
    stopping tolerance on logZ; `max_dead` dead-buffer size (default 200*nlive);
    `max_iter` (default: what fits in the buffer); `unroll` scan unroll; `chunk`
    steps of randoms drawn at once (default: largest divisor of `nsteps` with
    chunk * nbatch * ndim <= 4M).  `progress=True` shows a live status
    (tqdm if installed) while the loop runs; see `denest.progress`.
    Returns: `run`, a function key -> `Result` (not jittable itself: it slices on
    the host).  Caveat: `nbatch` and `nsteps` set the speed/accuracy trade-off and
    the sequential depth (iterations x nsteps), so use large `nbatch` on GPU.
    """
    N, K, d = nlive, nbatch or nlive // 4, ndim
    m = nsteps or 2 * d + 8
    S = N - K  # survivors per iteration
    cap = max(1, 4_000_000 // (K * d))  # bound the random-number block size
    chunk = chunk or max(c for c in range(1, min(m, cap) + 1) if m % c == 0)
    # H = size of each half of the survivors:
    # walkers clone from one half of the survivors, donors from the other
    H = S // 2
    if H < 2:
        raise ValueError(f"need nlive - nbatch >= 4 survivors, got {S}")
    lo, hi = log2_gamma_range
    # DE-MC jump 2.38 / sqrt(2 d_eff); with crossover only ~cr*d coordinates move
    gamma0 = 2.38 / jnp.sqrt(2.0 * jnp.maximum(1.0, cr * d))
    if prior_transform is None:
        loglike_u = loglike
    else:

        def loglike_u(u):
            return loglike(prior_transform(u))

    vloglike = jax.vmap(loglike_u)  # one call evaluates a whole generation
    ranks = N - jnp.arange(K)  # n_j for the j-th removal in a batch
    max_dead = max_dead or 200 * N
    max_iter = max_iter or max(1, (max_dead - N) // K)
    buf = max_iter * K + N  # room for all dead points plus the final flush
    dims = jnp.arange(d)
    bar = []  # the run's Progress object (set by `run`; empty = no display)

    def _report(it, logz, logx, gap):
        # host callback: silent for `batched` (no bar registered)
        if bar:
            bar[0].update(it, logz, logx, gap)

    def cond(s):
        # stop when the live points' remaining mass (mean L * X) cannot raise logZ
        # by more than dlogz, or when the dead buffer is full
        live = logsumexp(s.logl) - jnp.log(N) + s.logx
        return (s.it < max_iter) & (jnp.logaddexp(s.logz, live) - s.logz > dlogz)

    def body(s):
        # one NS iteration: delete the K worst points, then refill them with DE walkers
        # independent keys: parity, start indices, walker randoms
        key, kp, ks, kw = random.split(s.key, 4)

        # ascending-L order: dead = rows[:K], survivors = rows[K:], all static slices
        order = jnp.argsort(s.logl)
        u, logl = s.u[order], s.logl[order]
        dead_logl = logl[:K]
        lstar = dead_logl[-1]
        # survivors paired as (H, 2) rows; any odd leftover survivor is unused
        pool = u[K : K + 2 * H].reshape(H, 2, d)
        lpool = logl[K : K + 2 * H].reshape(H, 2)
        p = random.randint(kp, (), 0, 2)  # which column clones, which donates
        clone, donor, lclone = pool[:, p], pool[:, 1 - p], lpool[:, p]

        # evidence bookkeeping for this batch: X shrinks along the sorted deaths
        dlogx, logw = _dlogx_and_logw(dead_logl, ranks)
        logz = jnp.logaddexp(s.logz, logsumexp(logw + s.logx))
        logx = s.logx + dlogx.sum()
        z = jnp.zeros_like(s.it)  # index dtype must match it * K under x64
        # append the dead points with their alive-counts (no scatter: contiguous slice)
        dead_u = lax.dynamic_update_slice(s.dead_u, u[:K], (s.it * K, z))
        dead_ll = lax.dynamic_update_slice(s.dead_logl, dead_logl, (s.it * K,))
        dead_n = lax.dynamic_update_slice(s.dead_n, ranks, (s.it * K,))

        # each walker starts from a random point of the clone pool (with repeats)
        start = random.randint(ks, (K,), 0, H)

        def step(carry, xs):
            x, ll, nacc = carry
            ab, mask, g, eps = xs
            dd = donor[ab]  # (2, K, d): donors a and b in one gather
            # DE proposal: crossover-masked difference vector plus jitter
            prop = x + mask * (g[:, None] * (dd[0] - dd[1]) + eps)
            # uniform prior: outside the cube has zero prior mass, so reject
            inside = jnp.all((prop > 0.0) & (prop < 1.0), axis=1)
            # clip so the likelihood never sees out-of-cube points (result is masked)
            lp = vloglike(jnp.clip(prop, 0.0, 1.0))
            # NS constraint replaces DE selection; nan compares False and is rejected
            ok = inside & (lp > lstar)
            return (
                jnp.where(ok[:, None], prop, x),
                jnp.where(ok, lp, ll),
                nacc + ok.sum(dtype=nacc.dtype),
            ), None

        def draw_chunk(carry, k):
            # randoms for `chunk` steps at once: O(chunk K d) memory, far fewer
            # tiny RNG kernels than drawing inside every step
            k0, k1, k2, k3, k4, k5 = random.split(k, 6)

            # The next 2 lines draw indices for the a and b donors
            ab = random.randint(k0, (chunk, 2, K), 0, H)  # donor indices a, b
            ab = ab.at[:, 1].set((ab[:, 0] + 1 + ab[:, 1] % (H - 1)) % H)  # b != a

            # The next line draws a random index, which is used if none of the
            # dimensions are selected by the crossover probability
            force = random.randint(k1, (chunk, K), 0, d)
            # crossover: each dim moves w.p. cr, plus one forced dim per proposal
            mask = (random.uniform(k2, (chunk, K, d)) < cr) | (dims == force[..., None])

            # log-uniform gamma scale, and gamma = 1 mode jumps w.p. jump_prob
            g = gamma0 * jnp.exp2(random.uniform(k3, (chunk, K), minval=lo, maxval=hi))
            g = jnp.where(random.uniform(k4, (chunk, K)) < jump_prob, 1.0, g)
            eps = sigma * random.normal(k5, (chunk, K, d))
            return lax.scan(step, carry, (ab, mask, g, eps), unroll=unroll)

        (x, ll, nacc), _ = lax.scan(
            draw_chunk,
            (clone[start], lclone[start], s.nacc),
            random.split(kw, m // chunk),
        )

        if progress:
            # convergence gap (nats) of the new state, the quantity `cond` tests
            live = logsumexp(jnp.concatenate([ll, logl[K:]])) - jnp.log(N) + logx
            jax.debug.callback(
                _report, s.it + 1, logz, logx, jnp.logaddexp(logz, live) - logz
            )

        # new points go to the front, matching the sorted layout used next iteration
        return _State(
            key=key,
            u=jnp.concatenate([x, u[K:]]),
            logl=jnp.concatenate([ll, logl[K:]]),
            logx=logx,
            logz=logz,
            it=s.it + 1,
            nacc=nacc,
            dead_u=dead_u,
            dead_logl=dead_ll,
            dead_n=dead_n,
        )

    def core(key):
        """One full run: key -> padded buffers (u, logl, n), logz, niter, nacc."""
        k_init, k_run = random.split(key)
        u0 = random.uniform(k_init, (N, d))  # initial live set: uniform prior draws
        l0 = vloglike(u0)
        zero = jnp.zeros(())
        s = lax.while_loop(
            cond,
            body,
            _State(
                key=k_run,
                u=u0,
                logl=l0,
                logx=zero,
                logz=-jnp.inf * jnp.ones(()),
                it=jnp.zeros((), jnp.int32),
                nacc=jnp.zeros((), jnp.int32),
                dead_u=jnp.zeros((buf, d)),
                dead_logl=jnp.zeros(buf),
                dead_n=jnp.ones(buf, ranks.dtype),
            ),
        )
        # flush the live set as one final batch of N deletions (n = N..1), so its
        # remaining mass is counted
        order = jnp.argsort(s.logl)
        off = s.it * K
        z = jnp.zeros_like(off)
        n_live = N - jnp.arange(N)
        _, logw = _dlogx_and_logw(s.logl[order], n_live)
        logz = jnp.logaddexp(s.logz, logsumexp(logw + s.logx))
        return (
            lax.dynamic_update_slice(s.dead_u, s.u[order], (off, z)),
            lax.dynamic_update_slice(s.dead_logl, s.logl[order], (off,)),
            lax.dynamic_update_slice(s.dead_n, n_live, (off,)),
            logz,
            s.it,
            s.nacc,
        )

    core_jit = jax.jit(core)

    def wrap(u, logl, n, logz, it, nacc):
        # host side: trim the padded buffers to the filled size
        if int(it) >= max_iter:
            warnings.warn(
                "max_iter/max_dead reached before convergence; evidence is a lower "
                "bound. Raise max_dead: about nlive * H dead points are needed, with "
                "H the information gain in nats (e.g. ~400 * nlive at d=100)"
            )
        size = int(it) * K + N
        return Result(u[:size], logl[:size], n[:size], logz, it, nacc, it * K * m)

    def run(key):
        """key -> Result.  Not jittable (host-side trim); compile is cached in
        core_jit."""
        if progress:
            bar[:] = [Progress(N, K, m, dlogz)]
        out = core_jit(key)
        jax.block_until_ready(out)
        if progress:
            bar.pop().close()
        return wrap(*out)

    batched_jit = jax.jit(jax.vmap(core))

    def batched(keys):
        """keys (R, 2) -> list of R independent Results (combine with `merge`).

        Caveat: under vmap the while_loop runs until every run has converged, so
        finished runs keep iterating; their extra dead points are still valid."""
        out = batched_jit(keys)
        return [wrap(*(o[i] for o in out)) for i in range(keys.shape[0])]

    run.batched = batched
    return run


def merge(results) -> Result:
    """Merge independent runs into one Result.

    Args: iterable of Results.  Returns: Result whose dead points are interleaved
    by logl with n = sum over runs of the points alive at that level (exact NS
    combination); `logz` is nan (use `evidence`).
    Caveat: the runs must be independent, e.g. from `run.batched`.
    """
    logl = jnp.concatenate([r.logl for r in results])
    order = jnp.argsort(logl)
    # pad every run to the longest one plus a sentinel (logl = inf, n = 0: never
    # alive) so that the per-run count of alive points is one vmapped searchsorted
    size = max(r.logl.size for r in results) + 1
    pad = [(0, size - r.logl.size) for r in results]
    run_logl = jnp.stack(
        [jnp.pad(r.logl, p, constant_values=jnp.inf) for r, p in zip(results, pad)]
    )
    run_n = jnp.stack([jnp.pad(r.n, p) for r, p in zip(results, pad)])

    def alive(run_l, run_n):
        # points alive in a run at level L = its n at its first death with logl >= L
        return run_n[jnp.searchsorted(run_l, logl, side="left")]

    n = jax.vmap(alive)(run_logl, run_n).sum(0)
    return Result(
        u=jnp.concatenate([r.u for r in results])[order],
        logl=logl[order],
        n=n[order],
        logz=jnp.nan,
        niter=jnp.stack([r.niter for r in results]).sum(),
        nacc=jnp.stack([r.nacc for r in results]).sum(),
        neval=jnp.stack([r.neval for r in results]).sum(),
    )


def evidence(res: Result, key: Optional[jax.Array] = None, nsim: int = 200):
    """Evidence from a Result.

    Args: `res`; `key` (optional) to sample shrinkage; `nsim` number of samples.
    Returns: (logZ, logZ_err).  With a key, t ~ Beta(n, 1) is sampled so the error
    reflects the volume uncertainty; without one, mean shrinkage and err = nan.

    The error bar assumes an ideal nested-sampling run: N independent live points,
    each replacement an exact draw from the constrained prior; it is then about
    sqrt(H / N) (H = information in nats).  It does NOT include the correlation
    between a new point and its parent, the finite number of DE steps, or the
    drift of mode weights, which is why it typically UNDERESTIMATES the real error
    (measured seed spread / error bar: 1.2-1.3 where the evidence is right, up to
    3.8 with too few steps).  For a trustworthy error bar use `evidence_runs` on
    several independent runs (`run.batched`).
    Caveat: the sampled mean differs slightly from the mean-shrinkage value.
    """
    if key is None:
        _, logw = _dlogx_and_logw(res.logl, res.n)
        return logsumexp(logw), jnp.nan
    # t = U**(1/n) ~ Beta(n, 1), so log t = log(U) / n
    dlogx = jnp.log(random.uniform(key, (nsim, res.logl.size))) / res.n
    logx_prev = jnp.cumsum(dlogx, axis=1) - dlogx
    logw = res.logl + logx_prev + jnp.log(-jnp.expm1(dlogx))
    lz = logsumexp(logw, axis=1)
    return lz.mean(), lz.std()


def evidence_runs(results, key: Optional[jax.Array] = None, nsim: int = 200):
    """Evidence and an empirical error bar from independent runs (`run.batched`).

    Args: list of >= 2 independent Results; `key` (optional) for the within-run
    shrinkage error; `nsim` samples per run.
    Returns: (logZ, err_between, err_within, ratio).  logZ is the mean over runs;
    err_between = std over runs / sqrt(R) is the honest error of that mean (it
    contains everything: shrinkage, correlation between points, finite steps);
    err_within = the runs' own `evidence` error bars / sqrt(R) (nan without a key);
    ratio = std over runs / mean run error bar: a ratio well above 1 (measured
    1.2-1.3 at passing settings, larger when under-mixed) means the single-run
    error bar is too small.
    Caveat: it estimates the random error only, not a bias shared by all runs
    (too few DE steps): compare two step counts for that.
    """
    keys = [None] * len(results) if key is None else random.split(key, len(results))
    out = jnp.array([evidence(r, k, nsim) for r, k in zip(results, keys)])
    logz, err = out[:, 0], out[:, 1]
    spread = logz.std(ddof=1)
    return (
        logz.mean(),
        spread / jnp.sqrt(len(results)),
        err.mean() / jnp.sqrt(len(results)),
        spread / err.mean(),
    )


def posterior(res: Result, key: jax.Array, nsamples: int = 5000, prior_transform=None):
    """Equally weighted posterior samples by systematic resampling.

    Args: `res`; `key`; `nsamples`; `prior_transform` (optional, unit cube ->
    parameter space).  Returns: (samples (nsamples, d), ESS of the weights).
    Caveat: samples repeat dead points, so unique points <= ESS.
    """
    _, logw = _dlogx_and_logw(res.logl, res.n)
    w = jnp.exp(logw - logsumexp(logw))  # normalised posterior weights
    pos = (jnp.arange(nsamples) + random.uniform(key)) / nsamples
    idx = jnp.minimum(jnp.searchsorted(jnp.cumsum(w), pos), w.size - 1)
    x = res.u[idx]
    if prior_transform is not None:
        x = jax.vmap(prior_transform)(x)
    return x, 1.0 / jnp.sum(w**2)
