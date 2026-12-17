"""Differential-evolution nested sampling with per-generation adaptation, pure JAX.

Same sampler and public API as `denest.sampler` (make_sampler, evidence, posterior,
merge, Result), plus optional adaptation of the DE kernel between generations.
With both adaptations off it is the fixed-kernel baseline (binned instead of
continuous gamma scale).

Overview
--------
Nested sampling (NS) keeps N "live" points drawn from the prior (here the unit
hypercube).  Each iteration ("generation") it deletes the worst K points, records
their likelihoods, and replaces them by new prior draws that must beat the worst
deleted likelihood L*.  The dead points' likelihoods and the number of points
alive when each died give the evidence Z and the posterior weights.  New points
are drawn with differential-evolution (DE) moves: each replacement is a clone of
a surviving point that takes DE steps, and a step is kept only if it stays in the
cube and has L > L*.  All K replacements advance together, so a step is one
(K, d) array operation and one vmapped likelihood call.

Where the differential evolution ideas are used (see also denest/sampler.py)
-----------------------------------------------------------------------
* Donor difference gamma * (x_a - x_b) from two distinct survivors (`dd`, `ab`).
* Population = frozen survivors, split in two halves (`clone` / `donor`), so the
  kernel is a fixed symmetric proposal.
* Scale gamma0 = 2.38 / sqrt(2 d_eff) times a random 2**e; binomial crossover with
  rate `cr`; gamma = 1 mode jumps; small jitter `eps`.
* Selection "better than parent" is replaced by the NS constraint L > L*.

What is adapted, and how validity is kept
-----------------------------------------
Every adaptive quantity is a parameter of the proposal mixture chosen from
statistics of PREVIOUS generations (and from the frozen survivor set) and is
constant inside a generation.  Within a generation the kernel is therefore a
fixed mixture of symmetric proposals (exact for that generation); across
generations this is the usual "adapt from the past" scheme.  Walkers are never
stopped by a path-dependent rule (that would bias them).  Options live in the
`adapt` dict (defaults in `DEFAULT_ADAPT`), so each ablation is one flag:

* `steps` (S1, number of DE steps per generation).  `ref2` = median squared
  distance from a walker start to its nearest donor (within-mode spread, from the
  survivors only).  After the generation's steps, R = mean ||x_end - x_start||^2 /
  ref2 measures how far walkers decorrelated; `log m` follows
  log m += eta * clip(log(R* / R), -0.4, 0.4), in blocks of `chunk` steps run
  by a `lax.while_loop` with a scalar trip count (all walkers in lock-step, no
  masked lanes, so GPU depth = steps taken).
* `arms` = "bandit" (S2, DE scale gamma and crossover rate cr).  Each proposal draws
  an arm (log2 gamma multiplier, cr) from `arm_p`; gamma = mult * 2.38 / sqrt(2 |mask|)
  uses the actual number of moved coordinates.  Reward = accepted squared jump
  / ref2 per proposal, moving-averaged; `arm_p ~ reward**kappa` plus an
  exploration floor.  `arms` = "rm" (S2c): a random-scale window whose centre
  follows acceptance (Robbins-Monro).  `arms` = "none": baseline log-uniform scale.
* `jump_prob` (gamma = 1 mode-jump rate) and `jitter` (sigma relative to
  sqrt(ref2 / d), or absolute if `jitter_abs`) are fixed per run.

* `local=True` (multi-scale targets): `ref2` becomes per-walker (nearest donor of the
  walker's START point), the steering statistic R is the `r_quantile` (default 0.25)
  quantile over walkers instead of the mean, and the bandit keeps separate
  probabilities per bucket of the walker's local scale (`buckets` terciles).
  Approximate, not exact: the arm is a function of the start point (leaks weakly
  across scale regions at finite m).  Not done: label-preserving cells (exact).
* `arms="fixed"` (`fixed_arms`): a fixed (log2 mult, cr, prob) mixture, no adaptation;
  `arms="rm"` / `"rm_cr"`: acceptance-targeted gamma window (Robbins-Monro), with a
  cr bandit for `rm_cr`.

`Result.diag` holds per-generation `steps`, `R`, `acc`, `ref2`, arm probabilities
`p` (rows = generations, flattened (bucket, arm)), the gamma window centre `cen`,
and under-mixing diagnostics: `ks`/`ks_thr` (D1 insertion-rank KS), `stuck_frac`
(D2), `d3_frac` (D3 low R), `drift`/`drift_z` (D5 mean-rank drift between half and
all blocks), `under_mixed`.

Measured on the CPU benchmarks (results/adaptive, ADAPTATION.md), nlive = 10 d
-------------------------------------------------------------------------------
* Recommended: `adapt={"arms": "bandit"}` with fixed `nsteps = 3 * ndim`.  On AR(1)
  d=50 it is unbiased (+0.3 nats, 8 seeds) at 9.3e6 evaluations where fixed 4d
  (1.2e7) is biased (+1.2) and fixed 8d (2.5e7) is needed to pass; at d=20 it
  matches fixed 4d with 0.75x the evaluations.  m = 2d is marginal.
* `steps=True` (steering m on R) is NOT recommended: R* is not problem independent
  (about 4 for AR(1), about 1 in the early wide phase), it spends more evaluations
  than the fixed 8d it approximates, and with a global mean it collapses m on
  multi-scale mixtures (logZ 4 sigma low).  `local=True` limits but does not remove
  that.
* Not fixed by any step/arm adaptation: Rosenbrock chain (d >= 20), mode-weight drift
  of mixtures (needs more live points), egg-box mode coverage.
* The D1-D5 diagnostics did not detect these failures (D5 detection 3% at 2 sigma
  over 89 failing runs); do not rely on them as an alarm.
"""

import warnings
from typing import Callable, NamedTuple, Optional

import jax
import jax.numpy as jnp
from jax import lax, random
from jax.scipy.special import logsumexp

from .progress import Progress

DEFAULT_ADAPT = dict(
    steps=False,  # S1: adapt the number of DE steps per generation
    # "none" | "bandit" (S2) | "rm" (S2c) | "rm_cr" (rm + cr bandit) | "fixed"
    arms="none",
    fixed_arms=((0.0, 1.0, 0.5), (-1.0, 1.0, 0.2), (0.0, 0.15, 0.15), (0.0, 0.4, 0.15)),
    # arms="fixed": (log2 gamma multiplier, crossover rate, probability) triples
    chunk=8,  # steps per while_loop block when `steps` is on
    m0=None,  # initial steps per generation (default: ndim)
    m_max=None,  # cap on steps per generation (default: 8 * ndim)
    R_star=1.0,  # target decorrelation R = mean ||x_end - x_start||^2 / ref2
    eta=0.7,  # gain of the log m update
    P=256,  # walker starts used to estimate ref2
    mult_levels=(-4.0, -3.0, -2.0, -1.0, 0.0, 1.0),  # log2 gamma multipliers (arms)
    cr_levels=(0.15, 0.4, 0.7, 1.0),  # crossover rates (arms)
    lam=0.3,  # moving-average weight of a new generation's arm reward
    kappa=2.0,  # arm probability ~ reward ** kappa
    eps=0.1,  # total exploration probability spread uniformly over arms
    n_min=20,  # proposals an arm needs in a generation to update its reward
    jump_prob=0.1,  # probability of a gamma = 1 proposal
    # per-walker local scale, quantile R, per-scale-bucket bandit (multi-scale targets)
    local=False,
    # local mode: number of scale buckets (quantiles of the walkers' local scale)
    buckets=3,
    # local mode: quantile of the per-walker displacement that steers m
    r_quantile=0.25,
    jitter=None,  # jitter sigma = jitter * sqrt(ref2 / d); None = absolute `sigma`
    rm_width=1.0,  # half-width of the log2 gamma window in "rm" mode
    rm_gain=0.5,  # Robbins-Monro gain
    rm_target=None,  # target acceptance (default 0.25, or 0.15 for d >= 50)
)


NB = 16  # bins of the insertion-rank histogram (diagnostic D1)


class Result(NamedTuple):
    """Dead points followed by the flushed live set, all in ascending logl."""

    u: jax.Array  # (M, d) dead + final live points, unit cube, ascending logl
    logl: jax.Array  # (M,)
    n: jax.Array  # (M,) points alive when each point died
    logz: jax.Array  # online (mean-shrinkage) evidence; nan after `merge`
    niter: jax.Array  # NS iterations (batches)
    nacc: jax.Array  # accepted DE moves
    neval: jax.Array  # likelihood evaluations (excluding the initial live set)
    diag: Optional[dict] = (
        None  # per-generation steps, R, acc, ref2, p (rows = generations)
    )


class _State(NamedTuple):
    """Loop carry of the while_loop; every field has a fixed shape."""

    key: jax.Array
    u: jax.Array  # (N, d) live points
    logl: jax.Array  # (N,) their log-likelihoods
    logx: jax.Array  # running mean log prior volume
    logz: jax.Array  # running log evidence of the dead points
    it: jax.Array  # iterations done
    nacc: jax.Array  # accepted DE moves so far
    tsteps: jax.Array  # DE steps taken so far (evaluations = tsteps * K)
    dead_u: jax.Array  # (buf, d) preallocated dead-point storage,
    dead_logl: jax.Array  # filled K rows per iteration from row it * K
    dead_n: jax.Array
    arm_p: (
        jax.Array
    )  # (B, A) arm probabilities (per scale bucket) for the next generation
    rew: jax.Array  # (B, A) moving average of the per-arm reward
    seen: jax.Array  # (B, A) whether the arm's reward has been initialised
    logm: jax.Array  # log of the steps the next generation will run
    cen: jax.Array  # log2 gamma window centre ("rm" mode)
    d_steps: jax.Array  # (max_iter,) diagnostics, one row per generation
    d_R: jax.Array
    d_acc: jax.Array
    d_ref2: jax.Array
    d_p: jax.Array  # (max_iter, B * A)
    d_cen: jax.Array  # (max_iter,) log2 gamma window centre used in each generation
    d_rank: (
        jax.Array
    )  # (max_iter,) mean insertion rank of the new points among the survivors
    d_stuck: jax.Array  # (max_iter,) fraction of walkers with no accepted move
    d_rho: jax.Array  # (max_iter,) corr(start rank, end rank) of the walkers
    d_curve: jax.Array  # (max_iter, cmax) mean insertion rank after each block of steps
    rank_hist: jax.Array  # (NB,) cumulative histogram of insertion ranks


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
    jump_prob: Optional[float] = None,
    dlogz: float = 0.1,
    max_iter: Optional[int] = None,
    max_dead: Optional[int] = None,
    unroll: int = 1,
    chunk: Optional[int] = None,
    adapt: Optional[dict] = None,
    progress: bool = False,
):
    """Build the sampler `run(key) -> Result` (also `run.batched(keys)`).

    Args as in `denest.sampler.make_sampler` (`nsteps` is the fixed steps per
    generation,
    or with `adapt["steps"]` only a default for `m_max`), plus `adapt`: a dict
    overriding `DEFAULT_ADAPT` (see the module docstring).  `jump_prob`, if given,
    overrides `adapt["jump_prob"]`.
    Returns: `run`, a function key -> `Result` (not jittable itself: it slices on
    the host).  Caveat: adaptation uses previous generations only; with small
    `nbatch` the per-arm reward estimates are noisy.
    """
    ad = dict(DEFAULT_ADAPT, **(adapt or {}))
    if jump_prob is not None:
        ad["jump_prob"] = jump_prob
    N, K, d = nlive, nbatch or nlive // 4, ndim
    S = N - K  # survivors per iteration
    cap = max(1, 4_000_000 // (K * d))  # bound the random-number block size
    m_fixed = nsteps or 2 * d + 8
    if ad["steps"]:
        # blocks of `csz` steps; block count set per generation (scalar trip count)
        csz = min(ad["chunk"], cap)
        m_min = csz
        m_max = ad["m_max"] or 8 * d
        m0 = ad["m0"] or d
    else:
        # blocks of <= 16 steps so the rank-drift checkpoints (D5) have a resolution
        csz = chunk or max(
            c for c in range(1, min(m_fixed, cap, 16) + 1) if m_fixed % c == 0
        )
        m_min = m_max = m0 = m_fixed
    # H = size of each half of the survivors:
    # walkers clone from one half of the survivors, donors from the other half
    H = S // 2
    if H < 2:
        raise ValueError(f"need nlive - nbatch >= 4 survivors, got {S}")
    lo, hi = log2_gamma_range
    P = min(ad["P"], K, H)  # walker starts used to estimate the reference scale
    cmax = -(-m_max // csz)  # most blocks a generation can run
    # arms: (log2 gamma multiplier) x (crossover rate); "none" / "rm" use one arm
    bandit = ad["arms"] in ("bandit", "rm_cr")
    rm = ad["arms"] in ("rm", "rm_cr")
    fixed = ad["arms"] == "fixed"
    p_init = None
    if bandit:
        e_l, c_l = jnp.meshgrid(
            jnp.asarray(ad["mult_levels"] if ad["arms"] == "bandit" else (0.0,)),
            jnp.asarray(ad["cr_levels"]),
            indexing="ij",
        )
        arm_e, arm_cr = e_l.ravel(), c_l.ravel()
    elif fixed:
        fa = jnp.asarray(ad["fixed_arms"])  # list of (exponent, cr, weight)
        arm_e, arm_cr, p_init = (
            fa[:, 0],
            fa[:, 1],
            (fa[:, 2] / fa[:, 2].sum())[None],
        )
    else:
        arm_e, arm_cr = jnp.zeros(1), jnp.full(1, cr)
    A = arm_e.size
    B = (
        ad["buckets"] if (ad["local"] and bandit) else 1
    )  # scale buckets (contexts) of the bandit
    rm_target = ad["rm_target"] or (0.15 if d >= 50 else 0.25)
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
        x0, l0 = clone[start], lclone[start]

        # reference scale ref2: median squared distance from a start to its nearest
        # donor (within-mode spread).  Depends on the survivors only, not on the
        # walkers' future, so using it inside this generation is legal.
        def nn_d2(xs_):
            # squared distance from each start to its nearest donor (matmul form)
            d2 = (
                (xs_**2).sum(1)[:, None] + (donor**2).sum(1)[None] - 2.0 * xs_ @ donor.T
            )
            return jnp.min(d2, axis=1)

        ref2 = jnp.maximum(jnp.median(nn_d2(x0[:P])), 1e-30)
        if ad["local"]:
            # local scale of every walker: its own nearest-donor distance, measured from
            # the
            # START point (fixed before the walker moves, so the kernel stays legal)
            ref2_w = jnp.maximum(nn_d2(x0), 1e-30)
            edges = jnp.quantile(ref2_w, jnp.arange(1, B) / B)
            bucket = jnp.searchsorted(
                edges, ref2_w
            )  # scale bucket 0..B-1 of every walker
        else:
            ref2_w = jnp.full(K, ref2)
            bucket = jnp.zeros(K, s.it.dtype)
        inv_ref2 = 1.0 / ref2_w
        # jitter scale: relative to the local spread, or the absolute `sigma`
        sig = ad["jitter"] * jnp.sqrt(ref2 / d) if ad["jitter"] is not None else sigma
        logp = jnp.log(s.arm_p)[
            bucket
        ]  # (K, A): each walker's bucket probabilities, frozen

        def step(carry, xs):
            x, ll, nacc, racc, nprop, nw = carry
            ab, mask, g, eps, arm, isj = xs  # arm: flat (bucket * A + arm) index
            dd = donor[ab]  # (2, K, d): donors a and b in one gather
            # DE proposal: crossover-masked difference vector plus jitter
            dx = mask * (g[:, None] * (dd[0] - dd[1]) + eps)
            prop = x + dx
            # uniform prior: outside the cube has zero prior mass, so reject
            inside = jnp.all((prop > 0.0) & (prop < 1.0), axis=1)
            # clip so the likelihood never sees out-of-cube points (result is masked)
            lp = vloglike(jnp.clip(prop, 0.0, 1.0))
            # NS constraint replaces DE selection; nan compares False and is rejected
            ok = inside & (lp > lstar)
            # bandit statistics: accepted squared jump per arm (jump moves excluded)
            r = jnp.where(
                ok, jnp.sum(dx * dx, axis=1) * inv_ref2, 0.0
            )  # scale-free jump
            oh = (
                jax.nn.one_hot(arm, B * A, dtype=r.dtype) * (~isj)[:, None]
            )  # (K, B * A)
            return (
                jnp.where(ok[:, None], prop, x),
                jnp.where(ok, lp, ll),
                nacc + ok.sum(dtype=nacc.dtype),
                racc + oh.T @ r,
                nprop + oh.sum(0),
                nw + ok,
            ), None

        def run_block(carry, k):
            # csz steps: randoms drawn at once (O(csz K d) memory, few RNG kernels)
            k0, k1, k2, k3, k4, k5, k6 = random.split(k, 7)
            ab = random.randint(k0, (csz, 2, K), 0, H)  # donor indices a, b
            ab = ab.at[:, 1].set((ab[:, 0] + 1 + ab[:, 1] % (H - 1)) % H)  # b != a
            # each proposal draws its arm i.i.d. from arm_p, independent of the state
            arm = random.categorical(k3, logp, axis=-1, shape=(csz, K))  # in [0, A)
            # crossover: each dim moves w.p. cr(arm), plus one forced dim per proposal
            force = random.randint(k1, (csz, K), 0, d)
            mask = (random.uniform(k2, (csz, K, d)) < arm_cr[arm][..., None]) | (
                dims == force[..., None]
            )
            # gamma = multiplier * 2.38 / sqrt(2 * (coordinates actually moved))
            base = 2.38 / jnp.sqrt(2.0 * jnp.maximum(1.0, mask.sum(-1)))
            u4 = random.uniform(k4, (csz, K))
            if rm:
                e = s.cen + ad["rm_width"] * (2.0 * u4 - 1.0)  # window on log2 gamma
            elif bandit or fixed:
                e = arm_e[arm]  # log2 multiplier of the drawn arm
            else:
                e = lo + (hi - lo) * u4  # baseline: log-uniform multiplier
            isj = random.uniform(k5, (csz, K)) < ad["jump_prob"]  # gamma = 1 mode jumps
            g = jnp.where(isj, 1.0, base * jnp.exp2(e))
            eps = sig * random.normal(k6, (csz, K, d))
            flat = bucket[None, :] * A + arm  # statistics are kept per (bucket, arm)
            return lax.scan(step, carry, (ab, mask, g, eps, flat, isj), unroll=unroll)[
                0
            ]

        # blocks per generation: scalar trip count fixed by the previous generations
        # (1e-4 slack: exp(log m) can land a hair above an integer multiple of csz)
        nblocks = jnp.ceil(jnp.exp(s.logm) / csz - 1e-4).astype(s.it.dtype)

        def wbody(c):
            i, carry, curve = c
            carry = run_block(carry, random.fold_in(kw, i))
            # D5 checkpoint: mean insertion rank of the walkers' current points; relaxes
            # towards its equilibrium as steps accumulate, so a curve that is still
            # falling at the last block means the walkers have not equilibrated
            rk = jnp.mean(jnp.searchsorted(logl[K:], carry[1])) / S
            return i + 1, carry, curve.at[i].set(rk)

        carry0 = (
            x0,
            l0,
            s.nacc,
            jnp.zeros(B * A),
            jnp.zeros(B * A),
            jnp.zeros(K, s.it.dtype),
        )
        _, (x, ll, nacc, racc, nprop, nw), curve = lax.while_loop(
            lambda c: c[0] < nblocks,
            wbody,
            (jnp.zeros_like(s.it), carry0, jnp.full(cmax, jnp.nan)),
        )
        steps = nblocks * csz
        acc = (nacc - s.nacc) / (K * steps)
        # decorrelation measured in this generation: end-to-start displacement / ref2
        Rw = (
            jnp.sum((x - x0) ** 2, axis=1) * inv_ref2
        )  # per-walker displacement / local scale
        # global: mean (dominated by wide modes); local: a low quantile, so the slowest
        # scale governs m
        R = jnp.quantile(Rw, ad["r_quantile"]) if ad["local"] else jnp.mean(Rw)
        # D1 insertion rank: where each new point falls among the sorted survivors.  The
        # survivors are uniform on {L > L*}, so a correct kernel gives ranks ~ U(0, 1).
        rank = jnp.searchsorted(logl[K:], ll) / S
        bins = jnp.minimum((rank * NB).astype(s.it.dtype), NB - 1)
        rank_hist = s.rank_hist + jax.nn.one_hot(bins, NB).sum(0)
        stuck = jnp.mean(nw == 0)  # D2: walkers that never moved
        # D4 likelihood-space decorrelation: correlation between a walker's start rank
        # (position of its clone in the sorted survivors) and its end rank; 0 =
        # forgotten
        r0 = (2 * start + p) / S
        rc0, rc1 = r0 - r0.mean(), rank - rank.mean()
        rho = jnp.sum(rc0 * rc1) / jnp.sqrt(jnp.sum(rc0**2) * jnp.sum(rc1**2) + 1e-30)

        if ad["steps"]:
            # steer log m so that R reaches R_star; clipped step, capped m
            upd = ad["eta"] * jnp.clip(
                jnp.log(ad["R_star"] / jnp.maximum(R, 1e-30)), -0.4, 0.4
            )
            logm = jnp.clip(s.logm + upd, jnp.log(m_min), jnp.log(m_max))
        else:
            logm = s.logm
        if bandit:
            # reward = accepted squared jump per proposal / ref2, for arms with enough
            # data
            racc, nprop = racc.reshape(B, A), nprop.reshape(B, A)
            use = nprop >= ad["n_min"]
            r_new = racc / jnp.maximum(
                nprop, 1.0
            )  # rewards are already divided by the local scale
            rew_new = jnp.where(
                s.seen, (1 - ad["lam"]) * s.rew + ad["lam"] * r_new, r_new
            )
            rew = jnp.where(use, rew_new, s.rew)
            seen = s.seen | use
            pw = rew ** ad["kappa"]
            tot = pw.sum(-1, keepdims=True)
            arm_p = jnp.where(
                tot > 0,
                (1 - ad["eps"]) * pw / jnp.maximum(tot, 1e-30) + ad["eps"] / A,
                s.arm_p,
            )
        else:
            rew, seen, arm_p = s.rew, s.seen, s.arm_p
        # Robbins-Monro: shift the log2 gamma window so that acceptance approaches the
        # target
        cen = (
            jnp.clip(s.cen + ad["rm_gain"] * (acc - rm_target), -6.0, 1.0)
            if rm
            else s.cen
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
            tsteps=s.tsteps + steps,
            dead_u=dead_u,
            dead_logl=dead_ll,
            dead_n=dead_n,
            arm_p=arm_p,
            rew=rew,
            seen=seen,
            logm=logm,
            cen=cen,
            d_steps=s.d_steps.at[s.it].set(steps),
            d_R=s.d_R.at[s.it].set(R),
            d_acc=s.d_acc.at[s.it].set(acc),
            d_ref2=s.d_ref2.at[s.it].set(ref2),
            d_p=s.d_p.at[s.it].set(s.arm_p.ravel()),
            d_cen=s.d_cen.at[s.it].set(s.cen),
            d_rank=s.d_rank.at[s.it].set(jnp.mean(rank)),
            d_stuck=s.d_stuck.at[s.it].set(stuck),
            d_rho=s.d_rho.at[s.it].set(rho),
            d_curve=s.d_curve.at[s.it].set(curve),
            rank_hist=rank_hist,
        )

    def core(key):
        """One full run: key -> padded buffers (u, logl, n), logz, niter, nacc, ..."""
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
                tsteps=jnp.zeros((), jnp.int32),
                dead_u=jnp.zeros((buf, d)),
                dead_logl=jnp.zeros(buf),
                dead_n=jnp.ones(buf, ranks.dtype),
                arm_p=(
                    jnp.full((B, A), 1.0 / A)
                    if p_init is None
                    else jnp.tile(p_init, (B, 1))
                ),
                rew=jnp.zeros((B, A)),
                seen=jnp.zeros((B, A), bool),
                logm=jnp.log(m0),
                cen=jnp.zeros(()),
                d_steps=jnp.zeros(max_iter, jnp.int32),
                d_R=jnp.zeros(max_iter),
                d_acc=jnp.zeros(max_iter),
                d_ref2=jnp.zeros(max_iter),
                d_p=jnp.zeros((max_iter, B * A)),
                d_cen=jnp.zeros(max_iter),
                d_rank=jnp.zeros(max_iter),
                d_stuck=jnp.zeros(max_iter),
                d_rho=jnp.zeros(max_iter),
                d_curve=jnp.full((max_iter, cmax), jnp.nan),
                rank_hist=jnp.zeros(NB),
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
        diag = dict(
            steps=s.d_steps,
            R=s.d_R,
            acc=s.d_acc,
            ref2=s.d_ref2,
            p=s.d_p,
            cen=s.d_cen,
            rank_mean=s.d_rank,
            stuck=s.d_stuck,
            rho=s.d_rho,
            curve=s.d_curve,
            rank_hist=s.rank_hist,
        )
        return (
            lax.dynamic_update_slice(s.dead_u, s.u[order], (off, z)),
            lax.dynamic_update_slice(s.dead_logl, s.logl[order], (off,)),
            lax.dynamic_update_slice(s.dead_n, n_live, (off,)),
            logz,
            s.it,
            s.nacc,
            s.tsteps,
            diag,
        )

    core_jit = jax.jit(core)

    def wrap(u, logl, n, logz, it, nacc, tsteps, diag):
        # host side: trim the padded buffers to the filled size
        if int(it) >= max_iter:
            warnings.warn(
                "max_iter/max_dead reached before convergence; evidence is a lower "
                "bound. Raise max_dead: about nlive * H dead points are needed, with "
                "H the information gain in nats (e.g. ~400 * nlive at d=100)"
            )
        it_ = int(it)
        hist = diag["rank_hist"]
        diag = {k: v[:it_] for k, v in diag.items() if k != "rank_hist"}
        diag["rank_hist"] = hist
        # D1: KS distance of the insertion-rank histogram from uniform, against a
        # threshold with n_eff = generations * min(K, H) (walkers share parents)
        cdf = jnp.cumsum(hist) / jnp.maximum(hist.sum(), 1.0)
        diag["ks"] = jnp.max(jnp.abs(cdf - jnp.arange(1, NB + 1) / NB))
        diag["ks_thr"] = 1.5 * 1.36 / jnp.sqrt(jnp.maximum(it_ * min(K, H), 1))
        # D3: generations whose walkers moved less than half the target (at m_max when
        # adaptive)
        low = diag["R"] < 0.5 * ad["R_star"]
        if ad["steps"]:
            low = low & (diag["steps"] >= m_max - csz)
        diag["d3_frac"] = jnp.mean(low) if it_ else jnp.zeros(())
        diag["stuck_frac"] = jnp.mean(diag["stuck"]) if it_ else jnp.zeros(())
        # D5 rank drift: mean rank at half the blocks minus at the last block, per
        # generation; ~0 when equilibrated, > 0 while walkers are still relaxing
        nb = diag["steps"] // csz
        cv = diag["curve"]
        if it_ and nb.min() >= 2:
            g = jnp.arange(it_)
            drift = cv[g, nb // 2 - 1] - cv[g, nb - 1]
            drift_q = (
                cv[g, nb // 4 - 1] - cv[g, nb // 2 - 1]
                if nb.min() >= 4
                else jnp.full(it_, jnp.nan)
            )
            diag["drift"] = jnp.mean(drift)
            diag["drift_z"] = jnp.mean(drift) / (jnp.std(drift) / jnp.sqrt(it_) + 1e-30)
            diag["drift_q"] = jnp.nanmean(drift_q)
        diag["under_mixed"] = (diag["ks"] > diag["ks_thr"]) | (diag["d3_frac"] > 0.25)
        if ad["steps"] and it_ and jnp.mean(diag["steps"] >= m_max - csz) > 0.25:
            warnings.warn(
                "adaptive steps ran at m_max in >25% of generations: under-mixed"
            )
        if bool(diag["under_mixed"]):
            warnings.warn(
                "under-mixing diagnostics fired (insertion-rank KS or low R): "
                "evidence may be biased high with a too-small error bar"
            )
        size = it_ * K + N
        return Result(u[:size], logl[:size], n[:size], logz, it, nacc, tsteps * K, diag)

    def run(key):
        """key -> Result.  Not jittable (host-side trim); compile is cached in
        core_jit."""
        if progress:
            bar[:] = [Progress(N, K, m0, dlogz)]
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
        return [wrap(*jax.tree.map(lambda o: o[i], out)) for i in range(keys.shape[0])]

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
    reflects volume uncertainty only (it underestimates the real error: see
    `denest.sampler.evidence` and use `evidence_runs`); without one, mean
    shrinkage and err = nan.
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
