"""NS-ADE with the adaptive differential-evolution (DE) moves: the default sampler.

`make_sampler` chooses the scale and crossover rate of each proposal with a bandit
(paper, Sec. III C; options in `DEFAULT_ADAPT`).  `evidence`, `posterior` and `merge`
post-process a run.  The fixed moves are in `nestde.sampler`.
"""

import warnings
from typing import Any, Callable, NamedTuple, Optional, Union

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax, random
from jax.scipy.special import logsumexp

from .progress import Progress
from .sampler import (
    HV_NEIGHBORS,
    MaxDeadWarning,
    _affine_stats,
    _dlogx_and_logw,
    _hillvalley_labels,
    _merge_points,
    _merged_stop_reason,
    _mixed_proposal,
    _nearest_label,
    _register_result,
    _split_survivors,
    _warn_max_dead,
    evidence,
    posterior,
)

__all__ = [
    "DEFAULT_ADAPT",
    "MaxDeadWarning",
    "Result",
    "default_settings",
    "evidence",
    "make_sampler",
    "merge",
    "posterior",
]

# Options of the adaptation; `make_sampler(..., adapt={...})` overrides them.  The paper
# uses these values.  Experimental, not in the paper: steps=True, local=True, jitter,
# and arms other than "bandit" and "none".
# arms: how gamma and cr are chosen for each proposal
#   "bandit"       24 combinations (e, cr), probabilities from their rewards (default)
#   "none"         gamma = 2**s 2.38 / sqrt(2 |m|), s ~ U(log2_gamma_range), cr fixed
#   "fixed"        the fixed mixture `fixed_arms`
#   "rm", "rm_cr"  window of log2 gamma steered to a target acceptance (Robbins-Monro);
#                  "rm_cr" adds a bandit over cr
#   "anneal"       window of log2 gamma moved linearly from anneal_log2_start to
#                  anneal_log2_end over anneal_iters iterations, no feedback
DEFAULT_ADAPT: dict[str, Any] = dict(
    steps=False,  # adapt the steps per iteration (steered by R, below)
    arms="bandit",
    fixed_arms=((0.0, 1.0, 0.5), (-1.0, 1.0, 0.2), (0.0, 0.15, 0.15), (0.0, 0.4, 0.15)),
    # arms="fixed": (e, cr, probability) of each combination
    chunk=8,  # steps per block when `steps` is on
    m0=None,  # steps: initial steps per iteration (default d)
    m_max=None,  # steps: largest steps per iteration (default 8d)
    R_star=1.0,  # steps: target R = mean |u_end - u_start|^2 / l^2
    eta=0.7,  # steps: gain of the update of ln(steps)
    P=256,  # starting points used to estimate l^2
    mult_levels=(-4.0, -3.0, -2.0, -1.0, 0.0, 1.0),  # bandit: exponents e
    cr_levels=(0.15, 0.4, 0.7, 1.0),  # bandit: crossover rates
    lam=0.3,  # bandit: weight of the new reward in the moving average
    kappa=2.0,  # bandit: probability proportional to reward**kappa
    eps=0.1,  # bandit: probability spread uniformly over all combinations
    n_min=20,  # bandit: proposals a combination needs to update its reward
    jump_prob=0.1,  # probability of gamma = 1
    local=False,  # per-point scale l^2 and a bandit per scale bucket
    buckets=3,  # local: number of scale buckets
    r_quantile=0.25,  # local: quantile of the per-point R that steers the steps
    jitter=None,  # jitter * sqrt(l^2 / d); None: the absolute `sigma`
    rm_width=1.0,  # rm: half-width of the window of log2 gamma
    rm_gain=0.5,  # rm: gain
    rm_target=None,  # rm: target acceptance (default 0.25, 0.15 for d >= 50)
    anneal_log2_start=1.0,  # anneal: log2 gamma multiplier at iteration 0
    anneal_log2_end=-4.0,  # anneal: log2 gamma multiplier at the end of the schedule
    anneal_iters=None,  # anneal: iterations of the schedule (default 10d)
    anneal_width=0.5,  # anneal: half-width of the window around the schedule
)


NB = 16  # bins of the insertion-rank histogram (diagnostic)


class Result(NamedTuple):
    """Output of a run: the dead points, then the final live points, in ascending ln L.

    u      : (M, d) array   points in the unit hypercube, M = niter K + N
    logl   : (M,) array     their log-likelihoods
    n      : (M,) array     number of live points n_j when each point was removed
    logz   : float          ln Z of the run, mean shrinkage (nan after `merge`)
    niter  : int            iterations, each removing K points
    nacc   : int            accepted DE moves (Python int)
    neval  : int            likelihood evaluations, without the N initial points
    diag   : dict or None   per-iteration diagnostics (steps, acceptance, probabilities
                            of the combinations, ...); not a convergence test
    stop_reason : str       "dlogz" (criterion met) or "max_dead" (buffer full)
    The arrays are numpy arrays with `segment`, JAX arrays otherwise.
    """

    u: Union[jax.Array, np.ndarray]
    logl: Union[jax.Array, np.ndarray]
    n: Union[jax.Array, np.ndarray]
    logz: Union[jax.Array, float]
    niter: jax.Array
    nacc: int
    neval: int
    diag: Optional[dict] = None
    stop_reason: Optional[str] = None


_register_result(Result)  # stop_reason as static metadata in jit / vmap


class _State(NamedTuple):
    """Loop state of a run: live and dead points, ln X, ln Z, bandit, diagnostics."""

    key: jax.Array
    u: jax.Array  # (N, d) live points
    logl: jax.Array  # (N,) their log-likelihoods
    logx: jax.Array  # ln X with the mean shrinkage
    logz: jax.Array  # ln Z of the dead points so far
    it: jax.Array  # iterations done
    nacc: jax.Array  # accepted moves mod 2**30 (total = nacc_hi * 2**30 + nacc)
    tsteps: jax.Array  # DE steps so far (evaluations = tsteps K)
    dead_u: jax.Array  # (buf, d) dead points, K rows per iteration
    dead_logl: jax.Array  # (buf,)
    dead_n: jax.Array  # (buf,) n_j of each dead point
    arm_p: jax.Array  # (B, A) probabilities of the combinations, per scale bucket
    rew: jax.Array  # (B, A) moving average of the rewards
    seen: jax.Array  # (B, A) whether a reward has been set
    logm: jax.Array  # ln(steps) of the next iteration
    cen: jax.Array  # center of the window of log2 gamma ("rm", "anneal")
    d_steps: jax.Array  # (max_iter,) diagnostics, one row per iteration
    d_R: jax.Array
    d_acc: jax.Array
    d_ref2: jax.Array
    d_p: jax.Array  # (max_iter, B * A)
    d_cen: jax.Array  # (max_iter,)
    d_rank: jax.Array  # (max_iter,) mean rank of the new points among the survivors
    d_stuck: jax.Array  # (max_iter,) fraction of points with no accepted move
    d_rho: jax.Array  # (max_iter,) correlation of start rank and end rank
    d_curve: jax.Array  # (max_iter, cmax) mean rank after each block of steps
    d_jump: jax.Array  # (max_iter,) acceptance of the jumps, gamma = 1 or affine
    rank_hist: jax.Array  # (NB,) histogram of the ranks of the new points
    nacc_hi: jax.Array  # accepted moves // 2**30
    # first iteration of the current segment (`segment`); None without segments
    it0: Optional[jax.Array] = None


_LO = 2**30  # the accepted moves are counted as nacc_hi * _LO + nacc


def default_settings(ndim: int) -> dict:
    """Default settings of `make_sampler` for d dimensions.

    default_settings(ndim) -> dict

    ndim   : int    number of dimensions d
    -> dict         nlive = N = max(500, 20d), nbatch = K = N // 2,
                    nsteps = max(3d, 50), dlogz = 0.1, max_dead = 600 N
    Example:
        run = make_sampler(loglike, ndim, **default_settings(ndim))  # = the defaults
    """
    N = max(500, 20 * ndim)
    return dict(nlive=N, nbatch=N // 2, nsteps=max(3 * ndim, 50), dlogz=0.1,
                max_dead=600 * N)


def make_sampler(
    loglike: Callable,
    ndim: int,
    prior_transform: Optional[Callable] = None,
    nlive: Optional[int] = None,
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
    clustering: bool = False,
    progress: bool = False,
    segment: Optional[int] = None,
):
    """Build an NS-ADE sampler with the adaptive DE moves (the default of NestDE).

    make_sampler(loglike, ndim, prior_transform=None, nlive=None, ...) -> run

    loglike          : (d,) array -> float   log-likelihood of one point
    ndim             : int                   number of dimensions d
    prior_transform  : (d,) -> (d,)          hypercube -> parameters (default: identity)
    nlive            : int, max(500, 20d)    number of live points N
    nbatch           : int, default N // 2   batch size K, points replaced per iteration
    nsteps           : int, max(3d, 50)      DE steps per new point (2d + 8 without the
                                             bandit)
    dlogz            : float, default 0.1    stop when ln(Z + Z_live) - ln Z < dlogz
    max_dead         : int, default 600 N    dead-point buffer; the run stops when full
    adapt            : dict, optional        overrides of DEFAULT_ADAPT
    cr, sigma, log2_gamma_range, jump_prob   as in nestde.sampler (cr, log2_gamma_range:
                                             only with adapt={"arms": "none"})
    max_iter, unroll, chunk                  iteration cap, scan unroll, steps per block
    clustering       : bool, default False   clustering of the survivors and jumps
                                             between clusters (Sec. III D); each
                                             combination comes in two scopes, donors
                                             from all of D or from the cluster
    segment          : int, optional         copy the dead points to host memory every
                                             `segment` iterations (identical results)
    progress         : bool, default False   show a progress bar
    -> run           : key -> Result         one call = one run
       run.batched   : keys (R,) -> [Result] R independent runs in one compiled call

    Each proposal uses one of 24 combinations (e, cr), with gamma = 2**e 2.38 /
    sqrt(2 |m|), Eq. (15); after each iteration the probabilities follow the rewards,
    Eqs. (16)-(17).  Ref: Vrugt et al. (2009).
    Example:
        run = make_sampler(loglike, ndim)
        res = run(jax.random.key(0))
    """
    ad: dict[str, Any] = dict(DEFAULT_ADAPT, **(adapt or {}))
    if jump_prob is not None:
        ad["jump_prob"] = jump_prob
    dflt = default_settings(ndim)
    nlive = nlive or dflt["nlive"]
    N, K, d = nlive, nbatch or nlive // 2, ndim
    S = N - K  # survivors per iteration
    cap = max(1, 4_000_000 // (K * d))  # bound the size of a block of random numbers
    # default steps: max(3d, 50) with the bandit (default_settings), 2d + 8 otherwise
    m_fixed = nsteps or (max(3 * d, 50) if ad["arms"] == "bandit" else 2 * d + 8)
    if ad["steps"]:
        # blocks of `csz` steps; the number of blocks is set per iteration
        csz = min(ad["chunk"], cap)
        m_min = csz
        m_max = ad["m_max"] or 8 * d
        m0 = ad["m0"] or d
    else:
        # blocks of <= 16 steps, so that the rank diagnostics have a resolution
        csz = chunk or max(
            c for c in range(1, min(m_fixed, cap, 16) + 1) if m_fixed % c == 0
        )
        m_min = m_max = m0 = m_fixed
    # H = size of each half of the survivors (clones C and donors D)
    H = S // 2
    if H < 2:
        raise ValueError(f"need nlive - nbatch >= 4 survivors, got {S}")
    ab_max = jnp.array([[H], [H - 1]])  # exclusive upper bounds of the donor draw
    # likelihood calls of the clustering per iteration
    hv_evals = 2 * H * min(HV_NEIGHBORS, 2 * H - 1) if clustering else 0
    lo, hi = log2_gamma_range
    P = min(ad["P"], K, H)  # starting points used to estimate l^2
    cmax = -(-m_max // csz)  # most blocks in one iteration
    # combinations (e, cr); "none", "rm" and "anneal" use one, with cr = `cr`
    bandit = ad["arms"] in ("bandit", "rm_cr")
    rm = ad["arms"] in ("rm", "rm_cr")
    fixed = ad["arms"] == "fixed"
    anneal = ad["arms"] == "anneal"
    anneal_iters = float(ad["anneal_iters"] or 10 * d)
    anneal_lo, anneal_hi = ad["anneal_log2_end"], ad["anneal_log2_start"]

    def anneal_center(it):
        """Center of log2 gamma at iteration it (linear up to anneal_iters)."""
        frac = jnp.clip(it / anneal_iters, 0.0, 1.0)
        return anneal_hi + (anneal_lo - anneal_hi) * frac

    p_init = None
    if bandit:
        e_l, c_l = jnp.meshgrid(
            jnp.asarray(ad["mult_levels"] if ad["arms"] == "bandit" else (0.0,)),
            jnp.asarray(ad["cr_levels"]),
            indexing="ij",
        )
        arm_e, arm_cr = e_l.ravel(), c_l.ravel()
    elif fixed:
        fa = jnp.asarray(ad["fixed_arms"])  # rows (e, cr, weight)
        arm_e, arm_cr, p_init = (
            fa[:, 0],
            fa[:, 1],
            (fa[:, 2] / fa[:, 2].sum())[None],
        )
    else:
        arm_e, arm_cr = jnp.zeros(1), jnp.full(1, cr)
    # clustering: every combination in two scopes, donors from all of D (first
    # half) or from the cluster of the point (second half)
    if clustering:
        A0 = arm_e.size
        arm_e = jnp.concatenate([arm_e, arm_e])
        arm_cr = jnp.concatenate([arm_cr, arm_cr])
        if p_init is not None:
            p_init = jnp.concatenate([p_init, p_init], axis=1) / 2
        arm_scope = jnp.arange(2 * A0) >= A0
    A = arm_e.size
    B = ad["buckets"] if (ad["local"] and bandit) else 1  # scale buckets of the bandit
    rm_target = ad["rm_target"] or (0.15 if d >= 50 else 0.25)
    if prior_transform is None:
        loglike_u = loglike
    else:

        def loglike_u(u):
            return loglike(prior_transform(u))

    vloglike = jax.vmap(loglike_u)  # one call evaluates the K points of a step
    ranks = N - jnp.arange(K)  # n_j of the j-th removal of an iteration
    max_dead = max_dead or 600 * N
    max_iter = max_iter or max(1, (max_dead - N) // K)
    buf = max_iter * K + N  # all dead points plus the final live points
    dims = jnp.arange(d)
    bar = []  # Progress object of the current run (empty: no display)

    def _report(it, logz, logx, gap):
        # host callback; silent in `batched` (no bar)
        if bar:
            bar[0].update(it, logz, logx, gap)

    def cond(s):
        """Continue while ln(Z + Z_live) - ln Z > dlogz and the buffer has room."""
        # Z_live = mean live L times X
        live = logsumexp(s.logl) - jnp.log(N) + s.logx
        return (s.it < max_iter) & (jnp.logaddexp(s.logz, live) - s.logz > dlogz)

    def body(s):
        """One iteration: remove the K lowest points and replace them by K new ones.

        body(s: _State) -> _State
        """
        # the clustering key kc is split off only when clustering is on
        key, kp, ks, kw = random.split(s.key, 4)

        # sorted by ln L: dead = rows[:K], survivors = rows[K:]
        order = jnp.argsort(s.logl)
        u, logl = s.u[order], s.logl[order]
        dead_logl = logl[:K]
        lstar = dead_logl[-1]
        # survivors split at random into the clones C and the donors D (H each)
        pick = _split_survivors(kp, S, K, H)
        pool, lpool = u[pick], logl[pick]  # (H, 2, d), (H, 2)
        clone, donor, lclone = pool[:, 0], pool[:, 1], lpool[:, 0]

        if clustering:
            # clusters of the 2H survivors, donors grouped by cluster (as in
            # nestde.sampler)
            rawpool = pool.reshape(2 * H, d)
            labels_flat = _hillvalley_labels(rawpool, vloglike, lstar)
            ast = _affine_stats(rawpool, labels_flat)
            labels = labels_flat.reshape(H, 2)
            clone_label, donor_label = labels[:, 0], labels[:, 1]
            counts = jnp.zeros((2 * H,), jnp.int32).at[donor_label].add(1)
            offsets = jnp.cumsum(counts) - counts
            cluster_order = jnp.argsort(donor_label)

        # evidence of this batch: X shrinks along the sorted removals
        dlogx, logw = _dlogx_and_logw(dead_logl, ranks)
        logz = jnp.logaddexp(s.logz, logsumexp(logw + s.logx))
        logx = s.logx + dlogx.sum()
        z = jnp.zeros_like(s.it)  # index dtype must match it * K under x64
        # buffer row: it, or it - it0 within a segment
        row = s.it if s.it0 is None else s.it - s.it0
        # store the dead points and their n_j (contiguous slices)
        dead_u = lax.dynamic_update_slice(s.dead_u, u[:K], (row * K, z))
        dead_ll = lax.dynamic_update_slice(s.dead_logl, dead_logl, (row * K,))
        dead_n = lax.dynamic_update_slice(s.dead_n, ranks, (row * K,))

        if clustering:
            # starting points: a systematic sample of C sorted by cluster, so that
            # each cluster gets K times its share of C
            pos = (jnp.arange(K) + random.uniform(ks)) / K
            clone_order = jnp.argsort(clone_label)
            start = clone_order[jnp.minimum((pos * H).astype(jnp.int32), H - 1)]
        else:
            start = random.randint(ks, (K,), 0, H)  # random points of C
        x0, l0 = clone[start], lclone[start]
        # single precision (dtype at tracing): avoid cancellation and TF32 below
        low_precision = jnp.finfo(x0.dtype).bits < 64

        # scale l^2 = ref2: median squared distance from a starting point to its
        # nearest donor; it depends on the survivors only, so the moves stay valid
        def nn_d2(xs_):
            """Squared distance from each point of xs_ (P, d) to its nearest donor."""
            if not low_precision:
                sq = (xs_**2).sum(1)[:, None] + (donor**2).sum(1)[None]
                d2 = sq - 2.0 * xs_ @ donor.T
                return jnp.min(d2, axis=1)
            # nearest donor from centered full-precision products, then direct distance
            c = donor.mean(0)
            xc, dc = xs_ - c, donor - c
            prod = jnp.matmul(xc, dc.T, precision=lax.Precision.HIGHEST)
            d2 = (xc**2).sum(1)[:, None] + (dc**2).sum(1)[None] - 2.0 * prod
            nearest = donor[jnp.argmin(d2, axis=1)]
            return jnp.sum((xs_ - nearest) ** 2, axis=1)

        ref2 = jnp.maximum(jnp.median(nn_d2(x0[:P])), 1e-30)
        if ad["local"]:
            # per-point scale: distance of the starting point to its nearest donor
            ref2_w = jnp.maximum(nn_d2(x0), 1e-30)
            edges = jnp.quantile(ref2_w, jnp.arange(1, B) / B)
            bucket = jnp.searchsorted(edges, ref2_w)  # scale bucket 0..B-1 per point
        else:
            ref2_w = jnp.full(K, ref2)
            bucket = jnp.zeros(K, s.it.dtype)
        inv_ref2 = 1.0 / ref2_w
        # jitter: relative to l, or the absolute `sigma`
        sig = ad["jitter"] * jnp.sqrt(ref2 / d) if ad["jitter"] is not None else sigma
        # (K, A): probabilities of each point's bucket, fixed in this iteration
        logp = jnp.log(s.arm_p)[bucket]

        def step(carry, xs):
            """One DE move of the K points, accepted inside the hypercube if L > L*.

            step(carry, xs) -> (carry, None), carry = (u (K, d), ln L (K,), counters),
            xs = (donors (2, K), mask (K, d), gamma (K,), jitter (K, d), arm, jump)
            """
            x, ll, nacc, racc, nprop, nw, jp, ja, c = carry
            ab, mask, g, eps, arm, isj = xs  # arm: index bucket * A + combination
            if clustering:
                # ab = (global donors (2, K), uniforms (6, K)); c: labels of x
                ab_g, uu = ab
                prop, target, check, logacc, can = _mixed_proposal(
                    x, c, arm_scope[arm % A], ab_g, uu, mask, g, eps, isj, donor,
                    (counts, offsets, cluster_order), ast,
                )
                dx = prop - x
                tests = (target, check, logacc, can, uu)
            else:
                tests = None
                dd = donor[ab]  # (2, K, d): donors a and b
                # u' = u + m * (gamma (u_a - u_b) + sigma xi)
                dx = mask * (g[:, None] * (dd[0] - dd[1]) + eps)
                prop = x + dx
            # zero prior mass outside the hypercube
            inside = jnp.all((prop > 0.0) & (prop < 1.0), axis=1)
            # clipped, so that loglike never sees a point outside (rejected anyway)
            lp = vloglike(jnp.clip(prop, 0.0, 1.0))
            # the NS constraint replaces the DE selection; nan compares False
            ok = inside & (lp > lstar)
            if tests is not None:  # clustering
                # label check where the kernel needs it; MH on the det ratio
                target, check, logacc, can, uu = tests
                lab = _nearest_label(prop, ast)
                ok = (
                    ok
                    & can
                    & (~check | (lab == target))
                    & (jnp.log(uu[3]) < logacc)
                )
                c = jnp.where(ok, lab, c)
            # reward: accepted |du|^2 / l^2 per combination (gamma = 1 jumps excluded)
            r = jnp.where(ok, jnp.sum(dx * dx, axis=1) * inv_ref2, 0.0)
            # gamma = 1 proposals (and affine jumps) are not rewarded; (K, B * A)
            oh = jax.nn.one_hot(arm, B * A, dtype=r.dtype) * (~isj)[:, None]
            if low_precision:  # reward sums with full-precision products (no TF32)
                rsum = jnp.matmul(oh.T, r, precision=lax.Precision.HIGHEST)
            else:
                rsum = oh.T @ r
            return (
                jnp.where(ok[:, None], prop, x),
                jnp.where(ok, lp, ll),
                nacc + ok.sum(dtype=nacc.dtype),
                racc + rsum,
                nprop + oh.sum(0),
                nw + ok,
                jp + isj.sum(dtype=jp.dtype),
                ja + (ok & isj).sum(dtype=ja.dtype),
                c,
            ), None

        def run_block(carry, k):
            """Draw the random numbers of `csz` moves at once, then make the moves."""
            k0, k1, k2, k3, k4, k5, k6 = random.split(k, 7)
            # donors a != b, every ordered pair equally likely: a in 0..H-1, and
            # b = a + 1 + r mod H with r in 0..H-2
            ab = random.randint(k0, (csz, 2, K), 0, ab_max)
            ab = ab.at[:, 1].set((ab[:, 0] + 1 + ab[:, 1]) % H)
            if clustering:
                # and uniforms for the choices made in `step`
                ab = (ab, random.uniform(random.fold_in(k0, 1), (csz, 6, K)))
            # each proposal draws its combination from arm_p, independently of u
            arm = random.categorical(k3, logp, axis=-1, shape=(csz, K))  # in [0, A)
            # crossover mask: each coordinate moves with probability cr of the
            # combination, and one random coordinate always moves
            force = random.randint(k1, (csz, K), 0, d)
            mask = (random.uniform(k2, (csz, K, d)) < arm_cr[arm][..., None]) | (
                dims == force[..., None]
            )
            # gamma = 2**e 2.38 / sqrt(2 |m|), |m| = number of coordinates that move
            base = 2.38 / jnp.sqrt(2.0 * jnp.maximum(1.0, mask.sum(-1)))
            u4 = random.uniform(k4, (csz, K))
            if rm:
                e = s.cen + ad["rm_width"] * (2.0 * u4 - 1.0)  # window on log2 gamma
            elif anneal:
                e = s.cen + ad["anneal_width"] * (2.0 * u4 - 1.0)  # scheduled window
            elif bandit or fixed:
                e = arm_e[arm]  # exponent of the combination
            else:
                e = lo + (hi - lo) * u4  # arms="none": e ~ U(log2_gamma_range)
            isj = random.uniform(k5, (csz, K)) < ad["jump_prob"]  # gamma = 1 jumps
            g = jnp.where(isj, 1.0, base * jnp.exp2(e))
            eps = sig * random.normal(k6, (csz, K, d))
            flat = bucket[None, :] * A + arm  # statistics per (bucket, combination)
            xs = (ab, mask, g, eps, flat, isj)
            return lax.scan(step, carry, xs, unroll=unroll)[0]

        # blocks in this iteration, set by the previous ones (the 1e-4 absorbs the
        # rounding of exp(ln m))
        nblocks = jnp.ceil(jnp.exp(s.logm) / csz - 1e-4).astype(s.it.dtype)

        def wbody(c):
            """One block of moves, then the mean rank of the points (diagnostic)."""
            i, carry, curve = c
            carry = run_block(carry, random.fold_in(kw, i))
            # mean rank of the moving points among the survivors after this block
            rk = jnp.mean(jnp.searchsorted(logl[K:], carry[1])) / S
            return i + 1, carry, curve.at[i].set(rk)

        carry0 = (
            x0,
            l0,
            jnp.zeros_like(s.nacc),  # accepted moves of this iteration (< K steps)
            jnp.zeros(B * A),
            jnp.zeros(B * A),
            jnp.zeros(K, s.it.dtype),
            jnp.zeros((), s.it.dtype),
            jnp.zeros((), s.it.dtype),
            clone_label[start] if clustering else jnp.zeros(K, jnp.int32),
        )
        _, (x, ll, nacc, racc, nprop, nw, jprop, jacc, _), curve = lax.while_loop(
            lambda c: c[0] < nblocks,
            wbody,
            (jnp.zeros_like(s.it), carry0, jnp.full(cmax, jnp.nan)),
        )
        steps = nblocks * csz
        acc = nacc / (K * steps)
        # running total as nacc_hi * 2**30 + nacc, without integer overflow
        nacc_lo = s.nacc + nacc
        carry_hi = nacc_lo >= _LO
        nacc_hi = s.nacc_hi + carry_hi.astype(s.nacc_hi.dtype)
        nacc = jnp.where(carry_hi, nacc_lo - _LO, nacc_lo)
        # R = |u_end - u_start|^2 / l^2 of each point: how far the points moved
        Rw = jnp.sum((x - x0) ** 2, axis=1) * inv_ref2
        # mean over the points, or a low quantile with `local`
        R = jnp.quantile(Rw, ad["r_quantile"]) if ad["local"] else jnp.mean(Rw)
        # rank of each new point among the survivors: uniform for independent points
        rank = jnp.searchsorted(logl[K:], ll) / S
        bins = jnp.minimum((rank * NB).astype(s.it.dtype), NB - 1)
        rank_hist = s.rank_hist + jax.nn.one_hot(bins, NB).sum(0)
        stuck = jnp.mean(nw == 0)  # points with no accepted move
        # correlation of the start rank and the end rank of the points
        r0 = (pick[start, 0] - K) / S  # start ranks among the survivors
        rc0, rc1 = r0 - r0.mean(), rank - rank.mean()
        rho = jnp.sum(rc0 * rc1) / jnp.sqrt(jnp.sum(rc0**2) * jnp.sum(rc1**2) + 1e-30)

        if ad["steps"]:
            # steer ln(steps) towards R = R_star, with clipped updates
            upd = ad["eta"] * jnp.clip(
                jnp.log(ad["R_star"] / jnp.maximum(R, 1e-30)), -0.4, 0.4
            )
            logm = jnp.clip(s.logm + upd, jnp.log(m_min), jnp.log(m_max))
        else:
            logm = s.logm
        if bandit:
            # reward = sum of accepted |du|^2 / l^2 per proposal, for combinations
            # proposed at least n_min times; moving average; p ~ reward**kappa + eps
            racc, nprop = racc.reshape(B, A), nprop.reshape(B, A)
            use = nprop >= ad["n_min"]
            r_new = racc / jnp.maximum(nprop, 1.0)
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
            # guard: degenerate scale or non-finite values -> keep the previous values
            update_ok = (
                jnp.all(jnp.isfinite(ref2_w) & (ref2_w > 1e-30))
                & jnp.all(jnp.isfinite(rew))
                & jnp.all(jnp.isfinite(pw))
                & jnp.all(jnp.isfinite(arm_p))
            )
            rew = jnp.where(update_ok, rew, s.rew)
            seen = jnp.where(update_ok, seen, s.seen)
            arm_p = jnp.where(update_ok, arm_p, s.arm_p)
        else:
            rew, seen, arm_p = s.rew, s.seen, s.arm_p
        # "rm": move the window of log2 gamma towards the target acceptance;
        # "anneal": the scheduled center
        if rm:
            cen = jnp.clip(s.cen + ad["rm_gain"] * (acc - rm_target), -6.0, 1.0)
        elif anneal:
            cen = anneal_center(s.it + 1)
        else:
            cen = s.cen

        if progress:
            # convergence gap of the new state, as tested by `cond`
            live = logsumexp(jnp.concatenate([ll, logl[K:]])) - jnp.log(N) + logx
            jax.debug.callback(
                _report, s.it + 1, logz, logx, jnp.logaddexp(logz, live) - logz
            )

        # new points first, as in the sorted layout of the next iteration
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
            d_jump=s.d_jump.at[s.it].set(
                jnp.where(jprop > 0, jacc / jnp.maximum(jprop, 1), jnp.nan)
            ),
            rank_hist=rank_hist,
            nacc_hi=nacc_hi,
            it0=s.it0,
        )

    def _init_state(key, rows, it0):
        """Initial state: N uniform points and a dead-point buffer of `rows` rows."""
        k_init, k_run = random.split(key)
        u0 = random.uniform(k_init, (N, d))
        l0 = vloglike(u0)
        zero = jnp.zeros(())
        return _State(
            key=k_run,
            u=u0,
            logl=l0,
            logx=zero,
            logz=-jnp.inf * jnp.ones(()),
            it=jnp.zeros((), jnp.int32),
            nacc=jnp.zeros((), jnp.int32),
            tsteps=jnp.zeros((), jnp.int32),
            dead_u=jnp.zeros((rows, d)),
            dead_logl=jnp.zeros(rows),
            dead_n=jnp.ones(rows, ranks.dtype),
            arm_p=(
                jnp.full((B, A), 1.0 / A)
                if p_init is None
                else jnp.tile(p_init, (B, 1))
            ),
            rew=jnp.zeros((B, A)),
            seen=jnp.zeros((B, A), bool),
            logm=jnp.log(m0),
            cen=anneal_center(0) if anneal else jnp.zeros(()),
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
            d_jump=jnp.full(max_iter, jnp.nan),
            rank_hist=jnp.zeros(NB),
            nacc_hi=jnp.zeros((), jnp.int32),
            it0=it0,
        )

    def _flush(s):
        """Remove the final live points as one batch with n_j = N, ..., 1."""
        order = jnp.argsort(s.logl)
        n_live = N - jnp.arange(N)
        _, logw = _dlogx_and_logw(s.logl[order], n_live)
        logz = jnp.logaddexp(s.logz, logsumexp(logw + s.logx))
        return s.u[order], s.logl[order], n_live, logz

    def _diag(s):
        """Per-iteration diagnostics of the state s."""
        return dict(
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
            jump_acc=s.d_jump,
            rank_hist=s.rank_hist,
        )

    def core(key):
        """One run: key -> padded buffers (u, logl, n), logz, counters, diagnostics."""
        s = lax.while_loop(cond, body, _init_state(key, buf, None))
        u_f, l_f, n_live, logz = _flush(s)
        off = s.it * K
        z = jnp.zeros_like(off)
        return (
            lax.dynamic_update_slice(s.dead_u, u_f, (off, z)),
            lax.dynamic_update_slice(s.dead_logl, l_f, (off,)),
            lax.dynamic_update_slice(s.dead_n, n_live, (off,)),
            logz,
            s.it,
            s.nacc,
            s.nacc_hi,
            s.tsteps,
            _diag(s),
        )

    core_jit = jax.jit(core)

    def wrap(u, logl, n, logz, it, nacc, nacc_hi, tsteps, diag):
        """Trim the buffers on the host, add summary diagnostics, return a Result."""
        stop = "max_dead" if int(it) >= max_iter else "dlogz"
        if stop == "max_dead":
            _warn_max_dead()
        it_ = int(it)
        hist = diag["rank_hist"]
        diag = {k: v[:it_] for k, v in diag.items() if k != "rank_hist"}
        diag["rank_hist"] = hist
        # KS distance of the rank histogram from uniform, and a threshold with
        # n_eff = iterations min(K, H)
        cdf = jnp.cumsum(hist) / jnp.maximum(hist.sum(), 1.0)
        diag["ks"] = jnp.max(jnp.abs(cdf - jnp.arange(1, NB + 1) / NB))
        diag["ks_thr"] = 1.5 * 1.36 / jnp.sqrt(jnp.maximum(it_ * min(K, H), 1))
        # fraction of iterations with R < R_star / 2 (at the largest steps with `steps`)
        low = diag["R"] < 0.5 * ad["R_star"]
        if ad["steps"]:
            low = low & (diag["steps"] >= m_max - csz)
        diag["d3_frac"] = jnp.mean(low) if it_ else jnp.zeros(())
        diag["stuck_frac"] = jnp.mean(diag["stuck"]) if it_ else jnp.zeros(())
        # rank drift: mean rank after half the blocks minus after the last block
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
            warnings.warn("the steps were at m_max in more than 25% of the iterations")
        if bool(diag["under_mixed"]):
            warnings.warn(
                "under-mixing diagnostics fired (insertion-rank KS or low R): ln Z may "
                "be biased high, with a too-small error; try more nsteps"
            )
        size = it_ * K + N
        # exact counts as Python ints
        nacc_total = int(nacc_hi) * _LO + int(nacc)
        neval = int(tsteps) * K + it_ * hv_evals
        return Result(
            u[:size], logl[:size], n[:size], logz, it, nacc_total, neval, diag, stop
        )

    # `segment`: the same loop, `segment` iterations at a time from the carried state;
    # the dead points go to the host after each segment, and the state is donated so
    # that its buffers are reused
    seg_rows = (segment or 1) * K
    init_jit = jax.jit(lambda key: _init_state(key, seg_rows, jnp.zeros((), jnp.int32)))

    def _run_segment(s):
        """Run up to `segment` iterations from the state s."""
        s = s._replace(it0=s.it)
        end = jnp.minimum(s.it + segment, max_iter)
        return lax.while_loop(lambda c: cond(c) & (c.it < end), body, s)

    segment_jit = jax.jit(_run_segment, donate_argnums=0)
    flush_jit = jax.jit(_flush)

    def run_segmented(key):
        """One run with the dead points kept in host memory (numpy arrays)."""
        assert segment is not None
        s = init_jit(key)
        # host buffers, filled segment by segment
        hu = np.empty((buf, d), np.asarray(s.dead_u).dtype)
        hl = np.empty(buf, np.asarray(s.dead_logl).dtype)
        hn = np.empty(buf, np.asarray(ranks).dtype)
        r1 = 0
        while True:
            it_before = int(s.it)
            s = segment_jit(s)
            it_after = int(s.it)
            r0, r1 = it_before * K, it_after * K
            hu[r0:r1] = np.asarray(s.dead_u)[: r1 - r0]
            hl[r0:r1] = np.asarray(s.dead_logl)[: r1 - r0]
            hn[r0:r1] = np.asarray(s.dead_n)[: r1 - r0]
            if it_after - it_before < segment or it_after >= max_iter:
                break
        u_f, l_f, n_live, logz = flush_jit(s)
        size = it_after * K + N
        hu[r1:size], hl[r1:size], hn[r1:size] = (
            np.asarray(u_f),
            np.asarray(l_f),
            np.asarray(n_live),
        )
        return wrap(hu, hl, hn, logz, s.it, s.nacc, s.nacc_hi, s.tsteps, _diag(s))

    def run(key):
        """One run: key -> Result (not jittable: the output is trimmed on the host)."""
        if progress:
            bar[:] = [Progress(N, K, m0, dlogz)]
        if segment:
            res = run_segmented(key)
        else:
            out = core_jit(key)
            jax.block_until_ready(out)
            res = wrap(*out)
        if progress:
            bar.pop().close()
        return res

    batched_jit = jax.jit(jax.vmap(core))

    def batched(keys):
        """R independent runs in one compiled call: keys (R,) -> list of R Results.

        All runs iterate until the last one has converged; the extra dead points are
        valid.  `segment` is not used.  Combine the runs with `merge`.
        """
        out = batched_jit(keys)
        return [wrap(*jax.tree.map(lambda o: o[i], out)) for i in range(keys.shape[0])]

    run.batched = batched
    return run


def merge(results) -> Result:
    """Merge independent runs into one run with more live points.

    merge(results) -> Result

    results   : list of R Results   independent runs, e.g. from run.batched
    -> Result                       the dead points of all runs in ascending ln L, with
                                    n_j = sum over runs of their live points at that L
    The merged logz is nan: use `evidence`.  Ref: Skilling (2006); Higson et al. (2019).
    The merged stop_reason is "max_dead" if any run hit the buffer limit.
    Example:
        res = merge(run.batched(jax.random.split(jax.random.key(0), 4)))
    """
    u, logl, n = _merge_points(results)
    return Result(
        u=u,
        logl=logl,
        n=n,
        logz=jnp.nan,
        niter=jnp.stack([r.niter for r in results]).sum(),
        nacc=sum(int(r.nacc) for r in results),  # Python ints: no overflow
        neval=sum(int(r.neval) for r in results),
        stop_reason=_merged_stop_reason(results),
    )
