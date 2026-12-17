"""Oracle-partition experiment: per-cell nested sampling with DE restricted to the cell.

Question: given the TRUE mode partition (an oracle), does running one independent
nested-sampling run per cell (own live points, own threshold, own shrinkage counts) with
DE donors and clones restricted to the cell gain anything over the global sampler
(``denest.sampler``) in mode weights, acceptance or evaluations?  See
docs/ORACLE_CELLS.md for the results and docs/CLUSTERING_SURVEY.md for the design.

Method (exactness): for ANY fixed partition of the prior into cells with prior masses
p_c, Z = sum_c p_c Z_c, where Z_c is the evidence of the cell's own nested-sampling run
on the prior restricted to the cell.  Each cell run needs (i) uniform initial points in
the cell (rejection from the cube prior), (ii) replacements uniform in
{x in cell, L > L*_c}: a proposal is accepted iff inside the cube AND label(x') == c AND
L(x') > L*_c, and (iii) its own shrinkage counts n_j = N_c - j + 1.  The cells are
vmapped in lockstep (static shapes, leading axis C); a finished cell is masked.

Three samplers live here:
  make_cell_sampler        independent per-cell runs (the exact scheme above)
  make_restricted_sampler  CONTROL: one global run (shared threshold, global clones)
  whose
                           donors come from the clone's cell and whose cross-cell
                           proposals are rejected (separates acceptance from weights)
  denest.sampler           the global baseline

Run:  python benchmarks/oracle_cells.py --exp mixture --seeds 8
"""

import argparse
import json
import time
from pathlib import Path
from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp
from jax import lax, random
from jax.scipy.special import logsumexp

import _path  # noqa: F401  (makes denest importable from a checkout)
from denest import sampler as dn

jax.config.update("jax_enable_x64", True)


# ------------------------------------------------------------------ partitions
def voronoi_labels(centres):
    """label(x): (n, d) -> (n,) index of the nearest centre (Euclidean Voronoi cell)."""
    c2 = jnp.sum(centres**2, axis=1)

    def label(x):
        # |x - c|^2 = |x|^2 - 2 x.c + |c|^2; |x|^2 is common to all centres
        return jnp.argmin(c2[None, :] - 2.0 * x @ centres.T, axis=1)

    return label


def grid_edges_labels(edges):
    """Product grid with the given interior cell edges (same in every dimension).

    Returns (label, ncells_per_dim); label(x) = sum_i k_i * (n_edges+1)**i.
    """
    e = jnp.asarray(edges)
    k = e.size + 1

    def label(x):
        cell = jnp.searchsorted(e, x, side="right")  # (n, d) in [0, k-1]
        return jnp.sum(cell * k ** jnp.arange(x.shape[1]), axis=1)

    return label, k


def prior_mass(label, ncells, ndim, key, n=4_000_000, block=100_000):
    """Monte Carlo prior mass of every cell (no likelihood calls).

    Returns (p, p_err) with binomial errors.  Cells with zero hits get p = 0.
    """

    def count(_, k):
        return None, jnp.bincount(
            label(random.uniform(k, (block, ndim))), length=ncells
        )

    _, counts = lax.scan(count, None, random.split(key, n // block))
    p = counts.sum(0) / (block * (n // block))
    return p, jnp.sqrt(p * (1 - p) / n)


# ------------------------------------------------------------------ cell sampler
class CellState(NamedTuple):
    """Loop carry; every leaf has a leading cell axis C."""

    key: jax.Array
    u: jax.Array  # (C, N, d) live points
    logl: jax.Array  # (C, N)
    logx: jax.Array  # (C,) log prior volume of the cell's run (1 = whole cell)
    logz: jax.Array  # (C,) cell log evidence of the dead points
    it: jax.Array  # (C,) iterations done by each cell
    nacc: jax.Array  # (C,)
    dead_u: jax.Array  # (C, buf, d)
    dead_logl: jax.Array  # (C, buf)
    dead_n: jax.Array  # (C, buf)


class CellResult(NamedTuple):
    """Padded per-cell dead points (+ flushed live set); valid rows < size[c]."""

    u: jax.Array  # (C, buf, d)
    logl: jax.Array  # (C, buf)
    n: jax.Array  # (C, buf) points alive in the cell when each point died
    size: jax.Array  # (C,) number of valid rows
    logp: jax.Array  # (C,) log prior mass of each cell
    logz_cell: jax.Array  # (C,) mean-shrinkage cell evidence
    niter: jax.Array  # (C,)
    nacc: jax.Array  # (C,) accepted DE moves
    neval: jax.Array  # () likelihood evaluations of active cells (excl. initial set)
    lockstep_evals: jax.Array  # () evaluations paid under vmap (finished cells masked)
    init_ok: jax.Array  # () all cells got enough uniform initial points


def _dlogx_and_logw(logl, n):
    """Mean shrinkage step and log-weight relative to the volume before each death."""
    dlogx = -1.0 / n
    logx_prev = jnp.cumsum(dlogx) - dlogx
    return dlogx, logl + logx_prev + jnp.log(-jnp.expm1(dlogx))


def make_cell_sampler(
    loglike: Callable,
    ndim: int,
    label: Callable,
    ncells: int,
    logp: jax.Array,
    nlive_cell: int,
    nbatch: int = None,
    nsteps: int = None,
    cr: float = 0.9,
    sigma: float = 1e-4,
    log2_gamma_range: tuple = (-3.0, 1.0),
    jump_prob: float = 0.1,
    dlogz: float = 0.1,
    max_iter: int = 600,
    init_factor: float = 1.6,
):
    """Build run(key) -> CellResult: C independent nested-sampling runs in lockstep.

    Args: `label` maps (n, d) -> (n,) cell index in [0, ncells); `logp` (C,) log prior
    masses (cells with p = 0 must be dropped by the caller); `nlive_cell` live points
    per
    cell; `nbatch` deletions per iteration and cell (default nlive_cell // 2); `dlogz`
    is
    split as dlogz / C per cell, so that the total truncation stays below dlogz.
    Returns run.  Caveat: initial points come from a static-size rejection pool of about
    `init_factor * N / p_min`, so tiny cells are expensive to initialise (no likelihood
    evaluations are wasted on the rejected points).
    """
    N, K, d, C = nlive_cell, nbatch or nlive_cell // 2, ndim, ncells
    m = nsteps or 2 * d + 8
    S = N - K
    H = S // 2  # clone half / donor half
    if H < 2:
        raise ValueError(f"need nlive_cell - nbatch >= 4 survivors, got {S}")
    lo, hi = log2_gamma_range
    gamma0 = 2.38 / jnp.sqrt(2.0 * jnp.maximum(1.0, cr * d))
    vloglike = jax.vmap(loglike)
    ranks = N - jnp.arange(K)
    buf = max_iter * K + N
    dims = jnp.arange(d)
    cids = jnp.arange(C)
    cap = max(1, 4_000_000 // (K * d * C))
    chunk = max(c for c in range(1, min(m, cap) + 1) if m % c == 0)
    pool = int(init_factor * N / float(jnp.exp(logp).min())) + 4 * N  # rejection pool

    def init_cell(key, c):
        # uniform prior draws, keep the first N that fall in cell c (label == c)
        x = random.uniform(key, (pool, d))
        match = label(x) == c
        return x[jnp.argsort(~match, stable=True)[:N]], match.sum() >= N

    def active(s):
        # cell c is still needed while its remaining mass p_c * mean(L) * X_c can move
        # the running total evidence (dead points of all cells) by more than dlogz / C
        logz_tot = logsumexp(logp + s.logz)
        live = logsumexp(s.logl, axis=1) - jnp.log(N) + s.logx + logp
        gain = jnp.logaddexp(logz_tot, live) - logz_tot
        return (s.it < max_iter) & (gain > dlogz / C)

    def cell_body(s, c):
        """One NS iteration of one cell; s has no leading axis here (vmapped)."""
        key, kp, ks, kw = random.split(s.key, 4)
        order = jnp.argsort(s.logl)
        u, logl = s.u[order], s.logl[order]
        dead_logl = logl[:K]
        lstar = dead_logl[-1]
        pl = u[K : K + 2 * H].reshape(H, 2, d)
        lpl = logl[K : K + 2 * H].reshape(H, 2)
        p = random.randint(kp, (), 0, 2)
        clone, donor, lclone = pl[:, p], pl[:, 1 - p], lpl[:, p]

        dlogx, logw = _dlogx_and_logw(dead_logl, ranks)
        logz = jnp.logaddexp(s.logz, logsumexp(logw + s.logx))
        logx = s.logx + dlogx.sum()
        z = jnp.zeros_like(s.it)
        dead_u = lax.dynamic_update_slice(s.dead_u, u[:K], (s.it * K, z))
        dead_ll = lax.dynamic_update_slice(s.dead_logl, dead_logl, (s.it * K,))
        dead_n = lax.dynamic_update_slice(s.dead_n, ranks, (s.it * K,))
        start = random.randint(ks, (K,), 0, H)

        def step(carry, xs):
            x, ll, nacc = carry
            ab, mask, g, eps = xs
            dd = donor[ab]
            prop = x + mask * (g[:, None] * (dd[0] - dd[1]) + eps)
            inside = jnp.all((prop > 0.0) & (prop < 1.0), axis=1)
            lp = vloglike(jnp.clip(prop, 0.0, 1.0))
            # the cell constraint: a walker may not leave its cell (keeps the target
            # uniform on {cell, L > L*}); NS constraint replaces DE selection
            ok = inside & (label(prop) == c) & (lp > lstar)
            return (
                jnp.where(ok[:, None], prop, x),
                jnp.where(ok, lp, ll),
                nacc + ok.sum(dtype=nacc.dtype),
            ), None

        def draw_chunk(carry, k):
            k0, k1, k2, k3, k4, k5 = random.split(k, 6)
            ab = random.randint(k0, (chunk, 2, K), 0, H)
            ab = ab.at[:, 1].set((ab[:, 0] + 1 + ab[:, 1] % (H - 1)) % H)
            force = random.randint(k1, (chunk, K), 0, d)
            mask = (random.uniform(k2, (chunk, K, d)) < cr) | (dims == force[..., None])
            g = gamma0 * jnp.exp2(random.uniform(k3, (chunk, K), minval=lo, maxval=hi))
            g = jnp.where(random.uniform(k4, (chunk, K)) < jump_prob, 1.0, g)
            eps = sigma * random.normal(k5, (chunk, K, d))
            return lax.scan(step, carry, (ab, mask, g, eps))

        (x, ll, nacc), _ = lax.scan(
            draw_chunk,
            (clone[start], lclone[start], s.nacc),
            random.split(kw, m // chunk),
        )
        return CellState(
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

    def body(s):
        act = active(s)
        new = jax.vmap(cell_body)(s, cids)

        def keep(a, b):  # finished cells keep their old state
            return jnp.where(act.reshape((-1,) + (1,) * (a.ndim - 1)), a, b)

        # the dead buffers are written for every cell: a finished cell writes at its
        # (unchanged) offset it * K, which the final flush overwrites, so no masking
        # of the big arrays is needed
        return CellState(
            key=new.key,
            u=keep(new.u, s.u),
            logl=keep(new.logl, s.logl),
            logx=keep(new.logx, s.logx),
            logz=keep(new.logz, s.logz),
            it=keep(new.it, s.it),
            nacc=keep(new.nacc, s.nacc),
            dead_u=new.dead_u,
            dead_logl=new.dead_logl,
            dead_n=new.dead_n,
        )

    def flush_cell(s):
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
        )

    def core(key):
        k_init, k_run = random.split(key)
        u0, ok = jax.vmap(init_cell)(random.split(k_init, C), cids)
        s = CellState(
            key=random.split(k_run, C),
            u=u0,
            logl=jax.vmap(vloglike)(u0),
            logx=jnp.zeros(C),
            logz=jnp.full(C, -jnp.inf),
            it=jnp.zeros(C, jnp.int32),
            nacc=jnp.zeros(C, jnp.int32),
            dead_u=jnp.zeros((C, buf, d)),
            dead_logl=jnp.zeros((C, buf)),
            dead_n=jnp.ones((C, buf), ranks.dtype),
        )
        s = lax.while_loop(lambda t: jnp.any(active(t)), body, s)
        dead_u, dead_ll, dead_n, logz_cell = jax.vmap(flush_cell)(s)
        return CellResult(
            u=dead_u,
            logl=dead_ll,
            n=dead_n,
            size=s.it * K + N,
            logp=logp,
            logz_cell=logz_cell,
            niter=s.it,
            nacc=s.nacc,
            neval=(s.it * K * m).sum(),
            lockstep_evals=s.it.max() * C * K * m,
            init_ok=ok.all(),
        )

    core_jit = jax.jit(core)

    def run(key):
        res = core_jit(key)
        if not bool(res.init_ok):
            raise RuntimeError(
                "rejection pool too small for some cell: raise init_factor"
            )
        if int(res.niter.max()) >= max_iter:
            print("warning: max_iter reached in some cell; evidence is a lower bound")
        return res

    return run


# ------------------------------------------------------------------ postprocessing
def _valid(res):
    return jnp.arange(res.logl.shape[1])[None, :] < res.size[:, None]


def evidence(res: CellResult, key=None, nsim: int = 200):
    """(logZ, err): total log evidence sum_c p_c Z_c.

    With a key, shrinkage is sampled independently in every cell, so the error bar
    covers
    the volume noise of all cells; without, mean shrinkage and err = nan.  The Monte
    Carlo
    error of the prior masses p_c is NOT included (see prior_mass).
    """
    valid = _valid(res)

    def cell_logz(dlogx):  # (C, buf) shrinkage steps -> (C,) cell evidences
        dlogx = jnp.where(valid, dlogx, 0.0)
        logx_prev = jnp.cumsum(dlogx, axis=1) - dlogx
        logw = res.logl + logx_prev + jnp.log(-jnp.expm1(dlogx))
        return logsumexp(jnp.where(valid, logw, -jnp.inf), axis=1)

    if key is None:
        lz = logsumexp(res.logp + cell_logz(-1.0 / res.n))
        return lz, jnp.nan

    def one(k):
        dlogx = jnp.log(random.uniform(k, res.logl.shape)) / res.n
        return logsumexp(res.logp + cell_logz(dlogx))

    lz = lax.map(one, random.split(key, nsim))
    return lz.mean(), lz.std()


def point_logweights(res: CellResult):
    """(C, buf) posterior log-weights (mean shrinkage, incl. cell prior mass), -inf
    pad."""
    valid = _valid(res)
    dlogx = jnp.where(valid, -1.0 / res.n, 0.0)
    logx_prev = jnp.cumsum(dlogx, axis=1) - dlogx
    logw = res.logl + logx_prev + jnp.log(-jnp.expm1(dlogx)) + res.logp[:, None]
    return jnp.where(valid, logw, -jnp.inf)


def posterior(res: CellResult, key, nsamples: int = 20000):
    """Equally weighted posterior samples (systematic resampling) and the ESS."""
    logw = point_logweights(res).ravel()
    w = jnp.exp(logw - logsumexp(logw))
    pos = (jnp.arange(nsamples) + random.uniform(key)) / nsamples
    idx = jnp.minimum(jnp.searchsorted(jnp.cumsum(w), pos), w.size - 1)
    return res.u.reshape(-1, res.u.shape[-1])[idx], 1.0 / jnp.sum(w**2)


def cell_masses(res: CellResult):
    """Posterior mass of every cell: p_c Z_c / Z (mean shrinkage)."""
    lc = res.logp + res.logz_cell
    return jnp.exp(lc - logsumexp(lc))


# ------------------------------------------------------------------ control sampler
def make_restricted_sampler(
    loglike: Callable,
    ndim: int,
    label: Callable,
    ncells: int,
    nlive: int,
    nbatch: int = None,
    nsteps: int = None,
    cr: float = 0.9,
    sigma: float = 1e-4,
    log2_gamma_range: tuple = (-3.0, 1.0),
    jump_prob: float = 0.1,
    dlogz: float = 0.1,
    max_iter: int = 600,
):
    """CONTROL (not exact in general): global run, donors restricted to the clone's
    cell.

    One shared threshold and global clones, exactly like denest.sampler, except that a
    walker's donors are drawn from the survivors of its own cell (no clone/donor half
    split) and a proposal that changes the cell is rejected.  Returns run(key) ->
    denest.sampler.Result.  Cloning is still global, so mode-weight drift is not fixed;
    the point is to separate the acceptance effect from the weight effect.
    """
    N, K, d, C = nlive, nbatch or nlive // 2, ndim, ncells
    m = nsteps or 2 * d + 8
    S = N - K
    if S < 4:
        raise ValueError(f"need nlive - nbatch >= 4 survivors, got {S}")
    lo, hi = log2_gamma_range
    gamma0 = 2.38 / jnp.sqrt(2.0 * jnp.maximum(1.0, cr * d))
    vloglike = jax.vmap(loglike)
    ranks = N - jnp.arange(K)
    buf = max_iter * K + N
    dims = jnp.arange(d)
    cap = max(1, 4_000_000 // (K * d))
    chunk = max(c for c in range(1, min(m, cap) + 1) if m % c == 0)

    class State(NamedTuple):
        key: jax.Array
        u: jax.Array
        logl: jax.Array
        logx: jax.Array
        logz: jax.Array
        it: jax.Array
        nacc: jax.Array
        dead_u: jax.Array
        dead_logl: jax.Array
        dead_n: jax.Array

    def cond(s):
        live = logsumexp(s.logl) - jnp.log(N) + s.logx
        return (s.it < max_iter) & (jnp.logaddexp(s.logz, live) - s.logz > dlogz)

    def body(s):
        key, ks, kw = random.split(s.key, 3)
        order = jnp.argsort(s.logl)
        u, logl = s.u[order], s.logl[order]
        dead_logl = logl[:K]
        lstar = dead_logl[-1]
        surv, lsurv = u[K:], logl[K:]
        lab = label(surv)  # (S,)
        # survivors grouped by cell: perm sorts by label, [start, start + cnt) per cell
        perm = jnp.argsort(lab, stable=True)
        cnt = jnp.bincount(lab, length=C)
        cstart = jnp.cumsum(cnt) - cnt
        dlogx, logw = _dlogx_and_logw(dead_logl, ranks)
        logz = jnp.logaddexp(s.logz, logsumexp(logw + s.logx))
        logx = s.logx + dlogx.sum()
        z = jnp.zeros_like(s.it)
        dead_u = lax.dynamic_update_slice(s.dead_u, u[:K], (s.it * K, z))
        dead_ll = lax.dynamic_update_slice(s.dead_logl, dead_logl, (s.it * K,))
        dead_n = lax.dynamic_update_slice(s.dead_n, ranks, (s.it * K,))
        start = random.randint(ks, (K,), 0, S)  # global clone choice
        cw = lab[start]  # each walker's cell
        n_c, s_c = cnt[cw], cstart[cw]

        def step(carry, xs):
            x, ll, nacc = carry
            ua, ub, mask, g, eps = xs
            # donors: two distinct survivors of the walker's own cell
            ia = jnp.minimum((ua * n_c).astype(perm.dtype), n_c - 1)
            ib = (
                ia + 1 + jnp.minimum((ub * (n_c - 1)).astype(perm.dtype), n_c - 2)
            ) % n_c
            ia, ib = perm[s_c + ia], perm[s_c + jnp.where(n_c > 1, ib, ia)]
            prop = x + mask * (g[:, None] * (surv[ia] - surv[ib]) + eps)
            inside = jnp.all((prop > 0.0) & (prop < 1.0), axis=1)
            lp = vloglike(jnp.clip(prop, 0.0, 1.0))
            ok = inside & (label(prop) == cw) & (lp > lstar)
            return (
                jnp.where(ok[:, None], prop, x),
                jnp.where(ok, lp, ll),
                nacc + ok.sum(dtype=nacc.dtype),
            ), None

        def draw_chunk(carry, k):
            k0, k1, k2, k3, k4, k5 = random.split(k, 6)
            uu = random.uniform(k0, (2, chunk, K))
            force = random.randint(k1, (chunk, K), 0, d)
            mask = (random.uniform(k2, (chunk, K, d)) < cr) | (dims == force[..., None])
            g = gamma0 * jnp.exp2(random.uniform(k3, (chunk, K), minval=lo, maxval=hi))
            g = jnp.where(random.uniform(k4, (chunk, K)) < jump_prob, 1.0, g)
            eps = sigma * random.normal(k5, (chunk, K, d))
            return lax.scan(step, carry, (uu[0], uu[1], mask, g, eps))

        (x, ll, nacc), _ = lax.scan(
            draw_chunk,
            (surv[start], lsurv[start], s.nacc),
            random.split(kw, m // chunk),
        )
        return State(
            key=key,
            u=jnp.concatenate([x, surv]),
            logl=jnp.concatenate([ll, lsurv]),
            logx=logx,
            logz=logz,
            it=s.it + 1,
            nacc=nacc,
            dead_u=dead_u,
            dead_logl=dead_ll,
            dead_n=dead_n,
        )

    def core(key):
        k_init, k_run = random.split(key)
        u0 = random.uniform(k_init, (N, d))
        s = lax.while_loop(
            cond,
            body,
            State(
                key=k_run,
                u=u0,
                logl=vloglike(u0),
                logx=jnp.zeros(()),
                logz=jnp.full((), -jnp.inf),
                it=jnp.zeros((), jnp.int32),
                nacc=jnp.zeros((), jnp.int32),
                dead_u=jnp.zeros((buf, d)),
                dead_logl=jnp.zeros(buf),
                dead_n=jnp.ones(buf, ranks.dtype),
            ),
        )
        order = jnp.argsort(s.logl)
        off = s.it * K
        z = jnp.zeros_like(off)
        n_live = N - jnp.arange(N)
        return (
            lax.dynamic_update_slice(s.dead_u, s.u[order], (off, z)),
            lax.dynamic_update_slice(s.dead_logl, s.logl[order], (off,)),
            lax.dynamic_update_slice(s.dead_n, n_live, (off,)),
            s.it,
            s.nacc,
        )

    core_jit = jax.jit(core)

    def run(key):
        u, logl, n, it, nacc = core_jit(key)
        size = int(it) * K + N
        return dn.Result(u[:size], logl[:size], n[:size], jnp.nan, it, nacc, it * K * m)

    return run


# ------------------------------------------------------------------ scoring helpers
def mode_assignment(x, truth):
    """Index of the true mode with the largest responsibility, for each sample."""
    c, sig, lognorm = truth["centres"], truth["sigmas"], truth["lognorm"]
    if sig.ndim == 1:  # isotropic modes: one width per mode
        sig = sig[:, None]
    z = (x[:, None, :] - c[None]) / sig[None]
    return jnp.argmax(lognorm[None] - 0.5 * jnp.sum(z**2, -1), axis=1)


def tv_floor(weights, neff, key, reps=50):
    """Expected total-variation distance of `neff` iid draws from `weights`."""
    n = int(neff)

    def one(k):
        draws = random.categorical(k, jnp.log(weights), shape=(n,))
        return (
            0.5 * jnp.abs(jnp.bincount(draws, length=weights.size) / n - weights).sum()
        )

    return lax.map(one, random.split(key, reps)).mean()


def timed(run, keys):
    """Run over keys; return results and the mean wall time excluding the first call."""
    out, times = [], []
    for k in keys:
        t = time.time()
        r = run(k)
        jax.block_until_ready(r)
        times.append(time.time() - t)
        out.append(r)
    return out, (
        sum(times[1:]) / max(len(times) - 1, 1) if len(times) > 1 else times[0]
    )


def summarise(rows):
    """Mean and standard deviation over seeds for every numeric column."""
    out = {}
    for k in rows[0]:
        v = jnp.array([r[k] for r in rows], dtype=float)
        out[k] = (float(v.mean()), float(v.std()))
    return out


# ------------------------------------------------------------------ experiments
def score_global(res, p, key, truth_modes=None):
    k1, k2, k3 = random.split(key, 3)
    lz, err = dn.evidence(res, k1, 200)
    x, ess = dn.posterior(res, k2, 20000)
    row = dict(
        dz=float(lz - p.logz),
        z=float((lz - p.logz) / err),
        err=float(err),
        ess=float(ess),
        niter=float(res.niter),
        evals=float(res.neval),
        acc=float(res.nacc / res.neval),
    )
    if truth_modes is not None:
        w = truth_modes["weights"]
        got = jnp.bincount(mode_assignment(x, truth_modes), length=w.size) / x.shape[0]
        row["tv"] = float(0.5 * jnp.abs(got - w).sum())
        row["tv_floor"] = float(tv_floor(w, ess, k3))
    return row


def score_cells(res, p, key, truth_modes=None, match_cells=False):
    k1, k2, k3 = random.split(key, 3)
    lz, err = evidence(res, k1, 200)
    x, ess = posterior(res, k2, 20000)
    row = dict(
        dz=float(lz - p.logz),
        z=float((lz - p.logz) / err),
        err=float(err),
        ess=float(ess),
        niter=float(res.niter.max()),
        evals=float(res.neval),
        lockstep=float(res.lockstep_evals),
        acc=float(res.nacc.sum() / res.neval),
    )
    if truth_modes is not None:
        w = truth_modes["weights"]
        got = jnp.bincount(mode_assignment(x, truth_modes), length=w.size) / x.shape[0]
        row["tv"] = float(0.5 * jnp.abs(got - w).sum())
        row["tv_floor"] = float(tv_floor(w, ess, k3))
        if match_cells:  # cell c == mode c: read the weights off the cell evidences
            row["tv_cells"] = float(0.5 * jnp.abs(cell_masses(res) - w).sum())
    return row


def build_problem(name, d, modes):
    import hard_suite as hs

    if name == "mixture":
        return hs.mixture(d=d, m=modes)
    if name == "multiscale":
        import adapt_bench

        prob = adapt_bench.multiscale_problem(d)
        t = prob.truth
        sig = t["sigmas"][:, None] * jnp.ones((1, d))
        lognorm = jnp.log(t["weights"]) - jnp.sum(
            jnp.log(sig * jnp.sqrt(2 * jnp.pi)), 1
        )
        return prob._replace(truth=dict(t, lognorm=lognorm))
    if name == "eggbox":
        prob = hs.eggbox_pairs(pairs=1)
        return prob
    raise ValueError(name)


def print_table(title, table):
    print(f"\n=== {title}")
    cols = [
        "dz",
        "z",
        "err",
        "tv",
        "tv_floor",
        "tv_cells",
        "acc",
        "evals",
        "lockstep",
        "niter",
        "time",
    ]
    print(f"{'config':<30}" + "".join(f"{c:>15}" for c in cols))
    for name, s in table.items():
        cells = []
        for c in cols:
            if c in s:
                cells.append(f"{s[c][0]:>9.3g}±{s[c][1]:<5.2g}")
            else:
                cells.append(f"{'-':>15}")
        print(f"{name:<30}" + "".join(cells))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--exp",
        required=True,
        choices=["mixture", "multiscale", "eggbox", "mismatch", "restricted"],
    )
    ap.add_argument("--d", type=int, default=20)
    ap.add_argument("--modes", type=int, default=16)
    ap.add_argument("--nlive", default="1000,2000", help="comma list of TOTAL nlive")
    ap.add_argument("--steps-mult", default="3,4", help="comma list of nsteps / d")
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--batch-frac", type=float, default=0.5)
    ap.add_argument("--nlive-cell", type=int, default=0, help="extra: fixed N per cell")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    name = "mixture" if a.exp in ("mismatch", "restricted") else a.exp
    p = build_problem(name, a.d, a.modes)
    d = p.ndim
    truth = p.truth if name != "eggbox" else None
    keys = [random.key(1000 + s) for s in range(a.seeds)]
    skeys = [random.key(2000 + s) for s in range(a.seeds)]
    table = {}
    print(
        f"# {p.name} d={d} true logZ={p.logz:.4f} devices={jax.devices()}", flush=True
    )

    # ---- partitions
    if name == "eggbox":
        label, kpd = grid_edges_labels([0.1, 0.3, 0.5, 0.7, 0.9])
        ncells = kpd**d
        partitions = {"oracle-grid": (label, ncells, False)}
    elif a.exp == "mismatch":
        crand = random.uniform(random.key(7), (a.modes, d), minval=0.3, maxval=0.7)
        two = jnp.stack([jnp.full(d, 0.4), jnp.full(d, 0.6)])
        partitions = {
            "oracle-voronoi": (voronoi_labels(truth["centres"]), a.modes, True),
            "random-centres": (voronoi_labels(crand), a.modes, False),
            "two-cells": (voronoi_labels(two), 2, False),
        }
    else:
        partitions = {
            "oracle-voronoi": (voronoi_labels(truth["centres"]), a.modes, True)
        }

    for ntot in [int(v) for v in a.nlive.split(",")]:
        for sm in [float(v) for v in a.steps_mult.split(",")]:
            m = int(sm * d)
            tag = f"N{ntot} m{m}"
            # global baseline
            g = dn.make_sampler(
                p.loglike,
                d,
                nlive=ntot,
                nbatch=int(ntot * a.batch_frac),
                nsteps=m,
                max_dead=400 * ntot,
            )
            res, t = timed(g, keys)
            rows = [score_global(r, p, k, truth) for r, k in zip(res, skeys)]
            for r in rows:
                r["time"] = t
            table[f"global {tag}"] = summarise(rows)
            print_table(
                f"{p.name}: progress", {f"global {tag}": table[f"global {tag}"]}
            )
            for pname, (label, C, match) in partitions.items():
                logp, _ = prior_mass(label, C, d, random.key(5))
                keep = logp > 0
                if not bool(keep.all()):
                    print(f"  {pname}: {int((~keep).sum())} empty cells dropped")
                nc = a.nlive_cell or max(ntot // int(keep.sum()), 8)
                if name == "eggbox":  # cells are tiny in d=2: keep the same total
                    nc = max(ntot // int(keep.sum()), 12)
                # use only cells with non-zero prior mass (labels stay global ids)
                cid = jnp.nonzero(keep)[0]
                # remap labels to a dense range so that the vmapped cell index is c
                remap = jnp.full(C, -1).at[cid].set(jnp.arange(cid.size))
                lab = (lambda lb, rm: (lambda x: rm[lb(x)]))(label, remap)
                cs = make_cell_sampler(
                    p.loglike,
                    d,
                    lab,
                    int(cid.size),
                    jnp.log(logp[cid]),
                    nc,
                    nbatch=int(nc * a.batch_frac),
                    nsteps=m,
                )
                res, t = timed(cs, keys)
                rows = [
                    score_cells(r, p, k, truth, match and bool(keep.all()))
                    for r, k in zip(res, skeys)
                ]
                for r in rows:
                    r["time"] = t
                key = f"cells[{pname}] N_c={nc} {tag}"
                table[key] = summarise(rows)
                print_table(f"{p.name}: progress", {key: table[key]})
                if a.exp == "restricted":
                    rs = make_restricted_sampler(
                        p.loglike,
                        d,
                        label,
                        C,
                        ntot,
                        nbatch=int(ntot * a.batch_frac),
                        nsteps=m,
                    )
                    res, t = timed(rs, keys)
                    rows = [score_global(r, p, k, truth) for r, k in zip(res, skeys)]
                    for r in rows:
                        r["time"] = t
                    key = f"restricted[{pname}] {tag}"
                    table[key] = summarise(rows)
                    print_table(f"{p.name}: progress", {key: table[key]})
    print_table(f"{p.name} FINAL (mean±std over {a.seeds} seeds)", table)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        with open(a.out, "w") as f:
            json.dump(
                {k: {c: list(v) for c, v in s.items()} for k, s in table.items()},
                f,
                indent=1,
            )


if __name__ == "__main__":
    main()
