"""NS-ADE with the fixed differential-evolution (DE) moves, and the post-processing.

`make_sampler`: crossover rate 0.9 and scale gamma0 2**s, s uniform in [-3, 1] (paper,
Sec. III B), with the optional clustering and Gibbs blocking (Sec. III D).
`evidence`, `evidence_runs`, `posterior` and `merge` post-process a run of either
sampler.  The default sampler is in `nestde.adaptive`.
"""

import warnings
from typing import Callable, NamedTuple, Optional, Protocol, Union

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax, random
from jax.scipy.special import logsumexp

from .progress import Progress

__all__ = [
    "MaxDeadWarning",
    "Result",
    "evidence",
    "evidence_runs",
    "make_sampler",
    "merge",
    "posterior",
]


class MaxDeadWarning(UserWarning):
    """Warning issued by every run that stops because its dead-point buffer is full."""


def _warn_max_dead():
    """Issue MaxDeadWarning for every run, not only the first one of a session.

    _warn_max_dead() -> None
    Uses an "always" filter unless an "ignore" or "error" filter already covers it.
    """
    with warnings.catch_warnings():
        if not any(
            f[0] in ("ignore", "error") and issubclass(MaxDeadWarning, f[2])
            for f in warnings.filters
        ):
            warnings.simplefilter("always", MaxDeadWarning)
        warnings.warn(
            "max_iter/max_dead reached before convergence: ln Z is a lower bound. "
            "Raise max_dead: about nlive * H dead points are needed, with H the "
            "information gain in nats (e.g. ~400 * nlive at d=100)",
            MaxDeadWarning,
            stacklevel=4,
        )


class Result(NamedTuple):
    """Output of a run: the dead points, then the final live points, in ascending ln L.

    u      : (M, d) array   points in the unit hypercube, M = niter K + N
    logl   : (M,) array     their log-likelihoods
    n      : (M,) array     number of live points n_j when each point was removed
    logz   : float          ln Z of the run, mean shrinkage (nan after `merge`)
    niter  : int            iterations, each removing K points
    nacc   : int            accepted DE moves
    neval  : int            likelihood evaluations, without the N initial points
    stop_reason : str       "dlogz" (criterion met) or "max_dead" (buffer full)
    The arrays are numpy arrays with `segment`, JAX arrays otherwise.
    """

    u: Union[jax.Array, np.ndarray]
    logl: Union[jax.Array, np.ndarray]
    n: Union[jax.Array, np.ndarray]
    logz: Union[jax.Array, float]
    niter: jax.Array
    nacc: jax.Array
    neval: jax.Array
    stop_reason: Optional[str] = None


class _Points(Protocol):
    """Input of `evidence` and `posterior`: a Result of either sampler or of `merge`."""

    @property
    def u(self) -> Union[jax.Array, np.ndarray]: ...

    @property
    def logl(self) -> Union[jax.Array, np.ndarray]: ...

    @property
    def n(self) -> Union[jax.Array, np.ndarray]: ...


def _register_result(cls):
    """Register a Result class as a JAX tree whose stop_reason is static metadata.

    _register_result(cls) -> cls
    The array fields stay leaves, so jit, vmap and tree_map work on a Result as before.
    """

    def flatten(r):
        return tuple(r[:-1]), r.stop_reason

    def unflatten(stop_reason, children):
        return cls(*children, stop_reason)

    jax.tree_util.register_pytree_node(cls, flatten, unflatten)
    return cls


_register_result(Result)


class _State(NamedTuple):
    """Loop state of a run: live points, running ln X and ln Z, dead-point buffers."""

    key: jax.Array
    u: jax.Array  # (N, d) live points
    logl: jax.Array  # (N,) their log-likelihoods
    logx: jax.Array  # ln X with the mean shrinkage
    logz: jax.Array  # ln Z of the dead points so far
    it: jax.Array  # iterations done
    nacc: jax.Array  # accepted DE moves so far
    dead_u: jax.Array  # (buf, d) dead points, K rows per iteration
    dead_logl: jax.Array  # (buf,)
    dead_n: jax.Array  # (buf,) n_j of each dead point
    # first iteration of the current segment (`segment`); None without segments
    it0: Optional[jax.Array] = None


def _sq_dists(x, y):
    """Pairwise squared distances between the rows of x (n, d) and y (m, d).

    _sq_dists(x, y) -> (n, m)
    Uses |a - b|^2 = |a|^2 + |b|^2 - 2 a.b (no (n, m, d) array); clipped at 0.
    """
    x2 = jnp.sum(x * x, axis=-1)
    y2 = jnp.sum(y * y, axis=-1)
    d2 = x2[:, None] + y2[None, :] - 2.0 * (x @ y.T)
    return jnp.maximum(d2, 0.0)


def _edge_components(n, a, b, keep):
    """Connected components of the graph with edges (a_i, b_i) where keep_i.

    _edge_components(n, a (E,), b (E,), keep (E,) bool) -> (n,) int32 labels
    The label of a component is its smallest index.  Min-label propagation along the
    edge list with pointer jumping, until no label changes (O(E) per pass).
    """

    def body(c):
        lab, _ = c
        new = lab.at[a].min(jnp.where(keep, lab[b], n))
        new = new.at[b].min(jnp.where(keep, lab[a], n))
        new = new[new]  # pointer jumping
        return new, jnp.any(new != lab)

    lab0 = jnp.arange(n, dtype=jnp.int32)
    return lax.while_loop(lambda c: c[1], body, (lab0, jnp.array(True)))[0]


HV_NEIGHBORS = 4  # neighbours tested per survivor by the clustering


def _hillvalley_labels(x, vloglike, lstar, k=HV_NEIGHBORS, guard_factor=3.0):
    """Clusters of the points x (n, d) as connected parts of the region L > L*.

    _hillvalley_labels(x, vloglike, lstar, k=4) -> (n,) int32 labels in [0, n)
    Each point is linked to its k nearest neighbours if L > L* at the midpoint of the
    segment between them (n k likelihood calls).  Guard:
    a component with fewer than d + 1 points (too few for a covariance, e.g. a thin
    curved mode cut by its chords) keeps, untested, its kNN links no longer than
    guard_factor times the median link: fragments of one mode are about one spacing
    apart, while a small separate mode is far from the others and stays apart.
    """
    n, d = x.shape
    k = min(k, n - 1)
    idx = jnp.arange(n)
    d2 = _sq_dists(x, x).at[idx, idx].set(jnp.inf)  # no second (n, n) temp for the diag
    nb = lax.top_k(-d2, k)[1]  # (n, k) nearest neighbours
    a = jnp.repeat(jnp.arange(n), k)
    b = nb.reshape(-1)
    ok = vloglike(0.5 * (x[a] + x[b])) > lstar  # nan compares False: no link
    lab = _edge_components(n, a, b, ok)
    small = (jnp.zeros(n, jnp.int32).at[lab].add(1) < d + 1)[lab]
    l2 = d2[a, b]  # squared link lengths
    short = l2 <= guard_factor**2 * jnp.median(l2)
    return _edge_components(n, a, b, ok | ((small[a] | small[b]) & short))


class _AffineStats(NamedTuple):
    """Clusters of the survivors for the affine jumps (`clustering=True`).

    pool (P, d), labels (P,): the survivors and their cluster labels in [0, P)
    mean (P, d), A (P, d, d), Ainv (P, d, d), logdet (P,): per label id, the mean, a
    Cholesky factor of the (shrunk) covariance, its inverse and ln |det A|
    valid (P,): clusters that can send or receive a jump; vids: the valid ids first,
    vpos: position of each id in vids, nvalid: number of valid clusters
    """

    pool: jax.Array
    labels: jax.Array
    mean: jax.Array
    A: jax.Array
    Ainv: jax.Array
    logdet: jax.Array
    valid: jax.Array
    vids: jax.Array
    vpos: jax.Array
    nvalid: jax.Array


def _affine_stats(pool, labels, min_size=2):
    """Mean and Cholesky factor of the covariance of every cluster of the points pool.

    _affine_stats(pool (P, d), labels (P,) in [0, P)) -> _AffineStats
    The covariance of a cluster with n_k points is shrunk towards the pooled
    within-cluster covariance W with d pseudo-points: (n_k C_k + d W) / (n_k + d).  The
    shrinkage only changes the acceptance of the jumps, not their validity.
    """
    P, d = pool.shape
    dt = pool.dtype
    cnt = jnp.zeros(P, dt).at[labels].add(1.0)
    mean = jnp.zeros((P, d), dt).at[labels].add(pool) / jnp.maximum(cnt, 1.0)[:, None]
    xc = pool - mean[labels]
    outer = xc[:, :, None] * xc[:, None, :]
    cov = jnp.zeros((P, d, d), dt).at[labels].add(outer)
    W = outer.sum(0) / P
    n0 = float(d)
    eye = jnp.eye(d, dtype=dt)
    ridge = 1e-6 * jnp.trace(W) / d
    covs = (cov + n0 * W) / (cnt + n0)[:, None, None] + ridge * eye
    A = jnp.linalg.cholesky(covs)
    Ainv = jax.scipy.linalg.solve_triangular(
        A, jnp.broadcast_to(eye, A.shape), lower=True
    )
    logdet = jnp.sum(jnp.log(jnp.abs(jnp.diagonal(A, axis1=1, axis2=2))), axis=1)
    ok = jnp.isfinite(logdet) & jnp.all(jnp.isfinite(Ainv), axis=(1, 2))
    valid = (cnt >= min_size) & ok
    vids = jnp.argsort(~valid)  # stable: valid ids first, in increasing order
    vpos = jnp.zeros(P, jnp.int32).at[vids].set(jnp.arange(P, dtype=jnp.int32))
    return _AffineStats(
        pool, labels, mean, A, Ainv, logdet, valid, vids, vpos, valid.sum()
    )


def _nearest_label(y, st):
    """Cluster label of the points y (K, d): the label of the nearest survivor.

    _nearest_label(y, st: _AffineStats) -> (K,) int labels
    A fixed function of y within an iteration, as the affine jumps need.
    """
    return st.labels[jnp.argmin(_sq_dists(y, st.pool), axis=1)]


def _affine_jump(x, c, uj, st):
    """Affine jump of the points x (K, d) of clusters c (K,) to another cluster.

    _affine_jump(x, c, uj (K,) uniform, st) -> y (K, d), j (K,), logacc (K,), can (K,)
    j is uniform among the other valid clusters; y = mu_j + A_j A_c^-1 (x - mu_c).  With
    a symmetric choice of j, the jump is reversible for the uniform distribution if
    accepted with probability min(1, exp(logacc)), logacc = ln |det A_j| - ln |det A_c|,
    and only if label(y) == j (and L(y) > L*).  can: c is valid and has a partner.
    """
    nv = st.nvalid
    r = (uj * jnp.maximum(nv - 1, 1)).astype(jnp.int32)
    r = jnp.minimum(r, jnp.maximum(nv - 2, 0))
    r = r + (r >= st.vpos[c])  # skip the cluster c itself
    j = st.vids[jnp.minimum(r, st.vids.shape[0] - 1)]
    z = jnp.einsum("kij,kj->ki", st.Ainv[c], x - st.mean[c])
    y = st.mean[j] + jnp.einsum("kij,kj->ki", st.A[j], z)
    can = st.valid[c] & (nv >= 2)
    return y, j, st.logdet[j] - st.logdet[c], can


def _cluster_donors(c, ua, ub, dcnt, doff, dorder, H):
    """Donor indices a != b, uniform within the cluster c of each point.

    _cluster_donors(c (K,), ua, ub (K,) uniform, counts, offsets, order, H) -> a, b
    Clusters with fewer than 2 donors use all H donors.
    """
    cnt_k, off_k = dcnt[c], doff[c]
    small = cnt_k < 2
    ec = jnp.where(small, H, cnt_k)
    eo = jnp.where(small, 0, off_k)
    r0 = jnp.minimum((ua * ec).astype(ec.dtype), ec - 1)
    r1 = jnp.minimum((ub * (ec - 1)).astype(ec.dtype), jnp.maximum(ec - 2, 0))
    return dorder[eo + r0], dorder[eo + (r0 + 1 + r1) % ec]


def _mixed_proposal(x, c, scope_cl, ab, uu, mask, g, eps, isj, donor, tables, st,
                    vector_gamma=False):
    """Proposal of the clustered moves: a mixture of exact kernels, each chosen
    independently of the position of the point.

    _mixed_proposal(...) -> prop (K, d), target (K,), check (K,), logacc (K,), can (K,)
    x, c          : points (K, d) and their cluster labels
    scope_cl      : (K,) bool, DE with donors of the cluster of x (else of all of D)
    ab            : (2, K) global donor indices; uu: (5+, K) uniforms (cluster donors
                    a, b; target cluster; acceptance; jump kind)
    isj           : (K,) bool, a jump: affine with probability 1/2, else a gamma = 1
                    translation with global donors
    tables        : (counts, offsets, order) of the donors by cluster
    vector_gamma  : bool, g is (K,) (one gamma per point) if False, (K, d) (one gamma
                    per point per axis) if True (gamma_mode="vector")
    The move is accepted if L > L*, label(prop) == target where `check`, ln U < logacc
    and `can` (an affine jump from a cluster without partner is rejected).
    """
    counts, offsets, order = tables
    H = donor.shape[0]
    a_c, b_c = _cluster_donors(c, uu[0], uu[1], counts, offsets, order, H)
    y, j, logacc, can = _affine_jump(x, c, uu[2], st)
    use_aff = isj & (uu[4] < 0.5)
    cl_donor = ~isj & scope_cl  # DE with the donors of the cluster of x
    a = jnp.where(cl_donor, a_c, ab[0])
    b = jnp.where(cl_donor, b_c, ab[1])
    if vector_gamma:
        gg = jnp.where(isj[:, None], 1.0, g)
        de = x + mask * (gg * (donor[a] - donor[b]) + eps)
    else:
        gg = jnp.where(isj, 1.0, g)
        de = x + mask * (gg[:, None] * (donor[a] - donor[b]) + eps)
    prop = jnp.where(use_aff[:, None], y, de)
    target = jnp.where(use_aff, j, c)
    check = use_aff | cl_donor
    return prop, target, check, jnp.where(use_aff, logacc, 0.0), can | ~use_aff


def _split_survivors(key, S, K, H):
    """Random split of the S survivors (rows K..K+S-1 of the sorted live set).

    _split_survivors(key, S, K, H) -> (H, 2) row indices: column 0 the clones C,
    column 1 the donors D. The survivors are put in random order and cut into two
    halves of H, so C and D are a uniformly random half each, independent of the
    likelihood ranks; with S odd, a random survivor is left out.
    """
    return (K + random.permutation(key, S)[: 2 * H]).reshape(H, 2)


def _dlogx_and_logw(logl, n):
    """Volume steps and log-weights of points removed in ascending ln L.

    _dlogx_and_logw(logl (M,), n (M,)) -> dlogx (M,), logw (M,)
    dlogx_j = -1 / n_j (mean shrinkage); logw_j = ln L_j + ln(X_{j-1} - X_j), X_0 = 1.
    """
    dlogx = -1.0 / n  # E[ln t] for t ~ Beta(n, 1)
    logx_prev = jnp.cumsum(dlogx) - dlogx  # ln X before removal j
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
    clustering: bool = False,
    region_lo: float = 0.0,
    region_hi: float = 1.0,
    progress: bool = False,
    segment: Optional[int] = None,
    gamma_mode: str = "scalar",
    blocks: Optional[list] = None,
    oversample: Optional[list] = None,
):
    """Build an NS-ADE sampler with the fixed DE moves.

    make_sampler(loglike, ndim, prior_transform=None, nlive=500, ...) -> run

    loglike          : (d,) array -> float   log-likelihood of one point
    ndim             : int                   number of dimensions d
    prior_transform  : (d,) -> (d,)          hypercube -> parameters (default: identity)
    nlive            : int, default 500      number of live points N
    nbatch           : int, default N // 4   batch size K, points replaced per iteration
    nsteps           : int, default 2d + 8   DE steps per new point
    cr, sigma        : float, 0.9, 1e-4      crossover rate; jitter of the moves
    log2_gamma_range : (float, float)        gamma = gamma0 2**s, s uniform in (-3, 1)
    gamma_mode       : str, "scalar"         one gamma per point; "vector": one gamma
                                             per point and coordinate (experimental)
    jump_prob        : float, default 0.1    probability of gamma = 1 (mode jumps)
    dlogz            : float, default 0.1    stop when ln(Z + Z_live) - ln Z < dlogz
    max_dead         : int, default 200 N    dead-point buffer; the run stops when full
    max_iter, unroll, chunk                  iteration cap, scan unroll, steps per block
    clustering       : bool, default False   clustering of the survivors and jumps
                                             between clusters (Sec. III D)
    blocks           : list of lists         Gibbs blocking (Sec. III D): index lists
                                             that partition 0..d-1; default None, the
                                             cr mask
    oversample       : list of int           repeats of each block in the cyclic
                                             schedule (default 1 per block)
    region_lo, region_hi : float or (d,)     restrict the run to a sub-box of the cube
                                             (experimental, not in the paper)
    segment          : int, optional         copy the dead points to host memory every
                                             `segment` iterations (identical results)
    progress         : bool, default False   show a progress bar
    -> run           : key -> Result         one call = one run
       run.batched   : keys (R,) -> [Result] R independent runs in one compiled call

    gamma0 = 2.38 / sqrt(2 max(1, cr d)).  Ref: Storn & Price (1997); ter Braak (2006).

    Clustering: each survivor is linked to its 4 nearest ones if L > L* at the midpoint
    (2 (N - K) more likelihood calls per iteration, counted in neval); the connected
    parts are the clusters (see _hillvalley_labels).  Half the DE moves take their
    donors from the cluster of the point, half from all of D; half the gamma = 1 jumps
    are translations, half affine jumps to another cluster, Eq. (18).  With a single
    cluster the moves are the default ones.

    Gibbs blocking: each step moves the coordinates of one block, in a fixed cyclic
    order, with gamma0 = 2.38 / sqrt(2 n_b) for a block of n_b coordinates.  The moves
    stay exact; use it only with blocks that are close to independent.

    Example:
        run = make_sampler(loglike, ndim, nlive=1000, nbatch=500, nsteps=50)
        res = run(jax.random.key(0))
    """
    N, K, d = nlive, nbatch if nbatch is not None else nlive // 4, ndim
    m = nsteps or 2 * d + 8
    S = N - K  # survivors per iteration
    cap = max(1, 4_000_000 // (K * d))  # bound the size of a block of random numbers
    chunk = chunk or max(c for c in range(1, min(m, cap) + 1) if m % c == 0)
    # H = size of each half of the survivors (clones C and donors D)
    H = S // 2
    if H < 2:
        raise ValueError(f"need nlive - nbatch >= 4 survivors, got {S}")
    ab_max = jnp.array([[H], [H - 1]])  # exclusive upper bounds of the donor draw
    # likelihood calls of the clustering per iteration
    hv_evals = 2 * H * min(HV_NEIGHBORS, 2 * H - 1) if clustering else 0
    lo, hi = log2_gamma_range
    # gamma0 = 2.38 / sqrt(2 d_eff), with about cr d coordinates moving
    gamma0 = 2.38 / jnp.sqrt(2.0 * jnp.maximum(1.0, cr * d))
    if prior_transform is None:
        loglike_u = loglike
    else:

        def loglike_u(u):
            return loglike(prior_transform(u))

    vloglike = jax.vmap(loglike_u)  # one call evaluates the K points of a step
    ranks = N - jnp.arange(K)  # n_j of the j-th removal of an iteration
    max_dead = max_dead or 200 * N
    max_iter = max_iter or max(1, (max_dead - N) // K)
    buf = max_iter * K + N  # all dead points plus the final live points
    dims = jnp.arange(d)
    if gamma_mode not in ("scalar", "vector"):
        raise ValueError(f"gamma_mode must be 'scalar' or 'vector', got {gamma_mode!r}")
    vector_gamma = gamma_mode == "vector"

    gibbs = blocks is not None
    if blocks is not None:
        covered = sorted(i for blk in blocks for i in blk)
        if covered != list(range(d)):
            raise ValueError(
                f"blocks must partition 0..{d - 1}, each index once; got {covered}"
            )
        reps = oversample if oversample is not None else [1] * len(blocks)
        if len(reps) != len(blocks):
            raise ValueError("oversample must have one entry per block")
        bid = np.zeros(d, dtype=np.int32)
        for bi, idxs in enumerate(blocks):
            bid[np.asarray(idxs)] = bi
        block_id = jnp.asarray(bid)
        # cyclic schedule: block bi repeated reps[bi] times
        schedule = jnp.asarray(
            np.concatenate(
                [np.full(int(w), bi, dtype=np.int32) for bi, w in enumerate(reps)]
            )
        )
        n_slots = schedule.shape[0]
        # gamma0 = 2.38 / sqrt(2 n_b) with the size n_b of the block that moves
        sizes = np.array([len(b) for b in blocks], dtype=np.float64)
        block_gamma0 = jnp.asarray(2.38 / np.sqrt(2.0 * np.maximum(1.0, sizes)))
    # counters: int64 under x64 (they can pass 2**31), int32 otherwise
    cnt = jnp.int64 if jax.config.jax_enable_x64 else jnp.int32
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
        # 5 keys (one unused, kept so that the random stream of runs is unchanged)
        key, kp, ks, _, kw = random.split(s.key, 5)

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
            # clusters of the 2H survivors (connected parts of L > L*), split like
            # clone / donor; donors grouped by cluster: cluster_order sorts them by
            # label, counts and offsets give the size and start of each cluster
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

        def step_cluster(carry, xs):
            """One move of the K points with clustering.

            step_cluster(carry, xs) -> (carry, None), carry = (u, ln L, labels, nacc);
            xs = (global donors (2, K), uniforms (6, K), mask (K, d), gamma (K,),
            jitter (K, d), jump (K,) bool); see _mixed_proposal
            """
            x, ll, c, nacc = carry
            ab, uu, mask, g, eps, isj = xs
            prop, target, check, logacc, can = _mixed_proposal(
                x, c, uu[5] < 0.5, ab, uu, mask, g, eps, isj, donor,
                (counts, offsets, cluster_order), ast, vector_gamma,
            )
            inside = jnp.all((prop > region_lo) & (prop < region_hi), axis=1)
            lp = vloglike(jnp.clip(prop, region_lo, region_hi))
            lab = _nearest_label(prop, ast)
            ok = (
                inside
                & (lp > lstar)
                & can
                & (~check | (lab == target))
                & (jnp.log(uu[3]) < logacc)
            )
            return (
                jnp.where(ok[:, None], prop, x),
                jnp.where(ok, lp, ll),
                jnp.where(ok, lab, c),
                nacc + ok.sum(dtype=nacc.dtype),
            ), None

        def step(carry, xs):
            """One DE move of the K points, accepted inside the box if L > L*.

            step(carry, xs) -> (carry, None), carry = (u (K, d), ln L (K,), nacc),
            xs = (donor indices (2, K), mask (K, d), gamma (K,), jitter (K, d))
            """
            x, ll, nacc = carry
            ab, mask, g, eps = xs
            dd = donor[ab]  # (2, K, d): donors a and b
            # u' = u + m * (gamma (u_a - u_b) + sigma xi)
            g_mult = g if vector_gamma else g[:, None]
            prop = x + mask * (g_mult * (dd[0] - dd[1]) + eps)
            # zero prior mass outside the hypercube (or the box region_lo, region_hi)
            inside = jnp.all((prop > region_lo) & (prop < region_hi), axis=1)
            # clipped, so that loglike never sees a point outside (rejected anyway)
            lp = vloglike(jnp.clip(prop, region_lo, region_hi))
            # the NS constraint replaces the DE selection; nan compares False
            ok = inside & (lp > lstar)
            return (
                jnp.where(ok[:, None], prop, x),
                jnp.where(ok, lp, ll),
                nacc + ok.sum(dtype=nacc.dtype),
            ), None

        def _gibbs_mask_and_gamma0(chunk_idx):
            """Mask (chunk, K, d) and gamma0 of the blocks of the steps of a chunk.

            All K points move the same block at a given step (cyclic schedule); gamma0
            is that of the block, shaped for gamma of shape (chunk, K) or (chunk, K, d).
            """
            abs_step = chunk_idx * chunk + jnp.arange(chunk)
            bsel = schedule[abs_step % n_slots]  # (chunk,)
            mask = jnp.broadcast_to(
                block_id[None, None, :] == bsel[:, None, None], (chunk, K, d)
            )
            g0 = block_gamma0[bsel]  # (chunk,)
            g0 = g0[:, None, None] if vector_gamma else g0[:, None]
            return mask, g0

        def _gamma_draw(key, g0):
            """gamma = g0 2**s, s ~ U(lo, hi); shape (chunk, K) or (chunk, K, d)."""
            if vector_gamma:
                return g0 * jnp.exp2(
                    random.uniform(key, (chunk, K, d), minval=lo, maxval=hi)
                )
            return g0 * jnp.exp2(random.uniform(key, (chunk, K), minval=lo, maxval=hi))

        def _mask_and_gamma0(chunk_idx, k1, k2):
            """Crossover mask (chunk, K, d) and gamma0 of the steps of a chunk.

            Each coordinate moves with probability cr and one random coordinate always
            moves; with `blocks`, the coordinates of the block of each step.
            """
            if gibbs:
                return _gibbs_mask_and_gamma0(chunk_idx)
            force = random.randint(k1, (chunk, K), 0, d)
            mask = (random.uniform(k2, (chunk, K, d)) < cr) | (dims == force[..., None])
            return mask, gamma0

        def draw_chunk_cluster(carry, xs_in):
            """As draw_chunk, with clustering (see _mixed_proposal)."""
            chunk_idx, k = xs_in
            k0, k0b, k1, k2, k3, k4, k5 = random.split(k, 7)
            # global donors a != b, and uniforms for the choices made in the step
            ab = random.randint(k0, (chunk, 2, K), 0, ab_max)
            ab = ab.at[:, 1].set((ab[:, 0] + 1 + ab[:, 1]) % H)
            uu = random.uniform(k0b, (chunk, 6, K))
            mask, g0 = _mask_and_gamma0(chunk_idx, k1, k2)
            g = _gamma_draw(k3, g0)
            isj = random.uniform(k4, (chunk, K)) < jump_prob
            eps = sigma * random.normal(k5, (chunk, K, d))
            return lax.scan(
                step_cluster, carry, (ab, uu, mask, g, eps, isj), unroll=unroll
            )

        def draw_chunk(carry, xs_in):
            """Draw the random numbers of `chunk` moves at once, then make the moves."""
            chunk_idx, k = xs_in
            k0, k0b, k1, k2, k3, k4, k5 = random.split(k, 7)
            # donors a != b, uniform in D
            r0 = random.randint(k0, (chunk, K), 0, H)
            r1 = random.randint(k0b, (chunk, K), 0, H - 1)
            ab = jnp.stack([r0, (r0 + 1 + r1) % H], axis=1)  # (chunk, 2, K)

            mask, g0 = _mask_and_gamma0(chunk_idx, k1, k2)
            # gamma = g0 2**s, s ~ U(lo, hi); gamma = 1 with probability jump_prob
            g = _gamma_draw(k3, g0)
            jump = random.uniform(k4, (chunk, K)) < jump_prob
            g = jnp.where(jump[..., None] if vector_gamma else jump, 1.0, g)
            eps = sigma * random.normal(k5, (chunk, K, d))
            return lax.scan(step, carry, (ab, mask, g, eps), unroll=unroll)

        n_chunks = m // chunk
        chunk_xs = (jnp.arange(n_chunks), random.split(kw, n_chunks))
        if clustering:
            # the walkers carry their cluster label (= _nearest_label of the point)
            (x, ll, _, nacc), _ = lax.scan(
                draw_chunk_cluster,
                (clone[start], lclone[start], clone_label[start], s.nacc),
                chunk_xs,
            )
        else:
            (x, ll, nacc), _ = lax.scan(
                draw_chunk,
                (clone[start], lclone[start], s.nacc),
                chunk_xs,
            )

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
            dead_u=dead_u,
            dead_logl=dead_ll,
            dead_n=dead_n,
            it0=s.it0,
        )

    def _init_state(key, rows, it0):
        """Initial state: N uniform points and a dead-point buffer of `rows` rows."""
        k_init, k_run = random.split(key)
        u0 = random.uniform(k_init, (N, d), minval=region_lo, maxval=region_hi)
        l0 = vloglike(u0)
        return _State(
            key=k_run,
            u=u0,
            logl=l0,
            logx=jnp.zeros(()),
            logz=-jnp.inf * jnp.ones(()),
            it=jnp.zeros((), jnp.int32),
            nacc=jnp.zeros((), cnt),
            dead_u=jnp.zeros((rows, d)),
            dead_logl=jnp.zeros(rows),
            dead_n=jnp.ones(rows, ranks.dtype),
            it0=it0,
        )

    def _flush(s):
        """Remove the final live points as one batch with n_j = N, ..., 1."""
        order = jnp.argsort(s.logl)
        n_live = N - jnp.arange(N)
        _, logw = _dlogx_and_logw(s.logl[order], n_live)
        logz = jnp.logaddexp(s.logz, logsumexp(logw + s.logx))
        return s.u[order], s.logl[order], n_live, logz

    def core(key):
        """One run: key -> padded buffers (u, logl, n), logz, niter, nacc."""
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
        )

    core_jit = jax.jit(core)

    def _stop_reason(it):
        """"max_dead" (with MaxDeadWarning) if the buffer was full, else "dlogz"."""
        if int(it) >= max_iter:
            _warn_max_dead()
            return "max_dead"
        return "dlogz"

    def wrap(u, logl, n, logz, it, nacc):
        """Trim the padded buffers on the host and return a Result."""
        stop = _stop_reason(it)
        size = int(it) * K + N
        return Result(
            u[:size],
            logl[:size],
            n[:size],
            logz,
            it,
            nacc,
            it.astype(cnt) * (K * m + hv_evals),
            stop,
        )

    # `segment`: the same loop, `segment` iterations at a time from the carried state;
    # the dead points go to the host after each segment, and the state is donated so
    # that its buffers are reused
    seg_rows = (segment or 1) * K
    init_jit = jax.jit(
        lambda key: _init_state(key, seg_rows, jnp.zeros((), jnp.int32))
    )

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
        hu = np.empty((buf, d))
        hl, hn = np.empty(buf), np.empty(buf, np.asarray(ranks).dtype)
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
        stop = _stop_reason(it_after)
        it = s.it
        return Result(
            hu[:size],
            hl[:size],
            hn[:size],
            logz,
            it,
            s.nacc,
            it.astype(cnt) * (K * m + hv_evals),
            stop,
        )

    def run(key):
        """One run: key -> Result (not jittable: the output is trimmed on the host)."""
        if progress:
            bar[:] = [Progress(N, K, m, dlogz)]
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
        valid.  Combine the runs with `merge` or `evidence_runs`.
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
    """
    u, logl, n = _merge_points(results)
    return Result(
        u=u,
        logl=logl,
        n=n,
        logz=jnp.nan,
        niter=jnp.stack([r.niter for r in results]).sum(),
        nacc=jnp.stack([r.nacc for r in results]).sum(),
        neval=jnp.stack([r.neval for r in results]).sum(),
        stop_reason=_merged_stop_reason(results),
    )


def _merge_points(results):
    """Dead points of independent runs merged in ascending ln L.

    _merge_points(results) -> u (M, d), logl (M,), n (M,)
    n_j = sum over the runs of their live points at L_j.
    """
    logl = jnp.concatenate([r.logl for r in results])
    order = jnp.argsort(logl)
    # every run padded to the longest one plus a sentinel (logl = inf, n = 0), so that
    # the live points of each run at a level are one vmapped searchsorted
    size = max(r.logl.size for r in results) + 1
    pad = [(0, size - r.logl.size) for r in results]
    run_logl = jnp.stack(
        [jnp.pad(r.logl, p, constant_values=jnp.inf) for r, p in zip(results, pad)]
    )
    run_n = jnp.stack([jnp.pad(r.n, p) for r, p in zip(results, pad)])

    def alive(run_l, run_n):
        # live points of a run at level L: n_j of its first removal with ln L_j >= L
        return run_n[jnp.searchsorted(run_l, logl, side="left")]

    n = jax.vmap(alive)(run_logl, run_n).sum(0)
    return jnp.concatenate([r.u for r in results])[order], logl[order], n[order]


def _merged_stop_reason(results):
    """Stop reason of merged runs: "max_dead" if any run hit the buffer limit.

    _merged_stop_reason(results) -> "max_dead", "dlogz" (all runs), or None (unknown)
    """
    reasons = [getattr(r, "stop_reason", None) for r in results]
    if "max_dead" in reasons:
        return "max_dead"
    return "dlogz" if all(x == "dlogz" for x in reasons) else None


def evidence(res: _Points, key: Optional[jax.Array] = None, nsim: int = 200):
    """ln Z and its error from the dead points, by simulating the shrinkage factors.

    evidence(res, key=None, nsim=200) -> (logz, logz_err)

    res          : Result                output of a run, or of `merge`
    key          : PRNG key, optional    without a key: mean shrinkage, logz_err = nan
    nsim         : int, default 200      simulations of t_j ~ Beta(n_j, 1)
    -> logz      : float                 mean of ln Z over the simulations
    -> logz_err  : float                 standard deviation of ln Z over the simulations

    The error assumes independent new points; it does not include the bias left by too
    few nsteps: check that ln Z is stable when nsteps and N grow.  Ref: Skilling (2006).
    Example:
        logz, err = evidence(res, jax.random.key(1))
    """
    if key is None:
        _, logw = _dlogx_and_logw(res.logl, res.n)
        return logsumexp(logw), jnp.nan
    M = res.logl.size
    # simulations in blocks of `chunk`, so that memory is O(chunk M), not O(nsim M)
    chunk = max(1, min(nsim, 4_000_000 // M))
    nchunks = -(-nsim // chunk)  # ceil division

    def sim_chunk(k):
        # ln t = ln(U) / n for t = U**(1/n) ~ Beta(n, 1); U is clamped to the smallest
        # normal number, since U = 0 would give nan in float32
        u = random.uniform(k, (chunk, M))
        dlogx = jnp.log(jnp.maximum(u, jnp.finfo(u.dtype).tiny)) / res.n
        logx_prev = jnp.cumsum(dlogx, axis=1) - dlogx
        logw = res.logl + logx_prev + jnp.log(-jnp.expm1(dlogx))
        return logsumexp(logw, axis=1)

    lz = lax.map(sim_chunk, random.split(key, nchunks)).reshape(-1)[:nsim]
    return lz.mean(), lz.std()


def evidence_runs(results, key: Optional[jax.Array] = None, nsim: int = 200):
    """ln Z and an empirical error from R independent runs.

    evidence_runs(results, key=None, nsim=200) -> (logz, err_between, err_within, ratio)

    results        : list of R >= 2 Results   independent runs, e.g. from run.batched
    key, nsim      : as in `evidence`         without a key, err_within = ratio = nan
    -> logz        : float                    mean ln Z over the runs
    -> err_between : float                    std of ln Z over the runs / sqrt(R)
    -> err_within  : float                    mean `evidence` error / sqrt(R)
    -> ratio       : float                    std over the runs / mean `evidence` error
    A ratio well above 1 means that the single-run error is too small.  A bias common to
    all runs (too few nsteps) is not seen: compare runs with more steps for that.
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


def posterior(res: _Points, key: jax.Array, nsamples: int = 5000, prior_transform=None):
    """Equally weighted posterior samples from the weighted dead points.

    posterior(res, key, nsamples=5000, prior_transform=None) -> (samples, ess)

    res              : Result                output of a run, or of `merge`
    key              : PRNG key              offset of the systematic resampling
    nsamples         : int, default 5000     number of samples
    prior_transform  : (d,) -> (d,)          applied to the samples (default: hypercube)
    -> samples       : (nsamples, d) array   dead points drawn with probability p_j
    -> ess           : float                 effective sample size 1 / sum p_j^2
    p_j = L_j (X_{j-1} - X_j) / Z; samples repeat points, so distinct points <= ess.
    Ref: Kitagawa (1996).
    Example:
        x, ess = posterior(res, jax.random.key(2), nsamples=5000)
    """
    _, logw = _dlogx_and_logw(res.logl, res.n)
    w = jnp.exp(logw - logsumexp(logw))  # normalized weights p_j
    pos = (jnp.arange(nsamples) + random.uniform(key)) / nsamples
    idx = jnp.minimum(jnp.searchsorted(jnp.cumsum(w), pos), w.size - 1)
    x = res.u[idx]
    if prior_transform is not None:
        x = jax.vmap(prior_transform)(x)
    return x, 1.0 / jnp.sum(w**2)
