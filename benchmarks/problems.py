"""Benchmark problems of the paper, with their exact references and metrics.

`get(name, d)` returns a problem (likelihood, exact ln Z, exact sampler); the
likelihoods are those of hard_suite.py and validation/cases.py.  `make_scorer` scores
a run as in the paper (bias, error, D_JS / D_JS^ref); `chain_site_js` gives the
per-parameter distances of the Rosenbrock chain (Fig. 6b).  Importing it enables
float64.

The posterior distance is the Jensen-Shannon distance of Appendix B of the paper,
D_JS(p, q)^2 = KL(p || m) / 2 + KL(q || m) / 2 with m = (p + q) / 2 and base-2
logarithms, so that 0 <= D_JS <= 1 (`js_distance`).  A run passes when
|mean dlnZ| <= 2.5 mean sigma_lnZ and the median of D_JS / D_JS^ref is at most 1.5
(PASS_Z, PASS_JS).
"""

import os
import time
from typing import Any

import _path  # noqa: F401  (puts src/ and benchmarks/validation/ on sys.path)
import jax
import jax.numpy as jnp
import numpy as np

import cases
import hard_suite as hs
from nestde import adaptive as dna

# the exact references, e.g. of the Rosenbrock chain at large d, need double precision
if "JAX_ENABLE_X64" not in os.environ:  # JAX_ENABLE_X64=0 keeps single precision
    jax.config.update("jax_enable_x64", True)

NPOST = 20_000  # equally weighted points drawn from a run
NREP = 20  # repetitions of the exact-sample reference
NB1, NB2 = 50, 40  # bins of the 1-D marginals; bins per axis of the egg-box pairs
PASS_Z, PASS_JS = 2.5, 1.5  # pass: |mean dlnZ| <= 2.5 mean sigma, median ratio <= 1.5
NAMES = dict(
    gauss="Gaussian",
    corr="correlated Gaussian",
    shell="Gaussian shell",
    egg="egg-box",
    mix4="4-mode mixture",
    mix8="8-mode mixture",
    mix64="64-mode mixture",
    rosen="Rosenbrock",
    chain="Rosenbrock chain",
)


# ---------------------------------------------------------------- exact samplers
def _chain_sampler(d, lim, a=1.0, b=100.0, G=3000):
    """Exact sampler of the Rosenbrock chain on [-lim, lim]^d, by the transfer matrix.

    _chain_sampler(d, lim, G=3000) -> sample(n, rng) -> (n, d) points in the hypercube
    x_1 from its marginal, then x_{k+1} | x_k on a grid of G points, jittered in a cell.
    """
    h = 2 * lim / G
    x = -lim + h * (np.arange(G) + 0.5)
    T = np.exp(-((a - x) ** 2)[:, None] - b * (x[None, :] - x[:, None] ** 2) ** 2)
    g = [None] * d
    g[d - 1] = np.ones(G)
    for k in range(d - 2, -1, -1):
        v = T @ g[k + 1]
        g[k] = v / v.max()
    off = np.arange(G)[:, None]

    def draw_rows(P, rows, rng):
        # one inverse-CDF draw from each row `rows` of the unnormalized matrix P
        c = np.cumsum(P, 1)
        tot = c[:, -1:]
        c = np.where(tot > 0, c / np.where(tot > 0, tot, 1), 1.0) + off
        flat = c.ravel()
        q = rows + rng.uniform(size=len(rows))
        j = np.searchsorted(flat, q) - rows * G
        return np.clip(j, 0, G - 1)

    def sample(n, rng):
        out = np.empty((n, d))
        p0 = g[0] * np.exp(-0.0 * x)  # marginal of x_1 (its (a - x)^2 is in T)
        c0 = np.cumsum(p0) / p0.sum()
        idx = np.minimum(np.searchsorted(c0, rng.uniform(size=n)), G - 1)
        out[:, 0] = idx
        for k in range(1, d):
            P = T * g[k][None, :]
            idx = draw_rows(P, idx, rng)
            out[:, k] = idx
        xs = x[out.astype(int)] + (rng.uniform(size=out.shape) - 0.5) * h
        return (xs + lim) / (2 * lim)

    return sample


def _egg2_sampler(G=3000):
    """Exact sampler of one egg-box pair, on a G x G grid jittered in a cell.

    _egg2_sampler(G=3000) -> sample(n, rng) -> (n, 2); density exp((2 + cos cos)^5).
    """
    g = (np.arange(G) + 0.5) / G
    c = np.cos(5 * np.pi * g)
    ll = (2 + c[:, None] * c[None]) ** 5
    p = np.exp(ll - ll.max()).ravel()
    cdf = np.cumsum(p)
    cdf /= cdf[-1]

    def sample(n, rng):
        k = np.minimum(np.searchsorted(cdf, rng.uniform(size=n)), G * G - 1)
        i, j = np.divmod(k, G)
        return np.stack([g[i], g[j]], 1) + (rng.uniform(size=(n, 2)) - 0.5) / G

    return sample


def _trunc_mixture_sampler(c, sig, w):
    """Exact sampler of a mixture of axis-aligned Gaussians truncated to the hypercube.

    _trunc_mixture_sampler(c (m, d), sig (m, d), w (m,)) -> sample(n, rng) -> (n, d)
    w are the posterior weights of the modes (their mass inside the hypercube included).
    """
    c, sig, w = np.asarray(c), np.asarray(sig), np.asarray(w, float)
    w = w / w.sum()

    def sample(n, rng):
        comp = rng.choice(len(w), n, p=w)
        out = c[comp] + sig[comp] * rng.standard_normal((n, c.shape[1]))
        bad = (out <= 0) | (out >= 1)
        while bad.any():
            r, k = np.nonzero(bad)
            out[r, k] = c[comp[r], k] + sig[comp[r], k] * rng.standard_normal(len(r))
            bad = (out <= 0) | (out >= 1)
        return out

    return sample


def _gauss_sampler(mu, C):
    """Exact sampler of N(mu, C) truncated to the hypercube (the truncation is tiny).

    _gauss_sampler(mu (d,), C (d, d)) -> sample(n, rng) -> (n, d)
    """
    mu, C = np.asarray(mu), np.asarray(C)
    L = np.linalg.cholesky(C)

    def sample(n, rng):
        out = mu + rng.standard_normal((n, len(mu))) @ L.T
        bad = np.any((out <= 0) | (out >= 1), 1)
        while bad.any():
            out[bad] = mu + rng.standard_normal((bad.sum(), len(mu))) @ L.T
            bad = np.any((out <= 0) | (out >= 1), 1)
        return out

    return sample


def _shell_sampler(d, r, w):
    """Exact sampler of the Gaussian shell: radius by inverse CDF, uniform direction.

    _shell_sampler(d, r, w) -> sample(n, rng) -> (n, d)
    Radius density p^(d-1) N(p; r, w).
    """
    p = np.linspace(max(0.0, r - 12 * w), r + 12 * w, 200_001)
    pdf = p ** (d - 1) * np.exp(-0.5 * ((p - r) / w) ** 2)
    cdf = np.cumsum(pdf)
    cdf /= cdf[-1]

    def sample(n, rng):
        rad = np.interp(rng.uniform(size=n), cdf, p)
        v = rng.standard_normal((n, d))
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        return 0.5 + rad[:, None] * v

    return sample


# ---------------------------------------------------------------- problems
def get(name: str, d: int) -> dict[str, Any]:
    """One benchmark problem of the paper, in hypercube coordinates u.

    get(name, d) -> dict(name, ndim, loglike, logz, sample, kind, ...)

    name       : str     "gauss", "corr", "shell", "egg", "mix4", "mix8", "mix64",
                         "rosen" (d = 2 on [-5,5]^2, d = 6 on [-4,4]^6), "chain"
                         (on [-3,3]^d); see NAMES
    d          : int     number of dimensions d (the egg-box needs an even d)
    -> loglike : (d,) array -> float   log-likelihood of a point of the hypercube
    -> logz    : float                 exact ln Z
    -> sample  : (n, rng) -> (n, d)    exact posterior samples (numpy Generator rng)
    -> kind    : str                   distance used by `make_metric`
    -> truth   : dict                  "mix*": modes; "chain": exact marginals
    """
    if name == "gauss":  # s = 0.05, ln Z = 0
        cs = cases.gaussian(d)
        return dict(name=name, ndim=d, loglike=cs.loglike, logz=0.0,
                    sample=_gauss_sampler(np.full(d, 0.5), 0.05**2 * np.eye(d)),
                    kind="marg1d")
    if name == "corr":  # s = 0.03, rho = 0.95
        p = hs.gaussian_ar1(d=d)
        return dict(name=name, ndim=d, loglike=p.loglike, logz=p.logz,
                    sample=_gauss_sampler(np.full(d, 0.5), np.asarray(p.truth["cov"])),
                    kind="marg1d")
    if name in ("mix64", "mix4"):  # centers in [0.3, 0.7]^d, weights 10**U(-2, 0)
        p = hs.mixture(d=d, m=64 if name == "mix64" else 4)
        t = p.truth
        return dict(name=name, ndim=d, loglike=p.loglike, logz=p.logz,
                    sample=_trunc_mixture_sampler(t["centres"], t["sigmas"],
                                                  t["weights"]),
                    kind="modes_hs", truth=t)
    if name == "mix8":  # equal weights, s = 0.02, centers in [0.2, 0.8]^d
        cs = cases.gaussian_mixture(d, 8)
        c = np.random.default_rng(0).uniform(0.2, 0.8, (8, d))  # = the centers of cs
        return dict(name=name, ndim=d, loglike=cs.loglike, logz=0.0,
                    sample=_trunc_mixture_sampler(c, np.full((8, d), 0.02), np.ones(8)),
                    kind="modes_nearest", truth=dict(centres=c, weights=np.ones(8) / 8))
    if name == "egg":  # d / 2 independent pairs on [0, 10 pi]^2
        p = hs.eggbox_pairs(pairs=d // 2)
        s2 = _egg2_sampler()
        return dict(name=name, ndim=d, loglike=p.loglike, logz=p.logz,
                    sample=lambda n, rng: np.concatenate([s2(n, rng)
                                                          for _ in range(d // 2)], 1),
                    kind="pairs2d")
    if name == "chain":  # on [-3, 3]^d; exact values in double precision
        with jax.enable_x64(True):
            p = hs.rosenbrock_chain(d=d)
        return dict(name=name, ndim=d, loglike=p.loglike, logz=p.logz,
                    sample=_chain_sampler(d, 3.0, G=1500), kind="marg1d", truth=p.truth)
    if name == "rosen":  # d = 2 on [-5, 5]^2, otherwise on [-4, 4]^d
        B = 5.0 if d == 2 else 4.0
        cs = cases.rosenbrock(d, B)
        ll = cs.loglike

        def loglike(u):
            return ll(B * (2.0 * u - 1.0))

        return dict(name=name, ndim=d, loglike=loglike, logz=float(cs.logz_ref),
                    sample=_chain_sampler(d, B, G=5000 if d == 2 else 3000),
                    kind="marg1d")
    if name == "shell":  # w = 0.02, r = 0.2 (d = 2) or 0.3
        r = 0.2 if d == 2 else 0.3
        cs = cases.shell(d, r=r)
        return dict(name=name, ndim=d, loglike=cs.loglike, logz=float(cs.logz_ref),
                    sample=_shell_sampler(d, r, 0.02), kind="marg1d")
    raise ValueError(name)


def label(name, d):
    """Name of a problem in the paper: label("rosen", 6) -> "Rosenbrock chain"."""
    return "Rosenbrock chain" if name == "rosen" and d > 2 else NAMES[name]


# ---------------------------------------------------------------- metrics
def js_distance(p, q):
    """Jensen-Shannon distance of two histograms (normalized here), base 2, in [0, 1].

    js_distance(p, q) -> sqrt(KL(p || m) / 2 + KL(q || m) / 2), m = (p + q) / 2
    p, q : arrays of the same shape (counts or probabilities); empty bins add nothing.
    """
    p = np.asarray(p, np.float64)
    q = np.asarray(q, np.float64)
    p = p / p.sum()
    q = q / q.sum()
    m = 0.5 * (p + q)
    a = np.sum(np.where(p > 0, p * np.log2(np.where(p > 0, p, 1.0)
                                           / np.where(m > 0, m, 1.0)),
                        0.0))
    b = np.sum(np.where(q > 0, q * np.log2(np.where(q > 0, q, 1.0)
                                           / np.where(m > 0, m, 1.0)),
                        0.0))
    return float(np.sqrt(max(0.0, 0.5 * a + 0.5 * b)))


def make_metric(prob, truth_x):
    """Posterior distance D_JS of a set of points from a large exact sample.

    make_metric(prob, truth_x (n, d)) -> metric(x (m, d)) -> float

    kind "marg1d"   median over the parameters of the 1-D distance, 50 bins between
                    the 0.05% and 99.95% quantiles of truth_x
    kind "pairs2d"  mean over the first min(10, d/2) pairs of the 2-D distance, 40 x 40
    kind "modes_*"  distance of the fractions of points in each mode
    The distance is `js_distance` (Appendix B of the paper).
    """
    kind, d = prob["kind"], prob["ndim"]
    if kind == "marg1d":
        lo = np.quantile(truth_x, 0.0005, axis=0)
        hi = np.quantile(truth_x, 0.9995, axis=0)
        edges = [np.linspace(lo[k], hi[k], NB1 + 1) for k in range(d)]

        def marg_hists(x):
            return [np.bincount(np.clip(np.searchsorted(edges[k], x[:, k]) - 1, 0,
                                        NB1 - 1), minlength=NB1) for k in range(d)]

        ref = marg_hists(truth_x)

        def metric(x):
            hx = marg_hists(x)
            return float(np.median([js_distance(hx[k], ref[k]) for k in range(d)]))

        return metric
    if kind == "pairs2d":
        npair = min(10, d // 2)

        def pair_hists(x):
            out = []
            for k in range(npair):
                ij = np.clip((x[:, 2 * k: 2 * k + 2] * NB2).astype(int), 0, NB2 - 1)
                out.append(np.bincount(ij[:, 0] * NB2 + ij[:, 1], minlength=NB2 * NB2))
            return out

        ref = pair_hists(truth_x)

        def metric(x):
            hx = pair_hists(x)
            return float(np.mean([js_distance(hx[k], ref[k]) for k in range(npair)]))

        return metric
    if kind in ("modes_hs", "modes_nearest"):
        t = prob["truth"]
        c = np.asarray(t["centres"])
        M = len(c)
        sig, ln = np.asarray(t.get("sigmas", 1.0)), np.asarray(t.get("lognorm", 0.0))

        def assign_hs(x):  # mode of largest responsibility
            out = []
            for i in range(0, len(x), 2000):
                z = (x[i:i + 2000, None, :] - c[None]) / sig[None]
                out.append(np.argmax(ln[None] - 0.5 * np.sum(z**2, -1), 1))
            return np.concatenate(out)

        def assign_nearest(x):  # nearest center
            return np.argmin(((x[:, None] - c[None]) ** 2).sum(-1), 1)

        assign = assign_hs if kind == "modes_hs" else assign_nearest

        ref = np.bincount(assign(truth_x), minlength=M).astype(float)

        def metric(x):
            return js_distance(np.bincount(assign(x), minlength=M).astype(float), ref)

        return metric
    raise ValueError(kind)


def resample_counts(res, key, n=NPOST):
    """Systematic resampling of a run, as `nestde.posterior`, returned as counts.

    resample_counts(res, key, n=20000) -> (u (n_u, d), counts (n_u,), ess)
    """
    _, logw = dna._dlogx_and_logw(jnp.asarray(res.logl), jnp.asarray(res.n))
    w = jnp.exp(logw - jax.scipy.special.logsumexp(logw))
    pos = (jnp.arange(n) + jax.random.uniform(key)) / n
    idx = np.asarray(jnp.minimum(jnp.searchsorted(jnp.cumsum(w), pos), w.size - 1))
    uniq, counts = np.unique(idx, return_counts=True)
    return np.asarray(res.u)[uniq], counts, float(1.0 / jnp.sum(w**2))


def make_scorer(prob):
    """Scorer of runs on one problem, with the procedure of the paper.

    make_scorer(prob) -> score(res, seed) -> dict

    res, seed  : Result, int   a run made with jax.random.key(seed)
    -> dict    logz, err (evidence with key 1000 + seed), dlnz = logz - exact,
               JS (D_JS of 20000 points, resampling key 2000 + seed), JS_ref (median
               of 20 exact sets with the same repeats, numpy seed 10000 + seed),
               ratio = JS / JS_ref, JS_ref_reps (the 20 values of the reference)
    Exact sample of the metric: 200000 points (100000 for d > 20), numpy seed 777.
    """
    d = prob["ndim"]
    ntruth = 200_000 if d <= 20 else 100_000
    truth_x = prob["sample"](ntruth, np.random.default_rng(777))
    metric = make_metric(prob, truth_x)

    def score(res, seed):
        lz, err = dna.evidence(res, jax.random.key(1000 + seed))
        lz, err = float(lz), float(err)
        u, counts, ess = resample_counts(res, jax.random.key(2000 + seed))
        rng = np.random.default_rng(10_000 + seed)
        xr = prob["sample"](NREP * len(counts), rng).reshape(NREP, len(counts), d)
        reps = [metric(np.repeat(xr[r], counts, 0)) for r in range(NREP)]
        ref = float(np.median(reps))
        js = metric(np.repeat(u, counts, 0))
        return dict(logz=lz, err=err, dlnz=lz - prob["logz"], JS=js, JS_ref=ref,
                    ratio=js / ref, JS_ref_reps=reps, ess=ess, neval=int(res.neval),
                    niter=int(res.niter))

    return score


_COMPILE = []  # durations of the JAX compile events (see timed_run)


def _on_event(event: str, duration_secs: float, **kwargs: str | int) -> None:
    if event.startswith("/jax/core/compile"):
        _COMPILE.append(duration_secs)


jax.monitoring.register_event_duration_secs_listener(_on_event)


def timed_run(run, key):
    """One run, timed without the compilation.

    timed_run(run, key) -> (res, wall_s, compile_s)
    wall_s = wall time of run(key) minus the JAX compile events recorded during it.
    """
    _COMPILE.clear()
    t0 = time.time()
    res = run(key)
    jax.block_until_ready(res.logl)
    total = time.time() - t0
    comp = sum(_COMPILE)
    return res, total - comp, comp


def chain_site_js(res, prob, bw=0.01, nmax=5000, nrep=NREP, seed=0):
    """JS distance of each parameter's marginal for the Rosenbrock chain (Fig. 6b).

    chain_site_js(res, prob, bw=0.01, nmax=5000, nrep=20, seed=0) -> (JS, JS_ref)

    res, prob    : Result (or u, logl, n), get("chain", d)
    bw           : float   width of the Gaussian kernel density estimate (in x units)
    nmax, nrep   : int     points per resampling (min(ESS, nmax)); number of resamplings
    -> JS        : (nrep, d) array   D_JS of the run's marginals from the exact ones
    -> JS_ref    : (nrep, d) array   the same for exact points with the same repeats
    Resampling r draws its points with numpy seed r; the exact points are consecutive,
    disjoint rows of the exact pool used for Fig. 6b, from row 150000 * seed (see
    _ChainPool).  The KDE is evaluated and normalized on the grid of the exact
    marginals, and D_JS uses base-2 logarithms (Appendix B).
    Everything is computed in double precision, also after a single-precision run.
    """
    with jax.enable_x64(True):
        return _chain_site_js(res, prob, bw, nmax, nrep, seed)


def _chain_site_js(res, prob, bw, nmax, nrep, seed):
    t = prob["truth"]
    lim = t["lim"]
    grid = np.asarray(t["marginal_grid"], np.float64)
    marg = np.asarray(t["marginals"], np.float64)
    hcell = float(grid[1] - grid[0])
    x = -lim + 2 * lim * np.asarray(res.u, np.float64)
    logl = jnp.asarray(np.asarray(res.logl, np.float64))
    _, logw = dna._dlogx_and_logw(logl, jnp.asarray(res.n))
    w = np.exp(np.asarray(logw) - np.max(np.asarray(logw)))
    wn = w / w.sum()
    n1 = min(int(1.0 / np.sum(wn**2)), nmax)
    gj, mj = jnp.asarray(grid), jnp.asarray(marg)
    ln2 = float(np.log(2.0))

    @jax.jit
    def js_sites(xs):
        # xs (d, n) -> (d,): KDE of each row on the grid, against the exact marginal
        def one(a):
            xk, pk = a
            lq = (jax.scipy.special.logsumexp(
                -0.5 * (gj[:, None] - xk[None]) ** 2 / bw**2, 1)
                - jnp.log(xk.shape[0]) - jnp.log(jnp.sqrt(2 * jnp.pi) * bw))
            q = jnp.exp(lq)
            q = q / (jnp.sum(q) * hcell)
            pp = pk / (jnp.sum(pk) * hcell)
            m = 0.5 * (pp + q)
            kl_p = jnp.sum(jnp.where(
                pp > 0, pp * jnp.log(jnp.where(pp > 0, pp, 1.0) / m), 0.0)) * hcell
            kl_q = jnp.sum(jnp.where(
                q > 0, q * jnp.log(jnp.where(q > 0, q, 1.0) / m), 0.0)) * hcell
            return jnp.sqrt(jnp.maximum(0.5 * kl_p + 0.5 * kl_q, 0.0) / ln2)

        return jax.lax.map(one, (xs, mj))

    pool = _ChainPool(prob["ndim"], lim, start=POOL_STRIDE * seed)
    js, js_ref = [], []
    for r in range(nrep):
        idx = np.random.default_rng(r).choice(len(wn), n1, p=wn)
        cnt = np.unique(idx, return_counts=True)[1]
        js.append(np.asarray(js_sites(jnp.asarray(x[idx].T))))
        ex = np.repeat(pool.take(len(cnt)), cnt, axis=0)
        js_ref.append(np.asarray(js_sites(jnp.asarray(ex.T))))
    return np.array(js), np.array(js_ref)


POOL_STRIDE, POOL_CHUNK, POOL_G = 150_000, 5000, 3000  # exact pool of Fig. 6b


def _chain_exact_chunk(d, lim, n, G, seed, a=1.0, b=100.0):
    """n exact points (x, not u) of the Rosenbrock chain, with the sampler and random
    stream used for Fig. 6b: transfer matrix on G cells, inverse-CDF draws, jitter."""
    rng = np.random.default_rng(seed)
    h = 2 * lim / G
    x = -lim + h * (np.arange(G) + 0.5)
    T = np.exp(-(b * (x[None] - x[:, None] ** 2) ** 2 + (a - x[:, None]) ** 2))
    bwd = [np.ones(G)]
    for _ in range(d - 1):
        v = T @ bwd[-1]
        bwd.append(v / v.max())
    bwd = bwd[::-1]

    def draw(p):  # one inverse-CDF draw per (unnormalized) row
        c = np.cumsum(p, 1)
        u = rng.uniform(size=len(c))[:, None] * c[:, -1:]
        return np.minimum((c < u).sum(1), G - 1)

    idx = [draw(np.broadcast_to(bwd[0], (n, G)))]
    for k in range(1, d):
        idx.append(draw(T[idx[-1]] * bwd[k][None]))
    return x[np.stack(idx, 1)] + h * (rng.uniform(size=(n, d)) - 0.5)


class _ChainPool:
    """Consecutive rows of the exact pool of Fig. 6b, from row `start`: chunks of 5000
    points with numpy seeds 20000 + chunk index, stored in single precision."""

    def __init__(self, d, lim, start):
        self.d, self.lim, self.pos, self.chunks = d, lim, start, {}

    def _chunk(self, i):
        if i not in self.chunks:
            self.chunks = {i: _chain_exact_chunk(self.d, self.lim, POOL_CHUNK, POOL_G,
                                                 20_000 + i).astype(np.float32)}
        return self.chunks[i]

    def take(self, n):
        out = []
        while n > 0:
            i, j = divmod(self.pos, POOL_CHUNK)
            part = self._chunk(i)[j:j + n]
            out.append(part)
            self.pos += len(part)
            n -= len(part)
        return np.concatenate(out).astype(np.float64)
