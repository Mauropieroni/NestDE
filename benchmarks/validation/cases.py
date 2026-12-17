"""Test and benchmark cases of NestDE with exact references.

Every case has a single-point `loglike` (vmapped by the sampler), an optional
`prior_transform`, a reference logZ and a list of `stats`: (name, f, ref) where
f maps posterior samples (n, d) [parameter space] to (n, k) values whose posterior
mean must equal `ref`.  Moments, radii and mode-membership indicators are all
expressed this way.
"""

import functools
import os
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple, Union

import jax
import jax.numpy as jnp
import numpy as np  # only the Generator stream that defines the mixture centres

from nestde import sampler as dn

# the reference truths need double precision
if "JAX_ENABLE_X64" not in os.environ:  # JAX_ENABLE_X64=0 keeps single precision
    jax.config.update("jax_enable_x64", True)


@dataclass
class Case:
    name: str
    ndim: int
    loglike: Callable
    logz_ref: Union[float, jax.Array]
    prior_transform: Optional[Callable] = None
    stats: List[Tuple[str, Callable, jax.Array]] = field(default_factory=list)
    config: dict = field(default_factory=dict)
    slow: bool = False
    logz_floor: float = 0.1  # absolute slack on top of 4 * (volume error)
    stat_floor: float = 0.1  # slack, in units of the statistic's posterior sd


# ----------------------------------------------------------------- helpers
def _moment_stats(mean, std):
    mean, std = jnp.asarray(mean), jnp.asarray(std)
    return [
        ("mean", lambda x: x, mean),
        ("var", lambda x: (x - mean) ** 2, std**2),
    ]


def gaussian(d, s=0.05, **kw):

    def ll(x):
        return -0.5 * jnp.sum(((x - 0.5) / s) ** 2) - d * jnp.log(
            s * jnp.sqrt(2 * jnp.pi)
        )

    return Case(
        f"gauss{d}",
        d,
        ll,
        0.0,
        stats=_moment_stats(jnp.full(d, 0.5), jnp.full(d, s)),
        **kw,
    )


def correlated_gaussian(d, s=0.02, rho=0.5, **kw):
    i = jnp.arange(d)
    mu = 0.5 + 0.1 * jnp.sin(i)
    sd = s * (1 + 0.5 * jnp.cos(i))
    R = (1 - rho) * jnp.eye(d) + rho * jnp.ones((d, d))
    C = sd[:, None] * R * sd[None]
    P = jnp.linalg.inv(C)
    norm = 0.5 * (d * jnp.log(2 * jnp.pi) + jnp.linalg.slogdet(C)[1])

    def ll(x):
        return -0.5 * (x - mu) @ P @ (x - mu) - norm

    return Case(f"corrgauss{d}", d, ll, 0.0, stats=_moment_stats(mu, sd), **kw)


def _rosenbrock_ll(x):
    return -jnp.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2)


@functools.lru_cache(maxsize=None)
def rosenbrock_reference(d, B, G=5000):
    """Chain transfer-matrix quadrature: exact up to the grid (midpoint rule)."""
    h = 2 * B / G
    x = -B + h * (jnp.arange(G) + 0.5)
    K = jnp.exp(
        -(100.0 * (x[None, :] - x[:, None] ** 2) ** 2 + (1.0 - x[:, None]) ** 2)
    )
    fwd = [jnp.ones(G)]
    for _ in range(d - 1):
        fwd.append(h * (fwd[-1] @ K))
    bwd = [jnp.ones(G)]
    for _ in range(d - 1):
        bwd.append(h * (K @ bwd[-1]))
    bwd = bwd[::-1]
    Z = h * jnp.sum(fwd[0] * bwd[0])
    mean, std = [], []
    for a, b in zip(fwd, bwd):
        p = a * b
        p = p / p.sum()
        m = p @ x
        mean.append(m)
        std.append(jnp.sqrt(p @ (x - m) ** 2))
    return jnp.log(Z) - d * jnp.log(2 * B), jnp.array(mean), jnp.array(std)


def rosenbrock(d, B, **kw):
    logz, mean, std = rosenbrock_reference(d, B)

    def pt(u):
        return B * (2.0 * u - 1.0)

    return Case(
        f"rosen{d}",
        d,
        _rosenbrock_ll,
        logz,
        prior_transform=pt,
        stats=_moment_stats(mean, std),
        **kw,
    )


def gaussian_mixture(d, k, s=0.02, seed=0, **kw):
    if k == 2 and d == 2:
        c = jnp.array([[0.25, 0.25], [0.75, 0.75]])
    else:
        rng = np.random.default_rng(seed)
        c = jnp.asarray(rng.uniform(0.2, 0.8, (k, d)))
    dist = jnp.linalg.norm(c[:, None] - c[None], axis=-1) + jnp.eye(k) * 9
    assert dist.min() > 10 * s, "modes not well separated"
    norm = d * jnp.log(s * jnp.sqrt(2 * jnp.pi)) + jnp.log(k)

    def ll(x):
        return (
            jax.scipy.special.logsumexp(-0.5 * jnp.sum((x - c) ** 2, axis=-1) / s**2)
            - norm
        )

    def member(x):
        near = jnp.argmin(((x[:, None] - c[None]) ** 2).sum(-1), axis=1)
        return (near[:, None] == jnp.arange(k)).astype(float)

    def within(x):
        near = jnp.argmin(((x[:, None] - c[None]) ** 2).sum(-1), axis=1)
        return ((x - c[near]) ** 2).mean(1, keepdims=True)

    stats = [
        ("mode_weight", member, jnp.full(k, 1.0 / k)),
        ("within_var", within, jnp.array([s**2])),
    ]
    return Case(f"mix{k}_d{d}", d, ll, 0.0, stats=stats, **kw)


def _gauss_legendre(n):
    """Nodes and weights on [-1, 1] from the eigenvalues of the Jacobi matrix."""
    k = jnp.arange(1, n)
    beta = k / jnp.sqrt(4.0 * k**2 - 1.0)
    x, v = jnp.linalg.eigh(jnp.diag(beta, 1) + jnp.diag(beta, -1))
    return x, 2.0 * v[0] ** 2


def quad(f, edges, panels, order=20):
    """Composite Gauss-Legendre integral of the vectorised f over consecutive
    intervals `edges`, with `panels[i]` panels in interval i (float64: ~1e-15)."""
    x, w = _gauss_legendre(order)
    total = 0.0
    for a, b, n in zip(edges[:-1], edges[1:], panels):
        e = jnp.linspace(a, b, n + 1)
        mid, half = 0.5 * (e[1:] + e[:-1]), 0.5 * (e[1:] - e[:-1])
        t = mid[:, None] + half[:, None] * x[None]
        total = total + jnp.sum(f(t) * w[None] * half[:, None])
    return total


def shell(d, r=0.2, w=0.02, **kw):
    assert r + 6 * w <= 0.5

    def ll(x):
        return -0.5 * ((jnp.linalg.norm(x - 0.5) - r) / w) ** 2 - jnp.log(
            w * jnp.sqrt(2 * jnp.pi)
        )

    logS = jnp.log(2) + 0.5 * d * jnp.log(jnp.pi) - jax.scipy.special.gammaln(0.5 * d)
    pdf = (
        lambda p: p ** (d - 1)
        * jnp.exp(-0.5 * ((p - r) / w) ** 2)
        / (w * jnp.sqrt(2 * jnp.pi))
    )
    lo, hi = max(0.0, r - 12 * w), r + 12 * w
    edges, panels = [lo, r - 8 * w, r + 8 * w, hi], [
        8,
        200,
        8,
    ]  # fine panels at the peak
    z = quad(pdf, edges, panels)
    mr = quad(lambda p: p * pdf(p), edges, panels) / z
    vr = quad(lambda p: (p - mr) ** 2 * pdf(p), edges, panels) / z

    def rad(x):
        return jnp.linalg.norm(x - 0.5, axis=1, keepdims=True)

    stats = [
        ("radius", rad, jnp.array([mr])),
        ("radius_var", lambda x: (rad(x) - mr) ** 2, jnp.array([vr])),
        ("mean", lambda x: x, jnp.full(d, 0.5)),
    ]
    return Case(f"shell{d}", d, ll, logS + jnp.log(z), stats=stats, **kw)


EGG_EDGES = jnp.array([0, 1, 3, 5, 7, 9, 10]) * jnp.pi


@functools.lru_cache(maxsize=None)
def eggbox_reference(G=3000):
    L = 10 * jnp.pi
    t = L * (jnp.arange(G) + 0.5) / G
    c = jnp.cos(t / 2)
    cell = jnp.digitize(t, EGG_EDGES) - 1
    logw = (2.0 + c[:, None] * c[None]) ** 5
    lse = jax.scipy.special.logsumexp(logw)
    W = jnp.exp(logw - lse)
    onehot = (cell[:, None] == jnp.arange(6)).astype(W.dtype)  # (G, 6) cell membership
    masses = onehot.T @ W @ onehot
    mean = jnp.array([(W.sum(1) * t).sum(), (W.sum(0) * t).sum()])
    var = jnp.array(
        [(W.sum(1) * (t - mean[0]) ** 2).sum(), (W.sum(0) * (t - mean[1]) ** 2).sum()]
    )
    return float(lse) - jnp.log(G * G), masses.ravel(), mean, var


def eggbox(**kw):
    logz, masses, mean, var = eggbox_reference()
    L = 10 * jnp.pi

    def cells(x):
        ij = jnp.digitize(x, EGG_EDGES) - 1
        idx = ij[:, 0] * 6 + ij[:, 1]
        return (idx[:, None] == jnp.arange(36)).astype(float)

    def ll(t):
        return (2.0 + jnp.prod(jnp.cos(t / 2))) ** 5

    stats = [("cell_mass", cells, masses)] + _moment_stats(mean, jnp.sqrt(var))
    return Case(
        "eggbox", 2, ll, logz, prior_transform=lambda u: L * u, stats=stats, **kw
    )


# ------------------------------------------------------------------- suite
def all_cases():
    return {
        c.name: c
        for c in [
            gaussian(5, config=dict(nlive=500)),
            gaussian(20, config=dict(nlive=500)),
            gaussian(50, config=dict(nlive=500), slow=True),
            correlated_gaussian(100, config=dict(nlive=1000), slow=True),
            rosenbrock(2, 5.0, config=dict(nlive=1000)),
            rosenbrock(6, 4.0, config=dict(nlive=1000), slow=True),
            rosenbrock(20, 4.0, config=dict(nlive=1000), slow=True),
            gaussian_mixture(2, 2, config=dict(nlive=500)),
            gaussian_mixture(10, 8, config=dict(nlive=1000), slow=True),
            shell(2, config=dict(nlive=500)),
            shell(10, r=0.3, config=dict(nlive=1000), slow=True),
            eggbox(config=dict(nlive=2000), slow=True),
        ]
    }


# ------------------------------------------------------------------ running
def build(case):
    return dn.make_sampler(
        case.loglike, case.ndim, prior_transform=case.prior_transform, **case.config
    )


def build_with(case, **config):
    return dn.make_sampler(
        case.loglike,
        case.ndim,
        prior_transform=case.prior_transform,
        **{**case.config, **config},
    )


@functools.lru_cache(maxsize=None)
def run_case(name, seed=0):
    """Cached (result, logz, err, samples, ess); not timed."""
    case = all_cases()[name]
    key = jax.random.PRNGKey(seed)
    k_run, k_ev, k_post = jax.random.split(key, 3)
    res = build(case)(k_run)
    logz, err = dn.evidence(res, k_ev, 200)
    x, ess = dn.posterior(res, k_post, 5000, case.prior_transform)
    return res, float(logz), float(err), x, float(ess)


def stat_failures(case, x, ess, nsig=5.0):
    """Posterior-statistics check; tolerance = nsig * sd/sqrt(ESS) + stat_floor * sd."""
    bad = []
    for name, f, ref in case.stats:
        v = f(x)
        m, sd = v.mean(0), v.std(0)
        ref = jnp.broadcast_to(ref, m.shape)
        tol = nsig * sd / jnp.sqrt(ess) + case.stat_floor * sd
        off = jnp.abs(m - ref) - tol
        if (off > 0).any():
            i = int(jnp.argmax(off))
            bad.append(
                f"{name}[{i}]: got {m[i]:.4g}, ref {ref[i]:.4g}, tol {tol[i]:.2g} ("
                f"{(off > 0).sum()} of {off.size} bad)"
            )
    return bad


@functools.lru_cache(maxsize=None)
def run_case_config(name, seed=0, **config):
    """Like run_case but with config overrides (e.g. nbatch=...)."""
    case = all_cases()[name]
    key = jax.random.PRNGKey(seed)
    k_run, k_ev, k_post = jax.random.split(key, 3)
    res = dn.make_sampler(
        case.loglike,
        case.ndim,
        prior_transform=case.prior_transform,
        **{**case.config, **config},
    )(k_run)
    logz, err = dn.evidence(res, k_ev, 200)
    x, ess = dn.posterior(res, k_post, 5000, case.prior_transform)
    return res, float(logz), float(err), x, float(ess)
