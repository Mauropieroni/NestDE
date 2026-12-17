"""Hard, high-dimensional test likelihoods with EXACT ground truth.

Every problem lives on the unit cube (uniform prior) and exposes
    loglike(u)  -> scalar (pure JAX, single point)
    logz        -> exact log-evidence for that prior
    plus problem-specific truth used by hard_bench.py.

Problems (all d >= 100 by default):
  gaussian_ar1     strongly correlated Gaussian (condition number ~1e3)
  rosenbrock_chain curved 1-D ridge in d dims; truth by a 1-D transfer matrix
  mixture          many unequal, anisotropic modes; exact mode weights
  eggbox_pairs     d/2 independent 2-D egg-boxes: 25**(d/2) modes (exponentially many)
"""

from typing import Any, Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np  # only for the Generator stream that defines the mixture problem
from jax.scipy.special import log_ndtr, logsumexp

jax.config.update("jax_enable_x64", True)  # the exact truths need float64


class Problem(NamedTuple):
    name: str
    ndim: int
    loglike: Callable
    logz: float
    truth: Any  # problem specific (dict)


def gaussian_ar1(d=100, s=0.03, rho=0.95) -> Problem:
    """N(0.5, s^2 * AR1(rho)); Sigma_ij = s^2 rho^|i-j|.  Mass outside the cube is
    negligible."""
    idx = jnp.arange(d)
    cov = s**2 * rho ** jnp.abs(idx[:, None] - idx[None])
    L = jnp.linalg.cholesky(jnp.linalg.inv(cov))  # precision = L L^T
    logz = 0.5 * (d * jnp.log(2 * jnp.pi) + jnp.linalg.slogdet(cov)[1])

    def loglike(u):
        return -0.5 * jnp.sum((L.T @ (u - 0.5)) ** 2)

    return Problem(
        f"gaussian_ar1_d{d}",
        d,
        loglike,
        float(logz),
        dict(mean=jnp.full(d, 0.5), cov=cov),
    )


def mixture(d=100, m=64, seed=0, smin=0.03, smax=0.08, wdecades=2.0) -> Problem:
    """m anisotropic Gaussians, random centres in [0.3,0.7]^d, weights log-uniform over
    `wdecades`."""
    # numpy Generator stream: it defines the (reported) test problem, so it is kept
    rng = np.random.default_rng(seed)
    c = jnp.asarray(rng.uniform(0.3, 0.7, (m, d)))
    sig = jnp.exp(jnp.asarray(rng.uniform(jnp.log(smin), jnp.log(smax), (m, d))))
    w = jnp.asarray(10 ** rng.uniform(-wdecades, 0.0, m))
    w = w / w.sum()
    # exact per-mode mass inside the cube (each mode is a product of 1-D Gaussians)
    mass = jnp.exp(
        jnp.sum(
            jnp.log(jnp.exp(log_ndtr((1 - c) / sig)) - jnp.exp(log_ndtr(-c / sig))), 1
        )
    )
    post_w = w * mass
    logz = float(jnp.log(post_w.sum()))
    post_w = post_w / post_w.sum()
    lognorm = jnp.log(w) - jnp.sum(jnp.log(sig * jnp.sqrt(2 * jnp.pi)), 1)

    def loglike(u):
        return logsumexp(lognorm - 0.5 * jnp.sum(((u - c) / sig) ** 2, 1))

    truth = dict(centres=c, sigmas=sig, weights=post_w, lognorm=lognorm)
    return Problem(f"mixture_d{d}_m{m}", d, loglike, logz, truth)


def rosenbrock_chain(d=100, a=1.0, b=100.0, lim=3.0, grid=3000) -> Problem:
    """logL = -sum_i [(a-x_i)^2 + b (x_{i+1}-x_i^2)^2], x in [-lim, lim]^d.

    Markov chain => exact logZ and per-site marginals from a 1-D transfer matrix.
    """
    x = -lim + (jnp.arange(grid) + 0.5) * (2 * lim / grid)
    h = 2 * lim / grid
    B = jnp.exp(-((a - x) ** 2)[:, None] - b * (x[None, :] - x[:, None] ** 2) ** 2)
    # backward vectors g_k(i) (sum over sites > k), with running log scale
    g = [None] * d
    ls = [0.0] * d
    g[d - 1] = jnp.ones(grid)
    for k in range(d - 2, -1, -1):
        v = h * B @ g[k + 1]
        sc = v.max()
        g[k], ls[k] = v / sc, ls[k + 1] + jnp.log(sc)
    logI = jnp.log(h * g[0].sum()) + ls[0]
    logz = float(logI - d * jnp.log(2 * lim))
    # forward vectors and site marginals
    f = jnp.ones(grid)
    mean, std = [], []
    for k in range(d):
        p = f * g[k]
        p = p / p.sum()
        mean.append(p @ x)
        std.append(jnp.sqrt(p @ x**2 - mean[k] ** 2))
        f = h * B.T @ f
        f = f / f.max()
    mean, std = jnp.array(mean), jnp.array(std)

    def loglike(u):
        p = -lim + 2 * lim * u
        return -jnp.sum((a - p[:-1]) ** 2 + b * (p[1:] - p[:-1] ** 2) ** 2)

    return Problem(
        f"rosenbrock_chain_d{d}", d, loglike, logz, dict(lim=lim, mean=mean, std=std)
    )


def eggbox_pairs(pairs=50, grid=3000) -> Problem:
    """Sum of `pairs` independent egg-boxes L = exp(sum (2+cos(x/2)cos(y/2))^5), x,y in
    [0, 10 pi].

    Z factorises => logZ = pairs * logZ_2d (2-D quadrature).  25 peaks per pair,
    25**pairs modes.
    """
    g = (jnp.arange(grid) + 0.5) / grid
    c = jnp.cos(5 * jnp.pi * g)
    ll2 = (2 + c[:, None] * c[None]) ** 5
    logz2 = float(logsumexp(ll2) - jnp.log(grid**2))
    truth = dict(logz2=logz2, pairs=pairs)

    def loglike(u):
        p = 10 * jnp.pi * u.reshape(pairs, 2)
        return jnp.sum((2 + jnp.cos(p[:, 0] / 2) * jnp.cos(p[:, 1] / 2)) ** 5)

    return Problem(
        f"eggbox_pairs_d{2 * pairs}", 2 * pairs, loglike, pairs * logz2, truth
    )
