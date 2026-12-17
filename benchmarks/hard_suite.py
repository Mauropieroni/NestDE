"""High-dimensional test likelihoods with exact references.

Every problem lives on the unit cube (uniform prior) and has
    loglike(u)  -> float (JAX, one point)
    logz        -> exact ln Z
    truth       -> problem-specific references (hard_bench.py, problems.py)

Problems (d = 100 by default):
  gaussian_ar1       strongly correlated Gaussian (condition number ~1e3)
  rosenbrock_chain   curved ridge, Eq. (A9) of the paper; exact by a transfer matrix
  mixture            many unequal, anisotropic modes; exact mode weights
  eggbox_pairs       d/2 independent 2-D egg-boxes: 25**(d/2) modes
  twisted_chain      chain-coupled curved ridge with a closed-form ln Z at any d
  hybrid_rosenbrock  hybrid Rosenbrock with exact draws (not in the paper)
"""

import os
from typing import Any, Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np  # only for the Generator stream that defines the mixture problem
from jax.scipy.special import log_ndtr, logsumexp

# the exact truths, e.g. of the Rosenbrock chain at large d, need double precision
if "JAX_ENABLE_X64" not in os.environ:  # JAX_ENABLE_X64=0 keeps single precision
    jax.config.update("jax_enable_x64", True)


class Problem(NamedTuple):
    name: str
    ndim: int
    loglike: Callable
    logz: float
    truth: Any  # problem specific (dict)


def gaussian_ar1(d=100, s=0.03, rho=0.95) -> Problem:
    """Correlated Gaussian N(0.5, Sigma), Sigma_ij = s^2 rho^|i-j|.  Mass outside the
    cube is negligible."""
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
    g: list[Any] = [None] * d
    ls: list[Any] = [0.0] * d
    g[d - 1] = jnp.ones(grid)
    for k in range(d - 2, -1, -1):
        v = h * B @ g[k + 1]
        sc = v.max()
        g[k], ls[k] = v / sc, ls[k + 1] + jnp.log(sc)
    logI = jnp.log(h * g[0].sum()) + ls[0]
    logz = float(logI - d * jnp.log(2 * lim))
    # forward vectors and site marginals
    f = jnp.ones(grid)
    mean, std, marginals = [], [], []
    for k in range(d):
        p = f * g[k]
        p = p / p.sum()
        mean.append(p @ x)
        std.append(jnp.sqrt(p @ x**2 - mean[k] ** 2))
        marginals.append(p / h)  # density (p sums to 1 over cells of width h)
        f = h * B.T @ f
        f = f / f.max()
    mean, std = jnp.array(mean), jnp.array(std)
    marginals = jnp.stack(marginals)  # (d, grid): exact per-site marginal density

    def loglike(u):
        p = -lim + 2 * lim * u
        return -jnp.sum((a - p[:-1]) ** 2 + b * (p[1:] - p[:-1] ** 2) ** 2)

    return Problem(
        f"rosenbrock_chain_d{d}",
        d,
        loglike,
        logz,
        dict(lim=lim, mean=mean, std=std, marginal_grid=x, marginals=marginals),
    )


def twisted_chain(d=100, s=0.03, beta=5.0) -> Problem:
    """Volume-preserving ("banana"/twisted) shear of an i.i.d.\\ Gaussian, with
    a CLOSED-FORM logZ at any d -- no quadrature, no transfer matrix, no
    numerical truth at all beyond the same "Gaussian mass outside the cube is
    negligible" approximation `gaussian_ar1` already relies on.

    Let y_i ~iid N(0.5, s^2). Define x_1 = y_1 and, sequentially,
    x_i = y_i + beta * ((x_{i-1} - 0.5)^2 - s^2) for i = 2..d -- a chain-coupled
    curved ridge in the same spirit as `rosenbrock_chain` (x_i's conditional
    mean bends nonlinearly with x_{i-1}), but defined so the map y -> x is
    exactly volume preserving: its Jacobian is lower-triangular with every
    diagonal entry equal to 1 (d(x_i)/d(y_i) = 1, since x_i's shift term only
    depends on x_{i-1}, not y_i), so det = 1 regardless of beta or d. A plain
    change of variables then gives Z = integral of the UNTWISTED i.i.d.\\
    Gaussian's density exactly, i.e. logZ = 0.5 * d * log(2 pi s^2) -- the
    curvature changes the shape of the posterior, not the evidence.

    beta=5 (the default) is deliberately conservative, chosen from two checks
    (not just assumed): (1) brute-force d-dimensional grid quadrature matches
    this closed form to 1e-6 at d=2,3,4 for beta in {2,5}, with the mismatch
    growing sharply for beta >= 10 as tail mass starts leaking outside the
    cube; (2) direct forward Monte Carlo at d=100 (2e6 draws) shows beta=5 is
    safely inside the cube with zero divergences and barely any growth in
    spread from site 1 to site 100 (std 0.0299 -> 0.0306), while beta >= 5.5
    already shows the chain diverging to infinity for a growing fraction of
    draws -- this is a quadratic recursion (x_i depends on x_{i-1}^2), with a
    genuine dynamical stability threshold, not just a slowly-growing
    approximation error. Do not increase beta without rechecking both.
    """
    logz = float(0.5 * d * jnp.log(2 * jnp.pi * s**2))

    def loglike(x):
        def step(x_prev, x_i):
            y_i = x_i - beta * ((x_prev - 0.5) ** 2 - s**2)
            return x_i, y_i

        _, ys = jax.lax.scan(step, x[0], x[1:])
        y = jnp.concatenate([x[:1], ys])
        return -0.5 * jnp.sum((y - 0.5) ** 2) / s**2

    return Problem(f"twisted_chain_d{d}", d, loglike, logz, dict(s=s, beta=beta))


def _hybrid_rosenbrock_draws(key, n, n1, n2, mu, a, b):
    """Exact draws over R^d (Pagani et al. 2022, Algorithm 1): x_1 ~ N(mu, 1/(2a)),
    then x_{j,i} | x_{j,i-1} ~ N(x_{j,i-1}^2, 1/(2b)), with x_{j,1} = x_1.
    Returns (n, d) in the coordinate order x_1, block 1, ..., block n2."""
    k1, k2 = jax.random.split(key)
    x1 = mu + jax.random.normal(k1, (n,)) / jnp.sqrt(2 * a)
    eps = jax.random.normal(k2, (n1 - 1, n, n2)) / jnp.sqrt(2 * b)

    def level(prev, e):
        x = prev**2 + e
        return x, x

    _, xs = jax.lax.scan(level, jnp.broadcast_to(x1[:, None], (n, n2)), eps)
    blocks = jnp.moveaxis(xs, 0, -1).reshape(n, n2 * (n1 - 1))  # (n, n2, n1-1)
    return jnp.concatenate([x1[:, None], blocks], 1)


def hybrid_rosenbrock(
    n1=4, n2=33, mu=1.0, a=20.0, b=100.0, lim=20.0, ndraw=20_000_000, seed=0
) -> Problem:
    """Hybrid Rosenbrock (Pagani, Wiegand & Nadarajah, Scand. J. Stat. 49 (2022)
    657-680, arXiv:1903.09556, Eq. 12): d = (n1 - 1) n2 + 1,
    ln L = -a (x_1 - mu)^2 - b sum_j sum_{i=2..n1} (x_{j,i} - x_{j,i-1}^2)^2,
    x_{j,1} = x_1, uniform prior on [-lim, lim]^d.

    Exact: the integral over R^d is pi^(d/2) / (sqrt(a) b^((d-1)/2)) (Proposition 2).
    The box cuts a small tail: ln Z = ln(integral over R^d) + ln P_in - d ln(2 lim),
    with P_in the probability that an exact draw (Algorithm 1) lies in the box,
    estimated from `ndraw` exact draws (seeded, chunked).  Exact posterior samples:
    `truth["draw"](key, n)` (Algorithm 1 draws kept only inside the box).
    """
    d = (n1 - 1) * n2 + 1
    log_int = 0.5 * d * jnp.log(jnp.pi) - 0.5 * jnp.log(a) - 0.5 * (d - 1) * jnp.log(b)
    chunk = 500_000
    key = jax.random.key(seed)
    inside = 0
    for i in range(-(-ndraw // chunk)):
        n = min(chunk, ndraw - i * chunk)
        x = _hybrid_rosenbrock_draws(jax.random.fold_in(key, i), n, n1, n2, mu, a, b)
        inside += int(jnp.sum(jnp.all(jnp.abs(x) < lim, axis=1)))
    p_in = inside / ndraw
    p_in_err = float(np.sqrt(p_in * (1 - p_in) / ndraw))
    logz = float(log_int + np.log(p_in) - d * jnp.log(2 * lim))

    def draw(key, n):
        # exact posterior draws on the box: Algorithm 1, rejected outside
        out, i = [], 0
        while sum(len(o) for o in out) < n:
            x = _hybrid_rosenbrock_draws(
                jax.random.fold_in(key, i), max(n, 100_000), n1, n2, mu, a, b
            )
            out.append(np.asarray(x[np.asarray(jnp.all(jnp.abs(x) < lim, axis=1))]))
            i += 1
        return np.concatenate(out)[:n]

    def loglike(u):
        x = -lim + 2 * lim * u
        xb = x[1:].reshape(n2, n1 - 1)
        prev = jnp.concatenate([jnp.full((n2, 1), x[0]), xb[:, :-1]], 1)
        return -a * (x[0] - mu) ** 2 - b * jnp.sum((xb - prev**2) ** 2)

    return Problem(
        f"hybrid_rosenbrock_d{d}",
        d,
        loglike,
        logz,
        dict(
            n1=n1, n2=n2, mu=mu, a=a, b=b, lim=lim, log_int_R=float(log_int),
            p_in=p_in, p_in_err=p_in_err, ndraw=ndraw,
            logz_mc_err=p_in_err / p_in, draw=draw,
        ),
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
