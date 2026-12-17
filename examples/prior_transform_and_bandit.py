"""Physical priors and the recommended adaptive kernel on a correlated 20-D Gaussian.

`prior_transform` maps the unit cube to parameter space; `denest.adaptive` with the
step/crossover bandit and nsteps = 3 * ndim is the tested default for correlated
targets (docs/ADAPTATION.md).
"""

import jax
import jax.numpy as jnp

from denest import adaptive, evidence, posterior

jax.config.update("jax_enable_x64", True)

d, rho = 20, 0.9
idx = jnp.arange(d)
# AR(1) covariance in parameter space
cov = 0.3**2 * rho ** jnp.abs(idx[:, None] - idx[None])
prec_chol = jnp.linalg.cholesky(jnp.linalg.inv(cov))
lo, hi = -5.0, 5.0  # uniform prior box for every parameter


def prior_transform(u):
    return lo + (hi - lo) * u


def loglike(theta):
    return -0.5 * jnp.sum((prec_chol.T @ theta) ** 2)


run = adaptive.make_sampler(
    loglike,
    d,
    prior_transform=prior_transform,
    nlive=10 * d,
    nbatch=5 * d,
    nsteps=3 * d,
    adapt={"arms": "bandit"},
)
res = run(jax.random.key(0))
logz, err = evidence(res, jax.random.key(1))
exact = 0.5 * (d * jnp.log(2 * jnp.pi) + jnp.linalg.slogdet(cov)[1])
exact -= d * jnp.log(hi - lo)
theta, ess = posterior(res, jax.random.key(2), 4000, prior_transform=prior_transform)
print(
    f"logZ = {logz:.2f} +- {err:.2f} (exact {exact:.2f}); posterior std of theta_1 = "
    f"{theta[:, 0].std():.3f} (0.300); {int(res.neval):.2e} evaluations"
)
