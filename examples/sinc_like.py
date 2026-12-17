"""Sinc-squared likelihood on a wide uniform prior, with a corner plot.

L(theta) = prod_i sinc(theta_i / s)^2 on the box [-100, 100]^d: a narrow central peak
(~90% of the mass per dimension) surrounded by thousands of side lobes decaying as
1 / theta^2.  The target is separable, so the exact evidence and reference posterior
come from 1-D numerics.  Blue: samples from the sampler; black: the exact posterior.
Needs matplotlib.
"""

import jax
import jax.numpy as jnp
import numpy as np
import matplotlib.pyplot as plt
import corner

from denest import evidence, make_sampler, posterior

jax.config.update("jax_enable_x64", True)

d, s = 4, 10.0
lo, hi = -100.0, 100.0  # uniform prior box for every parameter


def prior_transform(u):
    return lo + (hi - lo) * u


def loglike_1d(t):
    return jnp.log(jnp.sinc(t * s) ** 2)  # jnp.sinc(x) = sin(pi x) / (pi x)


def loglike(theta):
    return jnp.sum(loglike_1d(theta))


run = make_sampler(
    loglike,
    d,
    prior_transform=prior_transform,
    nlive=10000,
    nbatch=1000,
    nsteps=4 * d,
    progress=True,
)
res = run(jax.random.key(0))
logz, err = evidence(res, jax.random.key(1))
x, ess = posterior(res, jax.random.key(2), 20000, prior_transform=prior_transform)

# exact 1-D marginal on a fine grid (~60 points per lobe); Z factorises over dims
grid = jnp.linspace(lo, hi, 400_001)
dt = grid[1] - grid[0]
p1 = jnp.exp(loglike_1d(grid))
z1 = jnp.sum(p1) * dt / (hi - lo)
truth_logz = d * jnp.log(z1)
cdf = jnp.cumsum(p1) / jnp.sum(p1)
# fraction of the mass with every coordinate in the central lobe |theta_i| < s
main = jnp.sum(jnp.where(jnp.abs(grid) < s, p1, 0.0)) / jnp.sum(p1)
print(f"logZ = {logz:.3f} +- {err:.3f} (exact {truth_logz:.3f}); ESS {ess:.0f}")
print(
    f"central-lobe weight {jnp.mean(jnp.all(jnp.abs(x) < s, 1)):.3f} "
    f"(exact {main**d:.3f}); {int(res.neval):.2e} evaluations"
)

# reference posterior: independent inverse-CDF draws per coordinate
v = jax.random.uniform(jax.random.key(3), (20000, d))
ref = jnp.interp(v, cdf, grid)

xx = np.array(x)
# exact 1-D moments (same for every coordinate): the mean vanishes by symmetry, and since
# t^2 sinc(s t)^2 = sin(pi s t)^2 / (pi s)^2 the variance is set by the prior width, not s:
# var = [hi - sin(2 pi s hi) / (2 pi s)] / [(pi s)^2 * int_{-hi}^{hi} sinc(s t)^2 dt]
truth_mean = jnp.sum(grid * p1) / jnp.sum(p1)
truth_std = jnp.sqrt(jnp.sum(grid**2 * p1) / jnp.sum(p1) - truth_mean**2)
approx_std = jnp.sqrt(
    (hi - jnp.sin(2 * jnp.pi * s * hi) / (2 * jnp.pi * s))
    / ((jnp.pi * s) ** 2 * z1 * (hi - lo))
)
print(f"mean {xx.mean(0)} (exact {truth_mean:.3f})")
print(f"std  {xx.std(0)} (exact {truth_std:.3f}, closed form {approx_std:.3f})")
fig = corner.corner(
    xx,
    labels=[f"$\\theta_{i}$" for i in range(d)],
    bins=50,
    plot_datapoints=False,
    plot_contours=True,
    contour_kwargs={"colors": "C0", "linewidths": 0.5},
    hist_kwargs={"color": "C0", "alpha": 0.6},
)
corner.corner(
    np.array(ref),
    labels=[f"$\\theta_{i}$" for i in range(d)],
    bins=50,
    plot_datapoints=False,
    plot_contours=True,
    contour_kwargs={"colors": "k", "linewidths": 0.5},
    hist_kwargs={"color": "k", "alpha": 0.6},
    fig=fig,
)

fig.savefig("sinc_corner.png", dpi=120)
print("saved sinc_corner.png (blue: denest, black: exact posterior)")
