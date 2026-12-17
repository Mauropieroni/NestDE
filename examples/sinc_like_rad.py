"""Radial sinc-squared likelihood on a wide uniform prior, with a corner plot.

L(theta) = sinc(s |theta|)^2 on the box [-100, 100]^d: a central peak of radius 1/s
surrounded by spherical shells whose height decays as 1 / r^2.  The radial posterior
is p(r) ~ r^(d-1) f(r) sinc(s r)^2, with f(r) the fraction of the sphere of radius r
inside the box (1 for r <= 100).  Since r^(d-1) sinc^2 ~ r^(d-3), for d >= 3 the
shells far from the origin carry almost all of the mass and the posterior fills the
box.  The exact evidence, moments and reference samples come from 1-D numerics in r.
Blue: samples from the sampler; black: the exact posterior.  Needs matplotlib, corner.
"""

import jax
import jax.numpy as jnp
import numpy as np
import matplotlib.pyplot as plt
import corner
from scipy.special import gammaln

from denest import evidence, make_sampler, posterior

jax.config.update("jax_enable_x64", True)

d, s = 4, 1.0
lo, hi = -100.0, 100.0  # uniform prior box for every parameter


def prior_transform(u):
    return lo + (hi - lo) * u


def loglike_r(r):
    return jnp.log(jnp.sinc(s * r) ** 2)  # jnp.sinc(x) = sin(pi x) / (pi x)


def loglike(theta):
    return loglike_r(jnp.sqrt(jnp.sum(theta**2)))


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
x = np.array(x)
r_x = np.linalg.norm(x, axis=1)

# exact radial posterior on a fine grid (~100 points per shell); f(r) from the
# distribution of max_i |u_i| over uniform directions u
rng = np.random.default_rng(3)
u = rng.normal(size=(1_000_000, d))
u /= np.linalg.norm(u, axis=1, keepdims=True)
umax = np.sort(np.abs(u).max(1))
L = hi  # box half-width (the box is centred on the origin)
r = np.linspace(0.0, np.sqrt(d) * L, 2_000_001)[1:]
dr = r[1] - r[0]
f = np.searchsorted(umax, L / r, side="right") / umax.size
w = r ** (d - 1) * f * np.sinc(s * r) ** 2  # unnormalised p(r)
log_area = np.log(2) + 0.5 * d * np.log(np.pi) - gammaln(0.5 * d)  # |S^(d-1)|
truth_logz = log_area + np.log(np.sum(w) * dr) - d * np.log(hi - lo)
p_r = w / np.sum(w)
std_exact = np.sqrt(np.sum(r**2 * p_r) / d)  # per coordinate: E[theta_i^2] = E[r^2]/d
main = np.sum(p_r[r < 1 / s])  # mass inside the central peak (first zero at r = 1/s)

print(f"logZ = {logz:.3f} +- {err:.3f} (exact {truth_logz:.3f}); ESS {ess:.0f}")
print(f"E[r] = {r_x.mean():.2f} (exact {np.sum(r * p_r):.2f})")
print(f"std per coordinate = {x.std(0).round(2)} (exact {std_exact:.2f})")
print(
    f"central-peak weight {np.mean(r_x < 1 / s):.2e} (exact {main:.2e}); "
    f"{int(res.neval):.2e} evaluations"
)

# reference posterior: r by inverse CDF, direction uniform, conditioned on the box
nref = 20000
r_ref = np.interp(rng.uniform(size=nref), np.cumsum(p_r), r)
ref = np.empty((nref, d))
todo = np.arange(nref)
while todo.size:
    v = rng.normal(size=(todo.size, d))
    v *= (r_ref[todo] / np.linalg.norm(v, axis=1))[:, None]
    ok = np.abs(v).max(1) <= L
    ref[todo[ok]] = v[ok]
    todo = todo[~ok]

labels = [f"$\\theta_{i}$" for i in range(d)]
fig = corner.corner(
    x,
    labels=labels,
    bins=50,
    range=[(lo, hi)] * d,
    plot_datapoints=False,
    plot_contours=True,
    contour_kwargs={"colors": "C0", "linewidths": 0.5},
    hist_kwargs={"color": "C0", "alpha": 0.6, "density": True},
)
corner.corner(
    ref,
    labels=labels,
    bins=50,
    range=[(lo, hi)] * d,
    plot_datapoints=False,
    plot_density=False,
    plot_contours=True,
    contour_kwargs={"colors": "k", "linewidths": 0.5},
    hist_kwargs={"color": "k", "density": True},
    fig=fig,
)
fig.savefig("sinc_corner.png", dpi=120)

# radial marginal: the variable the likelihood depends on
fig, ax = plt.subplots(figsize=(6, 3.5))
edges = np.linspace(0.0, np.sqrt(d) * L, 101)
ax.hist(r_x, edges, density=True, color="C0", alpha=0.6, label="denest")
mass = np.histogram(r, edges, weights=p_r)[0]  # exact p(r) averaged over each bin
ax.stairs(mass / np.diff(edges), edges, color="k", label="exact")
ax.set(xlabel="$r = |\\theta|$", ylabel="$p(r)$", xlim=(0, edges[-1]))
ax.legend()
fig.tight_layout()
fig.savefig("sinc_radius.png", dpi=120)
print("saved sinc_corner.png, sinc_radius.png (blue: denest, black: exact posterior)")
