"""Multimodal example with a corner plot against the reference posterior.

Three well separated Gaussian modes in 4-D with unequal weights.  Blue: samples from
the sampler; black: the exact (reference) posterior.  Needs matplotlib.  With many
modes use a large nlive: modes with few live points drift in weight (see the report).
"""

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from jax.scipy.special import logsumexp

from denest import evidence, make_sampler, posterior

jax.config.update("jax_enable_x64", True)

d, s = 4, 0.03
centres = jnp.array([[0.25] * d, [0.5, 0.75, 0.5, 0.25], [0.75, 0.3, 0.7, 0.7]])
w = jnp.array([0.5, 0.3, 0.2])


def loglike(u):
    return logsumexp(jnp.log(w) - 0.5 * jnp.sum(((u - centres) / s) ** 2, 1))


run = make_sampler(loglike, d, nlive=2000, nbatch=1000, nsteps=4 * d, progress=True)
res = run(jax.random.key(0))
logz, err = evidence(res, jax.random.key(1))
x, ess = posterior(res, jax.random.key(2), 20000)
truth_logz = jnp.log(jnp.sum(w * (s * jnp.sqrt(2 * jnp.pi)) ** d))
near = jnp.argmin(((x[:, None, :] - centres[None]) ** 2).sum(-1), 1)
print(f"logZ = {logz:.3f} +- {err:.3f} (exact {truth_logz:.3f}); ESS {ess:.0f}")
print("mode weights", jnp.bincount(near, length=3) / len(x), "exact", w)

# reference posterior: exact samples of the Gaussian mixture
kc, kn = jax.random.split(jax.random.key(3))
comp = jax.random.choice(kc, 3, (20000,), p=w)
ref = centres[comp] + s * jax.random.normal(kn, (20000, d))

edges = jnp.linspace(0.0, 1.0, 61)
mid = 0.5 * (edges[1:] + edges[:-1])
fig, ax = plt.subplots(d, d, figsize=(8, 8))
for i in range(d):
    for j in range(d):
        a = ax[i, j]
        if j > i:
            a.axis("off")
        elif i == j:
            a.hist(x[:, i], edges, density=True, color="C0", alpha=0.6, label="denest")
            a.hist(
                ref[:, i],
                edges,
                density=True,
                histtype="step",
                color="k",
                label="exact",
            )
        else:
            ours = jnp.histogram2d(x[:, j], x[:, i], (edges, edges))[0]
            exact = jnp.histogram2d(ref[:, j], ref[:, i], (edges, edges))[0]
            lv = ours.max() * jnp.array([0.05, 0.2, 0.4, 0.6, 0.8, 1.0])
            a.contourf(mid, mid, ours.T, levels=lv, cmap="Blues")
            a.contour(mid, mid, exact.T, levels=3, colors="k", linewidths=0.6)
        a.set_xticks([])
        a.set_yticks([])
ax[0, 0].legend(fontsize=7, loc="upper right")
fig.savefig("multimodal_corner.png", dpi=120)
print("saved multimodal_corner.png (blue: denest, black: exact posterior)")
