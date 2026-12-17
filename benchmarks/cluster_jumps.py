#!/usr/bin/env python
"""Mode weights with and without clustering=True (optional move, Sec. III D).

    python benchmarks/cluster_jumps.py PROBLEM [--d D] [--seeds 5] [--nlive N]
           [--variants none,clustering] [--fixed-moves] [--batched] [--x64]

Variants:
  none         the default sampler, no clustering
  clustering   clustering=True: clusters (connected parts of L > L*), DE with the
               cluster's or all donors, translation or affine jumps between clusters

PROBLEM (exact or numerically exact ln Z and mode weights):
  eggbox     (2 + prod cos(x_i/2))^5 on [0, 10 pi]^d: 18 modes in 2-D, 108 in 3-D
             (d = 3 needs nlive ~ 3000 or more)
  widths     3 Gaussians, sigma 0.01 / 0.02 / 0.04, weights 0.2 / 0.3 / 0.5; the
             narrow mode has a tiny prior volume (tests mode discovery, not weights)
  aniso      3 equal-volume Gaussians: isotropic, 3:1 axes, rotated 3:1; 0.2/0.3/0.5
  banana     curved banana (3x volume) + Gaussian, weights 0.5 / 0.5
  shells     two Gaussian shells, r = 0.12 / 0.09, width 0.01, amplitudes chosen so
             the weights are comparable
Per variant: mean ln Z error and its scatter over seeds, total-variation distance of the
mode weights, worst per-mode rms relative error, fraction of (seed, mode) pairs with a
lost mode (< 10% of its weight), mean jump acceptance (adaptive moves only), likelihood
calls per run (neval, with the calls of the clustering), time.
Examples (GPU):
    python benchmarks/cluster_jumps.py aniso --d 20 --seeds 5 --batched
    python benchmarks/cluster_jumps.py eggbox --d 3 --nlive 4000 --seeds 3 --batched
"""

import argparse
import inspect
import itertools
import math
import time

import _path  # noqa: F401
import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import logsumexp
from scipy import integrate, special

import nestde
from nestde import sampler as fixed_sampler


def eggbox(d=2):
    """(2 + prod_i cos(x_i / 2))^5 on [0, 10 pi]^d: 18 peaks in 2-D, 108 in 3-D."""
    if d not in (2, 3):
        raise ValueError("eggbox: d = 2 or 3")
    pk = np.array([p for p in itertools.product(range(6), repeat=d) if sum(p) % 2 == 0])
    pk = pk / 5.0

    def ll(u):
        return 5.0 * jnp.log(2.0 + jnp.prod(jnp.cos(10 * jnp.pi * u / 2)))

    def mode_of(u):
        return np.argmin(((u[:, None] - pk[None]) ** 2).sum(-1), 1)

    # truth on a grid (midpoints), in slabs to bound memory
    ng = 4000 if d == 2 else 240
    g = (np.arange(ng) + 0.5) / ng
    lz, w = [], np.zeros(len(pk))
    for i0 in range(ng):
        U = np.stack(np.meshgrid(*([g[i0:i0 + 1]] + [g] * (d - 1)), indexing="ij"), -1)
        U = U.reshape(-1, d)
        lg = 5 * np.log(2 + np.prod(np.cos(10 * np.pi * U / 2), 1))
        lz.append(special.logsumexp(lg))
        w += np.bincount(mode_of(U), np.exp(lg - 5 * np.log(3.0)), len(pk))
    return ll, mode_of, special.logsumexp(lz) - d * np.log(ng), w / w.sum()


def _gauss_mixture(c, L, w):
    """ln L and mode assignment of a mixture of Gaussians u = c_k + L_k z."""
    Li = np.stack([np.linalg.inv(m) for m in L])
    d = c.shape[1]
    const = np.log(w) - np.array([np.log(abs(np.linalg.det(m))) for m in L]) \
        - 0.5 * d * np.log(2 * np.pi)
    Lij, cj, constj = jnp.array(Li), jnp.array(c), jnp.array(const)

    def ll(u):
        z = jnp.einsum("kij,kj->ki", Lij, u - cj)
        return logsumexp(constj - 0.5 * jnp.sum(z**2, 1))

    def mode_of(u):
        z = np.einsum("kij,nkj->nki", Li, u[:, None] - c[None])
        return np.argmax(const[None] - 0.5 * (z**2).sum(-1), 1)

    return ll, mode_of, 0.0, np.asarray(w)


def widths(d=10):
    c = np.array([[0.25] * d, [0.5] + [0.75] * (d - 1), [0.75] * d])
    L = [np.eye(d) * s for s in (0.01, 0.02, 0.04)]
    return _gauss_mixture(c, L, [0.2, 0.3, 0.5])


def aniso(d=20):
    rng = np.random.default_rng(42)
    c = np.array([[0.25] * d, [0.5] + [0.75] * (d - 1), [0.75] * d])
    s0 = 0.02
    diag = np.diag(np.where(np.arange(d) < d // 2, 1.5 * s0, s0 / 1.5))
    Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    return _gauss_mixture(c, [np.eye(d) * s0, diag, Q @ diag], [0.2, 0.3, 0.5])


def banana(d=20):
    sb = sg = 0.02
    bend = 0.15
    c1 = np.array([0.35, 0.2] + [0.5] * (d - 2))
    c2 = np.array([0.75] * d)

    def ll(u):
        t = (u - c1) / sb
        t2 = t[1] - bend * (t[0] ** 2 - 9.0)
        lb = (-0.5 * ((t[0] / 3.0) ** 2 + t2**2 + jnp.sum(t[2:] ** 2))
              - d * jnp.log(sb * jnp.sqrt(2 * jnp.pi)) - jnp.log(3.0))
        lg = -0.5 * jnp.sum(((u - c2) / sg) ** 2)
        lg = lg - d * jnp.log(sg * jnp.sqrt(2 * jnp.pi))
        return jnp.logaddexp(lb, lg) + jnp.log(0.5)

    def mode_of(u):
        return (np.linalg.norm(u - c2, axis=1) < 0.25).astype(int)

    return ll, mode_of, 0.0, np.array([0.5, 0.5])


def shells(d=20):
    c = np.array([[0.3] * d, [0.72] * d])
    r = np.array([0.12, 0.09])
    wd = 0.01
    amp = np.array([0.0, (d - 1) * np.log(r[0] / r[1])])  # comparable weights
    cj, rj, aj = jnp.array(c), jnp.array(r), jnp.array(amp)

    def ll(u):
        rho = jnp.sqrt(jnp.sum((u - cj) ** 2, 1))
        return logsumexp(aj - 0.5 * ((rho - rj) / wd) ** 2)

    def mode_of(u):
        return np.argmin(np.linalg.norm(u[:, None] - c[None], axis=-1), 1)

    lSd = math.log(2) + 0.5 * d * math.log(math.pi) - special.gammaln(d / 2)
    lZ = []
    for k in range(2):
        def f(p, k=k):
            return np.exp((d - 1) * np.log(p / r[k]) - 0.5 * ((p - r[k]) / wd) ** 2)
        val = integrate.quad(f, 1e-9, r[k] + 12 * wd, points=[r[k]])[0]
        lZ.append(amp[k] + lSd + (d - 1) * np.log(r[k]) + np.log(val))
    lZ = np.array(lZ)
    lse = np.asarray(special.logsumexp(lZ))  # a numpy float
    return ll, mode_of, float(lse), np.exp(lZ - lse)


PROBLEMS = dict(eggbox=eggbox, widths=widths, aniso=aniso, banana=banana, shells=shells)
VARIANTS = {"none": {}, "clustering": dict(clustering=True)}


def main():
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("problem", choices=PROBLEMS)
    ap.add_argument("--d", type=int, default=None,
                    help="dimension (default per problem)")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--nlive", type=int, default=None, help="default: the sampler's")
    ap.add_argument("--nbatch", type=int, default=None)
    ap.add_argument("--variants", default="none,clustering")
    ap.add_argument("--fixed-moves", action="store_true",
                    help="nestde.sampler.make_sampler instead of the adaptive default")
    ap.add_argument("--batched", action="store_true", help="all seeds in one call")
    ap.add_argument("--x64", action="store_true", help="double precision")
    a = ap.parse_args()
    if a.x64:
        jax.config.update("jax_enable_x64", True)
    kw = {} if a.d is None else dict(d=a.d)
    ll, mode_of, lz0, w0 = PROBLEMS[a.problem](**kw)
    d = a.d or inspect.signature(PROBLEMS[a.problem]).parameters["d"].default
    make = fixed_sampler.make_sampler if a.fixed_moves else nestde.make_sampler
    print(f"== {a.problem} d={d}: true lnZ {lz0:.3f}, weights {np.round(w0, 3)}; "
          f"{'fixed' if a.fixed_moves else 'adaptive'} moves, {jax.devices()[0]}")
    size = {k: v for k, v in dict(nlive=a.nlive, nbatch=a.nbatch).items() if v}
    keys = jax.random.split(jax.random.key(0), a.seeds)
    for v in a.variants.split(","):
        run = make(ll, d, **size, **VARIANTS[v])
        t0 = time.time()
        res = run.batched(keys) if a.batched else [run(k) for k in keys]
        dt = time.time() - t0
        lz, wr, ja, nev = [], [], [], []
        for r in res:
            _, logw = fixed_sampler._dlogx_and_logw(r.logl, r.n)
            p = np.exp(np.asarray(logw - logw.max(), dtype=np.float64))
            w = np.bincount(mode_of(np.asarray(r.u)), p, len(w0))
            wr.append(w / w.sum())
            lz.append(float(logsumexp(logw)))
            nev.append(float(r.neval))
            diag = getattr(r, "diag", None)  # adaptive moves only
            if diag is not None and len(diag["jump_acc"]):
                ja.append(float(jnp.nanmean(diag["jump_acc"])))
        wr, lz = np.array(wr), np.array(lz)
        tv = 0.5 * np.abs(wr - w0).sum(1)
        rel = np.sqrt(np.mean(((wr - w0) / w0) ** 2, 0))
        print(f"{v:9s} lnZ err {lz.mean() - lz0:+.3f} (scatter {lz.std():.3f})  "
              f"TV {tv.mean():.3f}  worst-mode rel err {rel.max():.2f}  "
              f"lost {np.mean(wr < 0.1 * w0):.2f}  "
              f"jump acc {np.mean(ja) if ja else float('nan'):.2f}  "
              f"neval {np.mean(nev):.3g}  [{dt:.0f}s]",
              flush=True)


if __name__ == "__main__":
    main()
