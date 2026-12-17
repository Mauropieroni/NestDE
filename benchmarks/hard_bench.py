"""Run the DE nested sampler on the hard suite (hard_suite.py) and score it against
exact truth.

  python hard_bench.py --problem mixture --nlive 2000 --steps-mult 2 --seeds 3 [--out
  results/x.json]

Per run: logZ error in sigmas, evaluations, wall time, ESS, plus problem specific
accuracy:
  gaussian_ar1     mean error / std, std ratio, closed-form KL(truth || Gaussian fit) vs
  iid floor
  rosenbrock_chain per-site mean error / true std and std ratio (exact 1-D transfer
  matrix truth)
  mixture          total-variation distance of recovered mode weights vs exact (and vs
  iid floor), missed modes
  eggbox_pairs     mean 2-D marginal KL on the first pairs vs iid floor (25**pairs modes
  in total)
"""

import argparse
import json
import time

import jax
import jax.numpy as jnp
import numpy as np  # only the Generator streams of the iid-floor reference draws
from jax.scipy.special import logsumexp

import _path  # noqa: F401,E402

jax.config.update("jax_enable_x64", True)

from denest import sampler as dn  # noqa: E402
import hard_suite as hs  # noqa: E402


def weights(res):
    """Normalised posterior weights of the dead+live points (mean shrinkage)."""
    _, lw = dn._dlogx_and_logw(res.logl, res.n)
    return jnp.exp(lw - logsumexp(lw))


def wmoments(x, w):
    m = w @ x
    return m, jnp.sqrt(w @ (x - m) ** 2)


# ---------------------------------------------------------------- per problem scoring
def score_ar1(p, x, w, neff, rng):
    d, cov = p.ndim, p.truth["cov"]
    m = w @ x
    xc = x - m
    C = (xc * w[:, None]).T @ xc
    Ci = jnp.linalg.inv(C)
    dm = m - 0.5
    kl = 0.5 * (
        jnp.trace(Ci @ cov)
        + dm @ Ci @ dm
        - d
        + jnp.linalg.slogdet(C)[1]
        - jnp.linalg.slogdet(cov)[1]
    )
    xi = rng.multivariate_normal(
        jnp.full(d, 0.5), cov, int(neff)
    )  # iid floor, same ESS
    Ci_ = jnp.linalg.inv(jnp.cov(xi.T))
    Ch = jnp.cov(xi.T)
    dmi = xi.mean(0) - 0.5
    kl_iid = 0.5 * (
        jnp.trace(Ci_ @ cov)
        + dmi @ Ci_ @ dmi
        - d
        + jnp.linalg.slogdet(Ch)[1]
        - jnp.linalg.slogdet(cov)[1]
    )
    sd = jnp.sqrt(jnp.diag(cov))
    _, s = wmoments(x, w)
    return dict(
        kl=float(kl),
        kl_iid_floor=float(kl_iid),
        max_mean_err_over_std=float(jnp.max(jnp.abs(m - 0.5) / sd)),
        std_ratio_mean=float(jnp.mean(s / sd)),
        std_ratio_min=float(jnp.min(s / sd)),
    )


def score_chain(p, x, w, neff, rng):
    lim = p.truth["lim"]
    xp = -lim + 2 * lim * x
    m, s = wmoments(xp, w)
    tm, ts = p.truth["mean"], p.truth["std"]
    err = jnp.abs(m - tm) / ts
    return dict(
        max_mean_err_over_std=float(err.max()),
        mean_mean_err_over_std=float(err.mean()),
        iid_expected_mean_err=float(jnp.sqrt(2 / jnp.pi / neff)),
        std_ratio_mean=float(jnp.mean(s / ts)),
        std_ratio_min=float(jnp.min(s / ts)),
        std_ratio_max=float(jnp.max(s / ts)),
    )


def score_mixture(p, x, w, neff, rng):
    t = p.truth
    c, sig, wt = t["centres"], t["sigmas"], t["weights"]
    # responsibility argmax in chunks (n x m x d is large)
    idx = []
    for i in range(0, len(x), 2000):
        z = (x[i : i + 2000, None, :] - c[None]) / sig[None]
        idx.append(jnp.argmax(t["lognorm"][None] - 0.5 * jnp.sum(z**2, -1), 1))
    got = jnp.bincount(jnp.concatenate(idx), weights=w, length=len(wt))
    tv = 0.5 * jnp.abs(got - wt).sum()
    floor = jnp.mean(
        jnp.array(
            [
                0.5 * jnp.abs(rng.multinomial(int(neff), wt) / neff - wt).sum()
                for _ in range(50)
            ]
        )
    )
    big = wt > 0.01
    return dict(
        tv=float(tv),
        tv_iid_floor=float(floor),
        modes_found=int((got > 0).sum()),
        modes_total=len(wt),
        big_modes_missed=int(jnp.sum(big & (got == 0))),
        max_abs_weight_err=float(jnp.abs(got - wt).max()),
    )


def score_egg(p, x, w, neff, rng, npair=10, G=200):
    g = (jnp.arange(G) + 0.5) / G
    UU = jnp.stack(jnp.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)
    ll = (2 + jnp.cos(5 * jnp.pi * UU[:, 0]) * jnp.cos(5 * jnp.pi * UU[:, 1])) ** 5
    logp = ll - logsumexp(ll) - jnp.log(1.0 / G**2)  # density on the unit square
    prob = jnp.exp(logp) / G**2
    cell = 1.0 / G**2

    @jax.jit
    def kde(xs, ws, h):
        def one(ch):
            d2 = jnp.sum((ch[:, None, :] - xs[None]) ** 2, -1)
            return logsumexp(-0.5 * d2 / h**2 + jnp.log(ws)[None], 1)

        return jnp.concatenate(
            [one(UU[i : i + 5000]) for i in range(0, len(UU), 5000)]
        ) - jnp.log(2 * jnp.pi * h**2)

    def kl(xs, ws, h):
        lq = kde(xs, ws, h)
        lq = lq - jnp.log(jnp.sum(jnp.exp(lq)) * cell)
        return float(jnp.sum(jnp.exp(logp) * (logp - lq)) * cell)

    n = int(neff)
    n = min(n, 5000)
    xi = jnp.stack(
        [
            UU[rng.choice(len(UU), n, p=prob)] + (rng.random((n, 2)) - 0.5) / G
            for _ in range(npair)
        ]
    )
    wi = jnp.full(n, 1.0 / n)
    hs_ = [0.004, 0.008, 0.016]
    h = hs_[int(jnp.argmin(jnp.array([kl(xi[0], wi, h) for h in hs_])))]
    # resample to <= 5000 equally weighted points: the KDE cost is grid x samples
    sel = rng.choice(len(w), min(n, 5000), p=w / w.sum())
    xs, ws = x[sel], jnp.full(len(sel), 1.0 / len(sel))
    ours = [kl(xs[:, 2 * k : 2 * k + 2], ws, h) for k in range(npair)]
    iid = [kl(xi[k], wi, h) for k in range(npair)]
    return dict(
        kl_mean=float(jnp.mean(jnp.array(ours))),
        kl_max=float(jnp.max(jnp.array(ours))),
        kl_iid_floor=float(jnp.mean(jnp.array(iid))),
        h=h,
    )


SCORE = dict(
    gaussian_ar1=score_ar1,
    rosenbrock_chain=score_chain,
    mixture=score_mixture,
    eggbox_pairs=score_egg,
)


def build(name, d, kw):
    if name == "gaussian_ar1":
        return hs.gaussian_ar1(d=d)
    if name == "rosenbrock_chain":
        return hs.rosenbrock_chain(d=d)
    if name == "mixture":
        return hs.mixture(d=d, m=kw.get("modes", 64))
    if name == "eggbox_pairs":
        return hs.eggbox_pairs(pairs=d // 2)
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem", required=True, choices=list(SCORE))
    ap.add_argument("--ndim", type=int, default=100)
    ap.add_argument("--modes", type=int, default=64)
    ap.add_argument("--nlive", type=int, default=2000)
    ap.add_argument(
        "--batch-frac", type=float, default=0.5, help="nbatch = nlive * batch_frac"
    )
    ap.add_argument(
        "--steps-mult", type=float, default=2.0, help="nsteps = steps_mult * ndim"
    )
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--dlogz", type=float, default=0.1)
    ap.add_argument(
        "--max-dead-mult",
        type=int,
        default=800,
        help="dead buffer = mult * nlive points",
    )
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    p = build(a.problem, a.ndim, dict(modes=a.modes))
    nb, m = int(a.nlive * a.batch_frac), int(a.steps_mult * p.ndim)
    print(
        f"# {p.name} d={p.ndim} true logZ={p.logz:.3f} nlive={a.nlive} nbatch="
        f"{nb} nsteps={m} devices={jax.devices()}",
        flush=True,
    )
    run = dn.make_sampler(
        p.loglike,
        p.ndim,
        nlive=a.nlive,
        nbatch=nb,
        nsteps=m,
        dlogz=a.dlogz,
        max_dead=a.max_dead_mult * a.nlive,
    )
    rng = np.random.default_rng(0)
    rows = []
    for seed in range(a.seeds):
        t = time.time()
        r = run(jax.random.key(seed))
        jax.block_until_ready(r.logl)
        dt = time.time() - t
        lz, err = dn.evidence(r, jax.random.key(100 + seed))
        lz, err = float(lz), float(err)
        w = weights(r)
        neff = 1 / jnp.sum(w**2)
        x = r.u
        row = dict(
            seed=seed,
            time=dt,
            logz=lz,
            logz_err=err,
            z=(lz - p.logz) / err,
            niter=int(r.niter),
            evals=int(r.neval),
            acc=float(r.nacc / r.neval),
            ess=float(neff),
        )
        row.update(SCORE[a.problem](p, x, w, neff, rng))
        rows.append(row)
        print(
            json.dumps(
                {
                    k: (round(v, 4) if isinstance(v, float) else v)
                    for k, v in row.items()
                }
            ),
            flush=True,
        )
    if a.out:
        json.dump(
            dict(
                problem=p.name,
                ndim=p.ndim,
                true_logz=p.logz,
                nlive=a.nlive,
                nbatch=nb,
                nsteps=m,
                device=str(jax.devices()[0]),
                runs=rows,
            ),
            open(a.out, "w"),
            indent=1,
        )


if __name__ == "__main__":
    main()
