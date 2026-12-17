"""Fixed-move runs on the Rosenbrock chain of hard_suite.py, scored against the exact
per-site marginals of the transfer matrix (`score_chain`).

    python benchmarks/hard_bench.py --problem rosenbrock_chain --ndim 100 \
        --nlive 2000 --steps-mult 2 --seeds 3 [--out results/x.json]

Per run: ln Z error in sigmas, evaluations, wall time, ESS, and per-site mean error /
true std, std ratio and KDE distances of the first sites.  The distances of the paper
(Fig. 6b) are those of problems.chain_site_js.
"""

import argparse
import json
import os
import time

import jax
import jax.numpy as jnp
import numpy as np  # only the Generator streams of the iid-floor reference draws
from jax.scipy.special import logsumexp

import _path  # noqa: F401,E402

# the exact references, e.g. of the Rosenbrock chain at large d, need double precision
if "JAX_ENABLE_X64" not in os.environ:  # JAX_ENABLE_X64=0 keeps single precision
    jax.config.update("jax_enable_x64", True)

from nestde import sampler as dn  # noqa: E402
import hard_suite as hs  # noqa: E402


def _chunk_rows(d, cap=4_000_000):
    """Rows per chunk so that a (chunk, d) temporary has at most `cap` elements."""
    return max(1, cap // d)


def weights(res):
    """Normalised posterior weights of the dead+live points (mean shrinkage)."""
    _, lw = dn._dlogx_and_logw(res.logl, res.n)
    return jnp.exp(lw - logsumexp(lw))


def wmoments(x, w, chunk=None):
    """Weighted mean and std of `x` (M, d), chunked over M.

    `(x - m) ** 2` is computed `chunk` rows at a time: with M in the millions at
    d = 100 a full (M, d) temporary would take several GB.
    """
    chunk = chunk or _chunk_rows(x.shape[1])
    m = w @ x
    ss = sum(
        w[i : i + chunk] @ (x[i : i + chunk] - m) ** 2 for i in range(0, len(x), chunk)
    )
    return m, jnp.sqrt(ss)


# ---------------------------------------------------------------- per problem scoring
def score_chain(p, x, w, neff, rng, nsite=10, nrep=10, fair_seed=0):
    """Posterior accuracy on `rosenbrock_chain`: x (M, d) unit-cube points with
    normalised weights w, neff their effective sample size, rng the caller's numpy
    Generator.  Distances are on the first `nsite` sites, x in parameter units
    ([-lim, lim]); KL in nats; Hellinger in [0, 1], with
    H^2 = 1/2 int (sqrt p - sqrt q)^2.

    Fields: moment errors, `kl_*` and
    `hellinger_*` (KL(exact || KDE) and Hellinger of a KDE of n = min(neff, 5000)
    resampled points, bandwidth `h` chosen on those points) and their `*_iid_floor`.

    Fair comparison (`nrep` > 0; `nrep=0` skips it).  Each of `nrep` draws resamples
    n points with replacement from w, which repeats some; the reference is exact
    draws from the site marginals repeated in the same way, i.e. what a perfect
    sampler would score.  Own Generator (`fair_seed`): `rng` is not advanced.
      h_fair            KDE bandwidth (parameter units) minimising the mean reference
                        KL over the sites among 0.002-0.1: chosen on exact samples
      nrep_fair         number of draws
      unique_frac_fair  mean fraction of distinct points in a draw
      for q in kl (KL(exact || sampler)), kl_rev (KL(sampler || exact)), hellinger:
        {q}_mean_fair, _p05, _p95   site-mean distance of the sampler: median and
                                    5-95% over the draws
        {q}_mean_ref, _p05, _p95    the same for the reference
        {q}_site_fair, {q}_site_ref per-site medians over the draws (lists, site 1
                                    first); {q}_site_ref_p95 the reference's 95th
                                    percentile (a sampler above it deviates there)
      kl_usable_fair, kl_rev_usable_fair  per-site flags: that KL direction is
                        reliable where its reference median is below 2 x 4 H^2 (else
                        it is set by a few points in the tails)
    """
    lim = p.truth["lim"]
    xp = -lim + 2 * lim * x
    m, s = wmoments(xp, w)
    tm, ts = p.truth["mean"], p.truth["std"]
    err = jnp.abs(m - tm) / ts
    out = dict(
        max_mean_err_over_std=float(err.max()),
        mean_mean_err_over_std=float(err.mean()),
        iid_expected_mean_err=float(jnp.sqrt(2 / jnp.pi / neff)),
        std_ratio_mean=float(jnp.mean(s / ts)),
        std_ratio_min=float(jnp.min(s / ts)),
        std_ratio_max=float(jnp.max(s / ts)),
    )

    # exact 1-D marginals of the first `nsite` sites (transfer matrix of
    # hard_suite.rosenbrock_chain) against a 1-D KDE of the recovered samples
    nsite = min(nsite, p.ndim)
    grid = p.truth["marginal_grid"]  # (G,)
    marg = p.truth["marginals"]  # (d, G), density (not probability mass)
    G = grid.shape[0]
    hcell = float(grid[1] - grid[0])

    @jax.jit
    def kde_1d(xs, ws, bw):
        chunk = _chunk_rows(len(xs))  # bound the (chunk, len(xs)) temporary

        def one(gc):
            d2 = (gc[:, None] - xs[None]) ** 2
            return logsumexp(-0.5 * d2 / bw**2 + jnp.log(ws)[None], 1)

        return jnp.concatenate(
            [one(grid[i : i + chunk]) for i in range(0, G, chunk)]
        ) - jnp.log(jnp.sqrt(2 * jnp.pi) * bw)

    def kl_hell(site, xs, ws, bw):
        logp_true = jnp.log(jnp.maximum(marg[site], 1e-300))
        lq = kde_1d(xs, ws, bw)
        lq = lq - jnp.log(jnp.sum(jnp.exp(lq)) * hcell)
        kl_ = float(jnp.sum(marg[site] * (logp_true - lq)) * hcell)
        hell_ = float(
            jnp.sqrt(
                jnp.clip(
                    0.5
                    * jnp.sum((jnp.sqrt(marg[site]) - jnp.exp(0.5 * lq)) ** 2)
                    * hcell,
                    0.0,
                    1.0,
                )
            )
        )
        return kl_, hell_

    n = min(int(neff), 5000)
    sel = rng.choice(len(w), n, p=np.asarray(w / w.sum()))
    ws_sel = jnp.full(n, 1.0 / n)
    bws = [0.01, 0.02, 0.05, 0.1]
    bw = bws[
        int(jnp.argmin(jnp.array([kl_hell(0, xp[sel, 0], ws_sel, b)[0] for b in bws])))
    ]

    ours = [kl_hell(k, xp[sel, k], ws_sel, bw) for k in range(nsite)]
    # iid floor: draws from the exact marginal
    iid = []
    for k in range(nsite):
        probs = np.asarray(marg[k] / marg[k].sum())
        xi = np.asarray(grid)[rng.choice(G, n, p=probs)] + (rng.random(n) - 0.5) * hcell
        iid.append(kl_hell(k, jnp.asarray(xi), ws_sel, bw))
    ours_kl, ours_hell = zip(*ours)
    iid_kl, iid_hell = zip(*iid)
    out.update(
        kl_mean=float(np.mean(ours_kl)),
        kl_max=float(np.max(ours_kl)),
        kl_iid_floor=float(np.mean(iid_kl)),
        hellinger_mean=float(np.mean(ours_hell)),
        hellinger_max=float(np.max(ours_hell)),
        hellinger_iid_floor=float(np.mean(iid_hell)),
        h=bw,
    )
    if nrep:
        out.update(
            _chain_fair(marg, grid, hcell, kde_1d, xp, w, n, nsite, nrep, fair_seed)
        )
    return out


def _chain_fair(marg, grid, hcell, kde_1d, xp, w, n, nsite, nrep, seed):
    """Fair version of score_chain's 1-D comparison (new fields only).

    The sampler's weighted points are drawn with replacement (n per draw), which
    repeats some of them; the reference is exact points repeated in the same way
    (as many fresh draws from the exact marginal as the draw had distinct points,
    each repeated as often as its counterpart), i.e. what a perfect sampler would
    score.  The KDE bandwidth is the one minimising the mean reference KL over the
    sites, so it is chosen on exact samples.  `nrep` independent draws give the
    median and 5-95% range.  Own Generator (`seed`): the caller's `rng` is not
    advanced.
    """
    fr = np.random.default_rng(seed)
    G = grid.shape[0]
    wn = np.asarray(w / w.sum())
    ws = jnp.full(n, 1.0 / n)

    def exact(k, size):  # iid draws from site k's exact marginal, as in the iid floor
        pk = np.asarray(marg[k] / marg[k].sum())
        jitter = (fr.random(size) - 0.5) * hcell
        return np.asarray(grid)[fr.choice(G, size, p=pk)] + jitter

    @jax.jit
    def _dists(pk, xs, bw):
        logp = jnp.log(jnp.maximum(pk, 1e-300))
        lq = kde_1d(xs, ws, bw)
        lq = lq - jnp.log(jnp.sum(jnp.exp(lq)) * hcell)
        q = jnp.exp(lq)
        h2 = 0.5 * jnp.sum((jnp.sqrt(pk) - jnp.sqrt(q)) ** 2) * hcell
        return jnp.stack(
            [
                jnp.sum(pk * (logp - lq)) * hcell,
                jnp.sum(q * (lq - logp)) * hcell,
                jnp.sqrt(jnp.clip(h2, 0.0, 1.0)),
            ]
        )

    def dists(k, xs, bw):  # KL(exact || q), KL(q || exact), Hellinger
        return np.asarray(_dists(marg[k], jnp.asarray(xs), bw))

    reps = []
    for _ in range(nrep):
        idx = fr.choice(len(wn), n, p=wn)
        cnt = np.unique(idx, return_counts=True)[1]
        dup = [np.repeat(exact(k, len(cnt)), cnt) for k in range(nsite)]
        reps.append((idx, len(cnt), dup))
    bws = [0.002, 0.005, 0.01, 0.02, 0.05, 0.1]
    ref_kl = [
        np.mean([dists(k, r[2][k], b)[0] for r in reps for k in range(nsite)])
        for b in bws
    ]
    bw = bws[int(np.argmin(ref_kl))]
    # (nrep, nsite, 3): KL(exact || q), KL(q || exact), Hellinger
    ours = np.array([[dists(k, xp[r[0], k], bw) for k in range(nsite)] for r in reps])
    ref = np.array([[dists(k, r[2][k], bw) for k in range(nsite)] for r in reps])
    uniq = float(np.mean([r[1] for r in reps]) / n)
    out = dict(h_fair=bw, nrep_fair=nrep, unique_frac_fair=uniq)
    four_h2 = 4 * np.median(ref[..., 2], 0) ** 2
    for j, q in enumerate(("kl", "kl_rev", "hellinger")):
        a, b = ours[..., j], ref[..., j]
        out[f"{q}_mean_fair"] = float(np.median(a.mean(1)))
        lo, hi = np.percentile(a.mean(1), [5, 95])
        out[f"{q}_mean_fair_p05"], out[f"{q}_mean_fair_p95"] = float(lo), float(hi)
        out[f"{q}_mean_ref"] = float(np.median(b.mean(1)))
        lo, hi = np.percentile(b.mean(1), [5, 95])
        out[f"{q}_mean_ref_p05"], out[f"{q}_mean_ref_p95"] = float(lo), float(hi)
        out[f"{q}_site_fair"] = np.median(a, 0).tolist()  # per-site medians
        out[f"{q}_site_ref"] = np.median(b, 0).tolist()
        out[f"{q}_site_ref_p95"] = np.percentile(b, 95, 0).tolist()
        if q != "hellinger":  # usable: reference KL not set by a few tail points
            out[f"{q}_usable_fair"] = (np.median(b, 0) < 2 * four_h2).tolist()
    return out


SCORE = dict(rosenbrock_chain=score_chain)


def build(name, d):
    if name == "rosenbrock_chain":
        return hs.rosenbrock_chain(d=d)
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem", required=True, choices=list(SCORE))
    ap.add_argument("--ndim", type=int, default=100)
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
    ap.add_argument(
        "--clustering",
        action="store_true",
        help="clustering of the survivors and jumps between clusters (optional move)",
    )
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    p = build(a.problem, a.ndim)
    m = int(a.steps_mult * p.ndim)

    nb = int(a.nlive * a.batch_frac)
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
        clustering=a.clustering,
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
                clustering=a.clustering,
                device=str(jax.devices()[0]),
                runs=rows,
            ),
            open(a.out, "w"),
            indent=1,
        )


if __name__ == "__main__":
    main()
