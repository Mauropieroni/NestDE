"""Handley-lab blackjax nested slice sampling on the hard suite, scored like
hard_bench.py.

  python hard_blackjax.py --problem mixture --nlive 2000 --inner-mult 5 --seeds 1 --out
  results/hard/blackjax_mixture.json

Run with the blackjax venv.  Evaluations count every slice evaluation (stepping out +
shrinking).
"""

import argparse
import json
import time

import numpy as np  # only the Generator stream of the equal-weight resampling

import hard_bench as hb  # enables x64, imports denest/hard_suite
import jax
import jax.numpy as jnp
from blackjax.ns import utils as nsu
from blackjax.ns.base import NSInfo, StateWithLogLikelihood

from bench_vs_blackjax import make_bj_runner


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem", required=True, choices=list(hb.SCORE))
    ap.add_argument("--ndim", type=int, default=100)
    ap.add_argument("--modes", type=int, default=64)
    ap.add_argument("--nlive", type=int, default=2000)
    ap.add_argument("--batch-frac", type=float, default=0.5)
    ap.add_argument(
        "--inner-mult",
        type=float,
        default=5.0,
        help="num_inner_steps = inner_mult * ndim",
    )
    ap.add_argument("--max-iter", type=int, default=700)
    ap.add_argument("--dlogz", type=float, default=0.1)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    p = hb.build(a.problem, a.ndim, dict(modes=a.modes))
    N, K, m = a.nlive, int(a.nlive * a.batch_frac), int(a.inner_mult * p.ndim)
    print(
        f"# blackjax {p.name} d={p.ndim} true logZ={p.logz:.3f} nlive={N} nbatch="
        f"{K} inner_steps={m} {jax.devices()}",
        flush=True,
    )
    case = type(
        "C",
        (),
        dict(ndim=p.ndim, loglike=staticmethod(p.loglike), prior_transform=None),
    )()
    _, core = make_bj_runner(case, N, K, m, a.max_iter, a.dlogz)
    rng = np.random.default_rng(0)
    rows = []
    for seed in range(a.seeds):
        t = time.time()
        live, it, pos, ll, lb, lp, nev = core(jax.random.key(seed))
        jax.block_until_ready(it)
        dt = time.time() - t
        n = int(it) * K
        parts = StateWithLogLikelihood(
            jnp.concatenate([pos[:n], live.position]),
            jnp.concatenate([lp[:n], live.logdensity]),
            jnp.concatenate([ll[:n], live.loglikelihood]),
            jnp.concatenate([lb[:n], live.loglikelihood_birth]),
        )
        dead = NSInfo(parts, None)
        lw = nsu.log_weights(jax.random.key(100 + seed), dead, 200)
        lz = jax.scipy.special.logsumexp(lw, axis=0)
        w = jnp.mean(jnp.exp(lw - lz[None]), axis=1)
        w = w / w.sum()
        neff = 1 / jnp.sum(w**2)
        x = parts.position
        lzm, err = float(lz.mean()), float(lz.std())
        row = dict(
            seed=seed,
            time=dt,
            logz=lzm,
            logz_err=err,
            z=(lzm - p.logz) / err,
            niter=int(it),
            evals=int(nev) + N,
            ess=float(neff),
            hit_max_iter=bool(int(it) >= a.max_iter),
        )
        if a.problem == "eggbox_pairs":
            # score_egg builds (5000 x n x 2) tensors: resample to <= 4000 equal-weight
            # points to fit memory
            n = int(min(neff, 4000))
            idx = jnp.minimum(
                jnp.searchsorted(jnp.cumsum(w), (jnp.arange(n) + rng.random()) / n),
                len(w) - 1,
            )
            x, w, neff = x[idx], jnp.full(n, 1.0 / n), float(n)
        row.update(hb.SCORE[a.problem](p, x, w, neff, rng))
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
                nlive=N,
                nbatch=K,
                inner_steps=m,
                device=str(jax.devices()[0]),
                runs=rows,
            ),
            open(a.out, "w"),
            indent=1,
        )


if __name__ == "__main__":
    main()
