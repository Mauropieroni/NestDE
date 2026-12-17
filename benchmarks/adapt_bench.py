"""Benchmark harness for the fixed baseline (denest.sampler) vs the adaptive sampler.

  python adapt_bench.py --problem gaussian_ar1 --d 50 --nlive 1000 --seeds 6 \
      --method fixed --nsteps 100,200,400 --out results/adaptive/r0_ar1.json
  python adapt_bench.py --problem gaussian_ar1 --d 50 --method adaptive \
      --adapt '{"steps": true, "R_star": 1.0}' --nsteps 1600      # nsteps -> m_max
      default

Per run: z-score, evaluations (nlive + neval), sequential depth (sum of DE steps
over generations), wall time, ESS, problem specific accuracy vs exact truth and
vs the iid floor.  Per configuration: mean z, fraction |z| < 2, std of logZ over
seeds / mean reported err (error-bar honesty), and the median R reached.
"""

import argparse
import json
import time

import jax
import jax.numpy as jnp
import numpy as np  # only the Generator streams (problem centres, iid floors)
from jax.scipy.special import logsumexp

import _path  # noqa: F401,E402

jax.config.update("jax_enable_x64", True)

from denest import sampler as dn_fixed  # noqa: E402
from denest import adaptive as dn_adapt  # noqa: E402
import hard_bench as hb  # noqa: E402
import hard_suite as hs  # noqa: E402


def score_gauss(p, x, w, neff, rng):
    m, s = hb.wmoments(x, w)
    s0 = p.truth["std"]
    return dict(
        max_mean_err_over_std=float(jnp.max(jnp.abs(m - 0.5) / s0)),
        std_ratio_mean=float(jnp.mean(s / s0)),
    )


def multiscale_problem(d, seed=0):
    """6 isotropic modes, sigma 0.02*{1,1,2,2,4,4} (volume ratio 4^d), weights
    {.3,.05,.3,.05,.25,.05}; exact logZ = 0 (up to mass in cube)."""
    sig = 0.02 * jnp.array([1.0, 1.0, 2.0, 2.0, 4.0, 4.0])  # 4x width spread
    w = jnp.array([0.3, 0.05, 0.3, 0.05, 0.25, 0.05])
    w = w / w.sum()
    c = np.random.default_rng(seed).uniform(0.25, 0.75, (6, d))
    cj, sj = jnp.asarray(c), sig
    lw = jnp.log(w) - d * jnp.log(sig * jnp.sqrt(2 * jnp.pi))

    def ll(x):
        return logsumexp(lw - 0.5 * jnp.sum((x - cj) ** 2, 1) / sj**2)

    return hs.Problem(
        f"multiscale_d{d}", d, ll, 0.0, dict(centres=c, sigmas=sig, weights=w)
    )


def score_multi(p, x, w, neff, rng):
    t = p.truth
    c, sig, wt = t["centres"], t["sigmas"], t["weights"]
    idx = jnp.argmin(jnp.sum((x[:, None, :] - c[None]) ** 2, -1) / sig[None] ** 2, 1)
    got = jnp.bincount(idx, weights=w, minlength=6)
    floor = jnp.mean(
        jnp.array(
            [
                0.5 * jnp.abs(rng.multinomial(int(neff), wt) / neff - wt).sum()
                for _ in range(50)
            ]
        )
    )
    return dict(
        tv=float(0.5 * jnp.abs(got - wt).sum()),
        tv_iid_floor=float(floor),
        err_narrow=float(jnp.abs(got[:2] - wt[:2]).sum()),
        err_mid=float(jnp.abs(got[2:4] - wt[2:4]).sum()),
        err_wide=float(jnp.abs(got[4:] - wt[4:]).sum()),
        weights=[round(float(v), 3) for v in got],
    )


SCORE = dict(
    multiscale=score_multi,
    gaussian_ar1=hb.score_ar1,
    rosenbrock_chain=hb.score_chain,
    mixture=hb.score_mixture,
    eggbox_pairs=hb.score_egg,
    gauss=score_gauss,
)


def build(name, d, modes):
    if name == "gaussian_ar1":
        return hs.gaussian_ar1(d=d)
    if name == "rosenbrock_chain":
        return hs.rosenbrock_chain(d=d)
    if name == "mixture":
        return hs.mixture(d=d, m=modes)
    if name == "eggbox_pairs":
        return hs.eggbox_pairs(pairs=d // 2)
    if name == "multiscale":
        return multiscale_problem(d)
    if name == "gauss":
        # isotropic Gaussian, sigma=0.05, exact logZ = 0 for the normalised form
        s = 0.05

        def ll(x):
            return -0.5 * jnp.sum(((x - 0.5) / s) ** 2) - d * jnp.log(
                s * jnp.sqrt(2 * jnp.pi)
            )

        return hs.Problem(f"gauss{d}", d, ll, 0.0, dict(std=jnp.full(d, s)))
    raise ValueError(name)


def weights(res):
    return hb.weights(res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem", required=True, choices=list(SCORE))
    ap.add_argument("--d", type=int, default=50)
    ap.add_argument("--modes", type=int, default=32)
    ap.add_argument("--nlive", type=int, default=1000)
    ap.add_argument("--batch-frac", type=float, default=0.5)
    ap.add_argument(
        "--nsteps",
        default="200",
        help="comma list; fixed steps (fixed) or m_max (adaptive)",
    )
    ap.add_argument("--method", default="fixed", choices=["fixed", "adaptive"])
    ap.add_argument(
        "--adapt", default="{}", help="JSON dict for the adaptive `adapt` argument"
    )
    ap.add_argument("--cr", type=float, default=0.9)
    ap.add_argument("--jump-prob", type=float, default=None)
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--dlogz", type=float, default=0.1)
    ap.add_argument("--max-dead-mult", type=int, default=600)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    p = build(a.problem, a.d, a.modes)
    K = int(a.nlive * a.batch_frac)
    rng = np.random.default_rng(0)
    out = []
    for m in [int(v) for v in a.nsteps.split(",")]:
        kw = dict(
            nlive=a.nlive,
            nbatch=K,
            nsteps=m,
            cr=a.cr,
            dlogz=a.dlogz,
            max_dead=a.max_dead_mult * a.nlive,
        )
        if a.jump_prob is not None:
            kw["jump_prob"] = a.jump_prob
        if a.method == "fixed":
            run = dn_fixed.make_sampler(p.loglike, p.ndim, **kw)
            ev = dn_fixed.evidence
        else:
            ad = json.loads(a.adapt)
            if ad.get("steps"):
                ad.setdefault("m_max", m)
            run = dn_adapt.make_sampler(p.loglike, p.ndim, adapt=ad, **kw)
            ev = dn_adapt.evidence
        rows = []
        for seed in range(a.seeds):
            t = time.time()
            r = run(jax.random.key(seed))
            jax.block_until_ready(r.logl)
            dt = time.time() - t
            lz, err = ev(r, jax.random.key(100 + seed))
            lz, err = float(lz), float(err)
            w = weights(r)
            neff = 1 / jnp.sum(w**2)
            x = r.u
            depth = (
                int(jnp.sum(r.diag["steps"]))
                if getattr(r, "diag", None)
                else int(r.niter) * m
            )
            row = dict(
                seed=seed,
                time=dt,
                logz=lz,
                err=err,
                z=(lz - p.logz) / err,
                niter=int(r.niter),
                evals=a.nlive + int(r.neval),
                depth=depth,
                acc=float(r.nacc / r.neval),
                ess=float(neff),
            )
            if getattr(r, "diag", None):
                R = r.diag["R"]
                row.update(
                    R_med=float(jnp.median(R)),
                    R_late=float(jnp.median(R[len(R) // 2 :])),
                    m_med=float(jnp.median(r.diag["steps"])),
                    frac_mmax=float(
                        jnp.mean(
                            r.diag["steps"]
                            >= 0.99 * (a.d * 8 if not ad.get("m_max") else ad["m_max"])
                        )
                    ),
                )
                pf = r.diag["p"][-1]
                row["arm_entropy"] = float(-(pf * jnp.log(pf + 1e-30)).sum())
                row.update(
                    ks=float(r.diag["ks"]),
                    ks_thr=float(r.diag["ks_thr"]),
                    d3=float(r.diag["d3_frac"]),
                    stuck=float(r.diag["stuck_frac"]),
                    flag=bool(r.diag["under_mixed"]),
                    rank_mean=float(jnp.mean(r.diag["rank_mean"])),
                    rho_med=float(jnp.median(r.diag["rho"])),
                    drift=r.diag.get("drift"),
                    drift_z=r.diag.get("drift_z"),
                    drift_q=r.diag.get("drift_q"),
                )
            row.update(SCORE[a.problem](p, x, w, neff, rng))
            # per-generation traces of the first seed
            if seed == 0 and getattr(r, "diag", None):
                row["trace"] = {
                    k: jnp.round(r.diag[k], 4).tolist()
                    for k in ("steps", "R", "acc", "cen")
                }
                row["trace"]["p_last"] = jnp.round(r.diag["p"][-1], 4).tolist()
                row["trace"]["p_mid"] = jnp.round(
                    r.diag["p"][len(r.diag["p"]) // 2], 4
                ).tolist()
            rows.append(row)
            print(
                json.dumps(
                    {
                        k: (round(v, 4) if isinstance(v, float) else v)
                        for k, v in row.items()
                        if k != "trace"
                    }
                ),
                flush=True,
            )
        z = jnp.array([r_["z"] for r_ in rows])
        summ = dict(
            problem=p.name,
            method=a.method,
            tag=a.tag,
            nsteps=m,
            adapt=a.adapt if a.method == "adaptive" else None,
            mean_z=float(z.mean()),
            frac_abs_z_lt2=float(jnp.mean(jnp.abs(z) < 2)),
            std_over_err=(
                float(
                    jnp.std(jnp.array([r_["logz"] for r_ in rows]), ddof=1)
                    / jnp.mean(jnp.array([r_["err"] for r_ in rows]))
                )
                if len(rows) > 1
                else None
            ),
            bias=float(jnp.mean(jnp.array([r_["logz"] for r_ in rows])) - p.logz),
            evals=float(jnp.mean(jnp.array([r_["evals"] for r_ in rows]))),
            depth=float(jnp.mean(jnp.array([r_["depth"] for r_ in rows]))),
            time=float(jnp.mean(jnp.array([r_["time"] for r_ in rows]))),
        )
        print("SUMMARY", json.dumps(summ), flush=True)
        out.append(dict(summary=summ, runs=rows))
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
