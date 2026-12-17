"""Shared machinery for bench.py and bench_vs_blackjax.py (device-agnostic).

Call `parse(argv)` and `setup(args)` BEFORE importing jax anywhere: `setup` picks
the platform through JAX_PLATFORMS and enables x64.
"""

import argparse
import datetime
import importlib.metadata
import json
import os
import platform
import time

import _path  # noqa: F401  (denest, validation cases)


def parse(argv, description="", extra=None):
    p = argparse.ArgumentParser(description=description)
    p.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "gpu"],
        help="JAX platform (default: whatever JAX picks)",
    )
    p.add_argument(
        "--problems",
        default=None,
        help="comma-separated case names (default: all non-slow; see --slow)",
    )
    p.add_argument(
        "--slow", action="store_true", help="include the slow cases in the default set"
    )
    p.add_argument("--seeds", type=int, default=3, help="independent runs per problem")
    p.add_argument(
        "--nlive", type=int, default=None, help="override nlive for every case"
    )
    p.add_argument(
        "--batch-frac", type=int, default=4, help="nbatch = nlive // batch_frac"
    )
    p.add_argument("--max-iter", type=int, default=3000)
    p.add_argument(
        "--scaling", action="store_true", help="nlive/nbatch scaling benchmark"
    )
    p.add_argument(
        "--scaling-nlive", default="500,2000,5000", help="comma-separated nlive list"
    )
    p.add_argument("--out", default=None, help="write results as JSON")
    if extra:
        extra(p)
    return p.parse_args(argv)


def setup(args):
    if args.device == "cpu":
        os.environ["JAX_PLATFORMS"] = "cpu"
    elif args.device == "gpu":
        os.environ["JAX_PLATFORMS"] = "cuda"
    import jax

    jax.config.update("jax_enable_x64", True)
    return jax


def meta(args, extra_versions=()):
    import jax

    v = {
        "python": platform.python_version(),
        "jax": jax.__version__,
        "numpy": importlib.metadata.version("numpy"),
    }
    for name in extra_versions:
        try:
            v[name] = __import__(name).__version__
        except Exception:
            v[name] = "unknown"
    import hashlib

    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "..", "src", "denest", "sampler.py"), "rb") as f:
        v["sampler_md5"] = hashlib.md5(f.read()).hexdigest()[:10]
    return {
        "date": datetime.datetime.now().isoformat(timespec="seconds"),
        "devices": [str(d) for d in jax.devices()],
        "platform": jax.devices()[0].platform,
        "versions": v,
        "args": vars(args),
    }


def select_cases(args):
    from cases import all_cases

    cases = all_cases()
    if args.problems:
        cases = {n: cases[n] for n in args.problems.split(",")}
    elif not args.slow:
        cases = {n: c for n, c in cases.items() if not c.slow}
    return cases


def config_for(case, args):
    nlive = args.nlive or case.config.get("nlive", 500)
    return dict(nlive=nlive, nbatch=nlive // args.batch_frac)


def dump(path, obj):
    if path:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as f:
            json.dump(obj, f, indent=1, default=float)
        print("wrote", path)


class OursRunner:
    """Our sampler behind the common interface: sample(key) is timed, analyse is not."""

    name = "ours"

    def __init__(self, case, nlive, nbatch, max_iter, dlogz=0.1, **kw):
        from denest import sampler as dn

        self.dn, self.case, self.nlive = dn, case, nlive
        self.run = dn.make_sampler(
            case.loglike,
            case.ndim,
            prior_transform=case.prior_transform,
            nlive=nlive,
            nbatch=nbatch,
            max_iter=max_iter,
            dlogz=dlogz,
            **kw,
        )

    def sample(self, key):
        res = self.run(key)
        res.logl.block_until_ready()
        return res

    def analyse(self, res, key):
        import jax

        k1, k2 = jax.random.split(key)
        logz, err = self.dn.evidence(res, k1, 200)
        x, ess = self.dn.posterior(res, k2, 5000, self.case.prior_transform)
        return dict(
            logz=float(logz),
            err=float(err),
            x=x,
            ess=float(ess),
            neval=int(res.neval) + self.nlive,
            niter=int(res.niter),
        )


def stat_devs(case, x, ess):
    """(worst |mean - ref| in units of the statistic's posterior sd, #failed stats)."""
    import jax.numpy as jnp
    from cases import stat_failures

    x = jnp.asarray(x)  # samples from emcee / blackjax may be numpy arrays
    worst = 0.0
    for _, f, ref in case.stats:
        v = f(x)
        m, sd = v.mean(0), jnp.maximum(v.std(0), 1e-12)
        ref = jnp.broadcast_to(ref, m.shape)
        worst = max(worst, float(jnp.max(jnp.abs(m - ref) / sd)))
    return worst, len(stat_failures(case, x, ess))


def moment_errors(case, x):
    """(max |mean err| in units of the true std, max relative std err, max mode/cell
    weight err);
    nan when the case has no such statistic."""
    import jax.numpy as jnp

    x = jnp.asarray(x)
    st = {n: (f, ref) for n, f, ref in case.stats}
    nan = float("nan")
    mean_err = std_err = mode_err = nan
    if "mean" in st and "var" in st:
        f, mref = st["mean"]
        fv, vref = st["var"]
        m = f(x).mean(0)
        mean_err = float(jnp.max(jnp.abs(m - mref) / jnp.sqrt(vref)))
        v = fv(x).mean(0)  # E[(x - mean_ref)^2] = var + bias^2
        std_err = float(
            jnp.max(
                jnp.abs(jnp.sqrt(jnp.maximum(v - (m - mref) ** 2, 0.0) / vref) - 1.0)
            )
        )
    for n in ("mode_weight", "cell_mass"):
        if n in st:
            f, ref = st[n]
            mode_err = float(jnp.max(jnp.abs(f(x).mean(0) - ref)))
    return mean_err, std_err, mode_err


def run_problem(runner, case, seeds):
    """Run `seeds` independent runs; returns a JSON-able summary dict."""
    import jax
    import jax.numpy as jnp

    def mean(key):
        return float(jnp.mean(jnp.array([r[key] for r in rows])))

    t0 = time.perf_counter()
    runner.sample(
        jax.random.PRNGKey(10_000)
    )  # compile + warm-up (own key, not counted as a seed)
    t_first = time.perf_counter() - t0
    rows = []
    for s in range(seeds):
        key = jax.random.PRNGKey(s)
        t0 = time.perf_counter()
        res = runner.sample(key)
        dt = time.perf_counter() - t0
        a = runner.analyse(res, jax.random.fold_in(key, 1))
        x = a.pop("x")
        worst, nfail = stat_devs(case, x, a["ess"])
        me, se, mo = moment_errors(case, x)
        rows.append(
            dict(
                a,
                time=dt,
                dev=a["logz"] - case.logz_ref,
                stat_worst=worst,
                stat_fail=nfail,
                mean_err=me,
                std_err=se,
                mode_err=mo,
            )
        )
    dev = jnp.array([r["dev"] for r in rows])
    t_steady = mean("time")
    scatter = float(dev.std(ddof=1)) if seeds > 1 else float("nan")
    return dict(
        method=runner.name,
        logz_ref=case.logz_ref,
        seeds=seeds,
        logz_mean=mean("logz"),
        bias=float(dev.mean()),
        scatter=scatter,
        bias_over_scatter=float(dev.mean() / scatter) if seeds > 1 else float("nan"),
        err_est=mean("err"),
        stat_worst=mean("stat_worst"),
        mean_err=mean("mean_err"),
        std_err=mean("std_err"),
        mode_err=mean("mode_err"),
        stat_fail=int(sum(r["stat_fail"] for r in rows)),
        neval=mean("neval"),
        niter=mean("niter"),
        ess=mean("ess"),
        time=t_steady,
        compile_time=max(t_first - t_steady, 0.0),
        runs=rows,
    )


HEADER = (
    f"{'case':<13}{'method':<9}{'d':>4}{'nlive':>6}{'logZ ref':>10}{'bias':>8}"
    f"{'scatter':>8}{'b/s':>6}"
    f"{'err_est':>8}{'mean_e':>7}{'std_e':>7}{'modew_e':>8}{'fail':>5}{'neval':>11}"
    f"{'ESS':>7}{'time[s]':>9}{'compile[s]':>11}"
)


def fmt(name, case, nlive, r):
    return (
        f"{name:<13}{r['method']:<9}{case.ndim:>4}{nlive:>6}{r['logz_ref']:>10.3f}"
        f"{r['bias']:>8.3f}"
        f"{r['scatter']:>8.3f}{r['bias_over_scatter']:>6.1f}{r['err_est']:>8.3f}"
        f"{r['mean_err']:>7.2f}{r['std_err']:>7.2f}{r['mode_err']:>8.3f}"
        f"{r['stat_fail']:>5d}{r['neval']:>11.0f}{r['ess']:>7.0f}{r['time']:>9.2f}"
        f"{r['compile_time']:>11.1f}"
    )


def scaling_target(d=10):
    import jax.numpy as jnp

    return lambda x: -0.5 * jnp.sum((x - 0.5) ** 2) / 0.05**2, d * jnp.log(
        0.05 * jnp.sqrt(2 * jnp.pi)
    )
