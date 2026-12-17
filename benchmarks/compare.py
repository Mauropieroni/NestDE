#!/usr/bin/env python
"""CPU comparison of Appendix C (Table VI of the paper): NS-ADE on the CPU, dynesty,
UltraNest and PolyChord, with the same N and stopping rule (dlogz = 0.1) as NS-ADE, the
same problems and the same posterior metric (D_JS / D_JS^ref, benchmarks/problems.py).

    python benchmarks/compare.py npcheck                      # NumPy vs JAX likelihoods
    python benchmarks/compare.py run SAMPLER PROBLEM D SEED   # one run, 30-min cap

SAMPLER: nestde (`nestde.make_sampler` with its defaults; run with JAX_PLATFORMS=cpu for
the CPU table, after a warm-up run that compiles), dynesty (single process,
NestedSampler with nlive = N and its default bound and sampling), ultranest
(ReactiveNestedSampler with min_num_live_points = N; for d > 10 the SliceSampler with
nsteps = 2d and generate_mixture_random_direction), polychord (pypolychord, nlive = N,
num_repeats = 5d, precision_criterion = e^0.1 - 1).  N = max(500, 20d) for all.
PROBLEM D (names of benchmarks/problems.py): corr 10, corr 50 (corr 100: NS-ADE only);
shell 10; egg 2; mix64 10; chain 10.  Seeds as in Table VI: NS-ADE 0-9 (0-39 on egg 2
and chain 10, 0-2 at d = 100); the other samplers 0-2, one seed for runs longer than
ten minutes.  The GPU samplers (NSS, NS-AW) are in run_blackjax.py and bilby in
run_bilby.py; `python benchmarks/comparison.py plan` lists every run of the paper.
The weighted samples of every sampler go through the same systematic resampling (20000
points, numpy seed 2000 + seed), metric and exact-sample reference as NS-ADE.

Dependencies (optional extra "compare"): dynesty, ultranest, pypolychord (compiled at
installation), scipy.  Versions used for the paper: dynesty 3.2.0, UltraNest 4.6.3,
pypolychord 1.22.3.
Output: results/comparison/cpu/<sampler>_<problem>_d<d>_s<seed>.json (atomic); a run
longer than 30 minutes is recorded as "timeout".
Example, all seeds of one setting:
    for s in 0 1 2; do python benchmarks/compare.py run dynesty shell 10 $s; done
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/comparison/cpu"
CAP = 1800


def np_loglike(name, d):
    """Vectorized NumPy likelihoods (x: (n, d) unit cube) -> (n,)."""
    import problems as P
    from scipy.special import logsumexp
    if name == "corr":
        import hard_suite as hs
        cov = np.asarray(hs.gaussian_ar1(d=d).truth["cov"])
        L = np.linalg.cholesky(np.linalg.inv(cov))
        return lambda x: -0.5 * np.sum(((np.atleast_2d(x) - 0.5) @ L) ** 2, 1)
    if name == "shell":
        c = np.log(0.02 * np.sqrt(2 * np.pi))
        return lambda x: -0.5 * ((np.linalg.norm(np.atleast_2d(x) - 0.5, axis=1) - 0.3)
                                 / 0.02) ** 2 - c
    if name == "egg":
        def f(x):
            p = 10 * np.pi * np.atleast_2d(x).reshape(-1, d // 2, 2)
            return np.sum((2 + np.cos(p[..., 0] / 2) * np.cos(p[..., 1] / 2)) ** 5, -1)
        return f
    if name == "mix64":
        t = P.get("mix64", d)["truth"]
        c, sig, ln = (np.asarray(t["centres"]), np.asarray(t["sigmas"]),
                      np.asarray(t["lognorm"]))
        return lambda x: logsumexp(ln[None] - 0.5 * np.sum(
            ((np.atleast_2d(x)[:, None, :] - c[None]) / sig[None]) ** 2, -1), 1)
    if name == "chain":
        def f(x):
            p = -3.0 + 6.0 * np.atleast_2d(x)
            return -np.sum((1.0 - p[:, :-1]) ** 2
                           + 100.0 * (p[:, 1:] - p[:, :-1] ** 2) ** 2, 1)
        return f
    raise ValueError(name)


def npcheck():
    import problems as P
    import jax
    import jax.numpy as jnp
    out = {}
    for name, d in [("corr", 10), ("corr", 50), ("corr", 100), ("shell", 10),
                    ("egg", 2), ("mix64", 10), ("chain", 10)]:
        u = np.random.default_rng(0).uniform(size=(1000, d))
        lj = np.asarray(jax.vmap(P.get(name, d)["loglike"])(jnp.asarray(u)))
        ln = np_loglike(name, d)(u)
        rel = float(np.max(np.abs(ln - lj) / np.maximum(1.0, np.abs(lj))))
        out[f"{name}{d}"] = dict(max_rel_diff=rel, ok=rel < 1e-10)
        print(name, d, rel, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "npcheck.json").write_text(json.dumps(out, indent=1))


def settings(d):
    from nestde.adaptive import default_settings
    s = default_settings(d)  # the defaults of NestDE
    return s["nlive"], s["nbatch"], s["nsteps"]


def resampled_counts(points, logw, seed, n=20000):
    w = np.exp(logw - np.max(logw))
    w /= w.sum()
    pos = (np.arange(n) + np.random.default_rng(2000 + seed).uniform()) / n
    idx = np.minimum(np.searchsorted(np.cumsum(w), pos), len(w) - 1)
    uniq, counts = np.unique(idx, return_counts=True)
    return np.asarray(points)[uniq], counts, float(1.0 / np.sum(w**2))


def run_child(sampler, name, d, seed):
    """Runs the sampler, returns dict(logz, err, neval, wall, compile, points, logw)."""
    N, K, m = settings(d)
    if sampler == "nestde":
        import problems as P  # enables x64
        import jax
        import nestde
        from nestde import adaptive as dna
        prob = P.get(name, d)
        # library defaults, nothing passed
        run = nestde.make_sampler(prob["loglike"], d)
        if d <= 50:  # warm-up (compiles); the timed run below reuses the compiled code
            jax.block_until_ready(run(jax.random.key(seed)).logl)
        # wall time without the compilation during the run (evidence compiles apart)
        res, wall, c_run = P.timed_run(run, jax.random.key(seed))
        lz, err = nestde.evidence(res, jax.random.key(1000 + seed))
        _, lw = dna._dlogx_and_logw(res.logl, res.n)
        return dict(logz=float(lz), err=float(err), neval=int(res.neval) + N,
                    wall=wall, compile=c_run, points=np.asarray(res.u),
                    logw=np.asarray(lw))
    f = np_loglike(name, d)
    calls = [0]
    if sampler == "dynesty":
        import dynesty

        def ll1(x):
            calls[0] += 1
            return float(f(x)[0])
        nested_sampler: Any = dynesty.NestedSampler  # its annotations miss nlive
        s = nested_sampler(ll1, lambda u: u, d, nlive=N,
                           rstate=np.random.default_rng(seed))
        t = time.time()
        s.run_nested(dlogz=0.1, print_progress=False)
        wall = time.time() - t
        r: Any = s.results
        return dict(logz=float(r.logz[-1]), err=float(r.logzerr[-1]),
                    neval=int(np.sum(r.ncall)), wall=wall, compile=0.0,
                    points=np.asarray(r.samples), logw=np.asarray(r.logwt),
                    counted=calls[0], bound=str(s.bound if hasattr(s, "bound") else ""),
                    method=str(getattr(s, "method", "")))
    if sampler == "ultranest":
        import ultranest
        import ultranest.stepsampler as uss
        np.random.seed(seed)

        def llv(x):
            calls[0] += len(x)
            return f(x)
        # Any: the annotations of ultranest do not cover stepsampler or viz_callback
        s: Any = ultranest.ReactiveNestedSampler(
            [f"p{i}" for i in range(d)], llv, transform=lambda u: u, vectorized=True,
            log_dir=None)
        if d > 10:
            s.stepsampler = uss.SliceSampler(
                nsteps=2 * d, generate_direction=uss.generate_mixture_random_direction)
        t = time.time()
        r = s.run(min_num_live_points=N, dlogz=0.1, show_status=False,
                  viz_callback=False)
        wall = time.time() - t
        ws = r["weighted_samples"]
        return dict(logz=float(r["logz"]), err=float(r["logzerr"]),
                    neval=int(r["ncall"]), wall=wall, compile=0.0,
                    points=np.asarray(ws["points"]),
                    logw=np.log(np.maximum(np.asarray(ws["weights"]), 1e-300)),
                    counted=calls[0],
                    stepsampler="slice nsteps=2d mixture" if d > 10 else "default")
    if sampler == "polychord":
        import tempfile
        import pypolychord
        from pypolychord.settings import PolyChordSettings

        def ll_pc(theta):
            calls[0] += 1
            return float(f(np.asarray(theta))[0]), []
        st = PolyChordSettings(d, 0)
        st.nlive = N
        st.seed = seed
        st.precision_criterion = float(np.expm1(0.1))
        st.base_dir = tempfile.mkdtemp()
        st.file_root = "pc"
        st.feedback = 0
        st.read_resume = False
        st.write_resume = False
        st.equals = False
        st.posteriors = True
        t = time.time()
        out = pypolychord.run_polychord(ll_pc, d, 0, st, prior=lambda u: u)
        wall = time.time() - t
        post = np.loadtxt(os.path.join(st.base_dir, "pc.txt"))  # weight, -2 lnL, params
        w = post[:, 0]
        return dict(logz=float(out.logZ), err=float(out.logZerr), neval=int(calls[0]),
                    wall=wall, compile=0.0, points=post[:, 2:2 + d],
                    logw=np.log(np.maximum(w, 1e-300)), counted=calls[0],
                    num_repeats=int(st.num_repeats))
    raise ValueError(sampler)


def child(sampler, name, d, seed):
    import problems as P
    r = run_child(sampler, name, d, seed)
    prob = P.get(name, d)
    pts, counts, ess = resampled_counts(r.pop("points"), r.pop("logw"), seed)
    truth_x = prob["sample"](200_000 if d <= 20 else 100_000,
                             np.random.default_rng(777))
    metric = P.make_metric(prob, truth_x)
    x = np.repeat(pts, counts, 0)
    xr = prob["sample"](20 * len(counts), np.random.default_rng(10_000 + seed)).reshape(
        20, len(counts), d)
    ref = [metric(np.repeat(xr[i], counts, 0)) for i in range(20)]
    N, K, m = settings(d)
    row = dict(sampler=sampler, problem=name, d=d, seed=seed, N=N, status="ok",
               true_logz=prob["logz"], dlnz=r["logz"] - prob["logz"],
               z=(r["logz"] - prob["logz"]) / r["err"], metric_kind=prob["kind"],
               metric=metric(x), metric_ref_median=float(np.median(ref)),
               metric_ref=ref,
               metric_ratio=metric(x) / float(np.median(ref)), ess=ess,
               n_unique=int(len(counts)), **r)
    return row


def main():
    cmd = sys.argv[1]
    if cmd == "npcheck":
        return npcheck()
    if cmd == "_child":
        sampler, name, d, seed = (sys.argv[2], sys.argv[3], int(sys.argv[4]),
                                  int(sys.argv[5]))
        row = child(sampler, name, d, seed)
        out = OUT / f"{sampler}_{name}_d{d}_s{seed}.json"
        out.with_suffix(".json.tmp").write_text(
            json.dumps(row, indent=1, default=float))
        os.replace(out.with_suffix(".json.tmp"), out)
        print(json.dumps({k: v for k, v in row.items() if k != "metric_ref"},
                         default=float), flush=True)
        return
    if cmd == "run":
        sampler, name, d, seed = sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
        out = OUT / f"{sampler}_{name}_d{d}_s{seed}.json"
        if out.exists():
            return
        OUT.mkdir(parents=True, exist_ok=True)
        t = time.time()
        try:
            subprocess.run([sys.executable, __file__, "_child", sampler, name, d, seed],
                           timeout=CAP, check=True, cwd=ROOT)
        except subprocess.TimeoutExpired:
            row = dict(sampler=sampler, problem=name, d=int(d), seed=int(seed),
                       status="timeout", wall=time.time() - t, cap_s=CAP)
            out.with_suffix(".json.tmp").write_text(json.dumps(row, indent=1))
            os.replace(out.with_suffix(".json.tmp"), out)
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
