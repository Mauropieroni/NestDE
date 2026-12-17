#!/usr/bin/env python
"""bilby's acceptance walk on the CPU (Table VI and the single-core comparison of the
paper).

    JAX_PLATFORMS=cpu python benchmarks/run_bilby.py PROB D a<n_accept> SEED [--out DIR]

bilby 2.8.2 with dynesty 3.1.0 (extra "compare-aw"; bilby 2.8.2 does not import with
dynesty 3.2.0), sampler "dynesty" with sample="acceptance-walk", bound="live",
naccept = n (the paper: a60, bilby's default), maxmcmc = 5000,
nlive = N = max(500, 20d), npool = 1, a single process.  Priors: Uniform(0, 1) for
every parameter (the unit hypercube, as for every other sampler).  Likelihood: the
NumPy versions of compare.py where they exist (corr, shell, egg, mix64, chain),
otherwise the JAX likelihood of benchmarks/problems.py, jitted on the CPU in float64
(one point per call).
Stopping rule: dynesty stops when ln(Z + L_max X) - ln Z < dlogz; here L_max is
replaced by the mean live likelihood, so that the rule is that of every other sampler,
ln(Z + mean(L_live) X) - ln Z < 0.1.  Evidence and error: dynesty's own.  Posterior:
dynesty's weights, the same systematic resampling as the other samplers (numpy seed
2000 + seed).  Calls: dynesty's ncall (in-cube likelihood calls).
Output: <out>/<prob>_d<d>_a<n>_s<seed>.npz as run_nestde.py (default out:
results/comparison/bilby); score with `python benchmarks/comparison.py score <out>`.
"""

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
NPOST = 20_000


class _NP:
    """numpy, with max = log-mean-exp (only for dynesty.sampler's stopping rule)."""

    def __getattr__(self, k):
        return getattr(np, k)

    @staticmethod
    def max(x, *a, **k):
        x = np.asarray(x, float)
        m = np.max(x)
        if not np.isfinite(m):
            return m
        return m + np.log(np.mean(np.exp(x - m)))


def loglike_for(name, d, prob):
    import compare

    try:
        f = compare.np_loglike(name, d)
        return (lambda x: float(f(x)[0])), "numpy (benchmarks/compare.py)"
    except ValueError:
        import jax

        g = jax.jit(prob["loglike"])
        return (lambda x: float(g(x))), "JAX (jit, CPU, float64)"


def main(pname, d, config, seed, out=None):
    os.environ["JAX_ENABLE_X64"] = "1"
    sys.path.insert(0, str(ROOT / "benchmarks"))
    import bilby
    import dynesty
    import dynesty.sampler as dsamp
    from bilby.core.sampler.dynesty import Dynesty

    import problems as pb

    bilby.core.utils.logger.setLevel("WARNING")
    dsamp.np = _NP()  # the stopping rule of the other samplers (see the docstring)
    out = Path(out or ROOT / "results/comparison/bilby")
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"{pname}_d{d}_{config}_s{seed}.npz"
    if f.exists():
        return
    prob = pb.get(pname, d)
    ll, llkind = loglike_for(pname, d, prob)
    N = max(500, 20 * d)
    na = int(config[1:])
    names = [f"x{i}" for i in range(d)]

    class L(bilby.Likelihood):
        def __init__(self):
            super().__init__(parameters={n: None for n in names})

        def log_likelihood(self):
            return ll(np.array([self.parameters[n] for n in names]))

    pri = bilby.core.prior.PriorDict({n: bilby.core.prior.Uniform(0, 1, n)
                                      for n in names})
    tmp = Path(os.environ.get("TMPDIR", "/tmp")) / f"bilby_{os.getpid()}"
    s = Dynesty(L(), pri, outdir=str(tmp), label="run", nlive=N,
                sample="acceptance-walk", naccept=na, maxmcmc=5000, dlogz=0.1,
                bound="live", npool=1, check_point=False, plot=False, save=False,
                seed=seed, resume=False, print_progress=False)
    t0, c0 = time.time(), time.process_time()
    s.run_sampler()
    wall, cpu = time.time() - t0, time.process_time() - c0
    dr = s.sampler.results
    ps = [p for p in dr["proposal_stats"] if isinstance(p, dict) and "accept" in p]
    acc = np.array([p["accept"] for p in ps], float)
    walks = acc + np.array([p["reject"] for p in ps], float)
    niter = int(dr["niter"])
    ncall = int(np.sum(dr["ncall"]))
    logwt = np.asarray(dr["logwt"], float)
    x = np.asarray(dr["samples_u"], float)
    w = np.exp(logwt - logwt.max())
    w /= w.sum()
    pos = (np.arange(NPOST) + np.random.default_rng(2000 + seed).uniform()) / NPOST
    idx = np.minimum(np.searchsorted(np.cumsum(w), pos), len(w) - 1)
    uniq, counts = np.unique(idx, return_counts=True)
    meta = dict(problem=pname, d=d, config=config, seed=seed, family="bilby",
                prec="f64", N=N, K=1,
                settings=dict(nlive=N, naccept=na, maxmcmc=5000, dlogz=0.1,
                              sample="acceptance-walk", bound="live"),
                bilby=bilby.__version__, dynesty=dynesty.__version__, likelihood=llkind,
                logz=float(dr["logz"][-1]), logz_err=float(dr["logzerr"][-1]),
                niter=niter,
                stop_reason="dlogz", neval=ncall, proposals=ncall,
                calls_per_point=ncall / max(niter, 1),
                steps_per_point=float(walks.mean()) if len(walks) else None,
                acc_rate=float(acc.sum() / max(walks.sum(), 1)),
                maxmcmc_hits=int(np.sum(walks >= 5000)), wall_s=wall, cpu_s=cpu,
                compile_s=0.0, ess=float(1.0 / np.sum(w**2)), n_unique=int(len(counts)),
                device="cpu (1 process)", finished=time.strftime("%Y-%m-%dT%H:%M:%S"))
    tmpf = f.with_name(f.name + ".tmp")
    with open(tmpf, "wb") as fh:
        np.savez_compressed(fh, u=x[uniq], counts=counts, meta=json.dumps(meta))
    os.replace(tmpf, f)
    print(f"bilby {pname} d{d} {config} s{seed}: lnZ {meta['logz']:.3f} +- "
          f"{meta['logz_err']:.3f} (exact {prob['logz']:.3f}) calls {ncall:.3g} "
          f"wall {wall:.1f}s cpu {cpu:.1f}s", flush=True)


if __name__ == "__main__":
    import argparse

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("problem")
    ap.add_argument("d", type=int)
    ap.add_argument("config", help="a<n_accept>, e.g. a60")
    ap.add_argument("seed", type=int)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    main(a.problem, a.d, a.config, a.seed, a.out)
