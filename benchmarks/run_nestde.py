#!/usr/bin/env python
"""NS-ADE runs of the paper's comparisons: one (problem, d, config), one file per seed.

    python benchmarks/run_nestde.py PROB D CONFIG SEEDS [--prec f64|f32] [--out DIR]

PROB D : names of benchmarks/problems.py, e.g. corr 100, egg 2, chain 10
SEEDS  : "0-9" or "0,3,5"
CONFIG : tokens joined by "-":
  A        adaptive moves (nestde.make_sampler, the default sampler)
  F        fixed moves (nestde.sampler.make_sampler)
  W        NS-ADE with the moves of NS-AW (Appendix D): the fixed-move sampler with all
           coordinates moving (cr = 1), gamma = 1 with probability 1/2, otherwise
           gamma = 2.38 / sqrt(2 d) Gamma(4, scale 1/4), as NS-AW and bilby
  m<x>     nsteps = x max(3d, 50)          (default m1; budget factor b of Appendix D)
  s<n>     nsteps = n exactly
  n<x>     N = x max(500, 20d)             (default n1)
  k<a>o<b> K = round(N a / b)              (default k1o2)
  c        clustering
e.g. A-m1 (the default settings), A-m4 (four times the default steps), A-c-m2
(clustering, twice the steps), W-m1.  dlogz = 0.1 and max_dead = 600 N always.

Precision: float64 by default, as the paper; --prec f32 runs in single precision with
full-precision matrix products (JAX_DEFAULT_MATMUL_PRECISION=highest).  Clustering runs
with deterministic GPU reductions (XLA_FLAGS=--xla_gpu_deterministic_ops=true).  On the
CPU: JAX_PLATFORMS=cpu.

Each run uses the keys of the paper: run key(seed), evidence key(1000 + seed), 20000
equally weighted points by systematic resampling with key(2000 + seed).  Wall time =
run time minus the JAX compile events.  Output (one file per seed, skipped if present):
<out>/<prob>_d<d>_<config>_s<seed>.npz with the distinct resampled points `u`, their
`counts` and the metadata `meta` (JSON: ln Z, error, calls, wall time, ...); score them
with `python benchmarks/comparison.py score <out>`.
Default out: results/comparison/nestde.
"""

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
NPOST = 20_000
SENT = (-777.25, -776.75)  # marks the step-size draw replaced by Gamma(4) for W


def parse_config(config: str, d: int) -> dict[str, Any]:
    """Settings of a CONFIG string (see the module docstring) at d dimensions."""
    out: dict[str, Any] = dict(sampler="A", n=1.0, m=1.0, nsteps=None, k=(1, 2),
                               clustering=False)
    for t in config.split("-"):
        if t in ("A", "F", "W"):
            out["sampler"] = t
        elif t == "c":
            out["clustering"] = True
        elif t[0] == "n":
            out["n"] = float(t[1:])
        elif t[0] == "m":
            out["m"] = float(t[1:])
        elif t[0] == "s":
            out["nsteps"] = int(t[1:])
        elif t[0] == "k":
            a, b = t[1:].split("o")
            out["k"] = (int(a), int(b))
        else:
            raise ValueError(f"bad token {t!r} in {config!r}")
    if out["sampler"] == "W" and out["clustering"]:
        raise ValueError("W (moves of NS-AW) has no clustering")
    N = int(round(out["n"] * max(500, 20 * d)))
    K = int(round(N * out["k"][0] / out["k"][1]))
    M = out["nsteps"] or int(round(out["m"] * max(3 * d, 50)))
    out.update(N=N, K=K, M=M)
    return out


def seeds_of(s: str) -> list[int]:
    """Seeds of "0-9" or "0,3,5"."""
    if "-" in s:
        a, b = s.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(v) for v in s.split(",")]


def _nsaw_moves(jax, jnp, dns):
    """Fixed-move sampler with the moves of NS-AW: cr = 1, jump probability 1/2 and
    gamma0 Gamma(4, 1/4) steps.  The library is not modified: its step-size draw
    gamma = gamma0 2**s, s ~ U(lo, hi), is the only uniform draw with the bounds SENT,
    and the module's `random` returns log2(Gamma(4) / 4) for it."""

    class _RandomShim:
        def __getattr__(self, name):
            return getattr(jax.random, name)

        @staticmethod
        def uniform(key, shape=(), dtype=None, minval=0.0, maxval=1.0):
            if (isinstance(minval, float) and isinstance(maxval, float)
                    and (minval, maxval) == SENT):
                dt = dtype or jnp.result_type(float)
                return jnp.log2(jax.random.gamma(key, 4.0, shape, dt) * 0.25)
            kw = {} if dtype is None else dict(dtype=dtype)
            return jax.random.uniform(key, shape, minval=minval, maxval=maxval, **kw)

    assert dns.random is jax.random
    dns.random = _RandomShim()
    return dict(cr=1.0, jump_prob=0.5, log2_gamma_range=SENT)


def run(pname, d, config, seeds, prec="f64", out_dir=None):
    cfg = parse_config(config, d)
    os.environ["JAX_ENABLE_X64"] = "1" if prec == "f64" else "0"
    if prec == "f32":
        os.environ.setdefault("JAX_DEFAULT_MATMUL_PRECISION", "highest")
    if cfg["clustering"]:
        flags = os.environ.get("XLA_FLAGS", "")
        if "--xla_gpu_deterministic_ops=true" not in flags:
            os.environ["XLA_FLAGS"] = (
                flags + " --xla_gpu_deterministic_ops=true").strip()
    sys.path.insert(0, str(ROOT / "benchmarks"))
    import jax
    import jax.numpy as jnp
    import numpy as np

    import nestde
    import problems as pb
    from nestde import sampler as dns

    assert jax.config.jax_enable_x64 == (prec == "f64")
    out_dir = Path(out_dir or ROOT / "results/comparison/nestde")
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [s for s in seeds
            if not (out_dir / f"{pname}_d{d}_{config}_s{s}.npz").exists()]
    if not todo:
        print(f"{pname} d{d} {config}: all seeds done", flush=True)
        return
    prob = pb.get(pname, d)
    kw: dict[str, Any] = dict(nlive=cfg["N"], nbatch=cfg["K"], nsteps=cfg["M"],
                              dlogz=0.1, max_dead=600 * cfg["N"])
    nbytes = 4 if prec == "f32" else 8
    if kw["max_dead"] * d * nbytes > 1.5e9:  # dead points to host memory (same results)
        kw["segment"] = max(1, int(4e8 // (cfg["K"] * d * nbytes)))
    if cfg["clustering"]:
        kw["clustering"] = True
    if cfg["sampler"] == "A":
        runner = nestde.make_sampler(prob["loglike"], d, **kw)
        sampler = "nestde.make_sampler (adaptive moves)"
    else:
        if cfg["sampler"] == "W":
            kw.update(_nsaw_moves(jax, jnp, dns))
            sampler = "nestde.sampler.make_sampler with the moves of NS-AW"
        else:
            sampler = "nestde.sampler.make_sampler (fixed moves)"
        runner = dns.make_sampler(prob["loglike"], d, **kw)
    max_iter = (kw["max_dead"] - kw["nlive"]) // kw["nbatch"]
    dev = jax.devices()[0]
    print(f"# {pname} d={d} {config} {prec} N={cfg['N']} K={cfg['K']} "
          f"nsteps={cfg['M']} {sampler} {dev}", flush=True)
    for seed in todo:
        res, wall, comp = pb.timed_run(runner, jax.random.key(seed))
        lz, err = nestde.evidence(res, jax.random.key(1000 + seed))
        u, counts, ess = pb.resample_counts(res, jax.random.key(2000 + seed), NPOST)
        niter = int(res.niter)
        meta = dict(problem=pname, d=d, config=config, seed=seed, family="nestde",
                    prec=prec, sampler=sampler, N=cfg["N"], K=cfg["K"], nsteps=cfg["M"],
                    settings={k: v for k, v in kw.items() if k != "log2_gamma_range"},
                    logz=float(lz), logz_err=float(err), niter=niter, max_iter=max_iter,
                    stop_reason=res.stop_reason, neval=int(res.neval),
                    nacc=int(res.nacc), wall_s=wall, compile_s=comp, ess=ess,
                    n_unique=int(len(counts)), device=str(dev),
                    nestde=nestde.__version__, jax=jax.__version__,
                    finished=time.strftime("%Y-%m-%dT%H:%M:%S"))
        f = out_dir / f"{pname}_d{d}_{config}_s{seed}.npz"
        tmp = f.with_name(f.name + ".tmp")
        with open(tmp, "wb") as fh:
            np.savez_compressed(fh, u=u, counts=counts, meta=json.dumps(meta))
        os.replace(tmp, f)
        print(f"{pname} d{d} {config} s{seed}: lnZ {float(lz):.3f} +- {float(err):.3f} "
              f"(exact {prob['logz']:.3f}) calls {meta['neval']:.3g} wall {wall:.2f}s "
              f"(compile {comp:.1f}s) iterations {niter} {res.stop_reason}", flush=True)
        del res


def main(argv):
    import argparse

    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("problem")
    ap.add_argument("d", type=int)
    ap.add_argument("config")
    ap.add_argument("seeds")
    ap.add_argument("--prec", default="f64", choices=("f64", "f32"))
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    run(a.problem, a.d, a.config, seeds_of(a.seeds), a.prec, a.out)


if __name__ == "__main__":
    main(sys.argv[1:])
