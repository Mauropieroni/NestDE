#!/usr/bin/env python
"""Reproduce the adaptive-step study (replaces the old run_*.sh drivers).

    python benchmarks/adapt_study.py --list
    python benchmarks/adapt_study.py --round E --problem gaussian_ar1 --d 20 --nlive 200
    # fixed vs bandit vs steered steps
    python benchmarks/adapt_study.py --round F --problem gaussian_ar1 --d 20 --nlive 200
    # acceptance-targeted gamma (RM)
    python benchmarks/adapt_study.py --round G --d 5 --nlive 1000
    # multiscale multimodal, global vs local
    python benchmarks/adapt_study.py --round r0 | r0b | r12
    # baselines and first adaptive rounds
    add --dry to print the commands; --seeds N to change seeds; run with HARDWARE via
    JAX_PLATFORMS=cpu|cuda.
Output: results/adaptive/*.json, logs_adapt/*.log (see ADAPTATION.md for the results and
conclusions).
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

os.chdir(Path(__file__).resolve().parents[1])
OUT, LOG = Path("results/adaptive"), Path("logs_adapt")


def bench(
    problem,
    tag,
    out_name,
    method,
    *,
    d=50,
    nlive=1000,
    seeds=8,
    nsteps,
    adapt=None,
    modes=None,
    cr=None,
):
    cmd = [
        sys.executable,
        "benchmarks/adapt_bench.py",
        "--problem",
        problem,
        "--d",
        d,
        "--nlive",
        nlive,
        "--method",
        method,
        "--nsteps",
        nsteps,
        "--seeds",
        seeds,
        "--tag",
        tag,
        "--out",
        OUT / f"{out_name}.json",
    ]
    if adapt is not None:
        cmd += ["--adapt", json.dumps(adapt)]
    if modes:
        cmd += ["--modes", modes]
    if cr is not None:
        cmd += ["--cr", cr]
    return out_name, [str(c) for c in cmd]


def rounds(a):
    p, d, n, modes = a.problem, a.d, a.nlive, a.modes
    s = a.seeds

    def R(m, **kw):
        return {"steps": True, "R_star": 4.0, "m_max": m, **kw}

    if a.round == "r0":  # fixed-step baselines
        for prob, steps in [
            ("gaussian_ar1", "50,100,200,400,800"),
            ("rosenbrock_chain", "50,100,200,400,800"),
            ("eggbox_pairs", "50,100,200,400,800"),
            ("mixture", "50,100,200,400"),
        ]:
            yield bench(
                prob,
                "r0",
                f"r0_{prob}",
                "fixed",
                seeds=4,
                nsteps=steps,
                modes=32 if prob == "mixture" else None,
            )
    elif a.round == "r0b":  # same with nlive = 10 d
        for prob in ("gaussian_ar1", "mixture"):
            yield bench(
                prob,
                "nlive10d",
                f"r0b_{prob}_d50_n500",
                "fixed",
                nlive=500,
                seeds=4,
                nsteps="200,300",
                modes=32,
            )
    elif a.round == "r12":  # steered steps and bandit on the correlated Gaussian, d=50
        yield bench(
            "gaussian_ar1",
            "r2_bandit",
            "r2_bandit_ar1",
            "adaptive",
            seeds=3,
            nsteps="100,200",
            adapt={"arms": "bandit"},
        )
        yield bench(
            "gaussian_ar1",
            "r2b_cr1",
            "r2b_cr1_ar1",
            "adaptive",
            seeds=3,
            nsteps="100,200",
            adapt={"arms": "bandit", "cr_levels": [1.0]},
        )
        yield bench(
            "gaussian_ar1",
            "r1_R4",
            "r1_R4_ar1",
            "adaptive",
            seeds=3,
            nsteps=800,
            adapt=R(800),
        )
        yield bench(
            "gaussian_ar1",
            "r3_R4bandit",
            "r3_R4bandit_ar1",
            "adaptive",
            seeds=3,
            nsteps=800,
            adapt=R(800, arms="bandit"),
        )
    elif a.round == "E":  # fixed vs arm mixture vs bandit vs steered steps

        def k(tag, meth, steps, adapt):
            return bench(
                p,
                f"E_{tag}",
                f"E_{p}_d{d}_{tag}",
                meth,
                d=d,
                nlive=n,
                seeds=s,
                nsteps=steps,
                adapt=adapt,
                modes=modes,
            )

        yield k("fixed4d", "fixed", 4 * d, {})
        yield k("fixed8d", "fixed", 8 * d, {})
        yield k("mix2d", "adaptive", 2 * d, {"arms": "fixed"})
        yield k("mix3d", "adaptive", 3 * d, {"arms": "fixed"})
        yield k("band2d", "adaptive", 2 * d, {"arms": "bandit"})
        yield k("band3d", "adaptive", 3 * d, {"arms": "bandit"})
        yield k("R1", "adaptive", 16 * d, R(16 * d))
        yield k("R3", "adaptive", 16 * d, R(16 * d, arms="bandit"))
    elif a.round == "F":  # acceptance-targeted gamma (Robbins-Monro), user proposal U1
        M = 16 * d

        def k(tag, cr, steps, adapt):
            return bench(
                p,
                f"F_{tag}",
                f"F_{p}_d{d}_{tag}",
                "adaptive",
                d=d,
                nlive=n,
                seeds=s,
                nsteps=steps,
                adapt=adapt,
                modes=modes,
                cr=cr,
            )

        for t in (0.15, 0.25, 0.4):
            yield k(
                f"rm_a{t}_cr0.9", 0.9, M, R(M, arms="rm", rm_target=t, jump_prob=0.02)
            )
        yield k(
            "rm_a0.25_cr0.5", 0.5, M, R(M, arms="rm", rm_target=0.25, jump_prob=0.02)
        )
        yield k(
            "rmcr_a0.25", 0.9, M, R(M, arms="rm_cr", rm_target=0.25, jump_prob=0.02)
        )
        yield k(
            "rm_a0.25_fixed3d",
            0.9,
            3 * d,
            {"arms": "rm", "rm_target": 0.25, "jump_prob": 0.02},
        )
    elif a.round == "G":  # multiscale multimodal: global vs local statistics

        def k(tag, meth, steps, adapt):
            return bench(
                "multiscale",
                f"G_{tag}",
                f"G_multiscale_d{d}_{tag}",
                meth,
                d=d,
                nlive=n,
                seeds=s,
                nsteps=steps,
                adapt=adapt,
            )

        m, M = 8 * d, 32 * d
        yield k("fixed8d", "fixed", m, {})
        yield k("band_global", "adaptive", m, {"arms": "bandit"})
        yield k("band_local", "adaptive", m, {"arms": "bandit", "local": True})
        yield k("R1_global", "adaptive", M, R(M, R_star=3.0))
        yield k("R1_local", "adaptive", M, R(M, R_star=3.0, local=True))
        yield k("R3_local", "adaptive", M, R(M, R_star=3.0, local=True, arms="bandit"))
    else:
        sys.exit(f"unknown round {a.round}")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--round", choices=["r0", "r0b", "r12", "E", "F", "G"])
    ap.add_argument("--problem", default="gaussian_ar1")
    ap.add_argument("--d", type=int, default=20)
    ap.add_argument("--nlive", type=int, default=200)
    ap.add_argument("--modes", type=int, default=16)
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    if a.list or not a.round:
        print(__doc__)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    LOG.mkdir(exist_ok=True)
    for name, cmd in rounds(a):
        print("+", " ".join(cmd), ">", LOG / f"{name}.log", flush=True)
        if not a.dry:
            with open(LOG / f"{name}.log", "w") as f:
                subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)


if __name__ == "__main__":
    main()
