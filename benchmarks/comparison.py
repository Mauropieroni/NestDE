#!/usr/bin/env python
"""The benchmark runs of the paper: list them, score them, summarize them.

    python benchmarks/comparison.py plan [TABLE ...]     print the commands of the runs
    python benchmarks/comparison.py score DIR [DIR ...]  score the runs (.npz) with D_JS
    python benchmarks/comparison.py summary DIR [DIR ...] [--seeds 0-9]

TABLE: lowd (Table IV), scaling (Table I and Fig. 4), gpu (Table V), cpu (Table VI),
budget (Fig. 8, the matched-budget comparison of Appendix D); default: all.  The
commands use run_nestde.py (NS-ADE on the GPU), run_blackjax.py (NS-AW, NSS),
compare.py (NS-ADE on the CPU, dynesty, UltraNest, PolyChord) and run_bilby.py, with
the settings and seeds of the paper.  NS-AW and bilby need their own environment
(extra "compare-aw" and a clone of blackjax_ns_gw, see run_blackjax.py); NSS and the
CPU samplers need the extra "compare".  Run every timed run alone on the machine.

score: for every run file DIR/<prob>_d<d>_<config>_s<seed>.npz without a .json, the
posterior distance of the paper (benchmarks/problems.py, Appendix B): D_JS of the
20000 resampled points from an exact sample (200000 points, 100000 for d > 20, numpy
seed 777), and its reference D_JS^ref, the median over 20 sets of exact points
(numpy seed 10000 + seed) repeated with the run's multiplicities.  Writes the .json.

summary: one row per (sampler, problem, d, config), over the scored seeds: mean dlnZ,
mean reported error, scatter, median D_JS / D_JS^ref, mean likelihood calls (NS-AW and
NSS: all proposals, as in the paper), median and mean wall time, the verdicts
(|mean dlnZ| <= 2.5 mean error; median ratio <= 1.5) and the pass score of Fig. 8,
max(|dlnZ| / (2.5 sigma), ratio / 1.5), with the calls relative to NS-ADE's A-m1 run
of the same problem.  The JSON files of compare.py are read as well.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
B = "python benchmarks/"

# 35 cases of Table I / Fig. 4 (A-m1); 40 seeds where the verdict depends on the seeds
SCALING = dict(gauss=(2, 5, 10, 20, 50, 100), corr=(2, 5, 10, 20, 50, 100),
               shell=(2, 10), egg=(2, 10, 20, 50, 100), mix4=(2,), mix8=(10,),
               mix64=(2, 5, 10, 20, 50, 100), rosen=(2, 6),
               chain=(2, 5, 10, 20, 50, 100))
SEEDS40 = {("egg", 2), ("egg", 50), ("chain", 5), ("chain", 10), ("mix4", 2),
           ("rosen", 6)}
LOWD = [("corr", 10), ("gauss", 20), ("rosen", 2), ("shell", 2), ("shell", 10),
        ("egg", 2), ("mix4", 2), ("mix8", 10), ("rosen", 6)]
GPU = [("corr", 10), ("corr", 50), ("corr", 100), ("shell", 10), ("egg", 2),
       ("mix64", 10), ("chain", 10)]
# Fig. 8: the configurations of each line (NS-ADE, NS-ADE with the moves of NS-AW,
# NS-AW, NSS); b = budget factor, r = round(max(3d, 50) / 5)
BUDGET = {
    ("corr", 20): dict(nestde="A-m0.25 A-m0.5 A-m1 A-m2 A-m4",
                       nsaw_moves="W-m0.25 W-m0.5 W-m1 W-m2 W-m4",
                       aw="a6 a12 a24 a48 a60", nss="p6 p12 p20 p24 p48 p100"),
    ("corr", 100): dict(nestde="A-m0.25 A-m0.5 A-m1 A-m2 A-m4",
                        nsaw_moves="W-m0.25 W-m0.5 W-m1 W-m2 W-m4 W-m8 W-m16",
                        aw="a60 a120 a240 a480", nss="p60 p100 p120 p240 p500"),
    ("mix8", 10): dict(nestde="A-c-m0.5 A-c-m1 A-c-m2 A-c-m4",
                       nsaw_moves="W-m1 W-m2 W-m4 W-m8 W-m16",
                       aw="a2 a5 a10 a20 a40 a60", nss="p10 p20 p40 p50 p80 p160"),
    ("mix64", 10): dict(nestde="A-c-m1 A-c-m2 A-c-m4 A-c-m8 A-c-m16",
                        nsaw_moves="W-m1 W-m2 W-m4 W-m8 W-m16",
                        aw="a2 a5 a10 a20 a40 a60 a80 a160",
                        nss="p10 p20 p40 p50 p80 p160"),
    ("egg", 2): dict(nestde="A-c-m0.25 A-c-m0.5 A-c-m1 A-c-m2 A-c-m4",
                     nsaw_moves="W-m0.25 W-m0.5 W-m1 W-m2 W-m4",
                     aw="a2 a5 a10 a20 a40 a60",
                     nss="p2 p5 p6 p10 p12 p20 p24 p40 p80 p160"),
    ("chain", 10): dict(nestde="A-m1 A-m2 A-m4 A-m8 A-m12 A-m16",
                        nsaw_moves="W-m1 W-m2 W-m4 W-m8 W-m12 W-m16",
                        aw="a10 a20 a40 a60 a80 a160", nss="p10 p20 p40 p50 p80 p160"),
}
BUDGET_5SEEDS = {("corr", 100, "W-m16"), ("corr", 100, "p100"), ("corr", 100, "p500")}


def _plan_lines(tables):
    out = []
    nd = B + "run_nestde.py"
    bj = B + "run_blackjax.py"
    if "lowd" in tables:
        out.append("# Table IV: NS-ADE, default settings, GPU, float64")
        for p, d in LOWD:
            out.append(f"{nd} {p} {d} A-m1 {'0-39' if (p, d) in SEEDS40 else '0-9'}")
    if "scaling" in tables:
        out.append("# Table I and Fig. 4: NS-ADE, default settings, 35 cases")
        for p, ds in SCALING.items():
            for d in ds:
                s = "0-39" if (p, d) in SEEDS40 else "0-9"
                out.append(f"{nd} {p} {d} A-m1 {s}")
    if "gpu" in tables:
        out.append("# Table V: GPU samplers with their recommended settings")
        for p, d in GPU:
            s5 = "0-4" if p == "corr" else "0-9"
            s_de = "0-39" if (p, d) in SEEDS40 else ("0-4" if d >= 50 else "0-9")
            out.append(f"{nd} {p} {d} A-m1 {s_de}")
            out.append(f"{bj} aw {p} {d} a60 {s5} --kernel-dir $NSAW_KERNEL_DIR")
            out.append(f"{bj} nss {p} {d} p{d} {s5}")
    if "cpu" in tables:
        out.append("# Table VI: CPU samplers; NS-ADE with JAX_PLATFORMS=cpu; "
                   "dynesty, UltraNest, PolyChord: one seed when seed 0 takes > 10 min")
        for p, d in GPU:
            s_de = "0-39" if (p, d) in SEEDS40 else ("0-2" if d == 100 else "0-9")
            a, b = (int(v) for v in s_de.split("-"))
            out.append(f"for s in $(seq {a} {b}); do JAX_PLATFORMS=cpu "
                       f"{B}compare.py run nestde {p} {d} $s; done")
            if d == 100:
                continue
            for smp in ("dynesty", "ultranest", "polychord"):
                out.append(f"for s in 0 1 2; do {B}compare.py run {smp} {p} {d} $s; "
                           "done")
            nb = 4 if (p, d) == ("corr", 10) else 2
            out.append(f"for s in $(seq 0 {nb}); do timeout 1800 {B}run_bilby.py "
                       f"{p} {d} a60 $s; done")
    if "budget" in tables:
        out.append("# Fig. 8: matched budgets; NS-AW and NSS also at their recommended "
                   "settings, NSS also at p = 5d")
        for (p, d), lines in BUDGET.items():
            for line, cfgs in lines.items():
                for c in cfgs.split():
                    s = "0-4" if (p, d, c) in BUDGET_5SEEDS else (
                        "0-39" if (p, d, line, c) == ("chain", 10, "nestde", "A-m1")
                        else "0-9")
                    if line in ("nestde", "nsaw_moves"):
                        out.append(f"{nd} {p} {d} {c} {s}")
                    else:
                        kd = " --kernel-dir $NSAW_KERNEL_DIR" if line == "aw" else ""
                        out.append(f"{bj} {line} {p} {d} {c} {s}{kd}")
    return out


def score(dirs):
    sys.path.insert(0, str(ROOT / "benchmarks"))
    import os

    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    import problems as pb

    todo = defaultdict(list)
    for D in dirs:
        for f in sorted(Path(D).glob("*_s*.npz")):
            if not f.with_suffix(".json").exists():
                meta = json.loads(str(np.load(f)["meta"]))
                todo[(meta["problem"], meta["d"])].append(f)
    for (p, d), files in sorted(todo.items()):
        prob = pb.get(p, d)
        truth_x = prob["sample"](200_000 if d <= 20 else 100_000,
                                 np.random.default_rng(777))
        metric = pb.make_metric(prob, truth_x)
        for f in files:
            z = np.load(f)
            meta = json.loads(str(z["meta"]))
            row = dict(meta, true_logz=prob["logz"])
            if "logz" in meta:  # not a timeout
                counts = z["counts"]
                x = np.repeat(z["u"].astype(np.float64), counts, 0)
                xr = prob["sample"](pb.NREP * len(counts),
                                    np.random.default_rng(10_000 + meta["seed"]))
                xr = xr.reshape(pb.NREP, len(counts), d)
                ref = [metric(np.repeat(xr[r], counts, 0)) for r in range(pb.NREP)]
                js = metric(x)
                row.update(dlnz=meta["logz"] - prob["logz"],
                           z=(meta["logz"] - prob["logz"]) / meta["logz_err"], JS=js,
                           JS_ref=ref, JS_ratio=js / float(np.median(ref)))
                print(f"{f.name}: dlnZ {row['dlnz']:+.3f} z {row['z']:+.2f} "
                      f"D_JS/D_JS^ref {row['JS_ratio']:.2f}", flush=True)
            tmp = f.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(row))
            tmp.replace(f.with_suffix(".json"))


def _rows(dirs, seeds=None):
    """-> {(family, problem, d, config): [scored runs]} from the files of score and
    compare.py."""
    g = defaultdict(list)
    for D in dirs:
        for f in sorted(Path(D).glob("*.json")):
            r = json.loads(f.read_text())
            if "sampler" in r and "metric_ratio" in r or r.get("status") == "timeout":
                fam = r["sampler"] + ("_cpu" if r["sampler"] == "nestde" else "")
                r = dict(r, family=fam, config="default", logz_err=r.get("err"),
                         JS_ratio=r.get("metric_ratio"), wall_s=r.get("wall"),
                         stop_reason=("timeout" if r.get("status") == "timeout"
                                      else "dlogz"))
            if "family" not in r or (seeds is not None and r["seed"] not in seeds):
                continue
            g[(r["family"], r["problem"], r["d"], r["config"])].append(r)
    return g


def summarize(runs):
    ok = [r for r in runs if r.get("JS_ratio") is not None
          and r.get("stop_reason") not in ("timeout", "skipped_after_timeout")]
    o: dict[str, Any] = dict(n=len(ok), timeouts=len(runs) - len(ok))
    if not ok:
        return o
    g = {k: np.array([r[k] for r in ok], float)
         for k in ("dlnz", "logz_err", "JS_ratio", "wall_s")}
    calls = np.array([r.get("proposals", r.get("neval")) for r in ok], float)
    o.update(dlnz=g["dlnz"].mean(), sig=g["logz_err"].mean(),
             scatter=g["dlnz"].std(ddof=1) if len(ok) > 1 else float("nan"),
             ratio=float(np.median(g["JS_ratio"])), calls=calls.mean(),
             wall=float(np.median(g["wall_s"])), wall_mean=g["wall_s"].mean())
    o["okE"] = abs(o["dlnz"]) <= 2.5 * o["sig"]
    o["okP"] = o["ratio"] <= 1.5
    o["score"] = max(abs(o["dlnz"]) / (2.5 * o["sig"]), o["ratio"] / 1.5)
    return o


def summary(dirs, seeds=None):
    g = _rows(dirs, seeds)
    S = {k: summarize(v) for k, v in g.items()}
    print("| sampler | problem | d | config | seeds | mean dlnZ | sigma | scatter | "
          "D_JS/D_JS^ref | calls | calls / NS-ADE | t median [s] | t mean [s] | "
          "evidence | posterior | score |")
    print("|" + "---|" * 16)
    for k in sorted(S, key=lambda k: (k[1], k[2], k[0], k[3])):
        fam, p, d, c = k
        o = S[k]
        if not o["n"]:
            print(f"| {fam} | {p} | {d} | {c} | 0 ({o['timeouts']} timeouts) |"
                  + " |" * 11)
            continue
        ref = S.get(("nestde", p, d, "A-m1"), {})
        rel = o["calls"] / ref["calls"] if ref.get("n") else float("nan")
        okE, okP = ("pass" if o[t] else "FAIL" for t in ("okE", "okP"))
        print(f"| {fam} | {p} | {d} | {c} | {o['n']} | {o['dlnz']:+.2f} | "
              f"{o['sig']:.2f} | {o['scatter']:.2f} | {o['ratio']:.2f} | "
              f"{o['calls']:.3g} | {rel:.2f} | {o['wall']:.3g} | "
              f"{o['wall_mean']:.3g} | {okE} | {okP} | {o['score']:.2f} |")


def main(argv):
    if not argv or argv[0] not in ("plan", "score", "summary"):
        raise SystemExit(__doc__)
    if argv[0] == "plan":
        tables = argv[1:] or ["lowd", "scaling", "gpu", "cpu", "budget"]
        print("\n".join(_plan_lines(tables)))
    elif argv[0] == "score":
        score(argv[1:])
    else:
        seeds = None
        if "--seeds" in argv:
            i = argv.index("--seeds")
            from run_nestde import seeds_of

            seeds = set(seeds_of(argv[i + 1]))
            argv = argv[:i] + argv[i + 2:]
        summary(argv[1:], seeds)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main(sys.argv[1:])
