#!/usr/bin/env python
"""Run all benchmarks on CPU or GPU.

    python benchmarks/run_all.py                      # uses HARDWARE below
    python benchmarks/run_all.py --hardware gpu       # override from the command line
    python benchmarks/run_all.py --dry                # only print the commands

Results go to results/<hardware>/ and logs to logs/<hardware>/.  Afterwards:
    python benchmarks/compare_hardware.py    # CPU vs GPU table (needs both runs)
    cd report && python make_tables.py       # regenerate report tables/figures
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

# ======================================================================================
# <<<<<<<<<<  "cpu" | "gpu"   (gpu = CUDA; results are tagged by hardware)
HARDWARE = "cpu"
# ======================================================================================

# ---- which parts to run ------------------------------------------------------------
RUN_LOW = True  # low-d accuracy + scaling, vs blackjax, vs emcee (+ PolyChord)
# optional (needs pypolychord); host callback, mostly a transfer benchmark
RUN_POLYCHORD = True
RUN_ADAPT = False  # adaptive-step study (denest/adaptive.py), see adapt_bench.py
RUN_HARD = False  # d=100 hard suite, our sampler          (turn on for the GPU run)
RUN_HARD_BLACKJAX = False  # d=100 hard suite, blackjax nested slice sampling
RUN_SCALEUP = False  # big live sets (nlive 10k/50k, d=100): what a GPU is for

# ---- settings ---------------------------------------------------------------------
SEEDS = 5  # seeds for the low-dimensional suite
HARD_SEEDS = 3  # seeds for the d=100 hard suite
NLIVE_HARD = 2000
STEPS_MULT = 4  # DE steps per walker = STEPS_MULT * d  (2 was too few at d=100)
BATCH_FRAC = 0.5  # nbatch = nlive * BATCH_FRAC
INNER_MULT = 5  # blackjax slice steps = INNER_MULT * d (authors' recommendation)
PY = "python"  # python with jax and emcee
BJPY = None  # python with handley-lab/blackjax (default: same as PY)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--hardware", choices=["cpu", "gpu"], default=HARDWARE)
    ap.add_argument(
        "--dry", action="store_true", help="print the commands, run nothing"
    )
    ap.add_argument("--py", default=PY)
    ap.add_argument("--bjpy", default=BJPY)
    ap.add_argument("--seeds", type=int, default=SEEDS)
    ap.add_argument("--hard-seeds", type=int, default=HARD_SEEDS)
    for name in ("low", "polychord", "adapt", "hard", "hard_blackjax", "scaleup"):
        default = globals()["RUN_" + name.upper()]
        ap.add_argument(
            f"--{name.replace('_', '-')}",
            action=argparse.BooleanOptionalAction,
            default=default,
        )
    a = ap.parse_args()

    hw, py = a.hardware, a.py
    bjpy = a.bjpy or py
    device = hw
    os.environ["JAX_PLATFORMS"] = "cpu" if hw == "cpu" else "cuda"
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    R, L = Path("results") / hw, Path("logs") / hw
    if not a.dry:
        (R / "hard").mkdir(parents=True, exist_ok=True)
        (R / "adaptive").mkdir(parents=True, exist_ok=True)
        L.mkdir(parents=True, exist_ok=True)

    def run(log, *cmd):
        """Run a command, streaming its output to the terminal and to
        logs/<hw>/<log>."""
        cmd = [str(c) for c in cmd]
        print("+", " ".join(cmd), ">", L / log, flush=True)
        if a.dry:
            return
        with open(L / log, "w") as f:
            p = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
            )
            for line in p.stdout:
                sys.stdout.write(line)
                f.write(line)
            if p.wait() != 0:
                print(f"!! failed (exit {p.returncode}): {' '.join(cmd)}", flush=True)

    # ---- preflight: fail loudly if JAX does not see the requested hardware ----------
    if not a.dry:
        code = (
            "import jax; d = jax.devices(); print('JAX', jax.__version__, d); "
            f"assert d[0].platform == {'cpu' if hw == 'cpu' else 'gpu'!r}, d"
        )
        if subprocess.run([py, "-c", code]).returncode != 0:
            sys.exit(f"preflight failed: JAX cannot use '{hw}' (python: {py})")

    easy = "gauss5,gauss20,rosen2,mix2_d2,shell2"
    hard = "gauss50,rosen6,mix8_d10,shell10,eggbox"
    if a.low:
        run(
            "ours.log",
            py,
            "benchmarks/bench.py",
            "--device",
            device,
            "--problems",
            f"{easy},{hard}",
            "--seeds",
            a.seeds,
            "--out",
            R / "ours.json",
        )
        run(
            "ours_scaling.log",
            py,
            "benchmarks/bench.py",
            "--device",
            device,
            "--scaling",
            "--scaling-nlive",
            "500,2000,5000,10000,50000",
            "--out",
            R / "ours_scaling.json",
        )
        run(
            "vs_blackjax.log",
            bjpy,
            "benchmarks/bench_vs_blackjax.py",
            "--device",
            device,
            "--problems",
            f"{easy},{hard}",
            "--seeds",
            a.seeds,
            "--out",
            R / "vs_blackjax.json",
        )
        run(
            "vs_blackjax_scaling.log",
            bjpy,
            "benchmarks/bench_vs_blackjax.py",
            "--device",
            device,
            "--scaling",
            "--scaling-nlive",
            "500,2000,5000,10000",
            "--out",
            R / "vs_blackjax_scaling.json",
        )
        run(
            "vs_emcee.log",
            py,
            "benchmarks/bench_vs_emcee.py",
            "--device",
            device,
            "--problems",
            f"{easy},{hard}",
            "--seeds",
            3,
            "--out",
            R / "vs_emcee.json",
        )
        if a.polychord:
            run(
                "vs_polychord.log",
                py,
                "benchmarks/bench_vs_polychord.py",
                "--device",
                device,
                "--problems",
                "gauss5,rosen2,mix2_d2,shell2,gauss20",
                "--seeds",
                2,
                "--out",
                R / "vs_polychord.json",
            )

    hard_problems = ["gaussian_ar1", "mixture", "rosenbrock_chain", "eggbox_pairs"]
    if a.hard:
        for p in hard_problems:
            run(
                f"hard_{p}.log",
                py,
                "benchmarks/hard_bench.py",
                "--problem",
                p,
                "--ndim",
                100,
                "--nlive",
                NLIVE_HARD,
                "--batch-frac",
                BATCH_FRAC,
                "--steps-mult",
                STEPS_MULT,
                "--seeds",
                a.hard_seeds,
                "--out",
                R / "hard" / f"{p}_d100_n{NLIVE_HARD}_m{STEPS_MULT}.json",
            )
    if a.hard_blackjax:
        for p in hard_problems:
            run(
                f"hard_blackjax_{p}.log",
                bjpy,
                "benchmarks/hard_blackjax.py",
                "--problem",
                p,
                "--ndim",
                100,
                "--nlive",
                NLIVE_HARD,
                "--batch-frac",
                BATCH_FRAC,
                "--inner-mult",
                INNER_MULT,
                "--max-iter",
                3000,
                "--seeds",
                a.hard_seeds,
                "--out",
                R / "hard" / f"blackjax_{p}_n{NLIVE_HARD}_i{INNER_MULT}.json",
            )
    # same problems, bigger N: more walkers per generation is what the GPU parallelises
    if a.scaleup:
        for n in (10000, 50000):
            for p in ("gaussian_ar1", "mixture"):
                run(
                    f"scaleup_{p}_n{n}.log",
                    py,
                    "benchmarks/hard_bench.py",
                    "--problem",
                    p,
                    "--ndim",
                    100,
                    "--nlive",
                    n,
                    "--batch-frac",
                    BATCH_FRAC,
                    "--steps-mult",
                    STEPS_MULT,
                    "--seeds",
                    1,
                    "--max-dead-mult",
                    300,
                    "--out",
                    R / "hard" / f"{p}_d100_n{n}_m{STEPS_MULT}.json",
                )
    # fixed-step reference sweep; adaptive variants are added when the study concludes
    if a.adapt:
        run(
            "adapt_fixed_ar1.log",
            py,
            "benchmarks/adapt_bench.py",
            "--problem",
            "gaussian_ar1",
            "--d",
            50,
            "--nlive",
            500,
            "--seeds",
            4,
            "--method",
            "fixed",
            "--nsteps",
            "100,200,400",
            "--out",
            R / "adaptive" / "fixed_ar1.json",
        )
    print(f"done: results in {R}, logs in {L}")


if __name__ == "__main__":
    main()
