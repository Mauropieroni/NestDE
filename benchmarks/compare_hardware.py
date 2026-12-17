"""Print a CPU-vs-GPU table from results/cpu and results/gpu (run_all.py)."""

import glob
import json
import os
from pathlib import Path

os.chdir(Path(__file__).resolve().parents[1])


def load(p):
    return json.load(open(p)) if os.path.exists(p) else None


print(
    f"{'file':55s} {'cpu time':>9s} {'gpu time':>9s} {'speedup':>8s}  "
    f"{'cpu evals':>10s} {'gpu evals':>10s}"
)


def row(name, tc, tg, ec, eg):
    sp = tc / tg if tc and tg else float("nan")
    print(f"{name:55s} {tc:9.2f} {tg:9.2f} {sp:8.1f}  {ec:10.2e} {eg:10.2e}")


# hard suite: same file names in results/<tag>/hard
for fc in sorted(glob.glob("results/cpu/hard/*.json")):
    fg = fc.replace("results/cpu", "results/gpu")
    c, g = load(fc), load(fg)
    if not g:
        continue

    def m(d, k):
        return sum(r[k] for r in d["runs"]) / len(d["runs"])

    row(os.path.basename(fc), m(c, "time"), m(g, "time"), m(c, "evals"), m(g, "evals"))

# low-d suite: ours.json / vs_blackjax.json have problems -> method -> time, neval
for name in ("ours", "vs_blackjax", "vs_emcee", "vs_polychord"):
    c, g = load(f"results/cpu/{name}.json"), load(f"results/gpu/{name}.json")
    if not (c and g):
        continue
    for prob, vc in c["problems"].items():
        vg = g["problems"].get(prob)
        if not vg:
            continue
        if "time" in vc:  # ours.json layout
            row(f"{name}:{prob}", vc["time"], vg["time"], vc["neval"], vg["neval"])
        else:
            for meth, mc in vc.items():
                mg = vg.get(meth)
                if mg and "time" in mc:
                    row(
                        f"{name}:{prob}:{meth}",
                        mc["time"],
                        mg["time"],
                        mc.get("neval", float("nan")),
                        mg.get("neval", float("nan")),
                    )
