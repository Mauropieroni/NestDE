"""Consolidate results/adaptive/{E,F}_*.json into one table (evals, bias, z, error-bar
honesty, posterior
accuracy vs iid floor, D5 detection).  python consolidate.py [glob-prefix ...]
(default E_ F_)
"""

import glob
import json
import sys

import jax.numpy as jnp

pre = sys.argv[1:] or ["E_", "F_"]
files = sorted(f for p in pre for f in glob.glob(f"results/adaptive/{p}*.json"))
rows, drift = [], []
for f in files:
    for cfg in json.load(open(f)):
        s, runs = cfg["summary"], cfg["runs"]
        z = jnp.array([r["z"] for r in runs])
        post = ""
        if "kl" in runs[0]:
            post = (
                f"KL {jnp.mean(jnp.array([r['kl'] for r in runs])):.3f}/"
                f"{jnp.mean(jnp.array([r['kl_iid_floor'] for r in runs])):.3f}"
            )
        elif "tv" in runs[0]:
            post = (
                f"TV {jnp.mean(jnp.array([r['tv'] for r in runs])):.2f}/"
                f"{jnp.mean(jnp.array([r['tv_iid_floor'] for r in runs])):.2f}"
            )
        elif "kl_mean" in runs[0]:
            post = (
                f"KL {jnp.mean(jnp.array([r['kl_mean'] for r in runs])):.3f}/"
                f"{jnp.mean(jnp.array([r['kl_iid_floor'] for r in runs])):.3f}"
            )
        elif "max_mean_err_over_std" in runs[0]:
            site = jnp.mean(jnp.array([r["max_mean_err_over_std"] for r in runs]))
            post = f"site err {site:.1f}sd"
        pass_z = abs(z.mean()) <= 1.0 and jnp.mean(jnp.abs(z) < 2) >= 0.85
        soe = s["std_over_err"]
        rows.append(
            (
                s["problem"],
                s["tag"],
                s["nsteps"],
                s["evals"],
                s["bias"],
                z.mean(),
                jnp.mean(jnp.abs(z) < 2),
                soe if soe is not None else float("nan"),
                post,
                pass_z,
                jnp.mean(jnp.array([r["depth"] for r in runs])),
            )
        )
        for r in runs:
            if r.get("drift_z") is not None:
                drift.append((r["drift_z"], abs(r["z"]) > 3))
print(
    "| problem | config | m | evals | depth | bias | mean z | frac abs z<2 | std/err | "
    "posterior (ours/iid floor) | z-pass |"
)
print("|---|---|---|---|---|---|---|---|---|---|---|")
for r in rows:
    print(
        f"| {r[0]} | {r[1]} | {r[2]} | {r[3]:.2e} | {r[10]:.2e} | {r[4]:+.2f} | "
        f"{r[5]:+.2f} | {r[6]:.2f} | {r[7]:.2f} | {r[8]} | {'yes' if r[9] else 'no'} |"
    )
if drift:
    d = jnp.array(drift)
    bad, good = d[d[:, 1] == 1, 0], d[d[:, 1] == 0, 0]
    for thr in (2, 3):
        tp = jnp.mean(bad > thr) if len(bad) else float("nan")
        fp = jnp.mean(good > thr) if len(good) else float("nan")
        print(
            f"D5 drift_z > {thr}: detection {tp:.2f} of "
            f"{len(bad)} failing runs (|z|>3), false positives {fp:.2f} of "
            f"{len(good)} passing runs"
        )
