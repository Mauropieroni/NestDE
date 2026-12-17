import json
import sys

keys = [
    "seed",
    "z",
    "logz",
    "evals",
    "depth",
    "R_med",
    "drift_z",
    "flag",
    "arm_entropy",
    "m_med",
    "kl",
    "kl_iid_floor",
]
for f in sys.argv[1:]:
    print("==", f)
    for line in open(f):
        if line.startswith("{"):
            r = json.loads(line)
            print(
                "  ",
                {
                    k: (round(r[k], 3) if isinstance(r.get(k), float) else r.get(k))
                    for k in keys
                    if k in r
                },
            )
        elif line.startswith("SUMMARY"):
            r = json.loads(line[8:])
            print(
                "  SUM",
                {
                    k: (round(v, 2) if isinstance(v, float) else v)
                    for k, v in r.items()
                    if k
                    in [
                        "nsteps",
                        "adapt",
                        "mean_z",
                        "bias",
                        "std_over_err",
                        "evals",
                        "depth",
                        "time",
                    ]
                },
            )
