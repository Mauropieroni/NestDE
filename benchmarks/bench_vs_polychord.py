"""Compare our DE nested sampler with PolyChord (PolyChordLite / pypolychord, no MPI).

  python bench_vs_polychord.py [--problems gauss5,rosen2] [--seeds 3] [--pc-repeats-mult
  2]
                               [--device cpu|gpu] [--out results/vs_polychord_cpu.json]

Same problems, same nlive, x64 JAX likelihood, unit-cube prior (the prior callback is
the
identity, the case's prior_transform is folded into the likelihood).  Notes on fairness:
  * termination: PolyChord's precision_criterion is the remaining-evidence *fraction*;
    we
    set it to exp(dlogz) - 1 (~0.105 for dlogz = 0.1) so it matches our
    logaddexp(logZ, logZ_live) - logZ < dlogz rule (PolyChord's own default is 1e-3,
    which
    would cost it more evaluations);
  * num_repeats = pc_repeats_mult * ndim (PolyChord guidance is 2-5 * ndim, default 5);
  * clustering on (default), which is what lets PolyChord handle multimodal problems;
  * PolyChord calls the likelihood from Python one point at a time, i.e. one jitted JAX
    call per evaluation: wall time is dominated by that callback overhead and file I/O
    (unequal: our sampler evaluates whole generations inside one jit).  Compare
    evaluation counts (PolyChord's nlike) for algorithmic efficiency.
Posterior comes from PolyChord's weighted posterior file, resampled to 5000 points.
"""

import os
import shutil
import sys
import tempfile

import bench_common as bc


def add_args(p):
    p.add_argument("--pc-repeats-mult", type=int, default=2)
    p.add_argument("--dlogz", type=float, default=0.1)
    p.add_argument("--methods", default="ours,polychord")


def make_pc_runner(case, nlive, repeats_mult, dlogz):
    import jax
    import jax.numpy as jnp
    import numpy as np  # pypolychord and its run.txt output are numpy based
    import pypolychord

    d = case.ndim
    pt = case.prior_transform
    loglike_u = jax.jit(case.loglike if pt is None else (lambda u: case.loglike(pt(u))))
    loglike_u(jnp.full(d, 0.5)).block_until_ready()

    def ll(theta):
        return float(loglike_u(jnp.asarray(theta))), []

    class PC:
        name = "polychord"

        def sample(self, key):
            base = tempfile.mkdtemp(prefix="pc_", dir=os.environ.get("PC_TMP"))
            s = pypolychord.PolyChordSettings(d, 0)
            s.nlive, s.num_repeats = nlive, repeats_mult * d
            s.precision_criterion = float(jnp.expm1(dlogz))
            s.feedback, s.base_dir, s.file_root = 0, base, "run"
            s.read_resume = s.write_resume = s.write_live = s.write_dead = (
                s.write_prior
            ) = False
            s.seed = int(key[1]) % (2**31 - 1)
            out = pypolychord.run_polychord(ll, d, 0, s, prior=lambda x: np.asarray(x))
            out._base = base
            return out

        def analyse(self, out, key):
            rows = np.loadtxt(os.path.join(out._base, "run.txt"))
            shutil.rmtree(out._base, ignore_errors=True)
            w = rows[:, 0] / rows[:, 0].sum()
            idx = np.random.default_rng(int(key[1])).choice(len(w), 5000, p=w)
            x = rows[idx, 2 : 2 + d]
            if pt is not None:
                x = np.asarray(jax.vmap(pt)(jnp.asarray(x)))
            return dict(
                logz=float(out.logZ),
                err=float(out.logZerr),
                x=x,
                ess=float(1.0 / jnp.sum(w**2)),
                neval=int(out.nlike),
                niter=int(getattr(out, "ndead", 0)),
            )

    return PC()


def main(argv):
    args = bc.parse(argv, __doc__, add_args)
    bc.setup(args)

    out = dict(meta=bc.meta(args, ("pypolychord",)), problems={})
    print(out["meta"]["devices"], out["meta"]["versions"])
    print(bc.HEADER)
    for name, case in bc.select_cases(args).items():
        cfg = bc.config_for(case, args)
        out["problems"][name] = {}
        for m in args.methods.split(","):
            if m == "ours":
                runner = bc.OursRunner(
                    case, max_iter=args.max_iter, dlogz=args.dlogz, **cfg
                )
            else:
                runner = make_pc_runner(
                    case, cfg["nlive"], args.pc_repeats_mult, args.dlogz
                )
            r = bc.run_problem(runner, case, args.seeds)
            out["problems"][name][m] = r
            print(bc.fmt(name, case, cfg["nlive"], r), flush=True)
    bc.dump(args.out, out)


if __name__ == "__main__":
    main(sys.argv[1:])
