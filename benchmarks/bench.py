"""Benchmark our sampler on the test cases (accuracy, speed, scaling).

  python bench.py [--problems gauss5,rosen2] [--slow] [--seeds 3] [--device cpu|gpu]
                  [--out results/ours_cpu.json]
  python bench.py --scaling [--scaling-nlive 500,2000,5000,10000,50000]

Timing = second and later calls of the jitted sampler with block_until_ready;
compile time is (first call - steady-state call).  Evaluation counts include the
initial live set.  See README.md for the GPU recipe.
"""

import sys
import time

import bench_common as bc


def scaling(args, jax, dn):
    """Wall time per iteration / per likelihood evaluation vs nlive and nbatch (fixed
    nsteps)."""
    import jax.numpy as jnp

    d, nsteps = 10, 20
    ll, ref = bc.scaling_target(d)
    rows = []
    print(f"scaling: d={d}, nsteps={nsteps}, device={jax.devices()[0]}")
    print(
        f"{'nlive':>7}{'nbatch':>8}{'time[s]':>9}{'niter':>7}{'ms/iter':>9}"
        f"{'us/eval':>9}{'logZ':>9}"
    )
    for N in [int(n) for n in args.scaling_nlive.split(",")]:
        for frac in (4, 2):
            K = N // frac
            run = dn.make_sampler(ll, d, nlive=N, nbatch=K, nsteps=nsteps, max_iter=600)
            run(jax.random.PRNGKey(123)).logl.block_until_ready()
            t0 = time.perf_counter()
            res = run(jax.random.PRNGKey(0))
            res.logl.block_until_ready()
            dt = time.perf_counter() - t0
            it = int(res.niter)
            rows.append(
                dict(
                    nlive=N,
                    nbatch=K,
                    time=dt,
                    niter=it,
                    ms_per_iter=1e3 * dt / it,
                    us_per_eval=1e6 * dt / int(res.neval),
                    logz=float(res.logz),
                )
            )
            print(
                f"{N:>7}{K:>8}{dt:>9.2f}{it:>7}{rows[-1]['ms_per_iter']:>9.2f}"
                f"{rows[-1]['us_per_eval']:>9.3f}{float(res.logz):>9.3f}",
                flush=True,
            )

    # independent runs: per-run logZ spread (concatenating dead points of different
    # runs is not exact without birth likelihoods)
    run = dn.make_sampler(ll, d, nlive=1000, nsteps=nsteps, max_iter=600)
    keys = jax.random.split(jax.random.PRNGKey(7), 8)
    try:
        logz = jax.vmap(run)(keys).logz
        how = "jax.vmap over keys"
    except Exception as e:  # run() slices with a concrete iteration count
        logz = jnp.array([float(run(k).logz) for k in keys])
        how = f"serial loop (jax.vmap(run) unsupported: {type(e).__name__})"
    print(
        f"8 independent runs via {how}: logZ mean {logz.mean():.3f} std "
        f"{logz.std():.3f} (ref {ref:.3f})"
    )
    return dict(
        scaling=rows, independent_runs=dict(how=how, logz=logz.tolist(), ref=ref)
    )


def main(argv):
    args = bc.parse(argv, __doc__)
    jax = bc.setup(args)
    from denest import sampler as dn

    out = dict(meta=bc.meta(args))
    print(out["meta"]["devices"], out["meta"]["versions"])
    if args.scaling:
        out.update(scaling(args, jax, dn))
    else:
        out["problems"] = {}
        print(bc.HEADER)
        for name, case in bc.select_cases(args).items():
            cfg = bc.config_for(case, args)
            runner = bc.OursRunner(case, max_iter=args.max_iter, **cfg)
            r = bc.run_problem(runner, case, args.seeds)
            out["problems"][name] = r
            print(bc.fmt(name, case, cfg["nlive"], r), flush=True)
    bc.dump(args.out, out)


if __name__ == "__main__":
    main(sys.argv[1:])
