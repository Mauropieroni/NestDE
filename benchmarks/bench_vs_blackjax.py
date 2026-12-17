"""Compare our DE nested sampler with handley-lab/blackjax nested slice sampling (NSS).

  python bench_vs_blackjax.py [--problems gauss5,gauss20] [--seeds 5] [--inner-mult 2]
                              [--device cpu|gpu] [--out results/vs_blackjax_cpu.json]
  python bench_vs_blackjax.py --scaling [--scaling-nlive 500,2000,5000,10000]

Same problems (validation/cases.py), same nlive, same batch size (nbatch = nlive //
batch_frac),
same termination rule (logaddexp(logZ, logZ_live) - logZ < dlogz), x64, unit-cube prior.
Evaluation counts include the initial live set; for blackjax they include every
slice-sampling evaluation, accepted or not (stepping-out + shrinking, read from the
SliceInfo of each inner step).  Not equal: our inner kernel costs a fixed 1 evaluation
per DE step (2d+8 steps), the slice sampler's cost is data dependent (and under vmap
every lane pays for the slowest lane's while_loop, which "evaluations" does not show;
compare wall time too).  Blackjax's logZ/ESS/posterior come from its own
blackjax.ns.utils (birth-likelihood based live counts, trapezoid weights).
"""

import sys
import time

import bench_common as bc


def add_args(p):
    p.add_argument(
        "--inner-mult",
        type=int,
        default=2,
        help="blackjax num_inner_steps = inner_mult * ndim (NSS paper uses 5)",
    )
    p.add_argument("--dlogz", type=float, default=0.1)
    p.add_argument("--methods", default="ours,blackjax")


def make_bj_runner(case, nlive, nbatch, inner_steps, max_iter, dlogz):
    import blackjax
    import jax
    import jax.numpy as jnp
    from blackjax.ns import utils as nsu
    from blackjax.ns.base import NSInfo, StateWithLogLikelihood

    d = case.ndim
    pt = case.prior_transform
    loglike_u = case.loglike if pt is None else (lambda u: case.loglike(pt(u)))

    def logprior(u):
        return jnp.where(jnp.all((u > 0.0) & (u < 1.0)), 0.0, -jnp.inf)

    algo = blackjax.nss(
        logprior_fn=logprior,
        loglikelihood_fn=loglike_u,
        num_inner_steps=inner_steps,
        num_delete=nbatch,
    )
    N, K = nlive, nbatch
    buf = max_iter * K

    @jax.jit
    def core(key):
        k_init, k_run = jax.random.split(key)
        u0 = jax.random.uniform(k_init, (N, d))
        state = algo.init(u0)

        def cond(c):
            _, s, it = c[0], c[1], c[2]
            i = s.integrator
            return (it < max_iter) & (
                jnp.logaddexp(i.logZ, i.logZ_live) - i.logZ > dlogz
            )

        def body(c):
            key, s, it, pos, ll, lb, lp, nev = c
            key, k = jax.random.split(key)
            s, info = algo.step(k, s)
            p = info.particles
            off = it * K
            z = jnp.zeros_like(off)
            ui = info.update_info
            return (
                key,
                s,
                it + 1,
                jax.lax.dynamic_update_slice(pos, p.position, (off, z)),
                jax.lax.dynamic_update_slice(ll, p.loglikelihood, (off,)),
                jax.lax.dynamic_update_slice(lb, p.loglikelihood_birth, (off,)),
                jax.lax.dynamic_update_slice(lp, p.logdensity, (off,)),
                nev + jnp.sum(ui.num_steps) + jnp.sum(ui.num_shrink),
            )

        z = jnp.zeros((), int)
        init = (
            k_run,
            state,
            z,
            jnp.zeros((buf, d)),
            jnp.zeros(buf),
            jnp.zeros(buf),
            jnp.zeros(buf),
            z,
        )
        _, s, it, pos, ll, lb, lp, nev = jax.lax.while_loop(cond, body, init)
        return s.particles, it, pos, ll, lb, lp, nev

    class BJ:
        name = "blackjax"

        def sample(self, key):
            out = core(key)
            out[1].block_until_ready()
            return out

        def analyse(self, out, key):
            live, it, pos, ll, lb, lp, nev = out
            n = int(it) * K
            particles = StateWithLogLikelihood(
                jnp.concatenate([pos[:n], live.position]),
                jnp.concatenate([lp[:n], live.logdensity]),
                jnp.concatenate([ll[:n], live.loglikelihood]),
                jnp.concatenate([lb[:n], live.loglikelihood_birth]),
            )
            dead = NSInfo(particles, None)
            k1, k2 = jax.random.split(key)
            lw = nsu.log_weights(k1, dead, 200)
            lz = jax.scipy.special.logsumexp(lw, axis=0)
            x = nsu.sample(k2, dead, 5000).position
            if pt is not None:
                x = jax.vmap(pt)(x)
            return dict(
                logz=float(lz.mean()),
                err=float(lz.std()),
                x=x,
                ess=float(nsu.ess(k2, dead)),
                neval=int(nev) + N,
                niter=int(it),
            )

    return BJ(), core


def scaling(args, jax, dn):
    d, nsteps = 10, 20
    ll, ref = bc.scaling_target(d)
    rows = []
    print(
        f"scaling: d={d}; ours nsteps={nsteps}, blackjax num_inner_steps="
        f"{args.inner_mult * d}; "
        f"device={jax.devices()[0]}"
    )
    print(
        f"{'method':<9}{'nlive':>7}{'nbatch':>8}{'time[s]':>9}{'niter':>7}"
        f"{'ms/iter':>9}{'evals':>11}"
        f"{'us/eval':>9}{'logZ':>9}"
    )
    case = type("C", (), dict(ndim=d, loglike=staticmethod(ll), prior_transform=None))()
    for N in [int(n) for n in args.scaling_nlive.split(",")]:
        for frac in (4, 2):
            K = N // frac
            runners = {
                "ours": bc.OursRunner(case, N, K, 600, dlogz=args.dlogz, nsteps=nsteps),
                "blackjax": make_bj_runner(
                    case, N, K, args.inner_mult * d, 600, args.dlogz
                )[0],
            }
            for m in args.methods.split(","):
                r = runners[m]
                r.sample(jax.random.PRNGKey(123))
                t0 = time.perf_counter()
                out = r.sample(jax.random.PRNGKey(0))
                dt = time.perf_counter() - t0
                a = r.analyse(out, jax.random.PRNGKey(1))
                rows.append(
                    dict(
                        method=m,
                        nlive=N,
                        nbatch=K,
                        time=dt,
                        niter=a["niter"],
                        evals=a["neval"],
                        ms_per_iter=1e3 * dt / a["niter"],
                        us_per_eval=1e6 * dt / a["neval"],
                        logz=a["logz"],
                    )
                )
                q = rows[-1]
                print(
                    f"{m:<9}{N:>7}{K:>8}{dt:>9.2f}{q['niter']:>7}"
                    f"{q['ms_per_iter']:>9.2f}{q['evals']:>11}"
                    f"{q['us_per_eval']:>9.3f}{a['logz']:>9.3f}  (ref {ref:.3f})",
                    flush=True,
                )
    return dict(scaling=rows)


def main(argv):
    args = bc.parse(argv, __doc__, add_args)
    jax = bc.setup(args)
    from denest import sampler as dn

    out = dict(meta=bc.meta(args, ("blackjax",)))
    print(out["meta"]["devices"], out["meta"]["versions"])
    if args.scaling:
        out.update(scaling(args, jax, dn))
    else:
        out["problems"] = {}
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
                    runner = make_bj_runner(
                        case,
                        cfg["nlive"],
                        cfg["nbatch"],
                        args.inner_mult * case.ndim,
                        args.max_iter,
                        args.dlogz,
                    )[0]
                r = bc.run_problem(runner, case, args.seeds)
                out["problems"][name][m] = r
                print(bc.fmt(name, case, cfg["nlive"], r), flush=True)
    bc.dump(args.out, out)


if __name__ == "__main__":
    main(sys.argv[1:])
