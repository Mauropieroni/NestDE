"""Optional progress reporting for the jitted nested-sampling loop.

The loop calls `jax.debug.callback` once per iteration (one generation of K
replacements, so a few hundred calls per run: negligible next to the likelihood
calls).  The callback lives on the host and updates a `tqdm` bar if `tqdm` is
installed, otherwise a one-line `\\r` status on stderr.

What the numbers mean (the total number of iterations is not known in advance):
  it     iterations done, each deleting `nbatch` points
  logX   log prior volume of the current contour (falls by ~ ln(N/(N-K)) per it)
  logZ   evidence accumulated in the dead points so far
  gap    how much the live points could still add to logZ (in nats); the run
         stops when this drops below `dlogz`, so the bar is finished when
         gap -> dlogz
"""

import sys
import time


class Progress:
    """Host-side progress display; one instance per run."""

    def __init__(self, nlive, nbatch, nsteps, dlogz):
        self.nlive, self.nbatch, self.nsteps, self.dlogz = nlive, nbatch, nsteps, dlogz
        self.t0 = self.last = time.time()
        try:
            from tqdm import tqdm

            self.bar = tqdm(unit="it", desc="nested sampling", dynamic_ncols=True)
        except ImportError:
            self.bar = None

    def update(self, it, logz, logx, gap):
        """Called from the device loop with scalar arrays (host copies)."""
        it, logz, logx, gap = int(it), float(logz), float(logx), float(gap)
        evals = it * self.nbatch * self.nsteps
        if self.bar is not None:
            self.bar.n = it
            self.bar.set_postfix(
                logX=f"{logx:.1f}", logZ=f"{logz:.2f}", gap=f"{gap:.2f}"
            )
            self.bar.refresh()
        elif time.time() - self.last > 0.5:
            self.last = time.time()
            sys.stderr.write(
                f"\r it {it}  logX {logx:.1f}  logZ {logz:.2f}  gap {gap:.2f} "
                f"(stop < {self.dlogz})  evals {evals:.2e}  {self.last - self.t0:.0f}s"
            )
            sys.stderr.flush()

    def close(self):
        if self.bar is not None:
            self.bar.close()
        else:
            sys.stderr.write("\n")
