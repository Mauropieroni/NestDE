"""Progress display of a run: a tqdm bar if tqdm is installed, else one status line.

Shown per iteration: iterations, ln X, ln Z of the dead points so far, and the gap
ln(Z + Z_live) - ln Z; the run stops when the gap falls below dlogz.
"""

import sys
import time


class Progress:
    """Progress display of one run, updated from the compiled loop on the host.

    Progress(nlive, nbatch, nsteps, dlogz): N, K, steps per new point, stopping gap.
    """

    def __init__(self, nlive, nbatch, nsteps, dlogz):
        """Start the timer and the tqdm bar (if tqdm is installed)."""
        self.nlive, self.nbatch, self.nsteps, self.dlogz = nlive, nbatch, nsteps, dlogz
        self.t0 = self.last = time.time()
        try:
            from tqdm import tqdm

            self.bar = tqdm(unit="it", desc="nested sampling", dynamic_ncols=True)
        except ImportError:
            self.bar = None

    def update(self, it, logz, logx, gap):
        """Show iteration it, ln Z, ln X and the gap (called once per iteration)."""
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
        """Close the bar, or end the status line."""
        if self.bar is not None:
            self.bar.close()
        else:
            sys.stderr.write("\n")
