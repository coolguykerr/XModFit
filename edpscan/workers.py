"""Process pool over polish starts (2026-12-18).

The scan's cost is polish + certify of independent starts: the ~14 model-order starts at each K,
the enumeration members, the audit's Sobol starts, the members of each exact family and the
auto-curvature re-polishes -- and the exact-family pattern inversions (``invert_many``, up to
2^family_max_units per parent). Each batch goes to ``Polisher.run``, which polishes it in a pool of
worker processes (``Settings.workers``: 0 = auto, 1 = serial in this process) and returns the
raw ``polish_and_certify`` results IN TASK ORDER, so everything downstream (Minimum building,
matching, acceptance) is the serial code on the same inputs. What stays serial: the K loop (the
next K's nested starts and the stall rule need this K's results), the curvature lambda scan
(each lambda starts from the last), and the kinematic a-fits.

Workers are spawned once per scan (or per family stage on a saved result), each rebuilding the
objectives from the same picklable spec with ``make_objective`` -- the one place both the scan and
the workers construct an Objective. Startup is ~2.6 s (imports ~0.7 s, numba compilation ~1.6 s),
all workers in parallel. BLAS in the workers is single-threaded (a worker per core). Cancel: the
main process polls ``cancel`` every 0.2 s while it waits; on cancel it sets a shared event that
every worker's objective checks on each evaluation (``Cancelled`` within about one evaluation),
and the pool is shut down (the pattern inversions poll the same event). An exception in any task
does the same and propagates, as it would serially.
"""
import os
import numpy as np

from . import grid as GR
from . import certify as CE

AUTO_MAX = 16                 # auto: cores - 1, at most this many
_THREAD_VARS = ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS')


class Cancelled(Exception):
    pass


def resolve_workers(n):
    """``Settings.workers`` -> a process count: 0 (or None) = auto, cores - 1 capped at AUTO_MAX."""
    n = int(n or 0)
    if n > 0:
        return n
    return max(1, min(AUTO_MAX, (os.cpu_count() or 2) - 1))


def make_objective(q, r, noise, st, dz, K, curvature, checkpoint):
    """The scan's Parratt objective at grid size K and curvature lambda (scan and workers alike)."""
    grid = GR.Grid(K, dz, st.rho_top, st.rho_bottom, sig_hi=st.sig_hi, E=st.E)
    lo, hi = CE.bounds_for(grid, st)
    return CE.Objective(q, r, noise, grid, lo, hi, bandlimit=st.bandlimit, ys_bounds=(st.ys_lo, st.ys_hi),
                        checkpoint=checkpoint, curvature=curvature, stall=st.polish_stall,
                        jacobian=st.polish_jacobian)


# ---------------------------------------------------------------- worker side ---
_STATE = {}


def _init(spec, event):
    _STATE.clear()
    _STATE.update(spec=spec, event=event, objs={})


def _checkpoint(*_):
    if _STATE['event'].is_set():
        raise Cancelled()


def _task(K, c, u0):
    key = (int(K), float(c))
    objs = _STATE['objs']
    if key not in objs:
        sp = _STATE['spec']
        objs[key] = make_objective(sp['q'], sp['r'], sp['noise'], sp['st'], sp['dz'], key[0], key[1], _checkpoint)
    return CE.polish_and_certify(objs[key], np.asarray(u0, float))


def _invert(*args):
    """One exact-family pattern inversion (``exact.invert``)."""
    from . import exact as EX
    return EX.invert(*args, checkpoint=_checkpoint)


def _boxfit(*args):
    """One N-box refit of the box screen (``boxes.box_fit``)."""
    from . import boxes as BX
    return BX.box_fit(*args)


_FUNCS = {'polish': _task, 'invert': _invert, 'boxfit': _boxfit}


# ---------------------------------------------------------------- main side -----
class Polisher(object):
    """Runs batches of (K, curvature, u0) polishes; see the module docstring."""

    def __init__(self, spec, workers, chk):
        self.spec = spec
        self.n = resolve_workers(workers)
        self.chk = chk
        self._ex = None
        self._event = None

    def _executor(self):
        if self._ex is None:
            import multiprocessing as mp
            from concurrent.futures import ProcessPoolExecutor
            ctx = mp.get_context('spawn')
            self._event = ctx.Event()
            self._ex = ProcessPoolExecutor(max_workers=self.n, mp_context=ctx, initializer=_init,
                                           initargs=(self.spec, self._event))
        return self._ex

    def run(self, objective, tasks, done=None):
        """Polish ``tasks`` = [(K, c, u0), ...]; returns the ``polish_and_certify`` results in task
        order. ``objective(K, c)`` is the serial path's objective; ``done(i, n_done, raw)`` is
        called in this process as each task finishes (completion order)."""
        return self.map('polish', [(int(K), float(c), np.asarray(u0, float)) for K, c, u0 in tasks],
                        lambda K, c, u0: CE.polish_and_certify(objective(K, c), u0), done)

    def invert_many(self, arglist, done=None):
        """``exact.invert`` on each argument tuple, results in order (the exact-family patterns)."""
        from . import exact as EX
        return self.map('invert', arglist, EX.invert, done)

    def map(self, name, arglist, serial, done=None):
        """``_FUNCS[name](*args)`` for each args in ``arglist`` in the pool (``serial(*args)`` in
        this process when serial or for a single task); results in order, ``done(i, n_done, out)``
        as each finishes. ``chk`` is polled while waiting; any exception (Cancel included) stops
        the workers and propagates."""
        n = len(arglist)
        if self.n <= 1 or n < 2:
            out = []
            for i, a in enumerate(arglist):
                self.chk()
                out.append(serial(*a))
                if done is not None:
                    done(i, i + 1, out[-1])
            return out
        from concurrent.futures import wait, FIRST_COMPLETED
        first = self._ex is None
        saved = {v: os.environ.get(v) for v in _THREAD_VARS}
        if first:                            # the spawned workers inherit single-threaded BLAS
            for v in _THREAD_VARS:
                os.environ[v] = '1'
        try:
            ex = self._executor()
            futs = {ex.submit(_FUNCS[name], *a): i for i, a in enumerate(arglist)}
        finally:
            if first:
                for v, val in saved.items():
                    if val is None:
                        os.environ.pop(v, None)
                    else:
                        os.environ[v] = val
        out = [None] * n
        pending = set(futs)
        k = 0
        try:
            while pending:
                fin, pending = wait(pending, timeout=0.2, return_when=FIRST_COMPLETED)
                self.chk()
                for f in fin:
                    i = futs[f]
                    out[i] = f.result()
                    k += 1
                    if done is not None:
                        done(i, k, out[i])
        except BaseException:
            self._event.set()
            for f in pending:
                f.cancel()
            raise
        return out

    def close(self):
        if self._ex is not None:
            # after a Cancel or an error the event is set: every task in flight raises at its next
            # evaluation, so waiting for them is short (terminating the workers instead trips a
            # Python 3.9 race in the executor's manager thread: InvalidStateError on a cancelled future)
            self._ex.shutdown(wait=True, cancel_futures=True)
            self._ex = None
