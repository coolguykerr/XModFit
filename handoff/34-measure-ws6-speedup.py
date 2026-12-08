"""
34-measure-ws6-speedup.py -- spec 34 section 9: the speed-up of covariance joint MCMC
from WS6 (parallel sampling and seeding under the covariance, one pool per run).

A record, not a test. Two benchmarks, each run at emcee_cores 1 and 16, 32 walkers,
50 steps, covariance_mode 'model' (C frozen at a prior least-squares fit):

  bilayer  the bilayer bundle of handoff/34-measure-scale-choice.py (the "Extracted
           Data" folder outside the repo): every dataset of the 13-set fit that has a
           footprint covariance (12; El_Cat_Si_1_Air has none), each an XLayers
           DOPC-shaped model at El_Cat_Si_2_DOPC's joint-fit values and substrate (its
           own yscale, bkg), window q 0.04-0.55, attenuator + beam-footprint covariance;
           d_HGo, d_tail, d_HGi, d_wat, rho_tail and yscale free and shared (6 free:
           32 walkers need <= 16). No orientation, so no seeding.
  pdb      the XLayersPDB pair of validate_ws6_seeding.build_pdb_joint under its
           covariance (theta, phi, protins shared; per-dataset cov; prior on protins):
           the full both-shared joint orientation scan + per-walker refits, then sampling.

Wall time is split at the first sampler step: "setup + seeding" (pool spawn, seed scan,
refits) and "sampling". Per-worker memory is the peak RSS of each pool process (psutil).

    python handoff/34-measure-ws6-speedup.py [bilayer|pdb|all] > out.txt
"""
import importlib.util
import os
import sys
import threading
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'Functions'))

import numpy as np

WALKERS, STEPS = 32, 50
CORES = (1, 16)


def study():
    spec = importlib.util.spec_from_file_location(
        'scale_choice', os.path.join(ROOT, 'handoff', '34-measure-scale-choice.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def build_bilayer():
    import json
    from Joint_Fit_Routines import JointFit
    S = study()
    names = [k for k in json.load(open(S.RESULT))['datasets']
             if os.path.exists(S.covpath(k))]
    t0, fixed, _ = S.truth('El_Cat_Si_2_DOPC')
    free = ['d_HGo', 'd_tail', 'd_HGi', 'd_wat', 'rho_tail', 'yscale']
    jf = JointFit()
    allj = json.load(open(S.RESULT))['datasets']
    for name in names:
        d = allj[name]
        t = dict(t0, yscale=d['yscale'], bkg=d['bkg'][0])
        cv = S.load_cov(1.0, name)
        sel = S.window(cv)
        x = np.asarray(cv['x'], float)[sel]
        y = np.asarray(cv['R_corr'], float)[sel]
        sig = np.asarray(cv['sigma_meas'], float)[sel]
        dcov, _, _ = S.make_dcov(cv, sel)
        mdl = S.make_model(t, fixed, x)
        for k in mdl.params:
            mdl.params[k].vary = False
        for n in free:
            lo, hi = S.PARS[n][1], S.PARS[n][2]
            mdl.params[S.PARS[n][0][0]].set(value=t[n], vary=True, min=lo, max=hi)
        jf.add_dataset(name, func=mdl, x=x, y=y, yerr=sig, cov=dcov)
    jf.build_master_params(groups=[jf.share_all(S.PARS[n][0][0]) for n in free])
    jf.covariance_mode = 'model'
    t = time.time()
    jf.perform_fit(S.XMIN, S.XMAX, fit_scale='Linear', fit_method='leastsq', maxiter=400)
    print('bilayer: %d datasets, N = %d active rows, %d free; least squares %.1f s'
          % (len(names), sum(len(jf.active_index(i)) for i in range(len(names))),
             sum(1 for k in jf.master_params if jf.master_params[k].vary), time.time() - t),
          flush=True)
    return jf, (S.XMIN, S.XMAX)


def build_pdb():
    import validate_seed_mask as V
    from validate_ws6_seeding import build_pdb_joint
    jf = build_pdb_joint(cov=True, prior=True)
    jf.covariance_mode = 'model'
    t = time.time()
    jf.perform_fit(V.XMIN, V.XMAX, fit_scale='Linear', fit_method='least_squares', maxiter=30)
    print('pdb: 2 XLayersPDB datasets, N = %d, least squares %.1f s'
          % (sum(len(jf.active_index(i)) for i in range(2)), time.time() - t), flush=True)
    return jf, (V.XMIN, V.XMAX)


class MemWatch(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        import psutil
        self.me = psutil.Process()
        self.peak = {}
        self.main_peak = 0
        self.stop = False

    def run(self):
        while not self.stop:
            try:
                self.main_peak = max(self.main_peak, self.me.memory_info().rss)
                for c in self.me.children(recursive=True):
                    try:
                        self.peak[c.pid] = max(self.peak.get(c.pid, 0), c.memory_info().rss)
                    except Exception:
                        pass
            except Exception:
                pass
            time.sleep(0.25)


def timed_emcee(jf, xr, cores):
    import emcee
    import lmfit.customsampler as CS
    first = {}
    o_sample, o_custom = emcee.EnsembleSampler.sample, CS.CustomSampler.custom_sample

    def wrap(orig):
        def gen(self, *a, **k):
            first.setdefault('t', time.time())
            return orig(self, *a, **k)
        return gen

    emcee.EnsembleSampler.sample = wrap(o_sample)
    CS.CustomSampler.custom_sample = wrap(o_custom)
    mw = MemWatch()
    mw.start()
    t0 = time.time()
    try:
        jf.perform_fit(xr[0], xr[1], fit_scale='Linear', fit_method='emcee',
                       emcee_walkers=WALKERS, emcee_steps=STEPS, emcee_cores=cores)
    finally:
        t1 = time.time()
        mw.stop = True
        mw.join()
        emcee.EnsembleSampler.sample, CS.CustomSampler.custom_sample = o_sample, o_custom
    ts = first.get('t', t1)
    s = jf.mcmc_summary or {}
    workers = sorted(mw.peak.values())
    print('  cores %2d: wall %7.1f s = setup+seeding %6.1f s + sampling %6.1f s; workers %s; '
          'seeding %s; frozen_c %s; frozen_c_check %s'
          % (cores, t1 - t0, ts - t0, t1 - ts, s.get('workers'), s.get('seeding'),
             s.get('frozen_c'), s.get('frozen_c_check')), flush=True)
    if workers:
        print('           per-worker peak RSS %.0f-%.0f MB (%d processes); main %.0f MB'
              % (workers[0] / 2**20, workers[-1] / 2**20, len(workers), mw.main_peak / 2**20),
              flush=True)
    else:
        print('           main peak RSS %.0f MB' % (mw.main_peak / 2**20), flush=True)
    return t1 - t0, ts - t0, t1 - ts


def bench(build, label):
    jf, xr = build()
    rows = {}
    for c in CORES:
        rows[c] = timed_emcee(jf, xr, c)
    a, b = rows[CORES[0]], rows[CORES[-1]]
    print('%s speed-up at %d cores: wall x%.2f, sampling x%.2f, setup+seeding x%.2f'
          % (label, CORES[-1], a[0] / b[0], a[2] / b[2], a[1] / max(b[1], 1e-9)), flush=True)


if __name__ == '__main__':
    which = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if which in ('bilayer', 'all'):
        bench(build_bilayer, 'bilayer')
    if which in ('pdb', 'all'):
        bench(build_pdb, 'pdb')
