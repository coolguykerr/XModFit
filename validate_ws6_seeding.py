"""
validate_ws6_seeding.py -- spec 34 sections 5.4-5.6: one spawn pool per joint MCMC run
(seed scans, per-walker refits and sampling), orientation seeding under the covariance,
basin detection on a shared axis and the seeding knobs.

    O   (Task 5) one pool per run; closed on success, abort and an exception; the
        joint scan costs and the per-walker refit p0 from the pool == serial
    C   (Task 6) the same under the covariance; layouts; progress, abort, resume; note
    B   (Task 7) shared-axis basins, knobs, basin count

    QT_QPA_PLATFORM=offscreen python validate_ws6_seeding.py [--only O,C,B]
"""
import os
import sys
import types

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np

from tests.harness import check, finish
from validate_seed_mask import _Pointwise


class _Stop(BaseException):
    """Raised by an interceptor; a BaseException so `except Exception` cannot hide it."""


class _ProtPW(_Pointwise):
    """A cheap pointwise stand-in that plays a protein model (orientation handling is
    gated on lmfit.minimizer.PDB_FUNCNAMES)."""


_ProtPW.__name__ = 'XLayersPDB'

XP = np.linspace(0.1, 2.0, 60)


def sections():
    for a in sys.argv[1:]:
        if a.startswith('--only'):
            v = a.split('=', 1)[1] if '=' in a else sys.argv[sys.argv.index(a) + 1]
            return set(v.split(','))
    return {'O', 'C', 'B'}


def make_prot_jf(layout, cov=False, seed=3):
    """Two _ProtPW datasets; layout 'both-shared' (theta and phi shared),
    'per-dataset' (nothing shared) or 'mixed' (theta shared, phi per dataset)."""
    from Joint_Fit_Routines import JointFit
    import covariance_core as cc
    rng = np.random.RandomState(seed)
    jf = JointFit()
    for i, s in enumerate((1.0, 1.3)):
        f = _ProtPW()
        f.params['s'].set(value=s, min=0.1, max=10.0)
        th, ph = np.radians(40.0), np.radians(60.0)
        y = s * (1 + 0.7 * np.cos(th) * XP + 0.4 * np.sin(ph) * XP ** 2) + 0.01 * rng.randn(len(XP))
        e = 0.01 * np.ones_like(XP)
        c = None
        if cov:
            from validate_ws6_sampling import cov_terms
            c = cc.DatasetCovariance(XP, e, cov_terms(XP, 1.0))
        jf.add_dataset('D%d' % i, func=f, x=XP, y=y, yerr=e, cov=c)
    groups = {'both-shared': [jf.share_all('theta'), jf.share_all('phi')],
              'per-dataset': [], 'mixed': [jf.share_all('theta')]}[layout]
    jf.build_master_params(groups=groups or None)
    for k in jf.master_params:
        jf.master_params[k].vary = True
    return jf


class PoolCounter:
    """Counts multiprocessing.pool.Pool constructions in the main process."""

    def __enter__(self):
        import multiprocessing.pool as mpp
        self.mpp, self.orig, self.pools = mpp, mpp.Pool.__init__, []
        counter = self

        def init(pool_self, *a, **k):
            counter.pools.append(pool_self)
            return counter.orig(pool_self, *a, **k)

        mpp.Pool.__init__ = init
        return self

    def __exit__(self, *exc):
        self.mpp.Pool.__init__ = self.orig
        return False


def run_emcee(jf, cores, steps=3, walkers=32, **kw):
    jf.perform_fit(XP[0], XP[-1], fit_scale='Linear', fit_method='emcee', emcee_walkers=walkers,
                   emcee_steps=steps, emcee_cores=cores, **kw)


def pool_closed(pool):
    return getattr(pool, '_state', None) in ('CLOSE', 'TERMINATE')


# ------------------------------------------------------------------- O --
def section_O():
    for layout in ('both-shared', 'per-dataset', 'mixed'):
        jf = make_prot_jf(layout)
        jf.perform_fit(XP[0], XP[-1], fit_scale='Linear', fit_method='leastsq')
        with PoolCounter() as pc:
            run_emcee(jf, 4)
        check('O1 one pool per run (%s)' % layout, len(pc.pools) == 1,
              '%d pools; orient %s' % (len(pc.pools), getattr(jf.fitter, '_orient_seed', None)))
        if layout == 'both-shared':
            check('O2a pool closed after success', getattr(jf, '_mcmc_pool', 1) is None
                  and pc.pools and all(pool_closed(p) for p in pc.pools))

    # O2b: abort after 3 steps; O2c: an exception raised during sampling
    for how in ('abort', 'exception'):
        jf = make_prot_jf('both-shared')
        jf.perform_fit(XP[0], XP[-1], fit_scale='Linear', fit_method='leastsq')
        n = [0]

        def cb(params, it, resid, *a, _how=how):
            n[0] += 1
            if n[0] >= 3:
                if _how == 'abort':
                    return True
                raise RuntimeError('injected sampling failure (validate_ws6_seeding O2)')
            return None

        jf.callback = cb
        raised = False
        with PoolCounter() as pc:
            try:
                run_emcee(jf, 4, steps=20)
            except RuntimeError:
                raised = True
        ok = (getattr(jf, '_mcmc_pool', 1) is None and len(pc.pools) == 1
              and pool_closed(pc.pools[0]))
        if how == 'abort':
            ok = ok and getattr(jf.result, 'aborted', False)
        else:
            ok = ok and raised
        check('O2%s pool closed after %s' % ('b' if how == 'abort' else 'c', how), ok,
              'pools %d, state %s' % (len(pc.pools),
                                      [getattr(p, '_state', None) for p in pc.pools]))

    o3_pdb()


def o3_pdb():
    """O3/O3b on the XLayersPDB pair of validate_seed_mask.make_joint (no covariance):
    the in-emcee joint scan costs and the walker p0 after the per-walker refits, from the
    pool (4 cores) against serial (1 core), on a 16-cell subset of the grid."""
    sc = scan_and_p0('O', cov=False)
    if sc is None:
        return
    (cs, ps), (cp, pp) = sc
    check('O3 joint scan costs: pool == serial', relmax_dict(cs, cp) <= 1e-10,
          'max rel %.3g over %d cells' % (relmax_dict(cs, cp), len(cs)))
    d = relmax_arr(ps, pp)
    check('O3b per-walker refit p0: pool == serial', d <= 1e-10, 'max rel %.3g' % d)


def relmax_dict(a, b):
    if set(a) != set(b) or not a:
        return np.inf
    return max(abs(a[k] - b[k]) / max(1e-300, abs(a[k])) for k in a)


def relmax_arr(a, b):
    if a is None or b is None or np.shape(a) != np.shape(b):
        return np.inf
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(a), 1e-300)))


def build_pdb_joint(cov=False, prior=False):
    import validate_seed_mask as V
    import covariance_core as cc
    x, y, e = V.load_data()
    jf = V.make_joint(x, y, e, (None, None))
    if cov:
        from validate_ws6_sampling import cov_terms
        for o, s in zip(jf.objectives, (1.0, 1.3)):
            o['cov'] = cc.DatasetCovariance(x, s * e, cov_terms(x, 0.2))
    if prior:
        jf.set_priors({'protins': (6.1, 0.5)})
    return jf


def scan_and_p0(tag, cov=False, mode='model'):
    """((serial costs, serial p0), (pool costs, pool p0)) or None (a check failed)."""
    import validate_seed_mask as V
    import lmfit.minimizer as MZ
    import lmfit.customsampler as CS
    import pdb_joint_seed_worker as PJS
    V.SUB = V.subset_cells()
    V.SUBKEY = {(c[0], c[1]) for c in V.SUB}
    V.SUBVAL = {V._vkey(c[2], c[3]): (c[0], c[1]) for c in V.SUB}
    ncells = len(MZ.build_orientation_grid(thetares=10)[3])
    out = []
    for cores in (1, 4):
        jf = build_pdb_joint(cov=cov, prior=cov)
        if cov:
            jf.covariance_mode = mode
            jf.perform_fit(V.XMIN, V.XMAX, fit_scale='Linear', fit_method='least_squares',
                           maxiter=20)
        costs, rec = {}, {}
        orig_ls, orig_mcc, orig_run = MZ.least_squares, PJS.map_cell_costs, CS.CustomSampler.custom_run_mcmc
        calls = [0]

        def ls(fun, x0, *a, **k):
            calls[0] += 1
            if calls[0] > ncells:
                return orig_ls(fun, x0, *a, **k)        # the per-walker refits
            res = k.get('args', a[0] if a else None)[0]
            key = V.SUBVAL.get(V._vkey(res.params['theta'].value, res.params['phi'].value))
            if key is None:
                return types.SimpleNamespace(cost=0.0)
            r = orig_ls(fun, x0, *a, **k)
            costs[key] = float(r.cost)
            return r

        def mcc(cells, *a, **k):
            rec['pooled_scan'] = k.get('pool') is not None
            sub = [c for c in cells if (c[0], c[1]) in V.SUBKEY]
            got = {(ti, pi): c for (ti, pi, c) in orig_mcc(sub, *a, **k)}
            costs.update({kk: float(v) for kk, v in got.items()})
            return [(c[0], c[1], got.get((c[0], c[1]), 0.0)) for c in cells]

        def run(sampler, p0, *a, **k):
            rec['p0'] = np.array(p0, float)
            raise _Stop()

        MZ.least_squares, PJS.map_cell_costs, CS.CustomSampler.custom_run_mcmc = ls, mcc, run
        try:
            np.random.seed(1234)
            jf.perform_fit(V.XMIN, V.XMAX, fit_scale='Linear', fit_method='emcee',
                           emcee_walkers=10, emcee_steps=1, emcee_cores=cores)
        except _Stop:
            pass
        finally:
            MZ.least_squares, PJS.map_cell_costs, CS.CustomSampler.custom_run_mcmc = \
                orig_ls, orig_mcc, orig_run
        if cores == 4:
            check('%s3c the 4-core scan and refits ran in the run pool' % tag,
                  getattr(jf.fitter, '_ext_pool', None) is not None and jf._mcmc_pool is None
                  and rec.get('pooled_scan') is True and calls[0] == 0,
                  'pooled scan %s, serial least_squares calls %d'
                  % (rec.get('pooled_scan'), calls[0]))
        out.append((costs, rec.get('p0')))
    return out


def main():
    sec = sections()
    if 'O' in sec:
        section_O()
    if 'C' in sec:
        section_C()
    if 'B' in sec:
        section_B()
    return finish()


SEED_NOTE = 'orientation seed maps use per-dataset errors; sampling uses the covariance'


def angle_ranges(jf):
    names = list(jf.result.var_names)
    ch = jf.fitter.sampler.get_chain()
    th = ch[:, :, [i for i, k in enumerate(names) if k.endswith('theta')]]
    ph = ch[:, :, [i for i, k in enumerate(names) if k.endswith('phi')]]
    return th, ph


def section_C():
    # C1/C1b: XLayersPDB pair under a model-frozen covariance with a prior on protins
    sc = scan_and_p0('C', cov=True, mode='model')
    if sc is not None:
        (cs, ps), (cp, pp) = sc
        check('C1 joint scan costs under the covariance: pool == serial in-emcee scan',
              relmax_dict(cs, cp) <= 1e-10,
              'max rel %.3g over %d cells' % (relmax_dict(cs, cp), len(cs)))
        d = relmax_arr(ps, pp)
        check('C1b per-walker refits under the covariance: pool == serial', d <= 1e-10,
              'max rel %.3g' % d)

    # C2: every layout under the covariance, 4 cores: one pool, angles in range
    for layout in ('both-shared', 'per-dataset', 'mixed'):
        jf = make_prot_jf(layout, cov=True)
        jf.covariance_mode = 'model'
        jf.perform_fit(XP[0], XP[-1], fit_scale='Linear', fit_method='least_squares')
        with PoolCounter() as pc:
            run_emcee(jf, 4, steps=20)
        th, ph = angle_ranges(jf)
        ok = (len(pc.pools) == 1 and th.size and ph.size and th.min() >= 0 and th.max() <= 180
              and ph.min() >= 0 and ph.max() < 360
              and getattr(jf.fitter, '_ext_workers', 1) == 4
              and bool(getattr(jf.fitter, '_orient_seed', False)))
        check('C2 %s: one pool; theta in [0,180], phi in [0,360) over the whole chain' % layout,
              ok, '%d pools; theta [%.4g, %.4g], phi [%.4g, %.4g]'
              % (len(pc.pools), th.min(), th.max(), ph.min(), ph.max()))
        if layout == 'both-shared':
            check('C2b both-shared scan ran in the pool', getattr(jf.fitter, '_seed_workers', 1) == 4)
        else:
            check('C5 per-dataset seeding note under the covariance (%s)' % layout,
                  SEED_NOTE in jf._cov_info_notes and any(SEED_NOTE in w for w in jf.warnings))

    # C3: progress and abort under the covariance (both-shared, 4 cores)
    jf = make_prot_jf('both-shared', cov=True)
    jf.covariance_mode = 'model'
    jf.perform_fit(XP[0], XP[-1], fit_scale='Linear', fit_method='least_squares')
    emitted = [0]
    jf.functionCalled.connect(lambda *a: emitted.__setitem__(0, emitted[0] + 1))
    run_emcee(jf, 4, steps=10)
    check('C3 progress emitted >= steps times', emitted[0] >= 10, '%d emits' % emitted[0])
    n = [0]

    def cb(params, it, resid, *a):
        n[0] += 1
        return True if n[0] >= 3 else None

    jf.callback = cb
    with PoolCounter() as pc:
        run_emcee(jf, 4, steps=20)
    check('C3b abort after 3 steps returns and closes the pool',
          getattr(jf.result, 'aborted', False) and jf._mcmc_pool is None and len(pc.pools) == 1
          and pool_closed(pc.pools[0]))
    del jf.callback

    # C4: resume (reuse_sampler) under the covariance adds 5 steps
    import tempfile
    from lmfit.customhdf import CustomHDFBackend
    jf = make_prot_jf('both-shared', cov=True)
    jf.covariance_mode = 'model'
    jf.perform_fit(XP[0], XP[-1], fit_scale='Linear', fit_method='least_squares')
    path = os.path.join(tempfile.mkdtemp(prefix='ws6_c4_'), 'c4.h5')
    run_emcee(jf, 4, steps=10, backend=CustomHDFBackend(path))
    be = CustomHDFBackend(path)
    run_emcee(jf, 4, steps=5, backend=be, reuse_sampler=True)
    th, ph = angle_ranges(jf)
    check('C4 resume (reuse_sampler) adds 5 steps to the chain',
          CustomHDFBackend(path).iteration == 15 and th.max() <= 180 and ph.max() < 360,
          'iteration %d' % CustomHDFBackend(path).iteration)


def two_well(theta, phi, wells=((40.0, 90.0), (130.0, 270.0))):
    """Synthetic orientation cost with two equal-depth wells."""
    out = []
    for (t0, p0) in wells:
        dp = ((phi - p0 + 180.0) % 360.0) - 180.0
        out.append(10.0 * ((theta - t0) / 20.0) ** 2 + 10.0 * (dp / 40.0) ** 2)
    return 50.0 + min(out)


def b1_shared_axis(k=3, nwalkers=20):
    """_seed_shared_axis on a synthetic shared-theta map (minima at theta 40 and 130)."""
    from lmfit import minimizer as MZ
    jf = make_prot_jf('mixed')
    tm, phires, pm, cells = MZ.build_orientation_grid(thetares=10)
    Mi = {i: np.array([two_well(c[2], c[3]) for c in cells]) for i in (0, 1)}
    ds = [{'theta': 'theta', 'phi': 'd0_phi'}, {'theta': 'theta', 'phi': 'd1_phi'}]
    col = {'theta': 0, 'd0_phi': 1, 'd1_phi': 2}
    p0 = np.zeros((nwalkers, 3))
    out = jf._seed_shared_axis(p0, [0, 1], ds, col, Mi, {0: 60, 1: 60}, {0: 3, 1: 3}, tm, phires,
                               pm, cells, nwalkers, np.random.RandomState(0), 1.0,
                               shared='theta', shared_col=0, done_other=set(),
                               seed_uniform_frac=0.1, walkers_per_basin=k)
    return out, p0


def capture_p0(jf, run):
    """p0 handed to the sampler (custom_run_mcmc intercepted), then stop."""
    import lmfit.customsampler as CS
    orig = CS.CustomSampler.custom_run_mcmc
    rec = {}

    def stop(sampler, p0, *a, **k):
        rec['p0'] = np.array(p0, float)
        raise _Stop()

    CS.CustomSampler.custom_run_mcmc = stop
    try:
        run()
    except _Stop:
        pass
    finally:
        CS.CustomSampler.custom_run_mcmc = orig
    return rec.get('p0')


def synthetic_maps():
    """Patch both scan workers to return the two-well map (no model evaluation)."""
    import pdb_seed_worker as PSW
    import pdb_joint_seed_worker as PJS
    o1, o2 = PSW.map_cell_costs, PJS.map_cell_costs
    PSW.map_cell_costs = lambda cells, *a, **k: [(c[0], c[1], two_well(c[2], c[3])) for c in cells]
    PJS.map_cell_costs = lambda cells, *a, **k: [(c[0], c[1], two_well(c[2], c[3])) for c in cells]

    def restore():
        PSW.map_cell_costs, PJS.map_cell_costs = o1, o2
    return restore


def section_B():
    import lmfit.minimizer as MZ
    out, p0 = b1_shared_axis()
    n = out if isinstance(out, int) else None
    check('B1 two basins detected on the shared axis', n == 2, 'returned %r' % (out,))
    th = p0[:, 0]
    counts = [int(np.sum(np.abs(th - t0) <= 7.5)) for t0 in (40.0, 130.0)]
    check('B1b each basin has >= k walkers', all(c >= 3 for c in counts), 'counts %s' % counts)

    # B2: the knobs reach Minimizer.emcee on the both-shared joint path
    jf = make_prot_jf('both-shared')
    jf.perform_fit(XP[0], XP[-1], fit_scale='Linear', fit_method='leastsq')
    orig = MZ.Minimizer.emcee
    got = {}

    def em(self, *a, **k):
        got.update(k)
        raise _Stop()

    MZ.Minimizer.emcee = em
    try:
        try:
            run_emcee(jf, 1, walkers_per_basin=4, seed_uniform_frac=0.37)
        except _Stop:
            pass
    except TypeError as e:
        got['error'] = str(e)
    finally:
        MZ.Minimizer.emcee = orig
    check('B2 knobs reach Minimizer.emcee (both-shared joint)',
          (got.get('walkers_per_basin'), got.get('seed_uniform_frac')) == (4, 0.37), repr(got))

    # B2b: the knobs reach the precomputed seeders (per-dataset pairs and a shared axis)
    seen = []
    o_seed, o_axis = MZ.seed_thetaphi_from_costmap, type(jf)._seed_shared_axis

    def seed(*a, **k):
        seen.append(('pair', k.get('walkers_per_basin'), k.get('uniform_frac')))
        return o_seed(*a, **k)

    def axis(self, *a, **k):
        seen.append(('axis', k.get('walkers_per_basin'), k.get('seed_uniform_frac')))
        return o_axis(self, *a, **k)

    restore = synthetic_maps()
    MZ.seed_thetaphi_from_costmap, type(jf)._seed_shared_axis = seed, axis
    try:
        for layout in ('per-dataset', 'mixed'):
            j = make_prot_jf(layout)
            j.perform_fit(XP[0], XP[-1], fit_scale='Linear', fit_method='leastsq')
            try:
                capture_p0(j, lambda: run_emcee(j, 1, walkers_per_basin=4,
                                                seed_uniform_frac=0.37))
            except TypeError as e:
                seen.append(('error', str(e), None))
    finally:
        MZ.seed_thetaphi_from_costmap, type(jf)._seed_shared_axis = o_seed, o_axis
        restore()
    kinds = {s[0] for s in seen}
    check('B2b knobs reach the precomputed seeders',
          {'pair', 'axis'} <= kinds and all(s[1:] == (4, 0.37) for s in seen), repr(seen))

    # B2c: the seeds change with the knobs (per-dataset layout, same random seed)
    restore = synthetic_maps()
    try:
        ps = []
        for (k, u) in ((1, 0.0), (4, 0.5)):
            j = make_prot_jf('per-dataset')
            j.perform_fit(XP[0], XP[-1], fit_scale='Linear', fit_method='leastsq')
            np.random.seed(99)
            try:
                ps.append(capture_p0(j, lambda: run_emcee(j, 1, walkers_per_basin=k,
                                                          seed_uniform_frac=u)))
            except TypeError:
                ps.append(None)
    finally:
        restore()
    check('B2c seeds change with the knobs',
          all(p is not None for p in ps) and not np.allclose(ps[0], ps[1]))

    # B3: the basin count is recorded, precomputed (mixed) and in-emcee (both-shared)
    restore = synthetic_maps()
    try:
        j = make_prot_jf('mixed')
        j.perform_fit(XP[0], XP[-1], fit_scale='Linear', fit_method='leastsq')
        capture_p0(j, lambda: run_emcee(j, 1))
        mixed_n = getattr(j, '_seed_basins', None)
        j = make_prot_jf('both-shared')
        j.perform_fit(XP[0], XP[-1], fit_scale='Linear', fit_method='leastsq')
        run_emcee(j, 4, steps=2)
        both_n = (getattr(j, '_seed_basins', None), getattr(j.fitter, '_seed_basins', None))
    finally:
        restore()
    check('B3 basin count recorded', mixed_n == 2 and both_n == (2, 2),
          'mixed %r, both-shared (jf, fitter) %r' % (mixed_n, both_n))


if __name__ == '__main__':
    sys.exit(main())
