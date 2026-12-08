"""
validate_ws6_sampling.py -- spec 34 sections 5.1-5.3: the covariance likelihood seam
(covariance_core.FrozenGaussian), the covariance JointLogProb and parallel covariance
joint MCMC, and a resumed run keeping its frozen target.

    L   FrozenGaussian: whitening, -2 ln L, pickling, jitter warnings, jf._lik,
        least squares unchanged against tests/fixtures/ws6_serial_ref.json
    P   (Task 3) covariance JointLogProb in a spawn worker == the serial residual;
        serial == parallel in distribution; fallbacks; no serial downgrade
    R   (Task 4) resume keeps the frozen covariance

    QT_QPA_PLATFORM=offscreen python validate_ws6_sampling.py [--only L,P,R]
"""
import os
import sys
import json
import pickle

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np

from tests.harness import check, finish

REF = os.path.join(ROOT, 'tests', 'fixtures', 'ws6_serial_ref.json')


def sections():
    for a in sys.argv[1:]:
        if a.startswith('--only'):
            v = a.split('=', 1)[1] if '=' in a else sys.argv[sys.argv.index(a) + 1]
            return set(v.split(','))
    return {'L', 'P', 'R'}


# ------------------------------------------------------------------ L: seam --
def seam_blocks(n=(12, 9), near_singular=False):
    """Two blocks; block 0 carries a multiplicative and an additive term, block 1 a
    dense term. ``near_singular``: a huge multiplicative term over tiny sigma (as
    validate_covariance.section_c6), which needs jitter."""
    import covariance_core as cc
    rng = np.random.RandomState(3)
    out = []
    for k, nk in enumerate(n):
        x = np.linspace(0.1, 1.0, nk)
        y = 2.0 + rng.rand(nk)
        f = y * (1 + 0.01 * rng.randn(nk))
        sig = (1e-9 if near_singular else 0.05) * np.ones(nk)
        if near_singular:
            terms = [cc.CovTerm('big', 'multiplicative', np.array([[1e2]]), np.ones((nk, 1)))]
        elif k == 0:
            w = np.zeros((nk, 2)); w[:nk // 2, 0] = 1; w[nk // 2:, 1] = 1
            terms = [cc.CovTerm('m', 'multiplicative', np.diag([1e-4, 4e-4]), w),
                     cc.CovTerm('a', 'additive', np.array([[1e-3]]), np.ones((nk, 1)))]
        else:
            d = np.abs(x[:, None] - x[None, :])
            terms = [cc.CovTerm('dn', 'dense', 1e-3 * np.exp(-d / 0.3))]
        dc = cc.DatasetCovariance(x, sig, terms)
        out.append((cc.Block(dc, y, sig, f, name='B%d' % k), y, f))
    return out


def section_L():
    import covariance_core as cc
    for scale in ('Linear', 'Log'):
        trip = seam_blocks()
        blocks = [b for b, _, _ in trip]
        d = np.concatenate([y for _, y, _ in trip])
        f = np.concatenate([ff for _, _, ff in trip])
        r = d - f if scale == 'Linear' else np.log(d) - np.log(f)
        C, _ = cc.assemble(blocks, scale)
        L, _ = cc.factorize(C)
        try:
            lik = cc.FrozenGaussian(blocks, scale)
        except AttributeError as e:
            check('L0 FrozenGaussian exists (%s)' % scale, False, str(e))
            return
        check('L1 whitened == whiten(L, r) bitwise (%s)' % scale,
              np.array_equal(lik.whitened(r, f), cc.whiten(L, r)))
        check('L2 neg2loglike == sum of squares (%s)' % scale,
              lik.neg2loglike(r, f) == float(np.sum(lik.whitened(r, f) ** 2)))
        check('L2b kind is frozen', lik.kind == 'frozen')
        lik2 = pickle.loads(pickle.dumps(lik))
        check('L3 pickled state has no L (%s)' % scale, 'L' not in lik.__getstate__())
        check('L3b refactorised L identical (%s)' % scale, np.array_equal(lik2.L, lik.L),
              'max |dL| %.3g' % float(np.max(np.abs(lik2.L - lik.L))))
    blocks = [b for b, _, _ in seam_blocks(near_singular=True)]
    lik = cc.FrozenGaussian(blocks, 'Linear')
    lik2 = pickle.loads(pickle.dumps(lik))
    check('L4 jitter warnings survive pickling',
          lik.warnings and lik2.warnings == lik.warnings and lik2.jitter == lik.jitter > 0,
          '%r / jitter %g' % (lik.warnings, lik.jitter))
    check('L4b factor_warnings are the factorize ones', lik.factor_warnings
          and all('positive definite' in w for w in lik.factor_warnings), repr(lik.factor_warnings))

    sys.path.insert(0, os.path.join(ROOT, 'tests', 'fixtures'))
    import make_ws6_serial_ref as MR
    from validate_joint_stats import make_jf, X
    jf = make_jf(2, cov=MR.both_cov)
    jf.perform_fit(X[0], X[-1], fit_scale='Linear', fit_method='least_squares')
    check('L5 jf._L is jf._lik.L', getattr(jf, '_lik', None) is not None and jf._L is jf._lik.L)
    with open(REF, encoding='utf-8') as fh:
        ref = json.load(fh)
    bad = []
    for (mode, scale) in MR.CONFIGS:
        got = MR.run_config(mode, scale)
        want = ref['%s/%s' % (mode, scale)]
        if got != want:
            bad.append('%s/%s' % (mode, scale))
    check('L6 least squares unchanged (4 configurations, exact)', not bad, 'differ: %s' % bad)


def main():
    sec = sections()
    if 'L' in sec:
        section_L()
    if 'P' in sec:
        section_P()
    if 'R' in sec:
        section_R()
    return finish()


# ------------------------------------------------- P: covariance fixtures --
XP = np.linspace(0.1, 2.0, 60)
PDB_XMIN, PDB_XMAX = 0.026, 0.550


def cov_terms(x, sf_split):
    """A shared two-segment 'scale_factor' multiplicative term and a per-dataset
    'footprint' multiplicative term (largest at low x)."""
    import covariance_core as cc
    w = np.stack([(x <= sf_split).astype(float), (x > sf_split).astype(float)], axis=1)
    sf = cc.CovTerm('scale_factor', 'multiplicative', np.diag([1e-4, 2.5e-5]), weights=w,
                    labels=['sf_lo', 'sf_hi'], scope='shared')
    fp = cc.CovTerm('footprint', 'multiplicative', np.array([[4e-4]]),
                    weights=np.exp(-np.asarray(x) / (0.3 * np.max(x)))[:, None], scope='dataset')
    return [sf, fp]


def make_pw_jf(model_cls=None, scale='Linear', cov=True, seed=11):
    """Two pointwise datasets (validate_seed_mask._Pointwise), theta/phi shared, s per
    dataset; a window mask on dataset 1, a prior on d0_s, and in Log one y <= 0 point
    inside dataset 0's window (Review Focus 1)."""
    import covariance_core as cc
    from validate_seed_mask import _Pointwise
    from Joint_Fit_Routines import JointFit
    model_cls = model_cls or _Pointwise
    rng = np.random.RandomState(seed)
    jf = JointFit()
    for i, s in enumerate((1.0, 1.3)):
        f = model_cls()
        f.params['theta'].set(value=40.0, min=0.0, max=90.0)
        f.params['phi'].set(value=60.0, min=0.0, max=90.0)
        f.params['s'].set(value=s, min=0.1, max=10.0)
        th, ph = np.radians(40.0), np.radians(60.0)
        y = s * (1 + 0.7 * np.cos(th) * XP + 0.4 * np.sin(ph) * XP ** 2) + 0.01 * rng.randn(len(XP))
        e = 0.01 * np.ones_like(XP)
        if scale == 'Log' and i == 0:
            y[30] = -1e-3                         # dropped by _cov_mask before the log
        mask = None
        if i == 1:
            mask = np.ones(len(XP), bool)
            mask[40:46] = False
        c = cc.DatasetCovariance(XP, e, cov_terms(XP, 1.0)) if cov else None
        jf.add_dataset('D%d' % i, func=f, x=XP, y=y, yerr=e, cov=c, mask=mask)
    jf.build_master_params(groups=[jf.share_all('theta'), jf.share_all('phi')])
    for k in jf.master_params:
        jf.master_params[k].vary = True
    jf.set_priors({'d0_s': (1.0, 0.05)})
    return jf


def make_pdb_jf(scale='Linear'):
    """Two XLayersPDB datasets (validate_seed_mask.build_model) on the i2_tim3 data,
    shared protins, per-dataset cov; theta/phi held fixed so this logprob check does not
    run a 400-cell serial orientation scan (orientation is Task 6's); window mask on
    dataset 1, prior on protins, in Log one y <= 0 point in dataset 0's window."""
    import covariance_core as cc
    from validate_seed_mask import build_model, load_data, block_mask, window
    from Joint_Fit_Routines import JointFit
    x, y, e = load_data()
    imin, imax = window(x)
    jf = JointFit()
    for i, s in enumerate((1.0, 1.3)):
        func = build_model(x)
        for k in func.params:
            func.params[k].vary = k in ('protins', 'cov')
        yy, ee = s * y.copy(), s * e.copy()
        if scale == 'Log' and i == 0:
            yy[imin + 20] = -1e-12
        mask = block_mask(len(x), imin, start=30) if i == 1 else None
        c = cc.DatasetCovariance(x, ee, cov_terms(x, 0.2))
        jf.add_dataset('P%d' % i, func=func, x=x, y=yy, yerr=ee, cov=c, mask=mask)
    jf.build_master_params(groups=[jf.share_all('protins')])
    jf.set_priors({'protins': (6.1, 0.5)})
    return jf


def freeze(jf, mode, scale, xr, maxiter=None):
    """least_squares (model-mode needs a prior covariance fit), then a 1-step serial
    emcee that freezes C as perform_fit does for a sampling run."""
    jf.covariance_mode = mode
    kw = {} if maxiter is None else {'maxiter': maxiter}
    jf.perform_fit(xr[0], xr[1], fit_scale=scale, fit_method='least_squares', **kw)
    nv = sum(1 for k in jf.master_params if jf.master_params[k].vary)
    jf.perform_fit(xr[0], xr[1], fit_scale=scale, fit_method='emcee',
                   emcee_walkers=max(10, 2 * nv + 2), emcee_steps=1, emcee_cores=1)


def parallel_vs_serial(jf, scale, n=20, seed=5):
    """Max relative |worker logprob - (-0.5 sum residual^2)| at n random points within
    +-5% of the emcee start; the worker is a spawn pool built from what
    _attach_joint_parallel attaches."""
    import types
    import multiprocessing as mp
    stub = types.SimpleNamespace()
    ok = jf._attach_joint_parallel(stub, scale, True, 4)
    if not ok or getattr(stub, '_ext_objective', None) is None:
        return np.inf, 'not attached'
    names = [k for k in jf.emcee_params if jf.emcee_params[k].vary]
    base = np.array([jf.emcee_params[k].value for k in names])
    rng = np.random.RandomState(seed)
    thetas = [base * (1 + 0.05 * (2 * rng.rand(len(base)) - 1)) for _ in range(n)]
    serial = []
    for t in thetas:
        p = jf.emcee_params.copy()
        for k, v in zip(names, t):
            p[k].value = v
        p.update_constraints()
        with jf.quiet():
            r = np.asarray(jf.residual(p, scale), float)
        serial.append(-0.5 * float(np.sum(r * r)))
    init, iargs = stub._ext_obj_init
    # close + join, not terminate: terminating while a slow worker is still starting
    # makes its spawn handshake fail (WinError 6) with a traceback in the log
    pool = mp.get_context('spawn').Pool(2, initializer=init, initargs=iargs)
    try:
        par = [float(v) for v in pool.map(stub._ext_objective, thetas)]
    finally:
        pool.close()
        pool.join()
    d = max(abs(a - b) / abs(b) for a, b in zip(par, serial))
    return d, 'max rel %.2e (serial %s)' % (d, ['%.6g' % v for v in serial[:2]])


from validate_seed_mask import _Pointwise as _PW     # noqa: E402 (pure-numpy module)


class _PointwiseLocked(_PW):
    """A _Pointwise carrying a threading.Lock: it cannot be pickled into a worker."""

    def __init__(self):
        import threading
        _PW.__init__(self)
        self._lock = threading.Lock()


def _locked_model():
    return _PointwiseLocked


class _PointwiseChildDies(_PW):
    """Pickles in the main process, but unpickling it in a spawn worker kills the worker
    at bootstrap (as a class defined in a notebook's __main__ would fail there): the pool
    respawns workers forever unless the run checks that its workers came up."""

    def __getstate__(self):
        return dict(self.__dict__, _pickled_in=os.getpid())

    def __setstate__(self, state):
        if state.get('_pickled_in', os.getpid()) != os.getpid():
            os._exit(3)                      # in a worker: die silently (no traceback)
        self.__dict__.update(state)


def run_capture_stderr(fn):
    import io
    import contextlib
    buf = io.StringIO()
    with contextlib.redirect_stderr(buf):
        fn()
    return buf.getvalue()


def section_P():
    from validate_seed_mask import _PointwiseMasked
    pw_x = (XP[0], XP[-1])
    for mode in ('model', 'data'):
        for scale in ('Linear', 'Log'):
            jf = make_pw_jf(scale=scale)
            freeze(jf, mode, scale, pw_x)
            d, det = parallel_vs_serial(jf, scale)
            check('P1 pointwise %s/%s: worker logprob == -0.5*sum(residual**2)' % (mode, scale),
                  d <= 1e-12, det)
    for scale in ('Linear', 'Log'):
        jf = make_pw_jf(model_cls=_PointwiseMasked, scale=scale)
        freeze(jf, 'model', scale, pw_x)
        d, det = parallel_vs_serial(jf, scale)
        check('P1m __masked_x__ model, model/%s' % scale, d <= 1e-12, det)
    for mode in ('model', 'data'):
        for scale in ('Linear', 'Log'):
            jf = make_pdb_jf(scale=scale)
            freeze(jf, mode, scale, (PDB_XMIN, PDB_XMAX), maxiter=20)
            d, det = parallel_vs_serial(jf, scale, n=8)
            check('P1 XLayersPDB %s/%s: worker logprob == -0.5*sum(residual**2)' % (mode, scale),
                  d <= 1e-12, det)

    # P3: serial == parallel in distribution (generic path, covariance, model mode)
    means, mcse = {}, {}
    for cores in (1, 4):
        jf = make_pw_jf()
        jf.covariance_mode = 'model'
        jf.perform_fit(pw_x[0], pw_x[1], fit_scale='Linear', fit_method='least_squares')
        np.random.seed(1234)
        jf.perform_fit(pw_x[0], pw_x[1], fit_scale='Linear', fit_method='emcee',
                       emcee_walkers=32, emcee_steps=200, emcee_cores=cores)
        ch = jf.fitter.sampler.get_chain(discard=50)
        tau = jf.fitter.sampler.get_autocorr_time(discard=50, tol=0)
        flat = ch.reshape(-1, ch.shape[-1])
        means[cores] = flat.mean(axis=0)
        mcse[cores] = flat.std(axis=0) * np.sqrt(tau / (ch.shape[0] * ch.shape[1]))
        if cores == 4:
            check('P3a sampled with 4 workers', getattr(jf.fitter, '_ext_workers', 1) == 4)
            check('P6 no serial downgrade under the covariance',
                  not any('sampling runs serial' in w for w in jf.warnings),
                  repr([w for w in jf.warnings if 'serial' in w]))
    z = np.abs(means[1] - means[4]) / np.sqrt(mcse[1] ** 2 + mcse[4] ** 2)
    check('P3 serial == parallel in distribution (all |dmean| < 3 MC errors)',
          bool(np.all(z < 3)), 'z = %s' % np.round(z, 2))

    # P4: an unpicklable model falls back to serial with the warning
    jf = make_pw_jf(model_cls=_locked_model())
    jf.perform_fit(pw_x[0], pw_x[1], fit_scale='Linear', fit_method='least_squares')
    err = run_capture_stderr(lambda: jf.perform_fit(
        pw_x[0], pw_x[1], fit_scale='Linear', fit_method='emcee', emcee_walkers=10,
        emcee_steps=5, emcee_cores=4))
    ch = jf.fitter.sampler.get_chain()
    check('P4 unpicklable model falls back with the warning',
          ch.shape[0] == 5 and any(w.startswith('parallel MCMC setup failed') for w in jf.warnings)
          and 'Traceback' in err,
          'chain %s; warnings %r' % (ch.shape, [w for w in jf.warnings if 'parallel' in w]))

    # P5: a pool failure inside the minimizer falls back with the warning
    import lmfit.minimizer as MZ
    jf = make_pw_jf()
    jf.perform_fit(pw_x[0], pw_x[1], fit_scale='Linear', fit_method='least_squares')
    orig = MZ.multiprocessing.get_context

    def _boom(*a, **k):
        raise RuntimeError('injected pool failure (validate_ws6_sampling P5)')

    MZ.multiprocessing.get_context = _boom
    try:
        err = run_capture_stderr(lambda: jf.perform_fit(
            pw_x[0], pw_x[1], fit_scale='Linear', fit_method='emcee', emcee_walkers=10,
            emcee_steps=5, emcee_cores=4))
    finally:
        MZ.multiprocessing.get_context = orig
    ch = jf.fitter.sampler.get_chain()
    check('P5 minimizer pool failure falls back with the warning',
          ch.shape[0] == 5 and any(w.startswith('parallel MCMC setup failed') for w in jf.warnings)
          and 'injected pool failure' in err,
          'chain %s; warnings %r' % (ch.shape, [w for w in jf.warnings if 'parallel' in w]))

    with open(os.path.join(ROOT, 'xmodfit.py'), encoding='utf-8') as fh:
        src = fh.read()
    check('P7 xmodfit print removed', 'Covariance joint MCMC runs serially' not in src)

    # P8: MCMC after an error-rescaled least-squares fit samples unrescaled
    jf = make_pw_jf()
    jf.rescale_errors = 'per_dataset'
    jf.covariance_mode = 'model'
    jf.perform_fit(pw_x[0], pw_x[1], fit_scale='Linear', fit_method='least_squares')
    rescaled = jf.rescale_s is not None
    jf.perform_fit(pw_x[0], pw_x[1], fit_scale='Linear', fit_method='emcee',
                   emcee_walkers=10, emcee_steps=1, emcee_cores=1)
    d, det = parallel_vs_serial(jf, 'Linear', n=6)
    check('P8 MCMC after a rescaled LS fit samples unrescaled',
          rescaled and jf.rescale_s is None and d <= 1e-12, det)

    # P9 (final review M2): workers that never come up fall back to serial, no hang
    import time
    jf = make_pw_jf(model_cls=_PointwiseChildDies)
    jf.perform_fit(pw_x[0], pw_x[1], fit_scale='Linear', fit_method='least_squares')
    jf._pool_start_timeout = 30.0
    t0 = time.time()
    run_capture_stderr(lambda: jf.perform_fit(
        pw_x[0], pw_x[1], fit_scale='Linear', fit_method='emcee', emcee_walkers=10,
        emcee_steps=3, emcee_cores=2))
    ch = jf.fitter.sampler.get_chain()
    check('P9 workers that cannot start fall back to serial with the warning',
          ch.shape[0] == 3 and jf._mcmc_pool is None
          and any(w.startswith('parallel MCMC setup failed') for w in jf.warnings),
          'chain %s in %.0f s; warnings %r' % (ch.shape, time.time() - t0,
                                               [w for w in jf.warnings if 'parallel' in w]))


MIXES = 'the chain mixes two targets'


def _backend(name):
    import tempfile
    from emcee import backends
    d = tempfile.mkdtemp(prefix='ws6_resume_')
    return backends.HDFBackend(os.path.join(d, name))


def neg2_at(jf, theta, scale='Linear'):
    """-2 ln L (+ priors) of the target the last run sampled, at a fixed point."""
    names = [k for k in jf.emcee_params if jf.emcee_params[k].vary]
    p = jf.emcee_params.copy()
    for k, v in zip(names, theta):
        p[k].value = v
    p.update_constraints()
    with jf.quiet():
        r = np.asarray(jf.residual(p, scale), float)
    return float(np.sum(r * r))


def seg(jf, steps, backend, reuse, cores=1, xmin=None):
    xmin = XP[0] if xmin is None else xmin
    jf.perform_fit(xmin, XP[-1], fit_scale='Linear', fit_method='emcee', emcee_walkers=10,
                   emcee_steps=steps, emcee_cores=cores, backend=backend, reuse_sampler=reuse)


def mixes(jf):
    return any(MIXES in w for w in jf.warnings)


def section_R():
    for cores in (1, 4):
        jf = make_pw_jf()
        jf.covariance_mode = 'model'
        jf.perform_fit(XP[0], XP[-1], fit_scale='Linear', fit_method='least_squares')
        theta = np.array([jf.result.params[k].value for k in jf.result.params
                          if jf.result.params[k].vary])
        b = _backend('r1_%d.h5' % cores)
        seg(jf, 20, b, False, cores)
        n1 = neg2_at(jf, theta)
        check('R3 a fresh run gives no refreeze warning (cores %d)' % cores, not mixes(jf))
        seg(jf, 5, b, True, cores)
        n2 = neg2_at(jf, theta)
        check('R1 resumed segment samples the same target (cores %d)' % cores,
              n1 == n2 and not mixes(jf) and b.iteration == 25,
              'neg2 %.17g vs %.17g, chain %d steps' % (n1, n2, b.iteration))
        if cores == 1:
            seg(jf, 5, b, True, cores, xmin=XP[2])
            check('R2 changed window refreezes with the warning', mixes(jf),
                  repr([w for w in jf.warnings if 'target' in w or 'covariance' in w]))
    # R4: data mode, resumed in the same fit and in a fresh one from the .h5
    jf = make_pw_jf()
    jf.covariance_mode = 'data'
    b = _backend('r4.h5')
    seg(jf, 10, b, False)
    seg(jf, 5, b, True)
    same = not mixes(jf)
    jf2 = make_pw_jf()
    jf2.covariance_mode = 'data'
    seg(jf2, 5, b, True)
    check('R4 data-mode resume: no warning (same fit and a fresh one)', same and not mixes(jf2),
          '%s / %r' % (same, [w for w in jf2.warnings if MIXES in w]))
    # R5: a model-mode .h5 resumed by a fresh JointFit has no stored target: it warns
    jf = make_pw_jf()
    jf.covariance_mode = 'model'
    jf.perform_fit(XP[0], XP[-1], fit_scale='Linear', fit_method='least_squares')
    b = _backend('r5.h5')
    seg(jf, 10, b, False)
    jf3 = make_pw_jf()
    jf3.covariance_mode = 'model'
    jf3.perform_fit(XP[0], XP[-1], fit_scale='Linear', fit_method='least_squares')
    seg(jf3, 5, b, True)
    check('R5 model-mode .h5 resume in a fresh JointFit warns', mixes(jf3),
          repr([w for w in jf3.warnings]))
    # R6 (final review I1): the covariance changes, the data do not -> refreeze + warn
    import covariance_core as cc
    jf = make_pw_jf()
    jf.covariance_mode = 'data'
    b = _backend('r6.h5')
    seg(jf, 10, b, False)
    old_L = np.array(jf._lik.L)
    for o in jf.objectives:
        for t in o['cov'].terms:
            if t.name == 'footprint':
                t.cov = np.asarray(t.cov, float) * 100.0
    seg(jf, 5, b, True)
    fresh = cc.FrozenGaussian(jf._last_blocks, 'Linear').L
    check('R6 changed covariance, same data: refrozen with the warning',
          mixes(jf) and not np.array_equal(jf._lik.L, old_L) and np.array_equal(jf._lik.L, fresh),
          'mixes %s, L changed %s' % (mixes(jf), not np.array_equal(jf._lik.L, old_L)))
    jf.clear()
    check('R6b clear() drops the stored target and the MCMC state',
          jf._mcmc_lik is None and jf.mcmc_summary is None and jf.last_loo is None
          and getattr(jf, '_frozen_c_draws', None) is None)


if __name__ == '__main__':
    sys.exit(main())
