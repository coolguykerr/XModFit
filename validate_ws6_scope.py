"""
validate_ws6_scope.py -- spec 34 section 1 "Scope" / fix list A1.20: joint-fit
orientation handling (seeding, basin detection, angle wrapping) applies only to the
models in lmfit.minimizer.PDB_FUNCNAMES. A non-protein model whose parameter happens
to be called ``phi`` (an ASAXS-style volume fraction) is sampled by the generic
path, in parallel, with no orientation scan and no wrapping.

    S1  orientation_layout is None for a non-protein phi
    S2  set_emcee_minimizer sets no orientation seeding
    S3  no per-dataset orientation scan is started
    S4  mixed fit (XLayersPDB + non-protein): angles on the protein dataset only
    S5  an emcee run (4 cores, no covariance) samples negative phi: not wrapped
    S5b ... and samples in parallel
    S6  the same under a multiplicative covariance term (Task 3)

    QT_QPA_PLATFORM=offscreen python validate_ws6_scope.py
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

X = np.linspace(0.1, 3.0, 60)
XMIN, XMAX = 0.0, 10.0


class _Stop(BaseException):
    """Raised by an interceptor; a BaseException so `except Exception` cannot hide it."""


class HardSphereLike:
    """A non-protein model with a parameter named ``phi`` that is a volume fraction
    (as in Functions/ASAXS): y = norm * (1 - 2 phi exp(-x^2))."""

    def __init__(self, phi=0.0, norm=1.0):
        from lmfit import Parameters
        self.params = Parameters()
        self.params.add('phi', value=phi, min=-1.0, max=1.0, vary=True)
        self.params.add('norm', value=norm, min=0.1, max=10.0, vary=True)
        self.phi, self.norm = phi, norm
        self.x = X
        self.output_params = {}

    def init_params(self):
        pass

    def y(self):
        p = self.params
        return p['norm'].value * (1.0 - 2.0 * p['phi'].value * np.exp(-np.asarray(self.x) ** 2))


def make_hs_jf(cov=False, seed=7):
    """Two HardSphereLike datasets, nothing shared, truth phi = 0."""
    from Joint_Fit_Routines import JointFit
    rng = np.random.RandomState(seed)
    jf = JointFit()
    for i, s in enumerate((1.0, 1.4)):
        y = s * np.ones_like(X) + 0.01 * rng.randn(len(X))
        e = 0.01 * np.ones_like(X)
        c = None
        if cov:
            import covariance_core as cc
            c = cc.DatasetCovariance(
                x=X, sigma_meas=e, source='<ws6 scope>',
                terms=[cc.CovTerm('scale', 'multiplicative', np.array([[0.02 ** 2]]),
                                  np.ones((len(X), 1)))])
        jf.add_dataset('H%d' % i, func=HardSphereLike(phi=0.0, norm=s), x=X, y=y, yerr=e,
                       cov=c)
    jf.build_master_params()
    return jf


def build_pdb(x):
    from validate_seed_mask import build_model
    return build_model(x)


def s1_s3():
    import pdb_seed_worker as PSW
    jf = make_hs_jf()
    check('S1 layout is None for a non-protein phi',
          jf.orientation_layout(jf.master_params) is None,
          'layout %r' % (jf.orientation_layout(jf.master_params),))
    jf._set_ranges(XMIN, XMAX)
    orig = PSW.map_cell_costs
    hit = [False]

    def mcc(*a, **k):
        hit[0] = True
        raise _Stop()

    PSW.map_cell_costs = mcc
    fitter = None
    try:
        fitter = jf.set_emcee_minimizer(fit_scale='Linear', emcee_walkers=8, emcee_steps=1,
                                        emcee_cores=1)
    except _Stop:
        pass
    finally:
        PSW.map_cell_costs = orig
    check('S2 no orientation seeding',
          fitter is not None and not getattr(fitter, '_orient_seed', False)
          and getattr(fitter, '_angleindex', None) is None
          and getattr(fitter, '_seed_pos', None) is None,
          'orient_seed %s angleindex %s' % (getattr(fitter, '_orient_seed', None),
                                            getattr(fitter, '_angleindex', None)))
    check('S3 no orientation scan', not hit[0])


def s4():
    from Joint_Fit_Routines import JointFit
    raw = np.loadtxt(os.path.join(ROOT, 'Data', 'i2_tim3_1000_test.txt'))
    xp = raw[:, 0]
    jf = JointFit()
    f0 = build_pdb(xp)
    for k in f0.params:
        f0.params[k].vary = k in ('theta', 'phi', 'protins')
    jf.add_dataset('P0', func=f0, x=xp, y=raw[:, 1], yerr=raw[:, 2])
    jf.add_dataset('H1', func=HardSphereLike(), x=X, y=np.ones_like(X),
                   yerr=0.01 * np.ones_like(X))
    jf.build_master_params()
    lay = jf.orientation_layout(jf.master_params)
    ok = (lay is not None and lay['datasets'][1] == {'theta': None, 'phi': None}
          and lay['datasets'][0]['theta'] is not None and lay['datasets'][0]['phi'] is not None)
    check('S4 mixed: angles on the protein dataset only', ok,
          'datasets %r' % (None if lay is None else lay['datasets'],))


def run_s5(cov, label):
    jf = make_hs_jf(cov=cov)
    jf.perform_fit(XMIN, XMAX, fit_scale='Linear', fit_method='leastsq')
    np.random.seed(1234)
    jf.perform_fit(XMIN, XMAX, fit_scale='Linear', fit_method='emcee', emcee_walkers=32,
                   emcee_steps=300, emcee_cores=4)
    names = list(jf.result.var_names)
    chain = jf.fitter.sampler.get_chain(discard=100)
    cols = [i for i, k in enumerate(names) if k.endswith('phi')]
    ph = chain[:, :, cols].ravel()
    frac_neg = float(np.mean(ph < 0)) if ph.size else 0.0
    check('%s phi not wrapped: >=5%% of post-burn phi samples negative' % label,
          frac_neg >= 0.05, 'frac_neg %.3f, phi range [%.4g, %.4g]'
          % (frac_neg, ph.min() if ph.size else np.nan, ph.max() if ph.size else np.nan))
    check('%sb sampled in parallel' % label, getattr(jf.fitter, '_ext_workers', 1) == 4,
          '_ext_workers %r' % getattr(jf.fitter, '_ext_workers', None))
    return jf


def main():
    s1_s3()
    s4()
    run_s5(False, 'S5')
    if '--no-s6' not in sys.argv:
        run_s5(True, 'S6')
    return finish()


if __name__ == '__main__':
    sys.exit(main())
