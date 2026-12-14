"""
validate_fit_best_on_abort.py -- fix list A1.23 for the single-dataset Fit.

lmfit 1.0.3 returns the LAST evaluated parameters when a fit stops early (the
max_nfev cap from the Fit Iterations box, or iter_cb returning True on Stop),
and an aborted least_squares result carries no residual and garbage statistics
(chisqr 1e-250 was seen). Fit.perform_fit must instead return the lowest-chi2
point it visited, with statistics recomputed and a warning in the report. The
joint-fit counterpart is B23 in validate_joint_ws1.py.

Covers the plain path and the covariance path (data mode, and model mode where
each outer round is its own minimize), least_squares and leastsq, a Stop issued
from iter_cb, and that a converged fit is untouched.

    QT_QPA_PLATFORM=offscreen python validate_fit_best_on_abort.py
"""
import os, sys
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'Functions'))

import numpy as np
from PyQt5.QtWidgets import QApplication

from tests.harness import check, finish
from validate_joint_gls import Line, X, E, make_data


def _fit(y, cov=None, offset=5.0):
    from Fit_Routines import Fit
    f = Fit(lambda: Line(a=2.5, b=0.3), X, y=y, yerr=E * np.ones_like(X))
    if cov is not None:
        f.attach_covariance(cov)
    for nm in ('a', 'b'):
        f.fit_params[nm].set(value=f.fit_params[nm].value + offset, vary=True)
    return f


def _logged(f):
    """Record the chi2 of every residual call lmfit makes (via the tracked objective)."""
    seen = []
    plain = f.residual

    def logged(params, fit_scale):
        r = plain(params, fit_scale)
        seen.append(float(np.dot(r, r)))
        return r
    f.residual = logged
    return seen, plain


def _check_aborted(tag, f, seen, plain, rep, sc):
    res = f.result
    f.residual = plain
    r = np.asarray(f.residual(res.params, sc), float)
    # in model mode only the final round's evaluations share the result's objective
    best = min(seen[-len(seen):]) if seen else np.nan
    check('%s: kept chi2 == re-evaluated chi2 of the returned params' % tag,
          np.isclose(res.chisqr, r @ r, rtol=1e-10, atol=0), (res.chisqr, float(r @ r)))
    check('%s: statistics are sane (chisqr > 0, finite redchi)' % tag,
          res.chisqr > 1e-100 and np.isfinite(res.redchi), (res.chisqr, res.redchi))
    check('%s: report carries the early-stop warning exactly once' % tag,
          rep.count('before converging') == 1, ascii(rep[-400:]))
    check('%s: no error bars on a non-minimum' % tag,
          all(p.stderr is None for p in res.params.values() if p.vary))
    return best


def test_plain():
    y = make_data(1)[0]
    exercised = False
    for method in ('least_squares', 'leastsq'):
        for maxiter in range(2, 9):
            f = _fit(y)
            seen, plain = _logged(f)
            rep, msg = f.perform_fit(X[0], X[-1], fit_scale='Linear', fit_method=method,
                                     maxiter=maxiter)
            if not getattr(f.result, 'aborted', False):
                continue
            tag = 'plain %s maxiter=%d' % (method, maxiter)
            _check_aborted(tag, f, seen, plain, rep, 'Linear')
            check('%s: kept chi2 == lowest visited' % tag,
                  np.isclose(f.result.chisqr, min(seen), rtol=1e-10, atol=0),
                  (f.result.chisqr, min(seen)))
            exercised |= 'instead of the last one' in rep
    check('plain: at least one aborted fit ended on a worse point than its best', exercised)

    f = _fit(y)
    rep, msg = f.perform_fit(X[0], X[-1], fit_scale='Linear', fit_method='least_squares',
                             maxiter=2000)
    check('plain converged: not aborted, error bars, no warning',
          not getattr(f.result, 'aborted', False)
          and all(p.stderr is not None for p in f.result.params.values() if p.vary)
          and 'before converging' not in rep, ascii(rep[-400:]))


def test_stop():
    """Stop pressed mid-fit: iter_cb returns True once fit_abort is set."""
    y = make_data(1)[0]
    f = _fit(y)
    seen, plain = _logged(f)
    inner = f.residual

    def stop_after(params, fit_scale):
        r = inner(params, fit_scale)
        if len(seen) >= 4:
            f.fit_abort = True
        return r
    f.residual = stop_after
    rep, msg = f.perform_fit(X[0], X[-1], fit_scale='Linear', fit_method='leastsq',
                             maxiter=2000)
    check('Stop: result is marked aborted', getattr(f.result, 'aborted', False))
    _check_aborted('Stop', f, seen, plain, rep, 'Linear')
    check('Stop: kept chi2 == lowest visited',
          np.isclose(f.result.chisqr, min(seen), rtol=1e-10, atol=0),
          (f.result.chisqr, min(seen)))
    check('Stop: warning names the user', 'stopped by the user' in rep, ascii(rep[-400:]))


def test_cov():
    from validate_covariance import _j_data
    _, _, ya, _, cov = _j_data()
    # Log scale: a 5-unit start lets a trial step make the model negative (NaN in
    # log, raised by nan_policy -- with or without this fix), so start nearer there
    for mode, sc, off in (('data', 'Linear', 5.0), ('model', 'Log', 0.0)):
        hit = False
        for maxiter in range(3, 10):
            f = _fit(ya, cov, offset=off)
            seen, plain = _logged(f)
            rep, msg = f.perform_fit(X[0], X[-1], fit_scale=sc, fit_method='least_squares',
                                     maxiter=maxiter, covariance_mode=mode)
            if not getattr(f.result, 'aborted', False):
                continue
            hit = True
            _check_aborted('cov %s/%s maxiter=%d' % (mode, sc, maxiter), f, seen, plain, rep, sc)
            if mode == 'data':
                check('cov data maxiter=%d: kept chi2 == lowest visited' % maxiter,
                      np.isclose(f.result.chisqr, min(seen), rtol=1e-10, atol=0),
                      (f.result.chisqr, min(seen)))
            check('cov %s maxiter=%d: Covariance block still reported' % (mode, maxiter),
                  'Covariance:' in rep, ascii(rep[-400:]))
        check('cov %s: an early stop was exercised' % mode, hit)


def main():
    app = QApplication.instance() or QApplication(sys.argv)
    for t in (test_plain, test_stop, test_cov):
        try:
            t()
        except Exception as ex:
            import traceback; traceback.print_exc()
            check('%s runs' % t.__name__, False, repr(ex))
    sys.exit(finish())


if __name__ == '__main__':
    main()
