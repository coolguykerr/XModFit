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


def section_P():
    check('P0 section P implemented (Task 3)', False)


def section_R():
    check('R0 section R implemented (Task 4)', False)


if __name__ == '__main__':
    sys.exit(main())
