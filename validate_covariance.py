"""
validate_covariance.py -- general covariance fitting: data model and loaders (Qt-free).

    C1  v1 JSON loader: every field, and every load-time refusal of spec 7.1
    C2  match_problems (x and y, rtol 1e-4) and subset()
    C3  Peelle's puzzle: data mode 0.8823529, model-based outer iteration 1.1538462
    C4  blocks: private terms block-diagonal; shared terms couple blocks; conflicts warn
    C5  a mask is a submatrix of the full C (linear and log)
    C6  factorize: plain, jitter and eigenvalue-floor paths and their warnings
    C7  Log formulas for multiplicative and additive terms
    C8  legacy loaders (npz, c_factors + raw, bundle) and from_legacy_meta
    C9  optional covariance terms (spec 27): policy, promotion, refusals, report lines,
        pass-through, two-argument loaders, library round trip
    C10 optional terms at fit time and saved with fits (spec 27 3.2-3.4, 5.7-5.8): policy
        text, .jpar line and reload, the 3.2 warning on every joint fit, the 3.4 note for a
        .jpar without the line, _cov_file with the attached policy, spec_from_jointfit,
        build_jointfit_from_selection, chi2 == a hand-built two-term covariance
    J1  mixed joint fit (one dataset with a covariance, one without), Linear and Log
    J2  JointFit downgrades: Log y <= 0 point, w/o error scale, v1 mismatch, Sigma_logc conflict
    S1  single-dataset Fit == one-dataset JointFit with the same covariance (Linear, Log)
    S2  whitened analytic Jacobian == finite differences of the whitened residual
    S3  set_x without cov clears the covariance; residual == stock residual
    S4  window through a region + column mask + y <= 0 in Log: C is the restricted C;
        update_plot's pre-sliced call reproduces chi2; a mask change refactorises
    S5  Fit downgrades (spec 6.5): w/o error, dict-x, x changed (v1, legacy), round
        limit, indefinite term, parallel emcee runs serial
    S6  no change without a covariance (four scales): never-attached == attached+cleared
    S7  one Fit moved between datasets: set_x resets report state (the CI statistic
        follows the result); the cached L is keyed
        on the active rows; dict-x + legacy dict downgrades; MCMC freezes C only at a
        result of the same data
    F1  legacy (replaces_y) downgrades fit y_corr with sigma_meas in Fit and JointFit alike
        (Linear, Linear w/o error, Log w/o error, x mismatch); dict-x says uncorrected y
    F2  shared-term labels compared only when both carry real labels (legacy dict without
        SF_LIST shares with an npz); pairwise across copies
    F3  duplicate term names: refused by the v1 loader; assemble raises on a block's two
        shared terms of one name
    F4  a fit stopped during outer iteration reports aborted, not converged (Fit, JointFit)
    F5  JointFit model-mode MCMC freezes C only at a result of these data/ranges;
        pending_warnings reach the next report once
    F6  outside perform_fit Fit reuses the final round's factor when the rows match
        (model-mode chi2 == result.chisqr); other data on the same rows -> no reuse
    F7  the report says Chi-Sqr and residuals are of the whitened objective
    F8  a joint fit inheriting a covariance with another single-fit mode warns

    python validate_covariance.py
"""
import copy
import json
import os
import shutil
import sys
import tempfile

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

import numpy as np

from tests.harness import check, finish

FIX = os.path.join(ROOT, 'tests', 'fixtures', 'cov_v1')
GOOD = os.path.join(FIX, 'good.cov.json')
REF = os.path.join(FIX, 'good_ref.txt')


def _mutations(doc):
    n = len(doc['x'])
    out = {}

    def case(name, word, fn):
        d = copy.deepcopy(doc)
        fn(d)
        out[name] = (word, d)

    case('no_format', 'format', lambda d: d.pop('format'))
    case('bad_version', 'version', lambda d: d.__setitem__('version', 2))
    case('len_sigma', 'sigma_meas', lambda d: d['sigma_meas'].pop())
    case('neg_sigma', 'sigma_meas', lambda d: d['sigma_meas'].__setitem__(3, 0.0))
    case('w_shape', 'weights',
         lambda d: d['terms'][0].__setitem__('weights', [r[:-1] for r in d['terms'][0]['weights']]))
    case('cov_asym', 'symmetric', lambda d: d['terms'][0]['cov'][0].__setitem__(
        1, d['terms'][0]['cov'][0][1] + 1e-3))
    case('cov_not_psd', 'positive',
         lambda d: d['terms'][0].__setitem__('cov', [[1, 2, 0], [2, 1, 0], [0, 0, 1]]))

    def dense_w(d):
        t = d['terms'][0]
        t['kind'] = 'dense'
        t['cov'] = np.eye(n).tolist()          # weights left in place

    case('dense_w', 'dense', dense_w)
    case('bad_kind', 'kind', lambda d: d['terms'][0].__setitem__('kind', 'mult'))
    return out


def section_c1(cc):
    d = cc.load_covariance(GOOD)
    with open(GOOD) as f:
        doc = json.load(f)
    check('C1 loader name', d.loader == 'xmodfit-covariance-v1', d.loader)
    check('C1 n == 12', d.n == 12, str(d.n))
    check('C1 x/y/sigma exact', np.array_equal(d.x, doc['x']) and np.array_equal(d.y, doc['y'])
          and np.array_equal(d.sigma_meas, doc['sigma_meas']))
    check('C1 data_file kept', d.data_file == 'good_ref.txt', str(d.data_file))
    check('C1 one term', len(d.terms) == 1 and d.replaces_y is None)
    t = d.terms[0]
    check('C1 term fields', t.name == 'stitch' and t.kind == 'multiplicative'
          and t.scope == 'dataset' and t.labels == ['S12', 'S13', 'S14'])
    check('C1 term arrays', t.weights.shape == (12, 3) and t.cov.shape == (3, 3)
          and t.weights[4].tolist() == [0.5, 0.5, 0.0] and t.cov[2, 2] == 9e-4)
    check('C1 provenance kept', 'fac' in t.provenance)
    check('C1 y_for_fit without replaces_y', d.y_for_fit(d.x) is d.x)

    tmp = tempfile.mkdtemp()
    try:
        for name, (word, md) in _mutations(doc).items():
            p = os.path.join(tmp, name + '.cov.json')
            with open(p, 'w') as f:
                json.dump(md, f)
            try:
                cc.load_covariance(p)
                check('C1 %s refused' % name, False, 'no error raised')
            except cc.CovarianceError as e:
                check('C1 %s refused' % name, word in str(e), str(e))
        p = os.path.join(tmp, 'junk.txt')
        with open(p, 'w') as f:
            f.write('hello\n')
        try:
            cc.load_covariance(p)
            check('C1 unrecognised refused', False, 'no error raised')
        except cc.CovarianceError as e:
            check('C1 unrecognised refused', True, str(e))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def section_c2(cc):
    d = cc.load_covariance(GOOD)
    xf, yf = np.loadtxt(REF, usecols=(0, 1), unpack=True)
    check('C2 match with %.4e file', d.match_problems(xf, yf) == [],
          str(d.match_problems(xf, yf)))
    check('C2 x only', d.match_problems(xf) == [])
    p = d.match_problems(xf, yf * 1.01)
    check('C2 y_mismatch names y and index 0',
          len(p) == 1 and 'y' in p[0] and '0' in p[0], str(p))
    p = d.match_problems(np.r_[xf[1:], xf[-1] * 1.1], yf)
    check('C2 x shifted by one point', len(p) >= 1 and 'x' in p[0], str(p))
    p = d.match_problems(xf[:-1], yf[:-1])
    check('C2 length mismatch', len(p) >= 1, str(p))

    s = d.subset(np.array([2, 3, 4]))
    t, t0 = s.terms[0], d.terms[0]
    check('C2 subset n', s.n == 3)
    check('C2 subset rows', np.array_equal(s.x, d.x[2:5]) and np.array_equal(s.y, d.y[2:5])
          and np.array_equal(s.sigma_meas, d.sigma_meas[2:5])
          and np.array_equal(t.weights, t0.weights[2:5]))
    check('C2 subset K x K cov untouched', np.array_equal(t.cov, t0.cov))
    check('C2 original untouched', d.n == 12 and d.terms[0].weights.shape == (12, 3))

    dn = cc.DatasetCovariance(x=np.arange(5.), sigma_meas=np.ones(5),
                              terms=[cc.CovTerm('d', 'dense', np.arange(25.).reshape(5, 5), None, None)],
                              y=np.arange(5.) + 10, replaces_y=np.arange(5.) + 20)
    sd = dn.subset(np.array([1, 3]))
    check('C2 dense subset rows and columns',
          np.array_equal(sd.terms[0].cov, np.array([[6., 8.], [16., 18.]])))
    check('C2 replaces_y subset + y_for_fit', np.array_equal(sd.replaces_y, [21., 23.])
          and np.array_equal(sd.y_for_fit(np.zeros(2)), [21., 23.]))
    check('C2 without_terms', dn.without_terms().terms == [] and len(dn.terms) == 1)
    check('C2 data_file mismatch not an error at this level',
          d.match_problems(xf, yf) == [] and d.data_file != 'other.txt')


def _peelle_block(cc, intensity):
    t = cc.CovTerm('norm', 'multiplicative', np.array([[0.04]]), np.ones((2, 1)), ['n'])
    dc = cc.DatasetCovariance(x=np.array([1., 2.]), sigma_meas=np.array([0.15, 0.10]), terms=[t])
    y = np.array([1.5, 1.0])
    return cc.Block(cov=dc, y=y, yerr=np.array([0.15, 0.10]), intensity=intensity)


def _gls_const(cc, blocks):
    C, _ = cc.assemble(blocks, 'Linear')
    L, _ = cc.factorize(C)
    y = np.concatenate([b.y for b in blocks])
    a, o = cc.whiten(L, y), cc.whiten(L, np.ones_like(y))
    return float(a @ o / (o @ o)), float(1.0 / np.sqrt(o @ o))


def section_c3(cc):
    from lmfit import Parameters
    y = np.array([1.5, 1.0])
    mu, _ = _gls_const(cc, [_peelle_block(cc, y)])
    check('C3 Peelle data mode 0.8823529', abs(mu - 0.8823529) < 1e-6, '%.9f' % mu)
    sig = np.array([0.15, 0.10])
    wm = float(np.sum(y / sig ** 2) / np.sum(1 / sig ** 2))
    state = {'blk': _peelle_block(cc, y)}

    class Res:
        pass

    def fit_once():
        m, err = _gls_const(cc, [state['blk']])
        r = Res()
        r.params = Parameters()
        r.params.add('mu', value=m, vary=True)
        r.params['mu'].stderr = err
        return r

    def rebuild(r):
        state['blk'] = _peelle_block(cc, r.params['mu'].value * np.ones(2))

    res, rounds, conv = cc.outer_iterate(fit_once, rebuild, max_rounds=50, tol=1e-6)
    m = res.params['mu'].value
    check('C3 Peelle model mode 1.1538462', abs(m - 1.1538462) < 1e-6, '%.9f' % m)
    check('C3 model mode equals sigma-weighted mean', abs(m - wm) < 1e-6, '%.9f vs %.9f' % (m, wm))
    check('C3 converged', conv and rounds >= 1, '%s %s' % (conv, rounds))
    state['blk'] = _peelle_block(cc, y)
    _, r1, c1 = cc.outer_iterate(fit_once, rebuild, max_rounds=1, tol=1e-12)
    check('C3 round limit reports not converged', r1 == 1 and c1 is False, '%s %s' % (r1, c1))


def _two_blocks(cc, shared, cov_b=0.01):
    rng = np.random.RandomState(1)
    out = []
    for i, n in enumerate((6, 5)):
        w = np.zeros((n, 2))
        w[np.arange(n), np.arange(n) % 2] = 1.0
        w[2] = [0.5, 0.5]
        cov = np.array([[0.01, 0.002], [0.002, cov_b if i else 0.01]])
        t = cc.CovTerm('stitch', 'multiplicative', cov, w, ['a', 'b'],
                       'shared' if shared else 'dataset')
        dc = cc.DatasetCovariance(np.arange(n, dtype=float), 0.1 * np.ones(n), [t],
                                  source='d%d.json' % i)
        y = 1 + rng.rand(n)
        out.append(cc.Block(cov=dc, y=y, yerr=0.1 * np.ones(n), intensity=y))
    return out


def section_c4(cc):
    bl = _two_blocks(cc, shared=False)
    C, warn = cc.assemble(bl, 'Linear')
    check('C4 private terms: off-block exactly 0',
          np.max(np.abs(C[:6, 6:])) == 0.0 and warn == [], str(warn))
    check('C4 symmetric', np.array_equal(C, C.T))
    bl = _two_blocks(cc, shared=True)
    C, warn = cc.assemble(bl, 'Linear')
    a, b = bl
    ta = a.cov.terms[0]
    want = (a.intensity[:, None] * ta.weights) @ ta.cov @ (b.intensity[:, None] * b.cov.terms[0].weights).T
    check('C4 shared identical: off-block = D_a W S W_b^T D_b',
          np.max(np.abs(C[:6, 6:] - want)) < 1e-14 and warn == [], str(warn))
    check('C4 shared: off-block nonzero', np.max(np.abs(want)) > 0)
    Cp, _ = cc.assemble(_two_blocks(cc, shared=False), 'Linear')
    check('C4 shared: diagonal blocks equal private ones',
          np.max(np.abs(C[:6, :6] - Cp[:6, :6])) < 1e-14
          and np.max(np.abs(C[6:, 6:] - Cp[6:, 6:])) < 1e-14)
    bl = _two_blocks(cc, shared=True, cov_b=0.02)
    C, warn = cc.assemble(bl, 'Linear')
    check('C4 shared conflict: block-diagonal', np.max(np.abs(C[:6, 6:])) == 0.0)
    check('C4 shared conflict: one warning naming the term',
          len(warn) == 1 and 'stitch' in warn[0], str(warn))
    check('C4 shared conflict: warning names the datasets',
          'd0.json' in warn[0] and 'd1.json' in warn[0], str(warn))
    bl = _two_blocks(cc, shared=True)
    C, _ = cc.assemble(bl, 'Log')
    check('C4 log shared off-block = W S W^T',
          np.max(np.abs(C[:6, 6:] - bl[0].cov.terms[0].weights @ bl[0].cov.terms[0].cov
                        @ bl[1].cov.terms[0].weights.T)) < 1e-14)
    d = cc.CovTerm('dn', 'dense', 0.01 * np.eye(3), None, None, 'shared')
    dc = cc.DatasetCovariance(np.arange(3.), 0.1 * np.ones(3), [d])
    bk = [cc.Block(dc, np.ones(3), 0.1 * np.ones(3), np.ones(3)) for _ in range(2)]
    C, warn = cc.assemble(bk, 'Linear')
    check('C4 dense shared is private, no warning',
          warn == [] and np.max(np.abs(C[:3, 3:])) == 0.0)
    check('C4 needs_intensity: mult linear', cc.needs_intensity(_two_blocks(cc, False), 'Linear'))
    check('C4 needs_intensity: mult log False',
          not cc.needs_intensity(_two_blocks(cc, False), 'Log'))
    check('C4 needs_intensity: dense log True, linear False',
          cc.needs_intensity(bk, 'Log') and not cc.needs_intensity(bk, 'Linear'))
    nocov = [cc.Block(None, np.ones(3), 0.1 * np.ones(3), np.ones(3))]
    check('C4 no cov: diag yerr^2', np.allclose(cc.assemble(nocov, 'Linear')[0], 0.01 * np.eye(3), rtol=1e-14, atol=0))


def section_c5(cc):
    n = 9
    rng = np.random.RandomState(3)
    ta = cc.CovTerm('m', 'multiplicative', 0.01 * np.eye(3) + 0.001, rng.rand(n, 3), None)
    tb = cc.CovTerm('a', 'additive', np.array([[0.02, 0.0], [0.0, 0.03]]), rng.rand(n, 2), None)
    g = rng.rand(n, n)
    td = cc.CovTerm('d', 'dense', 0.01 * (g @ g.T) / n, None, None)
    dc = cc.DatasetCovariance(np.arange(n, dtype=float), 0.1 + 0.1 * rng.rand(n), [ta, tb, td])
    y = 1 + rng.rand(n)
    inten = 1 + rng.rand(n)
    idx = np.array([0, 2, 3, 6, 8])
    for scale in ('Linear', 'Log'):
        full, _ = cc.assemble([cc.Block(dc, y, 0.1 * np.ones(n), inten)], scale)
        sub, _ = cc.assemble([cc.Block(dc.subset(idx), y[idx], 0.1 * np.ones(len(idx)),
                                       inten[idx])], scale)
        dev = np.max(np.abs(sub - full[np.ix_(idx, idx)]))
        check('C5 submatrix %s' % scale, dev < 1e-14, '%.3g' % dev)


def section_c6(cc):
    C = np.diag([1.0, 2.0, 3.0]) + 0.1
    L, warn = cc.factorize(C)
    check('C6 PD: no warning, L L^T = C', warn == [] and np.max(np.abs(L @ L.T - C)) < 1e-12,
          str(warn))
    t = cc.CovTerm('big', 'multiplicative', np.array([[1e2]]), np.ones((6, 1)), None)
    dc = cc.DatasetCovariance(np.arange(6.), 1e-9 * np.ones(6), [t])
    Cr, _ = cc.assemble([cc.Block(dc, np.ones(6), 1e-9 * np.ones(6), np.ones(6))], 'Linear')
    L, warn = cc.factorize(Cr)
    check('C6 rank-deficient: one warning', len(warn) == 1 and np.all(np.isfinite(L)), str(warn))
    L, warn = cc.factorize(np.array([[1.0, 2.0], [2.0, 1.0]]))
    check('C6 indefinite: eigenvalues floored', len(warn) == 1 and 'floored' in warn[0], str(warn))
    r = np.array([1.0, 2.0, 3.0])
    L = np.linalg.cholesky(np.array([[4., 1., 0.], [1., 3., 1.], [0., 1., 2.]]))
    check('C6 whiten solves L z = r', np.allclose(L @ cc.whiten(L, r), r))
    J = np.arange(6.).reshape(3, 2)
    check('C6 whiten_jac solves L Z = J', np.allclose(L @ cc.whiten_jac(L, J), J))


def section_c7(cc):
    n = 4
    y = np.array([1., 2., 4., 8.])
    inten = np.array([2., 2., 5., 5.])
    sig = np.array([0.1, 0.2, 0.3, 0.4])
    w = np.eye(n)
    S = np.diag([0.01, 0.02, 0.03, 0.04])
    tm = cc.CovTerm('m', 'multiplicative', S, w, None)
    dc = cc.DatasetCovariance(np.arange(n, dtype=float), sig, [tm])
    C, _ = cc.assemble([cc.Block(dc, y, sig, inten)], 'Log')
    want = np.diag((sig / y) ** 2) + w @ S @ w.T
    check('C7 log multiplicative exact', np.max(np.abs(C - want)) < 1e-15)
    wa = np.array([[1., 0.], [1., 0.], [0., 1.], [0., 1.]])
    Sa = np.array([[0.5, 0.1], [0.1, 0.6]])
    dc = cc.DatasetCovariance(np.arange(n, dtype=float), sig, [cc.CovTerm('a', 'additive', Sa, wa, None)])
    C, _ = cc.assemble([cc.Block(dc, y, sig, inten)], 'Log')
    E = np.diag(1 / inten)
    want = np.diag((sig / y) ** 2) + E @ wa @ Sa @ wa.T @ E
    check('C7 log additive E W S W^T E', np.max(np.abs(C - want)) < 1e-15)
    C, _ = cc.assemble([cc.Block(dc, y, sig, inten)], 'Linear')
    check('C7 linear additive W S W^T (no intensity)',
          np.max(np.abs(C - (np.diag(sig ** 2) + wa @ Sa @ wa.T))) < 1e-15)


def _legacy_fixture(tmp, footprint):
    """Two datasets in the bundle layout (shared K2 / SIG2 / V_FP / VAR_FWHM), plus the
    single-dataset npz and c_factors+raw routes for dataset 'a'."""
    from validate_joint_gls import X, K2, SIG2, V_FP, VAR_FWHM, E, make_data
    ys = [np.abs(y) + 1.0 for y in make_data(2)]
    sf_list = np.array([1.0, 10.0])
    c = np.array([1.2, 0.9])
    names = ['a', 'b']
    z = {'Sigma_logc': SIG2, 'SF_LIST': sf_list, 'c': c}
    for nm, y in zip(names, ys):
        z[nm + '__x'] = X
        z[nm + '__R_corr'] = y
        z[nm + '__sigma_meas'] = E * np.ones_like(X)
        z[nm + '__v'] = V_FP
        z[nm + '__k_index'] = K2
        z[nm + '__scalars'] = np.array([1.0, 0.0, VAR_FWHM, 0.1, 0.01])
    bundle = os.path.join(tmp, 'bundle.npz')
    np.savez(bundle, **z)
    one = dict(x=X, y_corr=ys[0], sigma_meas=E * np.ones_like(X), k_index=K2,
               SF_LIST=sf_list, Sigma_logc=SIG2, c=c)
    if footprint:
        one.update(v=V_FP, var_fwhm=VAR_FWHM)
    single = os.path.join(tmp, 'a_corrected_cov%d.npz' % int(footprint))
    np.savez(single, **one)
    # c_factors + raw route: raw y chosen so y_raw * c[k] == ys[0]
    ck = c[K2]
    raw = os.path.join(tmp, 'a_raw.txt')
    with open(raw, 'w') as f:
        for i in range(len(X)):
            f.write('%.17g\t%.17g\t%.17g\t%.17g\n'
                    % (X[i], ys[0][i] / ck[i], E / ck[i], sf_list[K2[i]]))
    cf = os.path.join(tmp, 'a_c_factors.txt')
    with open(cf, 'w') as f:
        f.write('# SF c sigma(log c)\n')
        for i in range(2):
            f.write('%.17g %.17g %.17g\n' % (sf_list[i], c[i], np.sqrt(SIG2[i, i])))
        f.write('# Sigma_logc matrix\n')
        for i in range(2):
            f.write('%.17g %.17g\n' % tuple(SIG2[i]))
    return dict(bundle=bundle, single=single, raw=raw, cf=cf, ys=ys, names=names)


def _eq_dc(a, b, terms=None):
    ok = (np.array_equal(a.x, b.x) and np.allclose(a.sigma_meas, b.sigma_meas, rtol=1e-12)
          and np.allclose(a.replaces_y, b.replaces_y, rtol=1e-12))
    ta_, tb_ = (a.terms, b.terms) if terms is None else ([t for t in a.terms if t.name in terms],
                                                         [t for t in b.terms if t.name in terms])
    ok = ok and [t.name for t in ta_] == [t.name for t in tb_]
    for ta, tb in zip(ta_, tb_):
        ok = ok and np.allclose(ta.cov, tb.cov, rtol=1e-12) and np.allclose(ta.weights, tb.weights)
        ok = ok and ta.labels == tb.labels
    return ok


def section_c8(cc):
    from validate_joint_gls import X, K2, SIG2, V_FP, VAR_FWHM, E
    from joint_covariance import build_full_covariance
    tmp = tempfile.mkdtemp()
    try:
        fx = _legacy_fixture(tmp, True)
        ds = cc.load_bundle(fx['bundle'])
        check('C8 load_bundle returns both datasets', list(ds) == ['a', 'b'])
        for foot in (True, False):
            dcs = []
            for nm in fx['names']:
                d = ds[nm]
                if not foot:
                    d = cc.DatasetCovariance(d.x, d.sigma_meas,
                                             [t for t in d.terms if t.name != 'beam_fwhm'],
                                             d.y, d.replaces_y, d.source, d.loader)
                dcs.append(d)
            blocks = [cc.Block(d, d.replaces_y, d.sigma_meas, d.replaces_y) for d in dcs]
            C, warns = cc.assemble(blocks, 'Linear')
            ys = np.concatenate(fx['ys'])
            ref = build_full_covariance(
                ys, np.concatenate([E * np.ones_like(X)] * 2), np.concatenate([K2, K2]), SIG2,
                v=(np.concatenate([V_FP, V_FP]) if foot else None),
                var_fwhm=(VAR_FWHM if foot else 0.0))
            err = np.max(np.abs(C - ref)) / np.max(np.abs(ref))
            tag = 'with' if foot else 'without'
            check('C8 assemble == build_full_covariance (%s footprint)' % tag,
                  err < 1e-12 and warns == [], 'rel err %.3g, warns %s' % (err, warns))
            n = len(X)
            check('C8 cross-dataset block present (%s footprint)' % tag,
                  np.max(np.abs(C[:n, n:])) > 0)
        check('C8 bundle terms: attenuator_cal then beam_fwhm, both shared multiplicative',
              [t.name for t in ds['a'].terms] == ['attenuator_cal', 'beam_fwhm']
              and all(t.scope == 'shared' and t.kind == 'multiplicative' for t in ds['a'].terms))
        check('C8 labels from SF_LIST', ds['a'].terms[0].labels == ['1.0', '10.0'],
              str(ds['a'].terms[0].labels))
        check('C8 legacy fields: y None, replaces_y = y_corr, source = path',
              ds['a'].y is None and np.allclose(ds['a'].replaces_y, fx['ys'][0])
              and ds['a'].loader != '' and ds['a'].source == fx['bundle'])
        a_npz = cc.load_covariance(fx['single'])
        a_cf = cc.load_covariance(fx['cf'], raw_path=fx['raw'])
        check('C8 legacy-npz loader name', a_npz.loader == 'legacy-npz', a_npz.loader)
        check('C8 legacy-c-factors loader name', a_cf.loader == 'legacy-c-factors', a_cf.loader)
        check('C8 npz and c_factors+raw routes give equal arrays (attenuator_cal)',
              _eq_dc(a_npz, a_cf, terms=['attenuator_cal']))
        check('C8 npz route equals the bundle dataset', _eq_dc(a_npz, ds['a']))
        try:
            cc.load_covariance(fx['cf'])
            check('C8 c_factors without raw_path raises', False, 'no error')
        except cc.CovarianceError as e:
            check('C8 c_factors without raw_path raises, naming raw_path',
                  'raw_path' in str(e), str(e))
        try:
            cc.load_covariance(fx['bundle'])
            check('C8 bundle path to load_covariance raises', False, 'no error')
        except cc.CovarianceError as e:
            check('C8 bundle path to load_covariance names load_bundle',
                  'load_bundle' in str(e), str(e))
        nofoot = cc.load_covariance(_legacy_fixture(tmp, False)['single'])
        check('C8 no v/var_fwhm: only attenuator_cal',
              [t.name for t in nofoot.terms] == ['attenuator_cal'])
        bad = dict(y_corr=fx['ys'][0].copy(), sigma_meas=E * np.ones_like(X), k_index=K2,
                   Sigma_logc=SIG2, v=V_FP, var_fwhm=VAR_FWHM)
        bad['y_corr'][3] = 0.0
        try:
            cc.from_legacy_meta(bad, X, 'p', 'legacy-npz')
            check('C8 y_corr == 0 with v != 0 raises', False, 'no error')
        except cc.CovarianceError as e:
            check('C8 y_corr == 0 with v != 0 names beam_fwhm and index 3',
                  'beam_fwhm' in str(e) and '3' in str(e), str(e))
        zv = dict(bad, v=V_FP.copy())
        zv['v'][3] = 0.0                       # y_corr 0 where v is 0 too: allowed
        try:
            dz = cc.from_legacy_meta(zv, X, 'p', 'legacy-npz')
            wz = dz.terms[1].weights
            check('C8 beam_fwhm W is 0 (not NaN) where v == 0 and y_corr == 0',
                  np.all(np.isfinite(wz)) and wz[3, 0] == 0.0, str(wz[3]))
        except Exception as e:
            check('C8 beam_fwhm W is 0 (not NaN) where v == 0 and y_corr == 0', False, repr(e))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# --------------------------------------------------------------- JointFit ----
def _j_line(a=2.5, b=0.3):
    from validate_joint_gls import Line, X
    f = Line(x=X, a=a, b=b)
    for nm in ('a', 'b'):
        f.params[nm].vary = True
    return f


def _j_data():
    """Two noisy lines on validate_joint_gls's X, and a v1-style covariance for the first
    (private stitch term, two regions with averaged overlap rows, plus a private additive
    background term so Log model mode iterates as well)."""
    from validate_joint_gls import X, E
    import covariance_core as cc
    rng = np.random.default_rng(5)
    n = len(X)
    ya = 3.0 * X + 0.5 + E * rng.standard_normal(n)
    yb = 2.0 * X + 1.0 + E * rng.standard_normal(n)
    w = np.zeros((n, 2))
    w[X <= 1.0, 0] = 1.0
    w[X > 1.0, 1] = 1.0
    w[19:21] = [0.5, 0.5]
    stitch = cc.CovTerm('stitch', 'multiplicative', np.array([[4e-4, 1e-4], [1e-4, 9e-4]]),
                        w, ['r0', 'r1'], 'dataset')
    bkg = cc.CovTerm('bkg', 'additive', np.array([[1e-3]]), np.ones((n, 1)), None, 'dataset')
    cov = cc.DatasetCovariance(X.copy(), E * np.ones(n), [stitch, bkg], ya.copy(),
                               source='A.cov.json', loader='xmodfit-covariance-v1')
    return X, E, ya, yb, cov


def _j_fit(rows, sc, mode='model', **kw):
    from Joint_Fit_Routines import JointFit
    from validate_joint_gls import X, E
    jf = JointFit()
    for nm, y, cov in rows:
        jf.add_dataset(nm, func=_j_line(), x=X, y=y, yerr=E * np.ones_like(X), cov=cov)
    jf.build_master_params()
    rep, msg = jf.perform_fit(X[0], X[-1], fit_scale=sc, fit_method='leastsq', maxiter=2000,
                              covariance_mode=mode, **kw)
    return jf, rep


def section_j1(cc):
    from Fit_Routines import Fit
    from validate_joint_gls import Line, rel
    X, E, ya, yb, cov = _j_data()
    for sc in ('Linear', 'Log'):
        try:
            jf, rep = _j_fit([('A', ya, cov), ('B', yb, None)], sc)
        except Exception as e:
            check('J1 mixed joint (%s) runs' % sc, False, repr(e))
            continue
        check('J1 mixed joint (%s) runs' % sc, True)
        ja, _ = _j_fit([('A', ya, cov)], sc)
        fb = Fit(lambda: Line(a=2.5, b=0.3), X, y=yb, yerr=E * np.ones_like(X))
        for nm in ('a', 'b'):
            fb.fit_params[nm].vary = True
        fb.perform_fit(X[0], X[-1], fit_scale=sc, fit_method='leastsq', maxiter=2000)
        want = ja.result.chisqr + fb.result.chisqr
        d = rel(jf.result.chisqr, want)
        check('J1 (%s) joint chi2 == A one-dataset cov chi2 + B stock chi2 to 1e-8' % sc,
              d < 1e-8, 'joint=%.10e sum=%.10e rel=%.2e' % (jf.result.chisqr, want, d))
        db = max(rel(jf.result.params['d1_' + nm].value, fb.result.params[nm].value)
                 for nm in ('a', 'b'))
        check('J1 (%s) B params == stock Fit to 1e-6' % sc, db < 1e-6, 'max rel=%.2e' % db)
        da = max(rel(jf.result.params['d0_' + nm].value, ja.result.params['d0_' + nm].value)
                 for nm in ('a', 'b'))
        check('J1 (%s) A params == one-dataset cov fit to 1e-6' % sc, da < 1e-6,
              'max rel=%.2e' % da)
        info = jf.cov_info
        check('J1 (%s) cov_info: model mode, scale, iterated, converged' % sc,
              info.get('mode') == 'model' and info.get('scale') == sc
              and info.get('rounds', 0) >= 1 and info.get('converged') is True, str(info))
        check('J1 (%s) absolute errors: scale_covar off' % sc,
              jf.fitter.scale_covar is False)
        check('J1 (%s) report: Covariance block lists A source, both terms, and B as none'
              % sc, 'Covariance:' in rep and 'A.cov.json' in rep and 'stitch' in rep
              and 'bkg' in rep and 'chi2_red =' in rep and 'not rescaled' in rep, ascii(rep[-600:]))
        check('J1 (%s) report: not degraded' % sc, not rep.startswith('DEGRADED'))

    # the pre-T4 crash path: a legacy dict on A, nothing on B (data mode)
    from validate_joint_gls import K2, SIG2
    leg = dict(y_corr=ya, sigma_meas=E * np.ones_like(X), k_index=K2, Sigma_logc=SIG2)
    try:
        jf, _ = _j_fit([('A', ya, dict(leg)), ('B', yb, None)], 'Linear', mode='data')
        ja, _ = _j_fit([('A', ya, dict(leg))], 'Linear', mode='data')
        fb = Fit(lambda: Line(a=2.5, b=0.3), X, y=yb, yerr=E * np.ones_like(X))
        for nm in ('a', 'b'):
            fb.fit_params[nm].vary = True
        fb.perform_fit(X[0], X[-1], fit_scale='Linear', fit_method='leastsq', maxiter=2000)
        want = ja.result.chisqr + fb.result.chisqr
        d = rel(jf.result.chisqr, want)
        check('J1 legacy dict + no-cov: chi2 == sum of the separate fits to 1e-8', d < 1e-8,
              'rel=%.2e' % d)
    except Exception as e:
        check('J1 legacy dict + no-cov: chi2 == sum of the separate fits to 1e-8', False,
              repr(e))


def section_j2(cc):
    from validate_joint_gls import rel
    X, E, ya, yb, cov = _j_data()
    yneg = ya.copy()
    yneg[7] = -0.05                      # y <= 0 inside the window
    cneg = cc.DatasetCovariance(cov.x, cov.sigma_meas, cov.terms, yneg.copy(),
                                source='A.cov.json', loader='xmodfit-covariance-v1')
    try:
        jf, rep = _j_fit([('A', yneg, cneg), ('B', yb, None)], 'Log')
        ok = True
    except Exception as e:
        ok = False
        check('J2 Log with a y <= 0 point and a covariance: fit completes', False, repr(e))
    if ok:
        check('J2 Log with a y <= 0 point and a covariance: fit completes', True)
        m = jf._cov_mask
        check('J2 the y <= 0 point is not an active covariance row',
              m is not None and len(m) == 2 * len(X) and not m[7] and m.sum() == 2 * len(X) - 1,
              'len=%s n_false=%s' % (None if m is None else len(m),
                                      None if m is None else int((~m).sum())))
        check('J2 report lists the scale as Log', 'scale: Log' in rep, ascii(rep[-600:]))

    # 'w/o error' scale: covariance ignored, same fit as no covariance, report says so first
    jf, rep = _j_fit([('A', ya, cov), ('B', yb, None)], 'Linear w/o error')
    j0, _ = _j_fit([('A', ya, None), ('B', yb, None)], 'Linear w/o error')
    d = rel(jf.result.chisqr, j0.result.chisqr)
    check('J2 Linear w/o error with a covariance == no-covariance fit', d < 1e-12,
          'rel=%.2e' % d)
    check('J2 Linear w/o error: report first line DEGRADED FIT, names the ignored covariance',
          rep.startswith('DEGRADED FIT:') and 'ignored' in rep.splitlines()[0],
          rep.splitlines()[0])

    # v1 covariance whose y does not match at add_dataset: dataset fits without it
    bad = cc.DatasetCovariance(cov.x, cov.sigma_meas, cov.terms, ya * 1.01,
                               source='A.cov.json', loader='xmodfit-covariance-v1')
    jf, rep = _j_fit([('A', ya, bad), ('B', yb, None)], 'Linear')
    j0, _ = _j_fit([('A', ya, None), ('B', yb, None)], 'Linear')
    check('J2 mismatched v1 covariance: dataset added without it',
          jf.objectives[0]['cov'] is None and not jf._use_cov)
    check('J2 mismatched v1 covariance: fit == no-covariance fit',
          rel(jf.result.chisqr, j0.result.chisqr) < 1e-12)
    check('J2 mismatched v1 covariance: DEGRADED FIT first line naming the mismatch',
          rep.startswith('DEGRADED FIT:') and 'y mismatch' in rep.splitlines()[0],
          rep.splitlines()[0])
    jf.build_master_params()             # resets build-time warnings only
    rep2, _ = jf.perform_fit(X[0], X[-1], fit_scale='Linear', fit_method='leastsq',
                             maxiter=2000)
    check('J2 mismatch note survives build_master_params and a re-fit',
          rep2.startswith('DEGRADED FIT:') and 'y mismatch' in rep2.splitlines()[0])

    # legacy dicts with different Sigma_logc: private terms + a warning (was a ValueError)
    from validate_joint_gls import K2, SIG2
    leg = [dict(y_corr=y, sigma_meas=E * np.ones_like(X), k_index=K2, Sigma_logc=S)
           for y, S in ((ya, SIG2), (yb, 2 * SIG2))]
    try:
        jf, rep = _j_fit([('A', ya, leg[0]), ('B', yb, leg[1])], 'Linear', mode='data')
        n = len(X)
        check('J2 different Sigma_logc: fit runs, C block-diagonal',
              np.max(np.abs((jf._L @ jf._L.T)[:n, n:])) == 0.0)
        check('J2 different Sigma_logc: DEGRADED FIT naming attenuator_cal and both datasets',
              rep.startswith('DEGRADED FIT:') and 'attenuator_cal' in rep.splitlines()[0]
              and 'A' in rep.splitlines()[0] and 'B' in rep.splitlines()[0],
              rep.splitlines()[0])
    except Exception as e:
        check('J2 different Sigma_logc: fit runs, C block-diagonal', False, repr(e))

    # chi2_red band: central 99 % of chi2(nfree)/nfree
    from scipy.stats import chi2 as _chi2

    class _R:
        def __init__(self, redchi, nfree):
            self.redchi, self.nfree = redchi, nfree
    info = {'mode': 'data', 'scale': 'Linear', 'rounds': 0, 'converged': True}
    hi = _chi2.ppf(0.995, 50) / 50
    lo = _chi2.ppf(0.005, 50) / 50
    txt = [cc.report_block([('A', cov)], info, [], _R(v, 50))
           for v in (1.0, hi * 1.001, hi * 0.999, lo * 0.999)]
    check('J2 report_block: chi2_red line always, band warning only outside the 99% band',
          all('chi2_red = ' in t for t in txt)
          and 'WARNING' not in txt[0] and 'misfit exceeds' in txt[1]
          and 'WARNING' not in txt[2] and 'below the central 99%' in txt[3],
          '%.4f %.4f' % (lo, hi))

    # emcee with a covariance: C frozen at the best-fit model, serial, reported as such
    try:
        jf, _ = _j_fit([('A', ya, cov), ('B', yb, None)], 'Linear')
        rep, _ = jf.perform_fit(X[0], X[-1], fit_scale='Linear', fit_method='emcee',
                                emcee_walkers=16, emcee_steps=20, emcee_cores=1)
        check('J2 emcee with a covariance: C frozen at the best-fit model and reported',
              jf.cov_info.get('mcmc_frozen') == 'model' and 'C frozen for the run' in rep
              and not rep.startswith('DEGRADED'), str(jf.cov_info))
    except Exception as e:
        check('J2 emcee with a covariance: C frozen at the best-fit model and reported',
              False, repr(e))


# ------------------------------------------------------------- single Fit ----
class _ExpModel:
    """y = A exp(-k x) + B + C x with an analytic dydp (4 parameters, so Fit.can_jac
    accepts it)."""
    NAMES = ('A', 'k', 'B', 'C')

    def __init__(self, x=0, A=4.0, k=1.0, B=0.6, C=0.3):
        self.x = x
        self.A, self.k, self.B, self.C = A, k, B, C
        self.__mpar__ = {}
        self.choices = {}
        self.filepaths = {}
        self.__fit__ = False
        self.output_params = {'scaler_parameters': {}}
        self.init_params()

    def init_params(self):
        from lmfit import Parameters
        self.params = Parameters()
        for nm in self.NAMES:
            self.params.add(nm, value=getattr(self, nm), vary=0, min=-np.inf, max=np.inf)

    def y(self):
        x = np.asarray(self.x, float)
        return self.A * np.exp(-self.k * x) + self.B + self.C * x

    def dydp(self, names):
        x = np.asarray(self.x, float)
        e = np.exp(-self.k * x)
        col = {'A': e, 'k': -self.A * x * e, 'B': np.ones_like(x), 'C': x}
        return np.column_stack([col[n] for n in names])

    def parameter_columns(self, names):
        return list(range(len(names))) if all(n in self.NAMES for n in names) else None


class _DictLine:
    """Multi-curve (dict-x) a*x + b, for the dict-x downgrade."""

    def __init__(self, x=0, a=2.5, b=0.3):
        self.x = x
        self.a, self.b = a, b
        self.__mpar__ = {}
        self.choices = {}
        self.filepaths = {}
        self.__fit__ = False
        self.output_params = {'scaler_parameters': {}}
        self.init_params()

    def init_params(self):
        from lmfit import Parameters
        self.params = Parameters()
        self.params.add('a', value=self.a, vary=0, min=-np.inf, max=np.inf)
        self.params.add('b', value=self.b, vary=0, min=-np.inf, max=np.inf)

    def y(self):
        return {k: self.a * np.asarray(v, float) + self.b for k, v in self.x.items()}


def _s_fit(x, y, yerr, cov=None, model=None, names=('a', 'b'), mask=None):
    from Fit_Routines import Fit
    from validate_joint_gls import Line
    f = Fit(model or (lambda: Line(a=2.5, b=0.3)), x, y=y, yerr=yerr, mask=mask)
    for nm in names:
        f.fit_params[nm].vary = True
    if cov is not None:
        f.attach_covariance(cov)
    return f


def _s_run(f, sc, xmin=None, xmax=None, **kw):
    x = f.x if not isinstance(f.x, dict) else list(f.x.values())[0]
    lo = x[0] if xmin is None else xmin
    hi = x[-1] if xmax is None else xmax
    return f.perform_fit(lo, hi, fit_scale=sc, fit_method=kw.pop('fit_method', 'leastsq'),
                         maxiter=kw.pop('maxiter', 2000), **kw)


def section_s1(cc):
    from validate_joint_gls import rel
    X, E, ya, yb, cov = _j_data()
    for sc in ('Linear', 'Log'):
        jf, _ = _j_fit([('A', ya, cov)], sc)
        f = _s_fit(X, ya, E * np.ones_like(X), cov=cov)
        rep, _ = _s_run(f, sc)
        dp = max(rel(f.result.params[nm].value, jf.result.params['d0_' + nm].value)
                 for nm in ('a', 'b'))
        check('S1 (%s) Fit params == one-dataset JointFit to 1e-8' % sc, dp < 1e-8,
              'max rel=%.2e' % dp)
        dc = rel(f.result.chisqr, jf.result.chisqr)
        check('S1 (%s) Fit chi2 == one-dataset JointFit to 1e-10' % sc, dc < 1e-10,
              'fit=%.12e joint=%.12e rel=%.2e' % (f.result.chisqr, jf.result.chisqr, dc))
        de = max(rel(f.result.params[nm].stderr, jf.result.params['d0_' + nm].stderr)
                 for nm in ('a', 'b'))
        check('S1 (%s) stderr == JointFit to 1e-6 (absolute, scale_covar off)' % sc,
              de < 1e-6 and f.fitter.scale_covar is False, 'max rel=%.2e' % de)
        check('S1 (%s) cov_info rounds/converged == JointFit' % sc,
              f.cov_info.get('rounds') == jf.cov_info.get('rounds') and f.cov_info.get('rounds', 0) >= 1
              and f.cov_info.get('converged') == jf.cov_info.get('converged')
              and f.cov_info.get('mode') == 'model' and f.cov_info.get('scale') == sc,
              '%s vs %s' % (f.cov_info, jf.cov_info))
        check('S1 (%s) report: Covariance block, chi2_red line, not degraded' % sc,
              'Covariance:' in rep and 'A.cov.json' in rep and 'chi2_red =' in rep
              and not rep.startswith('DEGRADED'), ascii(rep[-500:]))
        check('S1 (%s) chi2_stat_for_ci -> absolute chisqr' % sc,
              f.chi2_stat_for_ci() == ('chisqr', f.result.chisqr), str(f.chi2_stat_for_ci()))


def _s2_data(cc):
    rng = np.random.default_rng(11)
    x = np.linspace(0.1, 3.0, 36)
    m = _ExpModel(x=x, A=5.0, k=1.3, B=0.5, C=0.2)
    y0 = m.y()
    e = 0.02 * y0
    y = y0 + e * rng.standard_normal(len(x))
    n = len(x)
    w = np.zeros((n, 2))
    w[x <= 1.5, 0] = 1.0
    w[x > 1.5, 1] = 1.0
    terms = [cc.CovTerm('stitch', 'multiplicative', np.array([[4e-4, 1e-4], [1e-4, 9e-4]]), w,
                        ['r0', 'r1'], 'dataset'),
             cc.CovTerm('bkg', 'additive', np.array([[1e-4]]), np.ones((n, 1)), None, 'dataset')]
    return x, y, e, cc.DatasetCovariance(x.copy(), e.copy(), terms, y.copy(), source='S2.cov.json',
                                         loader='xmodfit-covariance-v1')


def section_s2(cc):
    x, y, e, cov = _s2_data(cc)
    names = list(_ExpModel.NAMES)
    for sc in ('Linear', 'Log'):
        f = _s_fit(x, y, e, cov=cov, model=lambda: _ExpModel(A=4.0, k=1.0, B=0.6, C=0.3),
                   names=names)
        check('S2 (%s) can_jac accepts the harness model' % sc, f.can_jac(f.fit_params, sc))
        _s_run(f, sc)
        check('S2 (%s) the fit used the analytic Jacobian' % sc, 'Dfun' in f.fitter.kws)
        base = f.result.params.copy()
        snap = {nm: base[nm].value for nm in names}

        def pset(vals):
            p = base.copy()
            for nm, v in vals.items():
                p[nm].value = v
            return p
        J = f.residual_jac(pset(snap), sc)
        Jfd = np.zeros_like(J)
        for j, nm in enumerate(names):
            h = 1e-6 * max(abs(snap[nm]), 1e-3)
            rp = f.residual(pset(dict(snap, **{nm: snap[nm] + h})), sc)
            rm = f.residual(pset(dict(snap, **{nm: snap[nm] - h})), sc)
            Jfd[:, j] = (rp - rm) / (2 * h)
        err = np.max(np.abs(J - Jfd)) / np.max(np.abs(J))
        check('S2 (%s) whitened residual_jac == central FD of whitened residual (< 1e-6)' % sc,
              J.shape == Jfd.shape and err < 1e-6, 'shape %s, max rel err %.2e' % (J.shape, err))


def section_s3(cc):
    X, E, ya, yb, cov = _j_data()
    ee = E * np.ones_like(X)
    f = _s_fit(X, ya, ee, cov=cov)
    check('S3 attach_covariance stores it', f.cov is cov)
    f.set_x(X, y=ya, yerr=ee)
    check('S3 set_x without cov clears the covariance', f.cov is None)
    f0 = _s_fit(X, ya, ee)
    for sc in ('Linear', 'Log'):
        p = f0.fit_params.copy()
        r, r0 = f.residual(p, sc), f0.residual(p, sc)
        check('S3 (%s) residual after clearing == stock residual exactly' % sc,
              np.array_equal(r, r0), 'len %d vs %d' % (len(r), len(r0)))
    f.set_x(X, y=ya, yerr=ee, cov=cov)
    check('S3 set_x(cov=...) attaches', f.cov is cov)
    f.set_x(X, y=yb, yerr=ee)
    check('S3 moving to another dataset (set_x without cov) drops it', f.cov is None)
    try:
        f.set_x(X, y=ya * 1.01, yerr=ee, cov=cov)
        check('S3 set_x with a mismatching v1 covariance refuses', False, 'no error')
    except cc.CovarianceError as ex:
        check('S3 set_x with a mismatching v1 covariance refuses, naming y',
              'y mismatch' in str(ex) and f.cov is None, str(ex))


def _s4_setup(cc):
    X, E, ya, yb, cov = _j_data()
    y = ya.copy()
    y[8] = -0.05                                     # y <= 0 inside the window (Log)
    stitch = cov.terms[0]                            # multiplicative only: C(model) == C(data)
    c4 = cc.DatasetCovariance(X.copy(), E * np.ones_like(X), [stitch], y.copy(),
                              source='S4.cov.json', loader='xmodfit-covariance-v1')
    mask = np.ones(len(X), bool)
    mask[[4, 11, 25]] = False                        # three interior points
    return X, E * np.ones_like(X), y, c4, mask


def _s4_expected(X, xmax, mask, y):
    i1 = int(np.where(X <= xmax)[0][-1]) + 1
    return np.array([i for i in range(0, i1) if mask[i] and y[i] > 0])


def section_s4(cc):
    from validate_joint_gls import rel
    X, ee, y, c4, mask = _s4_setup(cc)
    xmax = 1.5                                       # region 2 is x > 1.0
    full, _ = cc.assemble([cc.Block(c4, y, ee, y)], 'Log')
    f = _s_fit(X, y, ee, cov=c4, mask=mask)
    try:
        _s_run(f, 'Log', xmax=xmax)
        ok = True
    except Exception as ex:
        ok = False
        check('S4 window + mask + y <= 0 in Log: fit completes', False, repr(ex))
    if not ok:
        return
    check('S4 window + mask + y <= 0 in Log: fit completes', f.result is not None)
    act = _s4_expected(X, xmax, mask, y)
    L = f._cov_cache['L']
    dev = np.max(np.abs(L @ L.T - full[np.ix_(act, act)])) if L.shape[0] == len(act) else np.inf
    check('S4 factorised C == full Log C restricted to the active indices (1e-14)',
          dev < 1e-14, 'L %s, expected %d active, dev %.3g' % (L.shape, len(act), dev))
    check('S4 window really cuts region 2 and the mask is inside it',
          X[act[-1]] > 1.0 and f.imax < len(X) - 1 and not mask[25] and 25 < f.imax)
    chi2_fit = f.result.chisqr
    i0, i1 = f.imin, f.imax + 1
    f.set_x(X[i0:i1], y=y[i0:i1], yerr=ee[i0:i1], mask=mask[i0:i1],
            cov=c4.subset(np.arange(i0, i1)))
    r = f.residual(f.result.params, 'Log')
    d = rel(float(np.sum(r ** 2)), chi2_fit)
    check('S4 update_plot pre-sliced call (set_x + cov.subset + residual) == fit chi2 (1e-10)',
          d < 1e-10 and len(r) == len(act), 'rel %.2e, len %d vs %d' % (d, len(r), len(act)))
    f.set_x(X, y=y, yerr=ee, mask=mask, cov=c4)
    m2 = mask.copy()
    m2[[4, 11]] = True
    m2[[2, 14, 17, 30]] = False
    _s_run(f, 'Log', xmax=xmax, mask=m2)
    act2 = _s4_expected(X, xmax, m2, y)
    L = f._cov_cache['L']
    dev = np.max(np.abs(L @ L.T - full[np.ix_(act2, act2)])) if L.shape[0] == len(act2) else np.inf
    check('S4 mask change refactorises: new size and == restricted C (1e-14)',
          len(act2) != len(act) and dev < 1e-14,
          'L %s, expected %d, dev %.3g' % (L.shape, len(act2), dev))


def _first(rep):
    return rep.splitlines()[0] if rep else ''


def section_s5(cc):
    from validate_joint_gls import rel, K2, SIG2
    X, E, ya, yb, cov = _j_data()
    ee = E * np.ones_like(X)
    # w/o error scales: ignored, residual == stock
    for sc in ('Linear w/o error', 'Log w/o error'):
        f = _s_fit(X, ya, ee, cov=cov)
        f0 = _s_fit(X, ya, ee)
        rep, _ = _s_run(f, sc)
        _s_run(f0, sc)
        p = f0.result.params
        check('S5 %s: residual == stock residual exactly' % sc,
              np.array_equal(f.residual(p, sc), f0.residual(p, sc)))
        check('S5 %s: fit == stock fit' % sc, f.result.chisqr == f0.result.chisqr)
        check('S5 %s: warning + DEGRADED FIT first line naming the ignored covariance' % sc,
              any('ignored' in w for w in f.warnings) and _first(rep).startswith('DEGRADED FIT:')
              and 'ignored' in _first(rep), _first(rep))
        check('S5 %s: chi2_stat_for_ci stays redchi' % sc,
              f.chi2_stat_for_ci()[0] == 'redchi')
    # dict-x
    xd = {'c1': X, 'c2': X}
    f = _s_fit(xd, {'c1': ya, 'c2': yb}, {'c1': ee, 'c2': ee}, model=lambda: _DictLine())
    f.attach_covariance(cov)
    f0 = _s_fit(xd, {'c1': ya, 'c2': yb}, {'c1': ee, 'c2': ee}, model=lambda: _DictLine())
    try:
        rep, _ = _s_run(f, 'Linear')
        _s_run(f0, 'Linear')
        check('S5 dict-x: covariance stored, fit == stock fit',
              f.cov is cov and f.result.chisqr == f0.result.chisqr)
        check('S5 dict-x: warning + DEGRADED FIT first line',
              any('dict-x' in w for w in f.warnings) and 'dict-x' in _first(rep)
              and _first(rep).startswith('DEGRADED FIT:'), _first(rep))
    except Exception as ex:
        check('S5 dict-x: covariance stored, fit == stock fit', False, repr(ex))
    # x changed after attach: v1 -> no covariance at all
    f = _s_fit(X, ya, ee, cov=cov)
    f.x = X * 1.01
    rep, _ = _s_run(f, 'Linear')
    f0 = _s_fit(X * 1.01, ya, ee)
    _s_run(f0, 'Linear')
    check('S5 v1 x changed: fit == stock fit without the covariance',
          f.result.chisqr == f0.result.chisqr and f.chi2_stat_for_ci()[0] == 'redchi')
    check('S5 v1 x changed: warning + DEGRADED FIT naming the mismatch',
          _first(rep).startswith('DEGRADED FIT:') and 'x mismatch' in _first(rep), _first(rep))
    # legacy: fallback is y_corr with diag sigma_meas^2
    leg = cc.from_legacy_meta(dict(y_corr=ya, sigma_meas=ee, k_index=K2, Sigma_logc=SIG2),
                              X, 'leg.npz', 'legacy-npz')
    f = _s_fit(X, 0.9 * ya, 2 * ee, cov=leg)
    f.x = X * 1.01
    rep, _ = _s_run(f, 'Linear')
    f0 = _s_fit(X * 1.01, ya, ee)
    _s_run(f0, 'Linear')
    d = rel(f.result.chisqr, f0.result.chisqr)
    dp = max(rel(f.result.params[nm].value, f0.result.params[nm].value) for nm in ('a', 'b'))
    check('S5 legacy x changed: fit == stock fit of y_corr with sigma_meas (1e-10)',
          d < 1e-10 and dp < 1e-8, 'chi2 rel %.2e, params rel %.2e' % (d, dp))
    check('S5 legacy x changed: warning + DEGRADED FIT, no correlated terms in the report',
          _first(rep).startswith('DEGRADED FIT:') and 'x mismatch' in _first(rep)
          and 'no terms' in rep, _first(rep))
    # model rounds hit the limit
    w = cov.terms[0].weights
    big = cc.DatasetCovariance(X.copy(), ee.copy(),
                               [cc.CovTerm('stitch', 'multiplicative',
                                           np.array([[0.04, 0.0], [0.0, 0.09]]), w, ['r0', 'r1'])],
                               ya.copy(), source='big.cov.json')
    f = _s_fit(X, ya, ee, cov=big)
    f.fit_params['a'].value, f.fit_params['b'].value = 0.5, 5.0
    f.cov_max_rounds = 1
    rep, _ = _s_run(f, 'Linear')
    check('S5 round limit: fit completes, not converged, last result kept',
          f.result is not None and f.cov_info.get('rounds') == 1
          and f.cov_info.get('converged') is False, str(f.cov_info))
    check('S5 round limit: warning + DEGRADED FIT',
          any('did not converge' in w for w in f.warnings)
          and _first(rep).startswith('DEGRADED FIT:') and 'converge' in _first(rep), _first(rep))
    # indefinite term -> eigenvalue floor
    bad = cc.DatasetCovariance(X.copy(), ee.copy(),
                               [cc.CovTerm('bad', 'multiplicative',
                                           np.array([[0.01, 0.02], [0.02, 0.01]]), w, None)],
                               ya.copy(), source='bad.cov.json')
    f = _s_fit(X, ya, ee, cov=bad)
    try:
        rep, _ = _s_run(f, 'Linear', covariance_mode='data')
        check('S5 indefinite term: fit completes, floor warning, DEGRADED FIT',
              any('not positive definite' in w for w in f.warnings)
              and _first(rep).startswith('DEGRADED FIT:')
              and 'not positive definite' in _first(rep), _first(rep))
        check('S5 indefinite term: report jitter/floor line filled',
              'jitter/floor: none' not in rep)
    except Exception as ex:
        check('S5 indefinite term: fit completes, floor warning, DEGRADED FIT', False, repr(ex))
    # emcee with emcee_cores=4: serial (workers=1 for sampling and the seed scan)
    import lmfit
    import Fit_Routines as FR
    seen = []

    class _Spy(lmfit.Minimizer):
        def __init__(self, *a, **k):
            seen.append(('init', k.get('workers', 'absent')))
            lmfit.Minimizer.__init__(self, *a, **k)

        def minimize(self, *a, **k):
            if k.get('method', a[0] if a else None) == 'emcee':
                seen.append(('minimize', k.get('workers', 'absent')))
            return lmfit.Minimizer.minimize(self, *a, **k)
    f = _s_fit(X, ya, ee, cov=cov)
    _s_run(f, 'Linear')
    orig = FR.Minimizer
    FR.Minimizer = _Spy
    try:
        rep, _ = _s_run(f, 'Linear', fit_method='emcee', emcee_walkers=8, emcee_steps=5,
                        emcee_cores=4)
        ws = [v for k, v in seen]
        check('S5 emcee cores=4 with a covariance: minimiser received workers=1 throughout',
              len(seen) >= 2 and all(v == 1 for v in ws), str(seen))
        check('S5 emcee: warning + DEGRADED FIT naming serial sampling',
              any('serial' in w for w in f.warnings) and _first(rep).startswith('DEGRADED FIT:')
              and 'serial' in _first(rep), _first(rep))
        check('S5 emcee: C frozen at the best-fit model, reported',
              f.cov_info.get('mcmc_frozen') == 'model' and 'C frozen for the run' in rep,
              str(f.cov_info))
    except Exception as ex:
        check('S5 emcee cores=4 with a covariance: minimiser received workers=1 throughout',
              False, repr(ex))
    finally:
        FR.Minimizer = orig


def section_s6(cc):
    X, E, ya, yb, cov = _j_data()
    ee = E * np.ones_like(X)
    base = {}
    for sc in ('Linear', 'Log', 'Linear w/o error', 'Log w/o error'):
        fa = _s_fit(X, ya, ee)                      # never saw a covariance
        rep, _ = _s_run(fa, sc)
        base[sc] = (rep, {n: p.value for n, p in fa.result.params.items()}, fa.result.chisqr)
    for sc, (rep_a, pa, ca) in base.items():
        fb = _s_fit(X, ya, ee, cov=cov)
        fb.set_x(X, y=ya, yerr=ee, cov=None)
        rep_b, _ = _s_run(fb, sc)
        pb = {n: p.value for n, p in fb.result.params.items()}
        check('S6 (%s) attached+cleared == never attached: params, chi2, report bit-for-bit' % sc,
              pa == pb and ca == fb.result.chisqr and rep_a == rep_b and fb.warnings == [],
              'chi2 %r vs %r' % (ca, fb.result.chisqr))
        # stronger: a covariance fit first, then cleared and refitted from the same start
        fc = _s_fit(X, ya, ee, cov=cov)
        _s_run(fc, 'Linear')
        fc.set_x(X, y=ya, yerr=ee)
        for nm, v in (('a', 2.5), ('b', 0.3)):
            fc.fit_params[nm].value = v
            fc.params[nm] = v
        rep_c, _ = _s_run(fc, sc)
        pc = {n: p.value for n, p in fc.result.params.items()}
        check('S6 (%s) after a covariance fit + clear: identical to never attached' % sc,
              pa == pc and ca == fc.result.chisqr and rep_a == rep_c
              and fc.chi2_stat_for_ci()[0] == 'redchi',
              'chi2 %r vs %r' % (ca, fc.result.chisqr))


def section_s7(cc):
    """GUI-driven Fit state (one Fit moved between datasets)."""
    from validate_joint_gls import K2, SIG2
    X, E, ya, yb, cov = _j_data()
    ee = E * np.ones_like(X)
    # (a) set_x to another dataset resets the report state of the covariance fit
    f = _s_fit(X, ya, ee, cov=cov)
    _s_run(f, 'Linear')
    f.set_x(X, y=yb, yerr=ee)
    st = f.chi2_stat_for_ci()[0]
    try:
        rep = f._report()
    except Exception as ex:
        rep = 'raised %r' % ex
    check('S7a set_x to another dataset: cov_info, warnings and report reset',
          f.cov_info == {} and f.warnings == []
          and 'Covariance:' not in rep and not rep.startswith('raised'),
          'cov_info=%s warnings=%s' % (f.cov_info, f.warnings))
    _s_run(f, 'Linear')                               # B's own fit, no covariance
    check('S7a the CI statistic follows the result: chisqr for the covariance fit (even '
          'after set_x), redchi for the next fit without one',
          st == 'chisqr' and f.chi2_stat_for_ci()[0] == 'redchi',
          'after set_x %s, after B fit %s' % (st, f.chi2_stat_for_ci()[0]))
    # (b) the cached L belongs to the active rows, not just to their count
    f = _s_fit(X, ya, ee, cov=cov)
    p = f.fit_params.copy()
    f.imin, f.imax = 0, 19
    f.residual(p, 'Linear')                           # builds and caches L on rows 0..19
    f.imin, f.imax = 10, 29                           # same count, different rows
    r = f.residual(p, 'Linear')
    g = _s_fit(X, ya, ee, cov=cov)
    g.imin, g.imax = 10, 29
    r0 = g.residual(p, 'Linear')
    check('S7b same-length window on other rows refactorises (== fresh Fit, 1e-12)',
          len(r) == len(r0) and np.max(np.abs(r - r0)) < 1e-12,
          'max dev %.3g' % (np.max(np.abs(r - r0)) if len(r) == len(r0) else np.inf))
    # (c) a legacy dict / DatasetCovariance on dict-x data downgrades, never raises
    xd = {'c1': X, 'c2': X}
    leg = dict(y_corr=ya, sigma_meas=ee, k_index=K2, Sigma_logc=SIG2)
    for lab, c in (('legacy dict', leg), ('DatasetCovariance', cov)):
        f = _s_fit(xd, {'c1': ya, 'c2': yb}, {'c1': ee, 'c2': ee}, model=lambda: _DictLine())
        try:
            f.attach_covariance(c)
            rep, _ = _s_run(f, 'Linear')
            ok = (any('dict-x' in w for w in f.warnings)
                  and _first(rep).startswith('DEGRADED FIT:') and 'dict-x' in _first(rep))
            msg = _first(rep)
        except Exception as ex:
            ok, msg = False, repr(ex)
        check('S7c %s on dict-x data: downgrade warning, no exception' % lab, ok, msg)
    # (d) model-mode emcee freezes C only at a result that belongs to these data
    f = _s_fit(X, yb, ee)
    _s_run(f, 'Linear')                               # dataset B, no covariance
    f.set_x(X, y=ya, yerr=ee, cov=cov)                # move to dataset A (with covariance)
    try:
        rep, _ = _s_run(f, 'Linear', fit_method='emcee', emcee_walkers=8, emcee_steps=5)
        check('S7d emcee after a fit of OTHER data: C frozen in data mode, with a warning',
              f.cov_info.get('mcmc_frozen') == 'data'
              and any('other data' in w for w in f.warnings)
              and 'other data' in _first(rep), '%s | %s' % (f.cov_info, _first(rep)))
    except Exception as ex:
        check('S7d emcee after a fit of OTHER data: C frozen in data mode, with a warning',
              False, repr(ex))
    f = _s_fit(X, ya, ee, cov=cov)
    _s_run(f, 'Linear')                               # a covariance fit of A itself
    f.set_x(X[:30], y=ya[:30], yerr=ee[:30], cov=cov.subset(np.arange(30)))
    f.set_x(X, y=ya, yerr=ee, cov=cov)                # GUI round trip (update_plot, doFit)
    try:
        _s_run(f, 'Linear', fit_method='emcee', emcee_walkers=8, emcee_steps=5)
        check('S7d emcee after a covariance fit of the same data: C frozen at the model',
              f.cov_info.get('mcmc_frozen') == 'model', str(f.cov_info))
    except Exception as ex:
        check('S7d emcee after a covariance fit of the same data: C frozen at the model',
              False, repr(ex))


# ------------------------------------------------ final review (COV final) ----
def _f_legacy(cc, x_cov=None):
    """Raw stepped line, and a legacy covariance whose y_corr is 1.3 x raw above x = 1
    (final review I1's case: the corrected and the raw data differ)."""
    from validate_joint_gls import X, E, K2, SIG2
    rng = np.random.default_rng(7)
    ytrue = 3.0 * X + 0.5
    ycorr = ytrue + E * rng.standard_normal(len(X))
    raw = np.where(X > 1.0, ycorr / 1.3, ycorr)
    ee = E * np.ones_like(X)
    meta = dict(y_corr=ycorr, sigma_meas=ee, k_index=K2, Sigma_logc=SIG2)
    leg = cc.from_legacy_meta(meta, X if x_cov is None else x_cov, 'leg.npz', 'legacy-npz')
    return X, ee, raw, ycorr, leg


def section_f1(cc):
    """I1: a legacy covariance's downgrade fits y_corr with sigma_meas in Fit and JointFit."""
    from Joint_Fit_Routines import JointFit
    from validate_joint_gls import rel
    X, ee, raw, ycorr, leg = _f_legacy(cc)
    for sc in ('Linear', 'Linear w/o error', 'Log w/o error'):
        f = _s_fit(X, raw, 2 * ee, cov=leg)
        rep, _ = _s_run(f, sc)
        jf, jrep = _j_fit([('A', raw, leg)], sc)
        ref = _s_fit(X, ycorr, ee)                    # the corrected data, no covariance
        _s_run(ref, sc)
        dj = max(rel(f.result.params[n].value, jf.result.params['d0_' + n].value)
                 for n in ('a', 'b'))
        dr = max(rel(f.result.params[n].value, ref.result.params[n].value) for n in ('a', 'b'))
        check('F1 legacy (%s): Fit == one-dataset JointFit (1e-6)' % sc, dj < 1e-6,
              'Fit a=%.6g JointFit a=%.6g rel %.2e' % (f.result.params['a'].value,
                                                    jf.result.params['d0_a'].value, dj))
        if sc != 'Linear':
            check('F1 legacy (%s): both fit y_corr (== stock fit of y_corr, 1e-6)' % sc,
                  dr < 1e-6, 'rel %.2e' % dr)
            check('F1 legacy (%s): the downgrade line says the corrected y is fitted' % sc,
                  'corrected y' in _first(rep) and 'corrected y' in _first(jrep),
                  '%s | %s' % (_first(rep), _first(jrep)))
    # JointFit x mismatch on a legacy covariance of the same length: y_corr + sigma_meas
    X, ee, raw, ycorr, leg = _f_legacy(cc, x_cov=_f_legacy(cc)[0] * 1.01)
    jf = JointFit()
    jf.add_dataset('A', func=_j_line(), x=X, y=raw, yerr=2 * ee, cov=leg)
    jf.build_master_params()
    jrep, _ = jf.perform_fit(X[0], X[-1], fit_scale='Linear', fit_method='leastsq', maxiter=2000)
    f = _s_fit(X * 1.01, raw, 2 * ee, cov=leg)
    f.x = X                                          # Fit's S5 'legacy x changed' row
    rep, _ = _s_run(f, 'Linear')
    ref = _s_fit(X, ycorr, ee)
    _s_run(ref, 'Linear')
    dj = max(rel(f.result.params[n].value, jf.result.params['d0_' + n].value) for n in ('a', 'b'))
    dr = max(rel(jf.result.params['d0_' + n].value, ref.result.params[n].value)
             for n in ('a', 'b'))
    check('F1 legacy x mismatch: JointFit fits y_corr with sigma_meas (== stock fit of y_corr, '
          '1e-6) and == Fit', dr < 1e-6 and dj < 1e-6, 'vs ref %.2e, vs Fit %.2e' % (dr, dj))
    check('F1 legacy x mismatch: JointFit DEGRADED FIT names the mismatch and the corrected y',
          _first(jrep).startswith('DEGRADED FIT:') and 'x mismatch' in _first(jrep)
          and 'corrected y' in _first(jrep), _first(jrep))
    # dict-x with a legacy covariance: the report says the uncorrected curves are fitted
    X, ee, raw, ycorr, leg = _f_legacy(cc)
    f = _s_fit({'c1': X, 'c2': X}, {'c1': raw, 'c2': raw}, {'c1': ee, 'c2': ee},
               model=lambda: _DictLine())
    f.attach_covariance(leg)
    rep, _ = _s_run(f, 'Linear')
    check('F1 dict-x + legacy covariance: DEGRADED FIT says the uncorrected y is fitted',
          'dict-x' in _first(rep) and 'uncorrected' in _first(rep), _first(rep))


def section_f2(cc):
    """M6: a legacy dict without SF_LIST shares Sigma_logc with an npz that has SF_LIST."""
    from validate_joint_gls import X, E, K2, SIG2
    ee = E * np.ones_like(X)
    y = 3.0 * X + 0.5
    no_sf = cc.from_legacy_meta(dict(y_corr=y, sigma_meas=ee, k_index=K2, Sigma_logc=SIG2),
                                X, '<dict>', 'legacy-dict')
    with_sf = cc.from_legacy_meta(dict(y_corr=y, sigma_meas=ee, k_index=K2, Sigma_logc=SIG2,
                                       SF_LIST=np.array([1.0, 10.0])), X, 'b.npz', 'legacy-npz')
    check('F2 legacy dict without SF_LIST: attenuator_cal labels are None',
          no_sf.terms[0].labels is None, str(no_sf.terms[0].labels))
    bl = [cc.Block(no_sf, y, ee, y, name='A'), cc.Block(with_sf, y, ee, y, name='B')]
    C, warn = cc.assemble(bl, 'Linear')
    n = len(X)
    check('F2 no SF_LIST + SF_LIST, same Sigma_logc: shared (off-block nonzero), no warning',
          warn == [] and np.max(np.abs(C[:n, n:])) > 0, str(warn))
    other = cc.from_legacy_meta(dict(y_corr=y, sigma_meas=ee, k_index=K2, Sigma_logc=SIG2,
                                     SF_LIST=np.array([1.0, 3.0])), X, 'c.npz', 'legacy-npz')
    C, warn = cc.assemble([cc.Block(with_sf, y, ee, y, name='B'),
                           cc.Block(other, y, ee, y, name='C')], 'Linear')
    check('F2 both carry real labels that differ: still private, with a warning',
          len(warn) == 1 and np.max(np.abs(C[:n, n:])) == 0.0, str(warn))
    C, warn = cc.assemble([cc.Block(no_sf, y, ee, y, name='A'),
                           cc.Block(with_sf, y, ee, y, name='B'),
                           cc.Block(other, y, ee, y, name='C')], 'Linear')
    check('F2 None + two different real labels: compared pairwise, private with a warning',
          len(warn) == 1 and np.max(np.abs(C[:n, n:])) == 0.0, str(warn))
    k3 = np.array([[4e-4, 0, 0], [0, 4e-4, 0], [0, 0, 4e-4]])
    t3 = cc.CovTerm('attenuator_cal', 'multiplicative', k3, np.eye(n, 3), None, 'shared')
    d3 = cc.DatasetCovariance(X, ee, [t3], None, y, 'd.npz', 'legacy-npz')
    C, warn = cc.assemble([cc.Block(no_sf, y, ee, y, name='A'),
                           cc.Block(d3, y, ee, y, name='D')], 'Linear')
    check('F2 labels None on one side: K and cov still compared (K 2 vs 3 -> private)',
          len(warn) == 1 and np.max(np.abs(C[:n, n:])) == 0.0, str(warn))


def section_f3(cc):
    """Duplicate term names: refused at load; assemble never counts a duplicate once."""
    with open(GOOD) as fh:
        doc = json.load(fh)
    doc['terms'].append(copy.deepcopy(doc['terms'][0]))
    tmp = tempfile.mkdtemp()
    try:
        p = os.path.join(tmp, 'dup.cov.json')
        with open(p, 'w') as fh:
            json.dump(doc, fh)
        try:
            cc.load_covariance(p)
            check('F3 v1 with two terms of one name refused, naming the term', False, 'no error')
        except cc.CovarianceError as e:
            check('F3 v1 with two terms of one name refused, naming the term',
                  'duplicate' in str(e) and "'stitch'" in str(e), str(e))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    from validate_joint_gls import X, E
    n = len(X)
    ee = E * np.ones_like(X)
    y = 3.0 * X + 0.5
    w = np.ones((n, 1))
    t = cc.CovTerm('s', 'multiplicative', np.array([[1e-3]]), w, None, 'shared')
    d = cc.DatasetCovariance(X, ee, [t, cc.CovTerm('s', 'multiplicative', np.array([[2e-3]]),
                                                   w, None, 'shared')], y)
    try:
        cc.assemble([cc.Block(d, y, ee, y, name='A')], 'Linear')
        check('F3 assemble: a block with two shared terms of one name raises', False,
              'assembled silently')
    except cc.CovarianceError as e:
        check('F3 assemble: a block with two shared terms of one name raises', "'s'" in str(e),
              str(e))


def _abort_after(fit, ncalls):
    """Make ``fit`` see a user Stop after ``ncalls`` residual evaluations."""
    seen = [0]

    def slot(*a):
        seen[0] += 1
        if seen[0] >= ncalls:
            fit.fit_abort = True
    fit.functionCalled.connect(slot)


def section_f4(cc):
    """Aborted outer iteration: cov_info and the report say aborted, not converged."""
    X, E, ya, yb, cov = _j_data()
    ee = E * np.ones_like(X)
    f = _s_fit(X, ya, ee, cov=cov)
    f.fit_params['a'].value, f.fit_params['b'].value = 0.5, 5.0
    _abort_after(f, 3)
    rep, _ = _s_run(f, 'Linear')
    check('F4 Fit aborted during outer iteration: cov_info aborted, not converged',
          f.cov_info.get('aborted') is True and f.cov_info.get('converged') is False,
          str(f.cov_info))
    check('F4 Fit aborted: the report says aborted, never "(converged)"',
          'aborted' in rep and '(converged)' not in rep, ascii(rep[-700:]))
    from Joint_Fit_Routines import JointFit
    jf = JointFit()
    jf.add_dataset('A', func=_j_line(a=0.5, b=5.0), x=X, y=ya, yerr=ee, cov=cov)
    jf.build_master_params()
    _abort_after(jf, 3)
    rep, _ = jf.perform_fit(X[0], X[-1], fit_scale='Linear', fit_method='leastsq', maxiter=2000)
    check('F4 JointFit aborted during outer iteration: cov_info aborted, not converged; report',
          jf.cov_info.get('aborted') is True and jf.cov_info.get('converged') is False
          and 'aborted' in rep and '(converged)' not in rep, str(jf.cov_info))
    f = _s_fit(X, ya, ee, cov=cov)
    rep, _ = _s_run(f, 'Linear')
    check('F4 a fit that is not aborted: converged, no aborted key',
          f.cov_info.get('converged') is True and 'aborted' not in f.cov_info
          and 'aborted' not in rep, str(f.cov_info))


def section_f5(cc):
    """M4: JointFit model-mode MCMC freezes C only at a result of these data and ranges;
    pending_warnings reach the next fit's report (run_joint_emcee's mode note)."""
    X, E, ya, yb, cov = _j_data()
    jf, _ = _j_fit([('A', ya, cov), ('B', yb, None)], 'Linear')
    try:
        rep, _ = jf.perform_fit(X[3], X[-1], fit_scale='Linear', fit_method='emcee',
                                emcee_walkers=16, emcee_steps=5, emcee_cores=1)
        check('F5 JointFit emcee on other ranges than the fit: C frozen in data mode, warned',
              jf.cov_info.get('mcmc_frozen') == 'data' and 'other data' in _first(rep),
              '%s | %s' % (jf.cov_info, _first(rep)))
    except Exception as e:
        check('F5 JointFit emcee on other ranges than the fit: C frozen in data mode, warned',
              False, repr(e))
    jf, _ = _j_fit([('A', ya, cov), ('B', yb, None)], 'Linear')
    jf.pending_warnings = ['a note for the next fit']
    rep, _ = jf.perform_fit(X[0], X[-1], fit_scale='Linear', fit_method='leastsq', maxiter=2000)
    check('F5 JointFit pending_warnings reach the next report once',
          'a note for the next fit' in rep and not getattr(jf, 'pending_warnings', None))
    rep, _ = jf.perform_fit(X[0], X[-1], fit_scale='Linear', fit_method='leastsq', maxiter=2000)
    check('F5 ... and not the one after', 'a note for the next fit' not in rep)


def section_f6(cc):
    """M1 (Ruling R2 changed): outside perform_fit, Fit reuses the last round's factor when
    the active rows match, so the displayed chi2 == result.chisqr in model mode too."""
    from validate_joint_gls import rel
    X, E, ya, yb, cov = _j_data()
    ee = E * np.ones_like(X)
    for sc in ('Linear', 'Log'):
        f = _s_fit(X, ya, ee, cov=cov)
        _s_run(f, sc, xmin=X[2], xmax=X[-3])
        check('F6 (%s) model mode iterated' % sc, f.cov_info.get('rounds', 0) >= 1, str(f.cov_info))
        i0, i1 = f.imin, f.imax + 1
        f.set_x(X[i0:i1], y=ya[i0:i1], yerr=ee[i0:i1], cov=cov.subset(np.arange(i0, i1)))
        r = f.residual(f.result.params, sc)
        d = rel(float(np.sum(r ** 2)), f.result.chisqr)
        check('F6 (%s) model mode: update_plot pre-sliced chi2 == result.chisqr (1e-10)' % sc,
              d < 1e-10, 'rel %.2e' % d)
    cny = cc.DatasetCovariance(X.copy(), cov.sigma_meas, cov.terms, None, source='A.cov.json')
    f = _s_fit(X, ya, ee, cov=cny)
    _s_run(f, 'Linear')
    f.set_x(X, y=yb, yerr=ee, cov=cny)               # other data on the same rows
    g = _s_fit(X, yb, ee, cov=cny)
    p = f.result.params
    try:
        r, r0 = f.residual(p, 'Linear'), g.residual(p, 'Linear')
        same = np.max(np.abs(r - r0)) < 1e-12
    except Exception as e:
        same = False
    check('F6 other data on the same rows: no reuse (== a fresh lazy build)', same)


def section_f7(cc):
    """M2: with a covariance the report says the numbers come from the whitened objective."""
    X, E, ya, yb, cov = _j_data()
    ee = E * np.ones_like(X)
    f = _s_fit(X, ya, ee, cov=cov)
    rep, _ = _s_run(f, 'Linear')
    jf, jrep = _j_fit([('A', ya, cov), ('B', yb, None)], 'Linear')
    check('F7 report (Fit and JointFit): a line saying chi-square and residuals are whitened',
          'whitened' in rep and 'whitened' in jrep, ascii(rep[-400:]))


def section_f8(cc):
    """M3: a joint fit inheriting a covariance whose single-fit mode differs warns."""
    from joint_fit_spec import JointFitSpec
    X, E, ya, yb, cov = _j_data()
    data = {nm: {'c': {'x': X, 'y': y, 'yerr': E * np.ones_like(X)}}
            for nm, y in (('A', ya), ('B', yb))}
    for single, joint, want in (('data', 'model', True), ('model', 'model', False)):
        spec = JointFitSpec()
        spec.add_dataset('A', model=_j_line())
        spec.add_dataset('B', model=_j_line())
        spec.covariance_mode = joint
        try:
            spec.inherit_covariances({'A': (cov, 'A.cov.json', None)}, modes={'A': single})
            jf = spec.compile(data)
            rep, _ = jf.perform_fit(X[0], X[-1], fit_scale='Linear', fit_method='leastsq',
                                    maxiter=2000)
            hit = any('single-fit' in w and "'%s'" % joint in w for w in jf.warnings)
            ok = hit == want and (('single-fit' in rep) == want)
            msg = str(jf.warnings)
        except Exception as e:
            ok, msg = False, repr(e)
        check('F8 inherited single-fit mode %s, joint mode %s: warning %s'
              % (single, joint, 'names the joint mode' if want else 'absent'), ok, msg)


REF375 = os.path.join(ROOT, 'handoff', '23-lss-reader2-audit', '375')
ON_REF = os.path.join(REF375, 'on_ref.cov.json')
OFF_REF = os.path.join(REF375, 'off_ref.cov.json')


def _c9_raises(fn, exc, words=()):
    """(ok, message): fn() raises exc and its message holds every word."""
    try:
        fn()
    except exc as e:
        return all(w in str(e) for w in words), '%s: %s' % (type(e).__name__, e)
    except Exception as e:
        return False, 'wrong exception %s: %s' % (type(e).__name__, e)
    return False, 'no error raised'


def section_c9(cc):
    """Optional covariance terms (spec 27 sections 3.1, 3.2 report lines, 5.1-5.6)."""
    from joint_fit_library import _enc, _dec
    names = lambda d: [t.name for t in d.terms]
    with open(ON_REF) as f:
        on_doc = json.load(f)
    with open(OFF_REF) as f:
        off_doc = json.load(f)

    # C9.1 default promotes an applied entry
    on = cc.load_covariance(ON_REF)
    off = cc.load_covariance(OFF_REF)
    off_all = cc.load_covariance(OFF_REF, optional='all')
    check('C9.1 on default: terms [stitch, between_scan]',
          names(on) == ['stitch', 'between_scan'], str(names(on)))
    raw = off_doc['optional_terms'][0]
    bs = on.terms[1] if len(on.terms) > 1 else None
    check('C9.1 on promoted between_scan == off offered entry exactly',
          bs is not None and bs.kind == raw['kind'] and bs.scope == raw['scope']
          and bs.labels == raw['labels']
          and np.array_equal(bs.cov, np.asarray(raw['cov'], float))
          and np.array_equal(bs.weights, np.asarray(raw['weights'], float)))
    check('C9.1 on promoted pair == off file stitch + offered entry (loaded with all)',
          len(off_all.terms) == 2 and bs is not None
          and np.array_equal(on.terms[0].weights, off_all.terms[0].weights)
          and np.array_equal(bs.cov, off_all.terms[1].cov)
          and np.array_equal(bs.weights, off_all.terms[1].weights))
    s_on, s_off = on.terms[0].cov, off.terms[0].cov
    rel = float(np.max(np.abs(s_on - s_off)) / np.max(np.abs(s_off)))
    check('C9.1 on stitch == off stitch within 1e-12 relative', rel <= 1e-12, '%.3g' % rel)
    if bs is not None:
        W = on.terms[0].weights
        want = W @ (on.terms[0].cov + bs.cov) @ W.T
        got = sum(t.weights @ t.cov @ t.weights.T for t in on.terms)
        e1 = float(np.max(np.abs(got - want)) / np.max(np.abs(want)))
        blk = cc.Block(on, on.y, on.sigma_meas, on.y, 'on')
        C, _ = cc.assemble([blk], 'Log')
        Cw = np.diag((on.sigma_meas / on.y) ** 2) + want
        e2 = float(np.max(np.abs(C - Cw)) / np.max(np.abs(Cw)))
        check('C9.1 sum_t W C_t W^T == W(stitch.cov + between_scan.cov)W^T (1e-12)',
              e1 <= 1e-12, '%.3g' % e1)
        check('C9.1 assemble (Log) == diag + W(stitch + between_scan)W^T (1e-12)',
              e2 <= 1e-12, '%.3g' % e2)
    else:
        check('C9.1 assembled Sigma', False, 'between_scan not promoted')
    prov = bs.provenance.get('optional') if bs is not None else None
    check('C9.1 provenance optional = {applied_by_producer True, included_by applied}',
          prov == {'applied_by_producer': True, 'included_by': 'applied'}, str(prov))
    check('C9.1 file provenance kept beside optional',
          bs is not None and bs.provenance.get('applied') is True and 'steps' in bs.provenance)
    check('C9.1 on optional_offered / optional_policy',
          getattr(on, 'optional_offered', None)
          == [{'name': 'between_scan', 'applied_by_producer': True, 'included': True}]
          and getattr(on, 'optional_policy', None) == 'applied',
          str(getattr(on, 'optional_offered', None)))
    rep = cc.report_block([('on', on)], {}, [], None)
    check('C9.1 report: promoted term line says optional, applied by the producer',
          any('term between_scan' in ln and 'optional, applied by the producer' in ln
              for ln in rep.splitlines()), ascii(rep))

    # C9.2 default does not promote an offered entry
    check('C9.2 off default: terms [stitch]', names(off) == ['stitch'], str(names(off)))
    check('C9.2 off optional_offered',
          getattr(off, 'optional_offered', None)
          == [{'name': 'between_scan', 'applied_by_producer': False, 'included': False}],
          str(getattr(off, 'optional_offered', None)))
    rep = cc.report_block([('off', off)], {}, [], None)
    check('C9.2 report: one line "optional term between_scan is available (not applied by '
          'the producer)"',
          rep.count('optional term between_scan is available (not applied by the producer)')
          == 1, ascii(rep))
    rep = cc.report_block([('on', on)], {}, [], None)
    check('C9.2 report on the on file has no "available" line', 'is available' not in rep)

    # C9.3 'all' and 'none'
    check("C9.3 'all' on off: two terms", names(off_all) == ['stitch', 'between_scan'],
          str(names(off_all)))
    check("C9.3 'all' provenance: not applied, included_by all",
          len(off_all.terms) == 2 and off_all.terms[1].provenance.get('optional')
          == {'applied_by_producer': False, 'included_by': 'all'})
    rep = cc.report_block([('off', off_all)], {}, [], None)
    check("C9.3 'all' report: optional, included at your request",
          any('term between_scan' in ln and 'optional, included at your request' in ln
              for ln in rep.splitlines()), ascii(rep))
    on_none = cc.load_covariance(ON_REF, optional='none')
    check("C9.3 'none' on on: [stitch]", names(on_none) == ['stitch'], str(names(on_none)))
    check("C9.3 'none' records policy and the excluded applied entry",
          getattr(on_none, 'optional_policy', None) == 'none'
          and getattr(on_none, 'optional_offered', None)
          == [{'name': 'between_scan', 'applied_by_producer': True, 'included': False}])
    rep = cc.report_block([('on', on_none)], {}, [], None)
    check("C9.3 'none' on an applied entry: no 'not applied' info line (warning is Task 2)",
          'is available' not in rep, ascii(rep))
    check("C9.3 'none' stitch equals the default's stitch",
          np.array_equal(on_none.terms[0].cov, on.terms[0].cov))

    # C9.4 names
    pick = cc.load_covariance(OFF_REF, optional=('between_scan',))
    check('C9.4 (between_scan,) promotes it', names(pick) == ['stitch', 'between_scan'],
          str(names(pick)))
    check('C9.4 policy stored as the tuple', pick.optional_policy == ('between_scan',)
          and pick.terms[1].provenance['optional']['included_by'] == ('between_scan',))
    lst = cc.load_covariance(OFF_REF, optional=['between_scan'])
    check('C9.4 a list becomes a tuple', lst.optional_policy == ('between_scan',),
          repr(lst.optional_policy))
    emp = cc.load_covariance(ON_REF, optional=())
    check('C9.4 () promotes nothing', names(emp) == ['stitch'] and emp.optional_policy == ())
    ok, msg = _c9_raises(lambda: cc.load_covariance(OFF_REF, optional=('nonesuch',)),
                         cc.CovarianceError, ('nonesuch', 'between_scan'))
    check('C9.4 (nonesuch,) raises CovarianceError naming between_scan', ok, msg)
    ok, msg = _c9_raises(lambda: cc.load_covariance(GOOD, optional=('between_scan',)),
                         cc.CovarianceError, ('between_scan',))
    check('C9.4 a name on a file without optional_terms raises CovarianceError', ok, msg)

    # C9.5 refusals (every entry validated, promoted or not)
    tmp = tempfile.mkdtemp()
    try:
        def write(name, doc):
            p = os.path.join(tmp, name + '.cov.json')
            with open(p, 'w') as f:
                json.dump(doc, f)
            return p

        def mutate(fn, base=off_doc):
            d = copy.deepcopy(base)
            fn(d)
            return d

        def ent(d):
            return d['optional_terms'][0]

        cases = [
            ('cov_shape', 'square', lambda d: ent(d).__setitem__(
                'cov', [[1e-4, 0, 0], [0, 1e-4, 0]])),
            ('not_psd', 'positive', lambda d: ent(d).__setitem__(
                'cov', [[1, 2, 0], [2, 1, 0], [0, 0, 1]])),
            ('no_applied', 'applied', lambda d: ent(d).pop('applied')),
            ('applied_str', 'applied', lambda d: ent(d).__setitem__('applied', 'yes')),
            ('no_name', 'name', lambda d: ent(d).pop('name')),
            ('not_list', 'optional_terms', lambda d: d.__setitem__('optional_terms',
                                                                    ent(d))),
            ('not_object', 'optional_terms', lambda d: d.__setitem__('optional_terms', [3])),
            ('empty_dict', 'optional_terms', lambda d: d.__setitem__('optional_terms', {})),
            ('empty_str', 'optional_terms', lambda d: d.__setitem__('optional_terms', '')),
            ('zero', 'optional_terms', lambda d: d.__setitem__('optional_terms', 0)),
            ('named_stitch', 'duplicate', lambda d: ent(d).__setitem__('name', 'stitch')),
            ('twice', 'duplicate', lambda d: d['optional_terms'].append(
                copy.deepcopy(ent(d)))),
            ('w_shape', 'weights', lambda d: ent(d).__setitem__(
                'weights', [r[:-1] for r in ent(d)['weights']])),
        ]
        for name, word, fn in cases:
            p = write(name, mutate(fn))
            ok, msg = _c9_raises(lambda: cc.load_covariance(p), cc.CovarianceError, (word,))
            check('C9.5 unpromoted entry %s refuses the file (names %s)' % (name, word), ok, msg)
        p = write('stitch_applied', mutate(lambda d: ent(d).__setitem__('name', 'stitch'),
                                           on_doc))
        ok, msg = _c9_raises(lambda: cc.load_covariance(p), cc.CovarianceError, ('duplicate',))
        check('C9.5 applied entry named stitch refused as duplicate', ok, msg)
        # fix round 1: an explicit null optional_terms is treated as absent
        p = write('null', mutate(lambda d: d.__setitem__('optional_terms', None), on_doc))
        try:
            dn = cc.load_covariance(p)
            ok, msg = names(dn) == ['stitch'] and dn.optional_offered == [], str(names(dn))
        except Exception as e:
            ok, msg = False, repr(e)
        check('C9.5 optional_terms null loads as absent: [stitch], optional_offered []',
              ok, msg)
        # fix round 1: a file term carrying provenance['optional'] is not labelled optional
        p = write('prov_opt', mutate(lambda d: d['terms'][0].setdefault('provenance', {})
                                     .__setitem__('optional', {'applied_by_producer': True})))
        rp = cc.report_block([('p', cc.load_covariance(p))], {}, [], None)
        check('C9.5 a file term with provenance["optional"] is not labelled optional',
              not any('term stitch' in ln and 'optional' in ln for ln in rp.splitlines())
              and 'optional term between_scan is available' in rp, ascii(rp))

        # C9.7 (Review Focus 1): an entry whose weights differ from stitch's uses its own W
        d2 = mutate(lambda d: ent(d).__setitem__(
            'weights', (2.0 * np.asarray(ent(d)['weights'])).tolist()), on_doc)
        p = write('w2', d2)
        w2 = cc.load_covariance(p)
        check('C9.7 entry with weights x2 is promoted with its own weights',
              names(w2) == ['stitch', 'between_scan']
              and np.array_equal(w2.terms[1].weights, 2.0 * on.terms[0].weights)
              and np.array_equal(w2.terms[0].weights, on.terms[0].weights))
        if len(w2.terms) == 2:
            C2, _ = cc.assemble([cc.Block(w2, w2.y, w2.sigma_meas, w2.y, 'w2')], 'Log')
            W = on.terms[0].weights
            Cw = (np.diag((w2.sigma_meas / w2.y) ** 2) + W @ on.terms[0].cov @ W.T
                  + 4.0 * W @ on.terms[1].cov @ W.T)
            e = float(np.max(np.abs(C2 - Cw)) / np.max(np.abs(Cw)))
            check('C9.7 assembled C uses 4 x the between_scan contribution (1e-12)',
                  e <= 1e-12, '%.3g' % e)

        # C9.9 a two-argument third-party loader still loads
        p9 = os.path.join(tmp, 'third.c9two')
        with open(p9, 'w') as f:
            f.write('x\n')
        seen = []

        def two_arg(path, raw_path=None):
            seen.append(path)
            return cc.DatasetCovariance(np.arange(3.), np.ones(3), [], source=path,
                                        loader='c9-two')

        cc.register_loader('c9-two', lambda pth: pth.endswith('.c9two'), two_arg)
        try:
            a = cc.load_covariance(p9)
            b = cc.load_covariance(p9, optional='none')
            check('C9.9 two-argument loader loads (default and optional=none)',
                  a.loader == 'c9-two' and b.loader == 'c9-two' and len(seen) == 2)
        except Exception as e:
            check('C9.9 two-argument loader loads (default and optional=none)', False, repr(e))
        finally:
            cc._LOADERS.pop('c9-two', None)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    # C9.6 pass-through (Review Focus 5)
    idx = np.array([0, 3, 10, 40, 74])
    s = on.subset(idx)
    check('C9.6 subset keeps optional_offered and optional_policy',
          s.optional_offered == on.optional_offered and s.optional_policy == 'applied')
    check('C9.6 subset restricts the promoted term rows',
          names(s) == ['stitch', 'between_scan']
          and np.array_equal(s.terms[1].weights, on.terms[1].weights[idx])
          and np.array_equal(s.terms[1].cov, on.terms[1].cov)
          and s.terms[1].provenance.get('optional') == on.terms[1].provenance['optional'])
    s.optional_offered[0]['included'] = None
    s.terms[1].provenance['optional']['included_by'] = 'changed'
    check('C9.6 subset copies optional_offered and provenance["optional"] (no aliasing)',
          on.optional_offered[0]['included'] is True
          and on.terms[1].provenance['optional']['included_by'] == 'applied',
          str(on.terms[1].provenance.get('optional')))
    s2 = pick.subset(idx)
    check('C9.6 subset keeps a tuple policy', s2.optional_policy == ('between_scan',))
    wt = on_none.without_terms()
    check('C9.6 without_terms keeps optional_offered and optional_policy',
          wt.terms == [] and wt.optional_policy == 'none'
          and wt.optional_offered == on_none.optional_offered)

    # C9.8 bad policies
    for bad, exc in ((True, TypeError), (False, TypeError), (None, TypeError),
                     ('yes', ValueError), (3, TypeError), (('between_scan', 4), TypeError)):
        ok, msg = _c9_raises(lambda: cc.load_covariance(ON_REF, optional=bad), exc)
        ok2, msg2 = _c9_raises(lambda: cc.normalize_optional(bad), exc) \
            if hasattr(cc, 'normalize_optional') else (False, 'no normalize_optional')
        check('C9.8 optional=%r raises %s (load_covariance and normalize_optional)'
              % (bad, exc.__name__), ok and ok2, msg + ' | ' + msg2)
    # a saved policy word in the wrong case (or a word this version does not know) parses
    # as a one-name tuple: the refusal says it is a policy value (final review, finding 4)
    for word in ('Applied', 'ALL', 'None'):
        ok, msg = _c9_raises(lambda: cc.load_covariance(ON_REF, optional=cc.parse_optional(word)),
                             cc.CovarianceError, ('unknown optional-terms policy', repr(word),
                                                  "'applied', 'all', 'none'"))
        check('C9.8 a saved policy %r is refused as an unknown policy value' % word,
              ok and 'is not in' not in msg, msg)
    ok, msg = _c9_raises(lambda: cc.load_covariance(ON_REF, optional=('nonesuch',)),
                         cc.CovarianceError, ("optional term 'nonesuch' is not in",))
    check('C9.8 ... an unknown name still gets the entries message', ok, msg)
    good = [('applied', 'applied'), ('all', 'all'), ('none', 'none'),
            (['a', 'b'], ('a', 'b')), (('a',), ('a',))]
    check('C9.8 normalize_optional canonicalises',
          hasattr(cc, 'normalize_optional')
          and all(cc.normalize_optional(v) == w for v, w in good))

    # C9.10 no change elsewhere: GOOD has no optional_terms
    g = cc.load_covariance(GOOD)
    with open(GOOD) as f:
        check('C9.10 GOOD fixture has no optional_terms', 'optional_terms' not in json.load(f))
    check('C9.10 GOOD loads with defaults',
          getattr(g, 'optional_offered', None) == [] and getattr(g, 'optional_policy', None)
          == 'applied' and names(g) == ['stitch'])
    rep = cc.report_block([('g', g)], {}, [], None)
    check('C9.10 GOOD report has no optional wording', 'optional' not in rep, ascii(rep))

    # C9.11 the WS3 library encoding round-trips the new fields and promoted terms
    for label, d in (('on default', on), ('off (between_scan,)', pick)):
        arrays = {}
        try:
            back = _dec(_enc(d, 'cov', arrays), arrays)
            ok = (back.optional_offered == d.optional_offered
                  and back.optional_policy == d.optional_policy
                  and names(back) == names(d)
                  and all(np.array_equal(a.cov, b.cov) and np.array_equal(a.weights, b.weights)
                          and a.provenance == b.provenance
                          for a, b in zip(back.terms, d.terms)))
            msg = '%r %r' % (back.optional_policy, back.optional_offered)
        except Exception as e:
            ok, msg = False, repr(e)
        check('C9.11 library _enc/_dec round trip (%s): fields and promoted terms' % label,
              ok, msg)


C10_WARN = ('dataset %s: optional covariance term between_scan was applied by the producer '
            '(LSS_Reader2) and is left out of this fit at your request')
C10_NOTE = ('optional term between_scan now included (applied by the producer; earlier '
            'XModFit versions ignored it)')


def _c10_data(tmp, names=('D0', 'D1')):
    """The on_ref data at full precision, one file per name: ``(x, y, yerr, paths)``."""
    with open(ON_REF) as f:
        doc = json.load(f)
    x, y, s = (np.asarray(doc[k], float) for k in ('x', 'y', 'sigma_meas'))
    paths = []
    for nm in names:
        p = os.path.join(tmp, nm + '.txt')
        with open(p, 'w') as fh:
            for row in zip(x, y, s):
                fh.write('\t'.join(repr(float(v)) for v in row) + '\n')
        paths.append(p)
    return x, y, s, paths


def _c10_line(x):
    from validate_joint_gls import Line
    f = Line(x=x, a=1e-3, b=1e-3)
    for nm in ('a', 'b'):
        f.params[nm].vary = True
    return f


def _c10_hand(cc, x, s, y):
    """A hand-built DatasetCovariance holding stitch + between_scan from on_ref's JSON."""
    with open(ON_REF) as f:
        doc = json.load(f)
    terms = []
    for raw in (doc['terms'][0], doc['optional_terms'][0]):
        terms.append(cc.CovTerm(raw['name'], raw['kind'], np.asarray(raw['cov'], float),
                                np.asarray(raw['weights'], float), list(raw['labels']),
                                raw['scope']))
    return cc.DatasetCovariance(np.array(x), np.array(s), terms, np.array(y),
                                source='<hand>', loader='hand')


def _c10_spec(paths, policies):
    from joint_fit_spec import JointFitSpec
    from validate_joint_gls import Line
    spec = JointFitSpec(default_model_class=Line)
    x = np.loadtxt(paths[0])[:, 0]
    for p, pol in zip(paths, policies):
        e = spec.add_dataset(p, model=_c10_line(x), cov_path=ON_REF,
                             **({} if pol is None else {'cov_optional': pol}))
    return spec


def section_c10(cc):
    """Optional covariance terms at fit time, persisted, reloaded (spec 27 3.2-3.4, 5.7-8)."""
    import joint_fit_io as jio
    import joint_fit_spec as jfs
    from Fit_Routines import Fit
    from Joint_Fit_Routines import JointFit
    from joint_fit_spec import JointFitSpec
    from validate_joint_gls import Line, rel
    names = lambda d: [t.name for t in d.terms]
    tmp = tempfile.mkdtemp(prefix='c10_')
    try:
        x, y, s, paths = _c10_data(tmp)
        data = {p: {'c': {'x': x, 'y': y, 'yerr': s}} for p in paths}

        # C10.1 the policy text of .xpar/.jpar lines
        for pol, txt in (('all', 'all'), ('none', 'none'), (('between_scan',), 'between_scan'),
                         (('a', 'b'), 'a,b'), ((), '')):
            try:
                ok = cc.format_optional(pol) == txt and cc.parse_optional(txt) == pol
                msg = '%r %r' % (cc.format_optional(pol), cc.parse_optional(txt))
            except Exception as e:
                ok, msg = False, repr(e)
            check('C10.1 policy %r <-> %r' % (pol, txt), ok, msg)

        # C10.2 (P2) .jpar: a sidecar offering optional terms always gets the line (also
        # 'applied', fix round 1), so a missing line marks a pre-change save (3.4)
        try:
            st = jio.JointSettings(fit_range='', fit_scale='Linear', fit_method='leastsq')
            txt0 = jio.jpar_text(_c10_spec(paths, (None, None)), st, base_dir=None)
            check('C10.2 .jpar default policy on on_ref: #CovOptional: applied per dataset',
                  txt0.count('#CovOptional: applied\n') == 2 and '#Cov: ' in txt0,
                  [l for l in txt0.splitlines() if 'Cov' in l])
            gspec = JointFitSpec(default_model_class=Line)
            for p in paths:
                gspec.add_dataset(p, model=_c10_line(x), cov_path=GOOD)
            gtxt = jio.jpar_text(gspec, st, base_dir=None)
            check('C10.2 .jpar default policy on GOOD (no optional_terms): no line',
                  '#CovOptional' not in gtxt and gtxt.count('#Cov: ') == 2)
            spec = _c10_spec(paths, ('none', None))
            txt = jio.jpar_text(spec, st, base_dir=None)
            check('C10.2 .jpar policy none: #CovOptional: none, and applied for the other',
                  txt.count('#CovOptional: none\n') == 1
                  and txt.count('#CovOptional: applied\n') == 1
                  and txt.count('#CovOptional') == 2,
                  [l for l in txt.splitlines() if 'Cov' in l])
            blocks = jio.parse_jpar(txt)['blocks']
            check('C10.2 parse_jpar block cov_optional', [b.get('cov_optional') for b in blocks]
                  == ['none', 'applied'], str([b.get('cov_optional') for b in blocks]))
            sp2, _st, d2, _rep = jio.spec_from_jpar(txt, tmp, data=data,
                                                    classes={'Line': Line})
            check('C10.2 spec_from_jpar restores cov_optional',
                  [e.cov_optional for e in sp2.datasets] == ['none', 'applied'],
                  str([e.cov_optional for e in sp2.datasets]))
            check('C10.2 reload of a save with the lines: no 3.4 note',
                  not [n for n in sp2.covariance_notes if C10_NOTE in n],
                  str(sp2.covariance_notes))
            cov_lines = lambda t: [l for l in t.splitlines() if l.startswith('#Cov')]
            check('C10.2 re-saving the reloaded spec writes the same #Cov lines (path-only '
                  'entries)', cov_lines(jio.jpar_text(sp2, st, base_dir=None)) == cov_lines(txt),
                  str(cov_lines(jio.jpar_text(sp2, st, base_dir=None))))
            jf = sp2.compile(d2)
            check('C10.2 compile loads with the policy: [stitch] and [stitch, between_scan]',
                  [names(o['cov']) for o in jf.objectives]
                  == [['stitch'], ['stitch', 'between_scan']],
                  str([names(o['cov']) for o in jf.objectives]))
            rep, _ = jf.perform_fit(x[0], x[-1], fit_scale='Linear', fit_method='leastsq')
            bn = lambda k: os.path.basename(k.split('<>', 1)[-1])
            w0 = C10_WARN % bn(jf.objectives[0]['name'])     # the basename (final review)
            check('C10.2 the joint 3.2 warning names the data file, not the <n><>path key',
                  w0 == C10_WARN % os.path.basename(paths[0]) and '<>' not in w0, w0)
            check('C10.2 joint fit: the 3.2 warning is on jf.warnings and in the report, '
                  'once, not a downgrade',
                  [str(w) for w in jf.warnings].count(w0) == 1 and rep.count(w0) == 1
                  and not rep.startswith('DEGRADED'), ascii(rep[-700:]))
            check('C10.2 ... only for the excluding dataset', not any(
                bn(jf.objectives[1]['name']) in str(w) and 'left out' in str(w)
                for w in jf.warnings), str(jf.warnings))
            rep2, _ = jf.perform_fit(x[0], x[-1], fit_scale='Linear', fit_method='leastsq')
            check('C10.2 the 3.2 warning is repeated on every fit (not a one-time note)',
                  rep2.count(w0) == 1 and [str(w) for w in jf.warnings].count(w0) == 1)
            import joint_fit_stats as jfst
            snap = jf.last_snapshot or jfst.snapshot(jf)
            check('C10.2 the 3.2 warning reaches the WS2 snapshot', w0 in snap.warnings)
            sp3 = _c10_spec(paths, (('between_scan',), 'all'))
            txt3 = jio.jpar_text(sp3, st, base_dir=None)
            sp4, _st, _d, _r = jio.spec_from_jpar(txt3, tmp, data=data, classes={'Line': Line})
            check('C10.2 a tuple and all round trip', '#CovOptional: between_scan\n' in txt3
                  and '#CovOptional: all\n' in txt3 and [e.cov_optional for e in sp4.datasets]
                  == [('between_scan',), 'all'] and not sp4.covariance_notes,
                  str([e.cov_optional for e in sp4.datasets]))
            # 3.4: a .jpar without the line (saved before the change) on an applied sidecar
            old = ''.join(l + '\n' for l in txt.splitlines() if not l.startswith('#CovOptional'))
            sp5, _st, d5, _r = jio.spec_from_jpar(old, tmp, data=data, classes={'Line': Line})
            notes = [n for n in sp5.covariance_notes if C10_NOTE in n]
            check('C10.2 old .jpar: both entries applied, one 3.4 note per dataset',
                  [e.cov_optional for e in sp5.datasets] == ['applied', 'applied']
                  and notes == ['dataset %s: %s' % (os.path.basename(p), C10_NOTE)
                                for p in paths],
                  str(sp5.covariance_notes))
            jf5 = sp5.compile(d5)
            rep5, _ = jf5.perform_fit(x[0], x[-1], fit_scale='Linear', fit_method='leastsq')
            check('C10.2 old .jpar: the joint fit includes the term and reports the note',
                  all(names(o['cov']) == ['stitch', 'between_scan'] for o in jf5.objectives)
                  and rep5.count(C10_NOTE) == 2, ascii(rep5[-700:]))
            check('C10.2 old .jpar: re-saving writes the lines again',
                  jio.jpar_text(sp5, st, base_dir=None).count('#CovOptional: applied\n') == 2)
            half = ''.join(l + '\n' for l in txt.splitlines()
                           if l != '#CovOptional: applied')
            sp6, _st, _d, _r = jio.spec_from_jpar(half, tmp, data=data, classes={'Line': Line})
            check('C10.2 a .jpar with the line removed for one dataset: the note only for it',
                  len([n for n in sp6.covariance_notes if C10_NOTE in n]) == 1
                  and ('dataset %s: %s' % (os.path.basename(paths[1]), C10_NOTE)
                       in sp6.covariance_notes), str(sp6.covariance_notes))
        except Exception as e:
            import traceback
            check('C10.2 .jpar persistence runs', False, traceback.format_exc()[-800:])

        # C10.3 (P3, Review Focus 2) _cov_file reloads with the attached policy
        cp = os.path.join(tmp, 'copy.cov.json')
        for pol in ('applied', 'none', ('between_scan',)):
            shutil.copy(ON_REF, cp)
            att = cc.load_covariance(cp, optional=pol)
            got = jfs._cov_file(att, paths[0])
            check('C10.3 _cov_file: a %r covariance reloads equal' % (pol,),
                  got == (cp, None, None), str(got))
            with open(ON_REF) as f:
                doc = json.load(f)
            doc.pop('optional_terms')
            with open(cp, 'w') as f:
                json.dump(doc, f)
            got = jfs._cov_file(att, paths[0])
            check('C10.3 _cov_file: %r, sidecar rewritten without optional_terms -> changed'
                  % (pol,), got[0] is None and got[2] is not None
                  and ('no longer holds' in got[2] or 'could not be loaded' in got[2]), str(got))

        # C10.4 spec_from_jointfit keeps the policy of a file-backed covariance
        try:
            jf = JointFit()
            for p, pol in zip(paths, ('none', 'applied')):
                jf.add_dataset('%d<>%s' % (paths.index(p), p), func=_c10_line(x), x=x, y=y,
                               yerr=s, cov=cc.load_covariance(ON_REF, optional=pol))
            jf.build_master_params()
            jf.perform_fit(x[0], x[-1], fit_scale='Linear', fit_method='leastsq')
            sp = jfs.spec_from_jointfit(jf)[0]
            check('C10.4 spec_from_jointfit: file-backed, cov_optional from the covariance',
                  [e.cov_path for e in sp.datasets] == [os.path.abspath(ON_REF)] * 2
                  and [e.cov_optional for e in sp.datasets] == ['none', 'applied'],
                  str([(e.cov_path, e.cov_optional) for e in sp.datasets]))
        except Exception as e:
            import traceback
            check('C10.4 spec_from_jointfit runs', False, traceback.format_exc()[-800:])

        # C10.5 build_jointfit_from_selection passes the policy
        try:
            import joint_fit_orchestration as JO
            jf = JO.build_jointfit_from_selection(
                data, paths, Line, cov_paths={p: ON_REF for p in paths},
                cov_optional={paths[0]: 'none'})
            check('C10.5 build_jointfit_from_selection: per-dataset policy',
                  [names(o['cov']) for o in jf.objectives]
                  == [['stitch'], ['stitch', 'between_scan']])
        except Exception as e:
            check('C10.5 build_jointfit_from_selection runs', False, repr(e))

        # C10.6 (F1, 5.8) the loaded on file fits as a hand-built two-term covariance
        on = cc.load_covariance(ON_REF)
        hand = _c10_hand(cc, x, s, y)
        # Linear only: a line goes negative on these data, which Log refuses (NaN)
        for sc in ('model', 'data'):
            try:
                fits = []
                for cov in (on, hand):
                    f = Fit(lambda: Line(a=1e-3, b=1e-3), x, y=y, yerr=s)
                    for nm in ('a', 'b'):
                        f.fit_params[nm].vary = True
                    f.attach_covariance(cov)
                    f.perform_fit(x[0], x[-1], fit_scale='Linear', fit_method='leastsq',
                                  maxiter=2000, covariance_mode=sc)
                    fits.append(f.result.chisqr)
                d = rel(fits[0], fits[1])
                check('C10.6 single fit (Linear, %s mode): loaded on == hand-built to 1e-10' % sc,
                      d <= 1e-10, '%r %r rel=%.2e' % (fits[0], fits[1], d))
                chis = []
                for cov in (on, hand):
                    jf = JointFit()
                    for p in paths:
                        jf.add_dataset(p, func=_c10_line(x), x=x, y=y, yerr=s, cov=cov)
                    jf.build_master_params()
                    jf.perform_fit(x[0], x[-1], fit_scale='Linear', fit_method='leastsq',
                                   maxiter=2000, covariance_mode=sc)
                    chis.append(jf.result.chisqr)
                d = rel(chis[0], chis[1])
                check('C10.6 2-dataset joint fit (Linear, %s mode): loaded on == hand-built to 1e-10'
                      % sc,
                      d <= 1e-10, '%r %r rel=%.2e' % (chis[0], chis[1], d))
            except Exception as e:
                import traceback
                check('C10.6 fit-level (%s) runs' % sc, False, traceback.format_exc()[-800:])

        # C10.7 the helpers: no warning or note without optional terms
        g = cc.load_covariance(GOOD)
        check('C10.7 GOOD: no 3.2 warning, no 3.4 note',
              cc.optional_excluded_warnings(g, 'g') == [] and cc.optional_reload_notes(g) == [])
        check('C10.7 on default: no 3.2 warning; the 3.4 note text',
              cc.optional_excluded_warnings(on, 'A') == []
              and cc.optional_reload_notes(on) == [C10_NOTE], str(cc.optional_reload_notes(on)))
        off = cc.load_covariance(OFF_REF)
        check('C10.7 off default (offered, not applied): neither',
              cc.optional_excluded_warnings(off, 'A') == [] and cc.optional_reload_notes(off) == [])
        check('C10.7 on none: the 3.2 warning text',
              cc.optional_excluded_warnings(cc.load_covariance(ON_REF, optional='none'), 'A')
              == [C10_WARN % 'A'])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    try:
        import covariance_core as cc
    except ModuleNotFoundError as e:
        check('import covariance_core', False, str(e))
        return finish()
    section_c1(cc)
    section_c2(cc)
    for sec in (section_c3, section_c4, section_c5, section_c6, section_c7, section_c8):
        sec(cc)
    try:
        section_c9(cc)
    except Exception as e:
        check('section_c9 runs', False, repr(e))
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    from PyQt5.QtWidgets import QApplication
    app = QApplication.instance() or QApplication(sys.argv)
    try:
        section_c10(cc)
    except Exception as e:
        check('section_c10 runs', False, repr(e))
    for sec in (section_j1, section_j2, section_s6, section_s1, section_s2, section_s3,
                section_s4, section_s5, section_s7, section_f1, section_f2, section_f3,
                section_f4, section_f5, section_f6, section_f7, section_f8):
        try:
            sec(cc)
        except Exception as e:
            check('%s runs' % sec.__name__, False, repr(e))
    return finish()


if __name__ == '__main__':
    sys.exit(main())
