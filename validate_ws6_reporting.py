"""
validate_ws6_reporting.py -- spec 34 sections 5.7-5.10: the joint MCMC convergence
summary, the leave-one-out spread beside the posterior width, the frozen-covariance
check, and MCMC summaries in library records.

    M   (Task 8)  jf.mcmc_summary: keys, burn, warnings, report block, workers/seeding
    J   (Task 9)  leave-one-out pairing (jackknife sd beside the posterior sd)
    F   (Task 10) the frozen-C check
    T   (Task 11) library round trip

    QT_QPA_PLATFORM=offscreen python validate_ws6_reporting.py [--only M,J,F,T]
"""
import os
import sys
import json

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'Functions'))

import numpy as np

from tests.harness import check, finish

TABLE_KEYS = {'nwalkers', 'steps', 'burn', 'thin', 'workers', 'frozen_c', 'seeding',
              'acceptance', 'tau', 'n_over_tau_min', 'converged', 'aborted'}


def sections():
    for a in sys.argv[1:]:
        if a.startswith('--only'):
            v = a.split('=', 1)[1] if '=' in a else sys.argv[sys.argv.index(a) + 1]
            return set(v.split(','))
    return {'M', 'J', 'F', 'T'}


def line_jf(nds=2, cov=None, seed=0):
    """validate_joint_stats.make_jf: nds datasets of a*x + b, a shared, b per dataset."""
    from validate_joint_stats import make_jf
    return make_jf(nds, cov=cov, seed=seed)


def emcee(jf, steps, walkers=32, cores=1, burn=0, **kw):
    from validate_joint_stats import X
    return jf.perform_fit(X[0], X[-1], fit_scale='Linear', fit_method='emcee',
                          emcee_walkers=walkers, emcee_steps=steps, emcee_cores=cores,
                          emcee_burn=burn, **kw)


def ls(jf, **kw):
    from validate_joint_stats import X
    return jf.perform_fit(X[0], X[-1], fit_scale='Linear', fit_method='least_squares', **kw)


class StubSampler:
    """Stands in for an emcee sampler in _summarize_mcmc (M5, M6)."""

    def __init__(self, nsteps, nwalkers, ndim, acc, tau):
        rng = np.random.RandomState(0)
        self._chain = rng.randn(nsteps, nwalkers, ndim)
        self.acceptance_fraction = np.full(nwalkers, float(acc))
        self._tau = np.full(ndim, float(tau))

    def get_chain(self, discard=0, thin=1, flat=False):
        return self._chain[discard::thin]

    def get_autocorr_time(self, discard=0, tol=0, **k):
        return self._tau


def summary_warns(jf, prefix):
    return [w for w in jf.warnings if str(w).startswith(prefix)]


# ------------------------------------------------------------------- M --
def section_M():
    jf = line_jf()
    ls(jf)
    emcee(jf, 20)
    s = getattr(jf, 'mcmc_summary', None)
    if s is None:
        check('M0 mcmc_summary exists after an emcee run', False)
        return
    check('M1 a 20-step run is not converged and warns',
          s['converged'] is False and bool(summary_warns(jf, 'chain is N/')),
          'n/tau %r; %r' % (s.get('n_over_tau_min'), summary_warns(jf, 'chain is')))
    check('M4 keys and JSON', set(s) == TABLE_KEYS | {'basins'} and bool(json.dumps(s)),
          'keys %s' % sorted(set(s) ^ (TABLE_KEYS | {'basins'})))
    check('M7 report has the MCMC block', 'MCMC:' in jf._report())

    jf = line_jf()
    ls(jf)
    np.random.seed(5)
    emcee(jf, 4000, burn=500)
    s = jf.mcmc_summary
    check('M2 a 4000-step Gaussian toy converges, no N/tau warning',
          s['converged'] is True and not summary_warns(jf, 'chain is N/'),
          'n/tau %.3g, tau %s' % (s['n_over_tau_min'] or -1, s['tau']))

    jf = line_jf()
    ls(jf)
    emcee(jf, 40, burn=10)
    s = jf.mcmc_summary
    check('M3 steps = chain length - burn', s['steps'] == 40 - 10 and s['burn'] == 10,
          'steps %r burn %r' % (s['steps'], s['burn']))
    before = {k: (p.value, p.stderr) for k, p in jf.result.params.items()}
    jf._summarize_mcmc(10, 1, 1, None, False)
    after = {k: (p.value, p.stderr) for k, p in jf.result.params.items()}
    check('M3b result.params unchanged by the summary', before == after)

    # M5/M6: a stub sampler
    real = jf.fitter.sampler
    jf.fitter.sampler = StubSampler(100, 32, 3, acc=0.05, tau=2.0)
    jf._reset_run_warnings()
    s = jf._summarize_mcmc(0, 1, 1, None, False)
    check('M5 low acceptance warns', bool(summary_warns(jf, 'low acceptance (0.05')),
          repr([str(w) for w in jf.warnings]))
    jf.fitter.sampler = StubSampler(100, 32, 3, acc=0.3, tau=50.0)
    jf._seed_basins = 3
    jf._reset_run_warnings()
    s = jf._summarize_mcmc(0, 1, 1, None, False)
    w = summary_warns(jf, 'chain is N/')
    check('M6 multimodal wording when basins > 1',
          s['basins'] == 3 and w and 'seeded in 3 orientation basins' in w[0], repr(w))
    jf.fitter.sampler = real
    jf._seed_basins = None

    # M8: Task 6's C2 fixture (both-shared under the covariance, 4 cores)
    from validate_ws6_seeding import make_prot_jf, XP
    jf = make_prot_jf('both-shared', cov=True)
    jf.covariance_mode = 'model'
    jf.perform_fit(XP[0], XP[-1], fit_scale='Linear', fit_method='least_squares')
    jf.perform_fit(XP[0], XP[-1], fit_scale='Linear', fit_method='emcee', emcee_walkers=32,
                   emcee_steps=20, emcee_cores=4)
    s = jf.mcmc_summary or {}
    check('M8 covariance both-shared at 4 cores: workers 4, frozen_c model, seeding joint',
          (s.get('workers'), s.get('frozen_c'), s.get('seeding')) == (4, 'model', 'joint'),
          '%r' % ((s.get('workers'), s.get('frozen_c'), s.get('seeding')),))
    for layout, want in (('per-dataset', 'per-dataset'), ('mixed', 'mixed')):
        jf = make_prot_jf(layout)
        jf.perform_fit(XP[0], XP[-1], fit_scale='Linear', fit_method='leastsq')
        jf.perform_fit(XP[0], XP[-1], fit_scale='Linear', fit_method='emcee', emcee_walkers=32,
                       emcee_steps=5, emcee_cores=1)
        s = jf.mcmc_summary or {}
        check('M8b seeding %s, workers 1, frozen_c None' % want,
              (s.get('seeding'), s.get('workers'), s.get('frozen_c')) == (want, 1, None),
              repr((s.get('seeding'), s.get('workers'), s.get('frozen_c'))))

    # M9: scope -- a non-protein phi at 4 cores reports parallel workers, no seeding
    from validate_ws6_scope import make_hs_jf, XMIN, XMAX
    jf = make_hs_jf()
    jf.perform_fit(XMIN, XMAX, fit_scale='Linear', fit_method='leastsq')
    jf.perform_fit(XMIN, XMAX, fit_scale='Linear', fit_method='emcee', emcee_walkers=32,
                   emcee_steps=20, emcee_cores=4)
    s = jf.mcmc_summary or {}
    check('M9 scope: a non-protein phi run reports workers == 4, seeding None',
          (s.get('workers'), s.get('seeding')) == (4, None),
          repr((s.get('workers'), s.get('seeding'))))
    jf = line_jf()
    ls(jf)
    check('M10 a least-squares fit resets mcmc_summary', jf.mcmc_summary is None)


NO_LOO = 'no leave-one-out result for these data and ranges'


def section_J():
    import joint_fit_stats as jfs
    from validate_joint_stats import X
    jf = line_jf(3)
    ls(jf)
    res = jfs.leave_one_out(jf)
    check('L0 leave_one_out stores last_loo', getattr(jf, 'last_loo', None) is not None
          and jf.last_loo[1] is res)
    emcee(jf, 60)
    s = jf.mcmc_summary or {}
    rows = {r['master']: r for r in s.get('loo') or []}
    row = rows.get('a')
    ok = row is not None
    if ok:
        n = row['n']
        want = (n - 1) / np.sqrt(n) * res.spread['a']
        ok = (n == 3 and abs(row['jackknife_sd'] - want) <= 1e-12 * abs(want)
              and row['loo_spread'] == res.spread['a']
              and row['posterior_sd'] == jf._mcmc_post_sd['a'])
    check('L1 jackknife row', ok, repr(row))
    rep = jf._report()
    check('L1b report shows it', row is not None and ('%.4g' % row['jackknife_sd']) in rep
          and 'with few datasets the jackknife sd is crude' in rep)
    check('L1c no no-LOO warning when the LOO matches', not summary_warns(jf, NO_LOO))
    check('L1d summary with LOO rows is JSON-able', bool(json.dumps(s)))

    jf.perform_fit(X[2], X[-1], fit_scale='Linear', fit_method='emcee', emcee_walkers=32,
                   emcee_steps=20)
    check('L2 changed window: no-LOO warning',
          bool(summary_warns(jf, NO_LOO)) and 'loo' not in (jf.mcmc_summary or {}))

    jf = line_jf(3)
    ls(jf)
    emcee(jf, 20)
    w = summary_warns(jf, NO_LOO)
    check('L3 never run: no-LOO warning',
          len(w) == 1 and 'a narrow posterior can be narrow and wrong' in w[0], repr(w))


FROZEN_WARN = 'the covariance changes across the posterior'


def mult_cov(scale=1.0):
    from validate_joint_stats import private_cov

    def f(y, k):
        c = private_cov(y, k)
        for t in c.terms:
            t.cov = np.asarray(t.cov, float) * scale
        return c
    return f


def add_cov(y, k):
    import covariance_core as cc
    from validate_joint_stats import X, E
    return cc.DatasetCovariance(
        X, E * np.ones_like(X),
        [cc.CovTerm('offset', 'additive', np.array([[4e-4]]), weights=np.ones((len(X), 1)))], y)


def perpoint_cov(var):
    """A per-point multiplicative term (K = N, identity weights): C(f) = sigma^2 +
    var diag(f^2). Inflating a single rank-1 term barely moves ln det C(f) over a narrow
    posterior; this one moves it point by point."""
    import covariance_core as cc
    from validate_joint_stats import X, E

    def f(y, k):
        return cc.DatasetCovariance(
            X, E * np.ones_like(X),
            [cc.CovTerm('perpoint', 'multiplicative', var * np.eye(len(X)),
                        weights=np.eye(len(X)))], y)
    return f


def run_fc(cov, mode='model', steps=60, **kw):
    jf = line_jf(2, cov=cov)
    jf.covariance_mode = mode
    ls(jf)
    np.random.seed(2)
    emcee(jf, steps, burn=10, **kw)
    return jf


def oracle_delta(jf, row):
    """-2 ln L(C(f)) - -2 ln L(C_frozen) at one chain row, dense numpy."""
    import covariance_core as cc
    names = [k for k in jf.emcee_params if jf.emcee_params[k].vary]
    p = jf.emcee_params.copy()
    for k, v in zip(names, row):
        p[k].value = v
    p.update_constraints()
    with jf.quiet():
        z = np.asarray(jf.residual(p, 'Linear'), float)
    z = z[:len(z) - len(jf.prior_rows(p))]
    L0 = jf._lik.L
    r = L0 @ z                                   # the raw masked residual
    blocks, _ = jf.model_blocks(p, 'Linear')
    C, _ = cc.assemble(blocks, 'Linear')
    C0 = L0 @ L0.T
    q1 = float(r @ np.linalg.solve(C, r)) + np.linalg.slogdet(C)[1]
    q0 = float(r @ np.linalg.solve(C0, r)) + np.linalg.slogdet(C0)[1]
    return q1 - q0, max(abs(q1), abs(q0))


def section_F():
    jf = run_fc(mult_cov())
    s = jf.mcmc_summary or {}
    v = s.get('frozen_c_check')
    check('F1 finite on an intensity-dependent fixture', v is not None and np.isfinite(v),
          repr(v))
    draws = getattr(jf, '_frozen_c_draws', None)
    if draws is not None:
        idx, deltas = draws
        flat = jf.fitter.sampler.get_chain(discard=10).reshape(-1, len(jf.result.var_names))
        got = [oracle_delta(jf, flat[i]) for i in idx[:3]]
        # Delta is a difference of two -2 ln L of order 1e2: its precision is relative to
        # those, not to Delta itself (cancellation)
        d = max(abs(a - b) / max(q, 1.0) for a, (b, q) in zip(deltas[:3], got))
        check('F5 Delta equals a dense numpy oracle (3 draws)', d <= 1e-9,
              'max |dDelta| / |-2 ln L| %.3g; %s vs %s'
              % (d, np.round(deltas[:3], 6), np.round([g[0] for g in got], 6)))
        check('F5b n_check draws from the post-burn chain', len(idx) == 50 and
              max(idx) < len(flat), '%d draws of %d' % (len(idx), len(flat)))
    else:
        check('F5 Delta equals a dense numpy oracle (3 draws)', False, 'no _frozen_c_draws')
    check('F1b no frozen-C warning at the nominal covariance', not summary_warns(jf, FROZEN_WARN)
          and v is not None and v <= 1, repr(v))

    jf = run_fc(add_cov)
    check('F2 absent when C does not depend on intensity',
          'frozen_c_check' not in (jf.mcmc_summary or {'frozen_c_check': 1}))
    jf = run_fc(mult_cov(), mode='data')
    check('F3 absent in data mode', 'frozen_c_check' not in (jf.mcmc_summary or {'frozen_c_check': 1}))
    jf = run_fc(perpoint_cov(0.01))
    s = jf.mcmc_summary or {}
    w = summary_warns(jf, FROZEN_WARN)
    check('F4 inflated term warns', (s.get('frozen_c_check') or 0) > 1 and len(w) == 1,
          '%r; %r' % (s.get('frozen_c_check'), w))
    jf = run_fc(mult_cov(), n_check=0)
    check('F6 n_check=0 turns it off',
          'frozen_c_check' not in (jf.mcmc_summary or {'frozen_c_check': 1}))


def _drop_mcmc(doc):
    """Remove every result['mcmc'] from a result.json doc (an entry written before WS6)."""
    n = 0
    if isinstance(doc, dict):
        if isinstance(doc.get('result'), dict) and 'mcmc' in doc['result']:
            del doc['result']['mcmc']
            n += 1
        for v in doc.values():
            n += _drop_mcmc(v)
    elif isinstance(doc, list):
        for v in doc:
            n += _drop_mcmc(v)
    return n


def section_T():
    import tempfile
    import joint_fit_library as jlib
    import joint_fit_stats as jfs
    from validate_joint_library import files_jf, CLASSES, X
    base = tempfile.mkdtemp(prefix='ws6_lib_')
    data = os.path.join(base, 'data')
    os.makedirs(data)
    jf, _paths = files_jf(3, folder=data)
    jf.perform_fit(X[0], X[-1], fit_scale='Linear', fit_method='leastsq')
    lib = jlib.FitLibrary(os.path.join(base, 'w.jfits'))
    i_ls = lib.add(jf, 'ls')
    check('T3 least-squares records carry no mcmc', 'mcmc' not in (lib.get(i_ls).result or {}))
    jfs.leave_one_out(jf)
    jf.perform_fit(X[0], X[-1], fit_scale='Linear', fit_method='emcee', emcee_walkers=8,
                   emcee_steps=10)
    i = lib.add(jf, 'mc')
    rec = lib.get(i)
    check('T1a the emcee record stores result[mcmc] (with the LOO rows)',
          (rec.result or {}).get('mcmc') == jf.mcmc_summary and 'loo' in jf.mcmc_summary,
          repr(sorted((rec.result or {}).get('mcmc') or {})))
    jf2, rep = lib.live(i, classes=CLASSES)
    check('T1 round trip', jf2 is not None and jf2.mcmc_summary == jf.mcmc_summary,
          '%r' % (None if jf2 is None else jf2.mcmc_summary,))
    # an entry written before WS6: the same record with result['mcmc'] removed
    path = os.path.join(base, 'w.jfits', i + '.result.json')
    with open(path, encoding='utf-8') as fh:
        doc = json.load(fh)
    n = _drop_mcmc(doc)
    with open(path, 'w', encoding='utf-8') as fh:
        json.dump(doc, fh)
    lib2 = jlib.FitLibrary(os.path.join(base, 'w.jfits'))
    jf3, rep3 = lib2.live(i, classes=CLASSES)
    check('T2 an old record without mcmc loads', n >= 1 and jf3 is not None
          and jf3.result is not None and jf3.mcmc_summary is None,
          'dropped %d; %r' % (n, rep3))


def main():
    from PyQt5.QtWidgets import QApplication
    _app = QApplication.instance() or QApplication([])   # noqa: F841
    sec = sections()
    for k, fn in (('M', section_M), ('J', section_J), ('F', section_F), ('T', section_T)):
        if k in sec:
            fn()
    return finish()


if __name__ == '__main__':
    sys.exit(main())
