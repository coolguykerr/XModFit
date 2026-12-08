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

# the spec's verbatim warnings carry tau and >= (as joint_fit_stats' text carries Delta)
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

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


def section_F():
    check('F0 section F implemented (Task 10)', False)


def section_T():
    check('T0 section T implemented (Task 11)', False)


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
