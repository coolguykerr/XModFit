"""
34-measure-scale-choice.py -- WS6 measurement: should covariance joint fits run in
Linear or Log?  (Recorded in handoff/34-spec-ws6-joint-mcmc.md, section "Scale choice".)

Simulation on one real bilayer dataset (El_Cat_Si_2_DOPC, the converged 13-set
corrected-footprint fit of 2026-11-19), with its real error model:

    y = f(theta*) * exp(W_sf a + w_fp b) + eps
    a ~ N(0, Sigma_logc)   (attenuator scale factors, 6 configurations)
    b ~ N(0, var_fwhm)     (shared beam FWHM, footprint sensitivity w_fp = v / R_corr)
    eps ~ N(0, sigma_meas^2)

Each replicate is fitted by five estimators, all started at the truth:

    lin_nocov  Linear, sigma_meas only (no covariance)          JointFit
    lin_data   Linear, covariance, data mode                     JointFit
    lin_model  Linear, covariance, model mode (outer_iterate)    JointFit
    lin_exact  Linear, exact likelihood r'C(t)^-1 r + ln det C(t) (scipy, dense)
    log        Log, covariance (C independent of the model)      JointFit

Reported per parameter: bias / empirical sd, mean reported stderr / empirical sd,
and the share of replicates whose +-1 stderr interval covers the truth.

    QT_QPA_PLATFORM=offscreen python handoff/34-measure-scale-choice.py check
    QT_QPA_PLATFORM=offscreen python handoff/34-measure-scale-choice.py run CONFIG NREP OUT
        CONFIG: fixed (densities fixed, 7 free) | free (densities free, 9 free)
                | free_x5 (as free, scale-factor and footprint sd x 5)
        replicate i uses seed 1000 + i; the spec's runs used NREP = 300
    QT_QPA_PLATFORM=offscreen python handoff/34-measure-scale-choice.py real OUT
        the four Si DOPC sets refitted individually by each estimator
    python handoff/34-measure-scale-choice.py summary OUT [OUT ...]
        the tables of the spec, from the files `run` wrote
"""
import os, sys, json, time
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'Functions'))
import numpy as np

DATA = os.path.join(os.path.expanduser('~'), 'Documents', 'Bilayers', 'GSE Beam Time 2025-3',
                    'kerr', 'Post analysis', 'Extracted Data')
RESULT = os.path.join(DATA, 'joint_fit_corrected_footprint_q055_converged.json')
NAME = 'El_Cat_Si_2_DOPC'
XMIN, XMAX = 0.04, 0.55
E_KEV = 15.126
RHO_W, RHO_OX, RHO_SI = 0.334, 0.662, 0.70

# free parameters: name -> (local key(s) in XLayers, lower, upper)
PARS = {
    'd_HGo':    (['__Model_d_001'], 3.0, 15.0),
    'd_tail':   (['__Model_d_002'], 10.0, 35.0),
    'd_HGi':    (['__Model_d_003'], 3.0, 15.0),
    'd_wat':    (['__Model_d_004'], 1.0, 15.0),
    'rho_HG':   (['__Model_rho_001', '__Model_rho_003'], 0.34, 0.8),
    'rho_tail': (['__Model_rho_002'], 0.15, 0.333),
    'sig_b':    (['__Model_sig_001', '__Model_sig_002', '__Model_sig_003',
                  '__Model_sig_004'], 1.0, 12.0),
    'yscale':   (['yscale'], 0.5, 2.0),
    'bkg':      (['bkg'], 0.0, 1e-6),
}
CONFIGS = {'fixed': ['d_HGo', 'd_tail', 'd_HGi', 'd_wat', 'sig_b', 'yscale', 'bkg'],
           'free': list(PARS),
           'free_x5': list(PARS)}       # stress case: scale-factor and footprint sd x 5
INFLATE = {'fixed': 1.0, 'free': 1.0, 'free_x5': 5.0}


def covpath(name):
    return os.path.join(DATA, 'transmission column', name + '_wtrans_corrected_footprint_cov.npz')


def truth(name=NAME):
    d = json.load(open(RESULT))['datasets'][name]
    p = {k: v[0] for k, v in d['phys'].items()}
    t = {'d_HGo': 6.0,                      # the fit rails at its 5 A bound; use 6
         'd_tail': p['d_tail'], 'd_HGi': p['d_HGi'], 'd_wat': p['d_wat'],
         'rho_HG': p['rho_HGo'], 'rho_tail': p['rho_tail'], 'sig_b': p['sig_b1'],
         'yscale': d['yscale'], 'bkg': d['bkg'][0]}
    fixed = {'d_ox': p['d_ox'], 'sig_oxtop': p['sig_oxtop'], 'sig_oxSi': p['sig_oxSi']}
    return t, fixed, d


def make_model(t, fixed, x):
    from XRR.XLayers import XLayers
    mpar = {'Model': {'Layers': ['top', 'HGo', 'tail', 'HGi', 'water', 'oxide', 'Si'],
                      'd': [0.0, t['d_HGo'], t['d_tail'], t['d_HGi'], t['d_wat'],
                            fixed['d_ox'], 1.0],
                      'rho': [RHO_W, t['rho_HG'], t['rho_tail'], t['rho_HG'], RHO_W,
                              RHO_OX, RHO_SI],
                      'mu': [0.0] * 7,
                      'sig': [0.0, t['sig_b'], t['sig_b'], t['sig_b'], t['sig_b'],
                              fixed['sig_oxtop'], fixed['sig_oxSi']]}}
    m = XLayers(x=x, E=E_KEV, mpar=mpar, dz=0.5, rrf=False, fix_sig=False,
                qoff=0.0, yscale=t['yscale'], bkg=t['bkg'])
    return m


def set_values(m, vals):
    for name, v in vals.items():
        for lk in PARS[name][0]:
            m.__dict__[lk] = v
            m.params[lk].value = v
            m.params[lk].expr = None


def model_y(m, x, vals):
    set_values(m, vals)
    m.x = x
    m.__fit__ = True
    return np.asarray(m.y(), float)


def load_cov(inflate=1.0, name=NAME):
    z = np.load(covpath(name), allow_pickle=True)
    out = {k: z[k] for k in z.files}
    out['Sigma_logc'] = np.asarray(out['Sigma_logc'], float) * inflate ** 2
    out['var_fwhm'] = float(out['var_fwhm']) * inflate ** 2
    return out


def window(cv):
    x = np.asarray(cv['x'], float)
    return (x >= XMIN) & (x <= XMAX)


def make_dcov(cv, sel):
    import covariance_core as cc
    n = int(sel.sum())
    k = np.asarray(cv['k_index'])[sel].astype(int)
    W = np.zeros((n, cv['Sigma_logc'].shape[0]))
    W[np.arange(n), k] = 1.0
    wv = np.asarray(cv['v'], float)[sel] / np.asarray(cv['R_corr'], float)[sel]
    terms = [cc.CovTerm('attenuator_cal', 'multiplicative', np.asarray(cv['Sigma_logc'], float), W),
             cc.CovTerm('beam_fwhm', 'multiplicative', np.array([[float(cv['var_fwhm'])]]),
                        wv[:, None])]
    return cc.DatasetCovariance(np.asarray(cv['x'], float)[sel],
                                np.asarray(cv['sigma_meas'], float)[sel], terms), W, wv


def simulate(f, cv, W, wv, sel, rng):
    a = rng.multivariate_normal(np.zeros(W.shape[1]), np.asarray(cv['Sigma_logc'], float))
    b = rng.normal(0.0, np.sqrt(float(cv['var_fwhm'])))
    sig = np.asarray(cv['sigma_meas'], float)[sel]
    return f * np.exp(W @ a + wv * b) + rng.normal(0.0, 1.0, size=f.size) * sig


# ------------------------------------------------------------------ estimators --
def fit_engine(y, x, sig, dcov, t, fixed, free, scale, mode):
    from Joint_Fit_Routines import JointFit
    jf = JointFit()
    m = make_model(t, fixed, x)
    for name in free:
        lo, hi = PARS[name][1], PARS[name][2]
        for lk in PARS[name][0]:
            m.params[lk].set(value=t[name], vary=True, min=lo, max=hi)
    jf.add_dataset(NAME, func=m, x=x, y=y, yerr=sig, cov=dcov)
    groups = [jf.share_endpoints([(0, lk) for lk in PARS[n][0]])
              for n in free if len(PARS[n][0]) > 1]
    jf.build_master_params(groups=groups or None)
    if dcov is not None:
        jf.covariance_mode = mode
    jf.perform_fit(XMIN, XMAX, fit_scale=scale, fit_method='leastsq', maxiter=5000)
    res = jf.result
    est, se = {}, {}
    for name in free:
        lk = PARS[name][0][0]
        mk = next(k for k, eps in jf.param_map.items() if (0, lk) in eps)
        p = res.params[mk]
        est[name] = float(p.value)
        se[name] = None if p.stderr is None else float(p.stderr)
    return est, se, bool(res.success), dict(jf.cov_info or {})


def fit_exact(y, x, sig, dcov, t, fixed, free, start):
    """Linear exact likelihood: Phi = r' C(theta)^-1 r + ln det C(theta), C from the model."""
    import covariance_core as cc
    from scipy.optimize import minimize
    m = make_model(t, fixed, x)
    lo = np.array([PARS[n][1] for n in free]); hi = np.array([PARS[n][2] for n in free])
    scl = np.array([max(abs(start[n]), 1e-12) for n in free])
    base = dict(t)

    def phi(u):
        v = dict(base); v.update({n: float(ui * s) for n, ui, s in zip(free, u, scl)})
        f = model_y(m, x, v)
        C = cc.assemble([cc.Block(dcov, y, sig, f)], 'Linear')[0]
        try:
            Lc = np.linalg.cholesky(C)
        except np.linalg.LinAlgError:
            return 1e300
        z = cc.whiten(Lc, y - f)
        return float(z @ z + 2.0 * np.sum(np.log(np.diag(Lc))))

    u0 = np.array([start[n] for n in free]) / scl
    bnds = list(zip(lo / scl, hi / scl))
    r = minimize(phi, u0, method='L-BFGS-B', bounds=bnds,
                 options={'maxiter': 2000, 'ftol': 1e-12, 'gtol': 1e-8})
    u = r.x
    # stderr from the numerical Hessian of Phi = -2 ln L: cov = 2 H^-1
    k = len(u); H = np.zeros((k, k)); h = 1e-4 * np.maximum(np.abs(u), 1e-3)
    f0 = phi(u)
    for i in range(k):
        for j in range(i, k):
            ei = np.zeros(k); ej = np.zeros(k); ei[i] = h[i]; ej[j] = h[j]
            H[i, j] = H[j, i] = (phi(u + ei + ej) - phi(u + ei - ej) - phi(u - ei + ej)
                                 + phi(u - ei - ej)) / (4 * h[i] * h[j])
    try:
        cov = 2.0 * np.linalg.inv(H)
        se_u = np.sqrt(np.diag(cov))
        se_u = np.where(np.isfinite(se_u), se_u, np.nan)
    except np.linalg.LinAlgError:
        se_u = np.full(k, np.nan)
    est = {n: float(ui * s) for n, ui, s in zip(free, u, scl)}
    se = {n: (None if not np.isfinite(e) else float(e * s)) for n, e, s in zip(free, se_u, scl)}
    return est, se, bool(r.success), {'phi': f0, 'nit': int(r.nit)}


def one_replicate(args):
    seed, config = args
    t, fixed, _ = truth()
    cv = load_cov(INFLATE[config])
    sel = window(cv)
    x = np.asarray(cv['x'], float)[sel]
    sig = np.asarray(cv['sigma_meas'], float)[sel]
    dcov, W, wv = make_dcov(cv, sel)
    m = make_model(t, fixed, x)
    f = model_y(m, x, t)
    rng = np.random.default_rng(seed)
    y = simulate(f, cv, W, wv, sel, rng)
    free = CONFIGS[config]
    out = {'seed': seed, 'npos': int(np.sum(y <= 0))}
    for key, scale, mode, use_cov in (('lin_nocov', 'Linear', 'data', False),
                                      ('lin_data', 'Linear', 'data', True),
                                      ('lin_model', 'Linear', 'model', True),
                                      ('log', 'Log', 'data', True)):
        try:
            est, se, ok, info = fit_engine(y, x, sig, dcov if use_cov else None, t, fixed,
                                           free, scale, mode)
            out[key] = {'est': est, 'se': se, 'ok': ok,
                        'rounds': info.get('rounds'), 'converged': info.get('converged')}
        except Exception as e:                       # noqa: BLE001 -- record and continue
            out[key] = {'error': '%s: %s' % (type(e).__name__, e)}
    try:
        start = out['lin_model'].get('est') or t
        est, se, ok, info = fit_exact(y, x, sig, dcov, t, fixed, free, start)
        out['lin_exact'] = {'est': est, 'se': se, 'ok': ok, **info}
    except Exception as e:                           # noqa: BLE001
        out['lin_exact'] = {'error': '%s: %s' % (type(e).__name__, e)}
    return out


def check():
    t, fixed, d = truth()
    cv = load_cov()
    xj = np.asarray(d['x'], float)
    print('x(json) == x(npz):', np.allclose(xj, cv['x']), len(xj), len(cv['x']))
    # reproduce the stored fit at the stored parameters (d_HGo 5.0, not the 6.0 truth)
    t0 = dict(t); t0['d_HGo'] = d['phys']['d_HGo'][0]
    m = make_model(t0, fixed, xj)
    f = model_y(m, xj, t0)
    fj = np.asarray(d['fit'], float)
    sel = window(cv)
    rel = np.abs(f[sel] / fj[sel] - 1)
    print('model vs stored fit in window: max rel %.3g, median %.3g' % (rel.max(), np.median(rel)))
    s = np.asarray(cv['sigma_meas'], float)[sel]; R = np.asarray(cv['R_corr'], float)[sel]
    print('window points', int(sel.sum()), ' sigma/R: median %.3g  max %.3g  >0.1: %d  >0.3: %d'
          % (np.median(s / R), np.max(s / R), np.sum(s / R > 0.1), np.sum(s / R > 0.3)))
    print('sqrt diag Sigma_logc', np.sqrt(np.diag(cv['Sigma_logc'])))
    _, W, wv = make_dcov(cv, sel)
    print('configs in window', sorted(set(np.asarray(cv['k_index'])[sel].tolist())),
          ' footprint rel sd: max %.3g' % (np.sqrt(float(cv['var_fwhm'])) * np.max(np.abs(wv))))
    # real data: any R <= 0 in the window, over all 13 datasets
    allds = json.load(open(RESULT))['datasets']
    neg = {k: int(np.sum((np.asarray(v['R']) <= 0) & (np.asarray(v['x']) >= XMIN)
                         & (np.asarray(v['x']) <= XMAX))) for k, v in allds.items()}
    print('real data points with R <= 0 in window:', neg)
    for config in ('fixed', 'free'):
        t1 = time.time()
        r = one_replicate((12345, config))
        print('\n[%s] one replicate in %.1f s' % (config, time.time() - t1))
        for k in ('lin_nocov', 'lin_data', 'lin_model', 'lin_exact', 'log'):
            v = r[k]
            if 'error' in v:
                print('  %-10s ERROR %s' % (k, v['error'])); continue
            print('  %-10s ok=%s ' % (k, v['ok']) + ' '.join(
                '%s=%.4g(%s)' % (n, v['est'][n], 'nan' if v['se'][n] is None else '%.2g' % v['se'][n])
                for n in CONFIGS[config]))
        print('  truth      ' + ' '.join('%s=%.4g' % (n, t[n]) for n in CONFIGS[config]))


REAL = ['El_Cat_Si_1_DOPC', 'El_Cat_Si_2_DOPC', 'El_Cat_Si_2_DOPC_HBS_1',
        'El_Cat_Si_2_DOPC_HBS_2']


def real_one(name):
    """The measured data of one Si DOPC dataset, densities free, substrate fixed at the
    joint fit's values; every estimator from the same start (the joint fit, d_HGo 6)."""
    t, fixed, _ = truth(name)
    cv = load_cov(1.0, name)
    sel = window(cv)
    x = np.asarray(cv['x'], float)[sel]
    sig = np.asarray(cv['sigma_meas'], float)[sel]
    y = np.asarray(cv['R_corr'], float)[sel]
    dcov, _, _ = make_dcov(cv, sel)
    free = CONFIGS['free']
    out = {'name': name, 'n': int(sel.sum())}
    for key, scale, mode, use_cov in (('lin_nocov', 'Linear', 'data', False),
                                      ('lin_data', 'Linear', 'data', True),
                                      ('lin_model', 'Linear', 'model', True),
                                      ('log', 'Log', 'data', True)):
        est, se, ok, info = fit_engine(y, x, sig, dcov if use_cov else None, t, fixed,
                                       free, scale, mode)
        out[key] = {'est': est, 'se': se, 'ok': ok, 'rounds': info.get('rounds'),
                    'converged': info.get('converged')}
    est, se, ok, info = fit_exact(y, x, sig, dcov, t, fixed, free, out['lin_model']['est'])
    out['lin_exact'] = {'est': est, 'se': se, 'ok': ok, **info}
    return out


def real(out):
    from multiprocessing import get_context
    with get_context('spawn').Pool(len(REAL)) as pool:
        res = pool.map(real_one, REAL)
    json.dump(res, open(out, 'w'))
    for r in res:
        ref = r['lin_model']
        print('\n%s (%d points); each row: value  (shift from lin_model / lin_model stderr)'
              % (r['name'], r['n']))
        for n in CONFIGS['free']:
            row = '  %-9s' % n
            for k in ('lin_nocov', 'lin_data', 'lin_model', 'lin_exact', 'log'):
                v, s0 = r[k]['est'][n], ref['se'][n]
                dz = (v - ref['est'][n]) / s0 if s0 else float('nan')
                row += '  %s %.4g (%+.2f)' % (k, v, dz)
            print(row)
        print('  ok:', {k: r[k]['ok'] for k in ('lin_nocov', 'lin_data', 'lin_model',
                                                 'lin_exact', 'log')},
              ' model rounds:', r['lin_model']['rounds'], r['lin_model']['converged'])


def run(config, nrep, out):
    from multiprocessing import get_context
    ctx = get_context('spawn')
    jobs = [(1000 + i, config) for i in range(nrep)]
    t1 = time.time()
    with ctx.Pool(min(30, os.cpu_count() or 2)) as pool:
        res = pool.map(one_replicate, jobs, chunksize=1)
    json.dump({'config': config, 'truth': truth()[0], 'results': res}, open(out, 'w'))
    print('%d replicates in %.0f s -> %s' % (nrep, time.time() - t1, out))


def summary(paths):
    """The tables spec 34 section 3 quotes, from the JSON files ``run`` wrote."""
    keys = ('lin_nocov', 'lin_data', 'lin_model', 'lin_exact', 'log')
    for path in paths:
        d = json.load(open(path))
        t, res = d['truth'], d['results']
        good = [r for r in res if all('est' in r.get(k, {}) for k in keys)]
        names = list(good[0]['lin_model']['est'])
        print('\n=== %s: %d replicates (%d with every estimator), free = %s'
              % (d['config'], len(res), len(good), names))
        print('not ok: %s' % {k: sum(not r[k]['ok'] for r in good) for k in keys})
        rnd = [r['lin_model'].get('rounds') for r in good]
        print('lin_model rounds: %s' % dict(zip(*np.unique(
            [x for x in rnd if x is not None], return_counts=True))))
        print('%-9s %-10s %8s %8s %8s %8s' % ('param', 'estimator', 'bias/sd',
                                            'sd/sdLX', 'se/sd', 'cover'))
        for n in names:
            sd_ref = np.std([r['lin_exact']['est'][n] for r in good], ddof=1)
            for k in keys:
                e = np.array([r[k]['est'][n] for r in good])
                sd = e.std(ddof=1)
                se = np.array([np.nan if r[k]['se'][n] is None else r[k]['se'][n]
                               for r in good])
                ok = np.isfinite(se)
                print('%-9s %-10s %+8.3f %8.3f %8.3f %8.3f' % (
                    n, k, (e.mean() - t[n]) / sd, sd / sd_ref, np.nanmean(se) / sd,
                    np.mean(np.abs(e[ok] - t[n]) <= se[ok])))
        print('mean |A - lin_exact| / sd(lin_exact):')
        for k in keys:
            if k == 'lin_exact':
                continue
            row = []
            for n in names:
                a = np.array([r[k]['est'][n] for r in good])
                b = np.array([r['lin_exact']['est'][n] for r in good])
                row.append('%s %.3f' % (n, np.mean(np.abs(a - b)) / b.std(ddof=1)))
            print('  %-10s %s' % (k, ', '.join(row)))


if __name__ == '__main__':
    if sys.argv[1] == 'check':
        check()
    elif sys.argv[1] == 'real':
        real(sys.argv[2])
    elif sys.argv[1] == 'run':
        run(sys.argv[2], int(sys.argv[3]), sys.argv[4])
    elif sys.argv[1] == 'summary':
        summary(sys.argv[2:])
