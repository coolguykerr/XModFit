"""Validation harness for the model-independent EDP enumerator (edpscan/).

A  on-lattice kinematic data: the a-fit is exact, the family is complete (2^m) and
   contains the truth.
B  realistic synthetic (off-lattice 2-box, Parratt, 1 % noise): the best accepted EDP
   is the truth to within 0.03 e/A^3, every accepted endpoint is certified, the audit
   finds nothing the enumeration missed.
C  real in-tree fixture (NX DPPC, handoff/36-walkthrough/data/new_rrf.txt): the run
   completes, minima are certified and qoff is inside its bound.
D  adapters: XLayers' analytic EDP == its own Model_EDP; Biphasic's coherent average ==
   its own Total_EDP (aveed).
E  EDP fit: XLayers recovers its own parameters and z0; the plateau proposal; a resized
   layer function has the right shape and free set.
F  guards (fake host): joint fit, multi-column, footprint model refused; raw R
   normalised; Biphasic incoherent suggests the incoherent regime.
G  the Parratt copy is identical to Functions/XRR/XLayers.parratt_numba.
H  certification: FD Hessian vs an exact one; planted saddle / flat / railed cases;
   saddle descent ends at a minimum.
I  .edpscan round trip; text export.
J  lateral regime: incoherent labelling warns; the incoherent sum is reproduced by a
   single effective profile (the Fejer-Riesz consequence, measured).
K  covariance (GLS): a diagonal C reproduces the independent-error path; the a-fit with a
   correlated C is the explicit GLS solution; the NX DPPC sidecar assembles to the
   exported error column and a sidecar run certifies its minima.
L  seams without metadata: detection on the legacy NX file finds the three true joins;
   the stitch covariance has the random-walk structure; on a synthetic multi-scan
   measurement with injected level steps, detection finds every seam and modelling the
   seams brings the kinematic AIC choice of K back to the clean value.
P  large grids and live reporting (2026-12-16, the dialog hung at "model order: K=37"): a
   family over the cap is not enumerated (two seed members, homometric to the parent); the
   de-duplication leaves no near-duplicates; a scan at a fixed large K reaches its first
   polish quickly and Cancel stops it inside a polish; progress never decreases and the
   live snapshots (data, Patterson, endpoints) arrive with consistent arrays.
Q  penalties (2026-12-16): roughness is 1 for one interface blurred at 1/q_max and scales as
   sigma^-3; exact homometric partners have the same roughness (the regulator cannot pick a
   phase partner); acceptance and K use the data AIC only, the penalties only rank (score,
   prior weights); "auto" picks the largest lambda within the chi2 tolerance.
R  exact-family parents (2026-12-17): auto candidates, the skip of known partners, the stage
   on a saved / loaded result, and auto inside the scan = the stage on the saved result.
S  polish stall stop (2026-12-17): with the stop never reached the polish is the plain
   least_squares one bit for bit; an early stop is certified and lies on the full trajectory;
   old settings load with it on; a DPPC scan with it on and off picks the same K and best AIC.
T  fast Parratt kernel (2026-12-17): parratt_fast = the verbatim recursion on absorbing stacks
   with repeated layers; the merge of identical layers is exact; slab_profile = Grid.profile;
   Grid.parratt_rrf = parratt_rrf_ref through the critical edge; the fast path is faster.
U  analytic Jacobian (2026-12-18): parratt_grad = Richardson differences (dR/drho, dR/dq) and
   unchanged by merging frozen layers; Objective.jac = differences with each penalty, correlated
   noise and a clipped scale; analytic default, old settings load with it; the polish ends
   where the differenced one does; a DPPC scan picks the same K and best AIC, faster.
   Also the exact-family inversion's adjoint (exact.amplitude_jac) and a family with it = differences.
V  certificate from the exact gradient (2026-12-18): the part H toys as residuals with a Jacobian
   (saddle with its exact Hessian, minimum, flat, railed stiff minimum, the KKT cases); on a real
   objective the same verdicts as the chi2-difference certificate, better step agreement, at most
   4n+2 gradients; a DPPC scan gives the same K, best AIC and labels.
W  process pool (2026-12-18): auto worker count; old settings load with it; pooled polishes = serial
   bit for bit, pooled exact-family inversions = serial to rounding (BLAS threads); a DPPC scan with audit and families and
   the family stage on a saved result = serial bit for bit; Cancel inside a pooled batch is
   immediate and leaves no worker running.
X  certificate at the scale bound (2026-12-21): inside the bounds the free branch, unchanged;
   just past a bound ('on bound') the free branch at every step size; well past it ('clipped')
   the held-scale branch; held - free is rank-1 PSD at the kink; a DPPC K=24 endpoint on the
   bound gets one label at every step size.
Y  dip filter and result-only settings (2026-12-21): a single interface has no dip, a minimum between
   two points is seen; every endpoint carries its dip and no accepted one exceeds the limit; reapply
   is idempotent, monotone in the window and the dip limit, fills old results' dips, re-ranks with a
   rank-only curvature, refuses a curvature change for 'fit'-mode results and search settings.
Z  box screen (2026-12-21): the box-model Jacobian (one roughness and one per interface); data from a
   3-box film give a lowest AIC at 3-4 boxes; chi2 never rises with N; pooled = serial bit for bit;
   propose_boxes / resized_layer_function / fit_family carry the refitted boxes and per-interface sigma.

Run:  "C:/Users/kerr/.conda/envs/cmc-py39/python.exe" validate_edpscan.py [--part ABC...]
"""
import os
import sys
import time
import types

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
# the NX DPPC fixtures (new_rrf.txt + its .cov.json sidecar, old_rrf.txt); the one place
# the stock export and the fork differ, so every part reads them through this
FIXTURES = os.path.join(ROOT, 'handoff', '36-walkthrough', 'data')
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
os.chdir(ROOT)
for _p in (ROOT, os.path.join(ROOT, 'Functions')):
    if _p not in sys.path:
        sys.path.insert(0, _p)
try:                       # the local xraydb/ directory has no source: stub it (CLAUDE.md)
    import xraydb as _xr
    _real = hasattr(_xr, 'XrayDB')
except Exception:
    _real = False
if not _real:
    _m = types.ModuleType('xraydb')

    class _XrayDB(object):
        def __init__(self, *a, **k):
            pass
    _m.XrayDB = _XrayDB
    _m.f0 = lambda *a, **k: np.array([1.0])
    _m.atomic_number = lambda s: 1
    _m.xray_delta_beta = lambda *a, **k: (0.0, 0.0, 0.0)
    sys.modules['xraydb'] = _m

from tests.harness import check, check_close, finish  # noqa: E402

RT, RB = 0.0, 0.334


def _parts():
    if '--part' in sys.argv:
        return set(sys.argv[sys.argv.index('--part') + 1].upper())
    return set('ABCDEFGHIJKLMNOPQRSTUVWXYZ')


def part_A():
    print('Part A: on-lattice kinematic exactness')
    from edpscan import grid as GR, family as FA
    qmax = 0.55
    dz = np.pi / qmax
    q = np.linspace(0.026, qmax, 80)
    grid = GR.Grid(4, dz, RT, RB)
    g_true = np.array([0.30, 0.0, 0.0, 0.15, -0.116])
    r = grid.kin_rrf(q, g_true, 3.0)
    e = 0.01 * r + 1e-5
    fit = GR.afit(q, r, e, grid, 3.0, 0.0)
    a_true = np.array([np.sum(g_true[:len(g_true) - k] * g_true[k:]) for k in range(5)])
    check('a-fit chi2 ~ 0', fit['chi2'] < 1e-12, '%.2e' % fit['chi2'])
    check_close('a-fit recovers a', float(np.max(np.abs(fit['a'] - a_true))), 0.0, 1e-10)
    check_close('yscale = 1', fit['yscale'], 1.0, 1e-9)
    mem, m, info = FA.factor(fit['a'], grid.contrast)
    check('family complete, |family| = 2^m = 8', info['family_complete'] and len(mem) == 8 and m == 3,
          '|family| %d m %d' % (len(mem), m))
    check('family contains the truth', min(np.max(np.abs(g - g_true)) for g in mem) < 1e-10)
    off = GR.afit(q, r, e, grid, 2.9, 0.0)
    check('sigma is identified (chi2 rises off the truth)', off['chi2'] > 1e2, '%.1f' % off['chi2'])


def _synthetic(seed=7):
    from edpscan import grid as GR
    rng = np.random.default_rng(seed)
    q = np.linspace(0.026, 0.55, 80)
    tg = GR.Grid(2, 1.0, RT, RB)
    tg.zpos = np.array([0.0, 15.0, 23.5]); tg.K = 2
    st = np.array([0.30, 0.16, -0.126])
    r0 = tg.parratt_rrf(q, st, 3.2, 0.0)
    e = 0.01 * r0 + 2e-5
    return q, r0 + rng.normal(0, e), e, tg, st


def part_B():
    print('Part B: realistic synthetic, full route')
    from edpscan import scan as SC, results as RS, family as FA
    q, r, e, tg, st = _synthetic()
    s = RS.Settings(rho_top=RT, rho_bottom=RB, qmin=0.026, audit_n=8, max_polish=200)
    t = time.time()
    res = SC.run_scan(q, r, e, s)
    print('    (%.0f s)' % (time.time() - t))
    check('some minima accepted', len(res.accepted) > 0, '%d' % len(res.accepted))
    check('every accepted endpoint is certified + converged',
          all(res.minima[i].certified for i in res.accepted))
    b = min((res.minima[i] for i in res.accepted), key=lambda m: m.chi2)
    check('best chi2/N < 1 (truth 0.81)', b.chi2 / len(res.q) < 1.0, '%.3f' % (b.chi2 / len(res.q)))
    z = np.arange(-40, 80, res.dz / SC.SAMPLES_PER_CELL)
    pt = tg.profile(st, 3.2, z=z)
    dev = min(FA.aligned_deviation(SC.profile_of(res, res.minima[i], z), pt, len(z) // 3, 1) for i in res.accepted)
    check('an accepted EDP is the truth to 0.03 e/A^3', dev < 0.03, '%.4f' % dev)
    a = res.audit.get('summary') or {}
    check('audit found no accepted minimum the enumeration missed', a.get('audit_only_accepted', 1) == 0,
          str(a))
    check('summary carries q range, dz, K and spread',
          all(k in res.summary() for k in ('q_min', 'q_max', 'dz', 'K', 'chi2n_spread')))
    return res


def part_C():
    print('Part C: in-tree real fixture (NX DPPC)')
    from edpscan import scan as SC, results as RS
    path = os.path.join(FIXTURES, 'new_rrf.txt')
    if not os.path.isfile(path):
        print('    fixture missing (%s), part C skipped' % path)
        return
    d = np.loadtxt(path)
    s = RS.Settings(rho_top=RT, rho_bottom=RB, audit_n=0, max_polish=60)
    res = SC.run_scan(d[:, 0], d[:, 1], d[:, 2], s, dataset='dppc')
    check('DPPC: minima accepted', len(res.accepted) > 0, res.warnings and res.warnings[0] or '')
    if res.accepted:
        b = res.minima[res.accepted[0]]
        check('DPPC: certified', b.certified, b.label)
        check('DPPC: qoff inside its bound', abs(b.qoff) < s.qoff_max, '%+.5f' % b.qoff)
        check('DPPC: yscale plausible', 0.85 < b.yscale < 1.25, '%.3f' % b.yscale)


def _xlayers(q):
    from Functions.XRR.XLayers import XLayers
    mp = {'Model': {'Layers': ['top', 'tail', 'head', 'bottom'], 'd': [0.0, 15.0, 8.5, 1.0],
                    'rho': [0.0, 0.30, 0.46, RB], 'mu': [0.0] * 4, 'sig': [0.0, 3.2, 3.2, 3.2]}}
    return XLayers(x=q, mpar=mp, rrf=True, fix_sig=True)


def part_D():
    print('Part D: adapters')
    from edpscan import adapters as AD
    q = np.linspace(0.026, 0.55, 60)
    f = _xlayers(q)
    f.__fit__ = False
    f.y()
    ed = f.output_params['Model_EDP']
    ad = AD.adapter_for(f)
    check('XLayers -> analytic layer adapter, smooth', isinstance(ad, AD.LayerAdapter) and ad.smooth)
    check_close('XLayers adapter == Model_EDP', float(np.max(np.abs(ad.edp(f.params, ed['x']) - ed['y']))), 0, 1e-12)
    from Functions.XRR.XLayers_Biphasic import XLayers_Biphasic
    mp = {'Phase1': {'Layers': ['top', 'tail', 'head', 'bottom'], 'd': [0.0, 15.0, 8.5, 1.0],
                     'rho': [0.0, 0.30, 0.46, RB], 'mu': [0.0] * 4, 'sig': [0.0, 3.0, 3.0, 3.0]},
          'Phase2': {'Layers': ['top', 'tail', 'head', 'prot', 'bottom'], 'd': [0.0, 15.0, 8.5, 30.0, 1.0],
                     'rho': [0.0, 0.30, 0.46, 0.40, RB], 'mu': [0.0] * 5, 'sig': [0.0, 3.0, 3.0, 3.0, 3.0]}}
    b = XLayers_Biphasic(x=q, mpar=mp, coherrent=True, aveed=True, cov1=0.6, fix_sig=False)
    b.__fit__ = False
    b.y()
    tot = b.output_params['Total_EDP']
    adb = AD.adapter_for(b)
    L = max(sum(mp[k]['d'][:-1]) for k in mp)
    got = adb.edp(b.params, np.asarray(tot['x']) + L)
    check('Biphasic -> mixture adapter', isinstance(adb, AD.MixtureAdapter))
    check_close('Biphasic coherent average == Total_EDP (aveed)', float(np.max(np.abs(got - tot['y']))), 0, 1e-9)


def part_E():
    print('Part E: EDP fit, layer proposal, resize')
    import copy
    from edpscan import adapters as AD, edpfit as EF, results as RS
    q = np.linspace(0.026, 0.55, 60)
    f = _xlayers(q)
    ad = AD.adapter_for(f)
    z = np.arange(-20, 50, 0.25)
    tgt = ad.edp(f.params, z - 2.0)
    p = copy.deepcopy(f.params)
    for k, v in (('__Model_d_001', 13.0), ('__Model_d_002', 10.0), ('__Model_rho_001', 0.27),
                 ('__Model_rho_002', 0.5), ('__Model_sig_001', 2.5)):
        p[k].set(value=v, vary=True)
    r = EF.fit_edp(ad, p, z, tgt)
    want = dict(__Model_d_001=15.0, __Model_d_002=8.5, __Model_rho_001=0.30, __Model_rho_002=0.46,
                __Model_sig_001=3.2)
    check('EDP fit recovers the parameters', all(abs(r.values[k] - v) < 1e-5 for k, v in want.items()),
          str({k: round(r.values[k], 6) for k in want}))
    check_close('EDP fit recovers z0', r.z0, 2.0, 1e-5)
    check('EDP-fit endpoint certified MIN', r.label == 'MIN', r.label)
    check('qoff/yscale/bkg are never free in an EDP fit', not ({'qoff', 'yscale', 'bkg'} & set(r.free)))
    cells = np.array([0.01, 0.30, 0.31, 0.30, 0.46, 0.45, 0.335])
    d, rho, off = EF.plateaus(cells, 4.0, RT, RB)
    check('plateau proposal: 2 boxes, offset one cell', len(d) == 2 and abs(off - 4.0) < 1e-12,
          'd=%s rho=%s off=%s' % (d, np.round(rho, 3), off))
    m = RS.Minimum(K=7, dz=4.0, g=np.diff(np.r_[RT, cells, RB]), sigma=3.0, qoff=0.0, yscale=1.0, chi2=1.0,
                   label='MIN', eigmin=1.0, cond=1.0, decrement=0.0, agree=0.0, converged=True,
                   origin='enumeration')
    prop = EF.propose_layers(m, RT, RB)
    g3 = EF.resized_layer_function(f, prop['N'], prop)
    mk = list(g3.__mpar__.keys())[0]
    check('resized function has N+2 rows', len(g3.__mpar__[mk]['d']) == prop['N'] + 2)
    free = [k for k in g3.params if g3.params[k].vary and not g3.params[k].expr]
    nb = prop['N'] + 1                                  # index of the bulk row
    check('resized: box d/rho free, bulk fixed, one sig with fix_sig',
          '__Model_d_001' in free and '__Model_rho_002' in free and '__Model_rho_000' not in free
          and '__Model_rho_%03d' % nb not in free and '__Model_sig_002' not in free, ', '.join(free))
    # cells finer than the roughness: an alternation must not become one box per cell
    alt = np.array([0.30, 0.05, 0.55, 0.10, 0.60, 0.15, 0.55, 0.30, 0.40, 0.33])
    ma = RS.Minimum(K=len(alt), dz=4.5, g=np.diff(np.r_[RT, alt, RB]), sigma=5.0, qoff=0.0, yscale=1.0, chi2=1.0,
                    label='MIN', eigmin=1.0, cond=1.0, decrement=0.0, agree=0.0, converged=True,
                    origin='enumeration')
    pa = EF.propose_layers(ma, RT, RB)
    n_raw = len(EF.plateaus(alt, 4.5, RT, RB)[0])
    check('alternating cells with sigma > dz: proposal reads the profile (few boxes, not one per cell)',
          pa['N'] <= 3 and n_raw >= 6, 'N %d (raw cells: %d)' % (pa['N'], n_raw))


class _Fit(object):
    pass


class _Host(object):
    pass


def part_F():
    print('Part F: guards')
    from edpscan import data as DA
    from fastscan import core as fs_core
    q = np.linspace(0.02, 0.5, 50)
    f = _xlayers(q)
    h = _Host()
    fit = _Fit(); fit.func = f; fit.x = q; fit.y = np.ones_like(q) * 0.5; fit.yerr = np.ones_like(q) * 0.01
    fit.mask = None
    h.fit = fit; h.sfnames = ['1<>C:/x/a.txt']; h.xmin = {'1<>C:/x/a.txt': 0.0}; h.xmax = {'1<>C:/x/a.txt': 1.0}
    fit.objectives = []
    try:
        DA.from_host(h); check('joint fit refused', False)
    except DA.NotApplicable:
        check('joint fit refused', True)
    del fit.objectives
    fit.x = {'a': q}
    try:
        DA.from_host(h); check('multi-column refused', False)
    except DA.NotApplicable:
        check('multi-column refused', True)
    fit.x = q
    p = DA.from_host(h)
    check('R/R_F model: not renormalised; bulks from the table',
          not p.normalised_here and abs(p.rho_bottom - RB) < 1e-12)
    f.rrf = False
    rf = __import__('edpscan.parratt', fromlist=['x'])
    fit.y = rf.fresnel(q, RT, RB, rf.lam_from_E(10.0)) * 0.5
    p = DA.from_host(h)
    check('raw R divided by R_F', p.normalised_here and np.allclose(p.r, 0.5), '%s' % p.notes)
    fit.y = np.full_like(q, 0.5)                # R/R_F data under a model set to raw R
    p = DA.from_host(h)
    class _PeriodicLike(object):
        averaging = 'incoherent'
    check('a model averaging domains incoherently (XLayers_Periodic_Dist) suggests the incoherent regime',
          DA.lateral_default(_PeriodicLike()) == 'incoherent')
    check('R/R_F data under a raw-R model: not divided again, with a note',
          not p.normalised_here and np.allclose(p.r, 0.5) and any('look like R/R_F' in n for n in p.notes),
          '%s' % p.notes)
    f.rrf = True
    from Functions.XRR.XLayers_Biphasic import XLayers_Biphasic
    fit.func = XLayers_Biphasic(x=q, coherrent=False)
    check('Biphasic incoherent suggests the incoherent regime', DA.from_host(h).lateral == 'incoherent')

    class XLayers_Beamfootprint(object):
        pass
    fit.func = XLayers_Beamfootprint()
    try:
        DA.from_host(h); check('footprint model refused', False)
    except DA.NotApplicable:
        check('footprint model refused', True)
    _ = fs_core


def part_G():
    print('Part G: Parratt identity')
    from Functions.XRR import XLayers as XL
    from edpscan import parratt as P
    rng = np.random.default_rng(3)
    q = np.linspace(0.01, 0.7, 120)
    d = np.r_[0.0, rng.uniform(0.5, 3, 60), 1.0]
    rho = np.r_[0.0, rng.uniform(0, 0.6, 60), RB]
    beta = np.r_[0.0, rng.uniform(0, 1e-8, 60), 0.0]
    a = XL.parratt_numba(q, 1.54, d, rho, beta)[0]
    b = P.parratt_numba(q, 1.54, d, rho, beta)
    check('edpscan.parratt == XLayers.parratt_numba', np.array_equal(a, b), '%.2e' % np.max(np.abs(a - b)))


def part_H():
    print('Part H: certification')
    from edpscan import certify as CE

    class Toy(object):
        def __init__(s, fn, lo, hi):
            s.chi2, s.lo, s.hi = fn, np.array(lo, float), np.array(hi, float)
    # exact Hessian of a quartic
    A = np.array([[3.0, 1.0], [1.0, 2.0]])
    f = lambda u: float((u @ A @ u) ** 2 / 10 + u @ A @ u)
    u0 = np.array([0.3, -0.2])
    s = u0 @ A @ u0
    He = (2 * np.outer(2 * A @ u0, 2 * A @ u0) / 10 + 2 * s * 2 * A / 10) + 2 * A
    Hfd = CE.fd_hessian(f, u0, np.full(2, 1e-5))
    check_close('FD Hessian vs exact (rel)', float(np.max(np.abs(Hfd - He)) / np.max(np.abs(He))), 0, 1e-6)
    sad = lambda u: u[0] ** 2 - u[1] ** 2 + u[1] ** 4
    check('planted saddle -> SADDLE', CE.certify(Toy(sad, [-2, -2], [2, 2]), np.zeros(2))['label'] == 'SADDLE')
    check('planted minimum -> MIN', CE.certify(Toy(sad, [-2, -2], [2, 2]), np.array([0, 2 ** -0.5]))['label'] == 'MIN')
    check('flat direction -> DEGENERATE',
          CE.certify(Toy(lambda u: (u[0] + u[1]) ** 2, [-2, -2], [2, 2]), np.zeros(2))['label'] == 'DEGENERATE')
    check('railed -> MIN-BOUND',
          CE.certify(Toy(lambda u: (u[0] - 3) ** 2 + u[1] ** 2, [-2, -2], [2, 2]), np.array([2.0, 0.0]))['label']
          == 'MIN-BOUND')
    # railed + stiff coupling (2026-12-15): c (u0 + u1 - 3)^2 + u1^2 on [-2, 2]^2 has its minimum on
    # the bound u0 = 2 (u1 = c/(c+1), outward slope), so the free gradient there is zero. The old
    # certificate evaluated the gradient at a copy with u0 shifted inward and reported a fake
    # decrement ~6e-3 (> tol): railed minima on stiff real-data objectives were never certified
    # (f7 / hTIM4 exact partners).
    cst = 1e6
    stiff = lambda a: (lambda u: cst * (u[0] + u[1] - a) ** 2 + u[1] ** 2)
    cr = CE.certify(Toy(stiff(3.0), [-2, -2], [2, 2]), np.array([2.0, cst / (cst + 1.0)]))
    check('railed stiff minimum: decrement at the true point, converged',
          cr['label'] == 'MIN-BOUND' and cr['converged'] and abs(cr['decrement']) < 1e-6 and cr['kkt'] == 0.0,
          '%s dec %.3g kkt %.3g' % (cr['label'], cr['decrement'], cr['kkt']))
    # KKT: the same valley with a = 1 has its minimum INSIDE (u0 = 1); at (2, -c/(c+1)) the free
    # gradient is zero too, but chi2 falls inward along the stiff coupled valley. A per-coordinate
    # slope test sees only 0.5 s^2 / H_00 ~ 1e-6; the active-set decrement sees the true drop ~1.
    ck = CE.certify(Toy(stiff(1.0), [-2, -2], [2, 2]), np.array([2.0, -cst / (cst + 1.0)]))
    check('railed point with descent along a coupled valley is not converged (KKT)',
          not ck['converged'] and ck['kkt'] > 0.5 and ck['kkt_active'] == 1,
          'dec %.3g kkt %.3g' % (ck['decrement'], ck['kkt']))
    ck2 = CE.certify(Toy(lambda u: (u[0] - 1.0) ** 2 + u[1] ** 2, [-2, -2], [2, 2]), np.array([2.0 - 1e-5, 0.0]))
    check('railed point with an inward descent slope is not converged (KKT)', not ck2['converged'] and ck2['kkt'] > 0.1,
          'dec %.3g kkt %.3g' % (ck2['decrement'], ck2['kkt']))
    ok_ = CE.certify(Toy(lambda u: (u[0] - 3.0) ** 2 + u[1] ** 2, [-2, -2], [2, 2]), np.array([2.0, 0.0]))
    check('railed point with an outward slope passes KKT', ok_['converged'] and ok_['kkt'] == 0.0,
          'dec %.3g kkt %.3g' % (ok_['decrement'], ok_['kkt']))
    # saddle descent on a real grid objective is exercised in part B; check the helper here

    class LSObj(Toy):
        def __init__(s):
            Toy.__init__(s, lambda u: float(s.resid(u) @ s.resid(u)), [-2, -2], [2, 2])

        def resid(s, u):
            return np.array([u[0], u[1] ** 2 - 0.5])
    o = LSObj()
    u, c, cert, note = CE.polish_and_certify(o, np.array([0.0, 1e-9]))
    check('polish from the saddle line ends at a MIN', cert['label'] == 'MIN' and abs(abs(u[1]) - 2 ** -0.5) < 1e-6,
          '%s %s %s' % (cert['label'], u, note))


def part_I(res):
    print('Part I: persistence')
    import tempfile
    from edpscan import results as RS
    if res is None:
        print('    needs part B; skipped')
        return
    d = tempfile.mkdtemp()
    p = RS.save(res, os.path.join(d, 't.edpscan'))
    r2 = RS.load(p)
    check('round trip keeps minima, accepted, reps', len(r2.minima) == len(res.minima)
          and r2.accepted == res.accepted and r2.reps == res.reps)
    check('round trip keeps g exactly', all(np.array_equal(a.g, b.g) for a, b in zip(res.minima, r2.minima)))
    t = RS.export_profiles(res, os.path.join(d, 't.txt'))
    arr = np.loadtxt(t)
    check('export has z + one column per distinct EDP', arr.shape[1] == 1 + len(res.reps))


def part_J():
    print('Part J: lateral regime')
    from edpscan import grid as GR, family as FA, results as RS, scan as SC
    # incoherent sum of two on-lattice films, kinematic: one single profile reproduces it
    qmax = 0.55
    dz = np.pi / qmax
    q = np.linspace(0.026, qmax, 80)
    grid = GR.Grid(6, dz, RT, RB)
    g1 = np.array([0.30, 0.0, 0.16, -0.126, 0.0, 0.0, 0.0])            # lipid
    g2 = np.array([0.30, 0.0, 0.16, 0.10, 0.0, 0.0, -0.226])           # lipid + dense 3-cell layer
    r = 0.5 * grid.kin_rrf(q, g1, 3.0) + 0.5 * grid.kin_rrf(q, g2, 3.0)
    e = 0.01 * r + 1e-5
    fit = GR.afit(q, r, e, grid, 3.0, 0.0)
    check('incoherent sum fitted EXACTLY by one profile family (Fejer-Riesz)', fit['chi2'] < 1e-10,
          '%.2e' % fit['chi2'])
    mem, m, info = FA.factor(fit['a'], grid.contrast)
    gbar = 0.5 * (g1 + g2)
    dev = min(np.max(np.abs(g - gbar)) for g in mem)
    dev1 = min(np.max(np.abs(g - g1)) for g in mem)
    dev2 = min(np.max(np.abs(g - g2)) for g in mem)
    print('    effective-family distance (max |dg|): to average %.3f, to phase 1 %.3f, to phase 2 %.3f'
          % (dev, dev1, dev2))
    check('...the area average is NOT a member (effective != average)', dev > 1e-3, '%.4f' % dev)
    check('...nor is either phase', min(dev1, dev2) > 1e-3, '%.4f / %.4f' % (dev1, dev2))
    s = RS.Settings(rho_top=RT, rho_bottom=RB, qmin=0.026, audit_n=0, max_polish=8, lateral='incoherent')
    q2, r2, e2, _, _ = _synthetic()
    res = SC.run_scan(q2, r2, e2, s)
    check('incoherent regime is flagged in the warnings', any('EFFECTIVE' in w for w in res.warnings))


def part_K():
    print('Part K: covariance (GLS)')
    from edpscan import grid as GR, scan as SC, results as RS, data as DA
    q, r, e, tg, st = _synthetic()
    grid = GR.Grid(6, np.pi / (1.25 * q.max()), RT, RB)
    a = GR.afit(q, r, e, grid, 3.0, 0.0)
    b = GR.afit(q, r, GR.Noise(C=np.diag(e ** 2)), grid, 3.0, 0.0)
    check_close('diagonal C == independent errors (a-fit chi2, rel)', abs(a['chi2'] / b['chi2'] - 1), 0, 1e-10)
    rng = np.random.default_rng(2)
    W = np.zeros((len(q), 3)); W[np.arange(len(q)), np.minimum(np.arange(len(q)) // 27, 2)] = 1
    C = np.diag(e ** 2) + (r[:, None] * W) @ np.diag([0.0, 4e-4, 9e-4]) @ (r[:, None] * W).T
    nz = GR.Noise(C=C)
    c = GR.afit(q, r, nz, grid, 3.0, 0.0)
    X = GR.kin_design(q, grid, 3.0, 0.0)
    Ci = np.linalg.inv(C)
    c_ref = np.linalg.solve(X.T @ Ci @ X, X.T @ Ci @ r)
    if c['feasible_unconstrained']:
        check_close('correlated C: a-fit == explicit GLS (max rel)', float(np.max(np.abs(c['c'] - c_ref)) /
                                                                        np.max(np.abs(c_ref))), 0, 1e-6)
    resid = r - X @ c['c']
    check_close('GLS chi2 == r^T C^-1 r (rel)', abs(c['chi2'] / float(resid @ Ci @ resid) - 1), 0, 1e-8)
    path = os.path.join(FIXTURES, 'new_rrf.txt')
    cpath = path.replace('.txt', '.cov.json')
    if not (os.path.isfile(path) and os.path.isfile(cpath)):
        print('    NX fixture missing (%s); sidecar checks skipped' % path)
        return
    import covariance_core as cc
    d = np.loadtxt(path)
    cov = cc.load_covariance(cpath)
    Cn, yf, note = DA.covariance_for(cov, d[:, 0], d[:, 1], np.arange(len(d)))
    check('NX sidecar loads and matches the data', Cn is not None, note)
    check_close('sqrt(diag C) == the exported error column, to file precision (max rel)',
                float(np.max(np.abs(np.sqrt(np.diag(Cn)) / d[:, 2] - 1))), 0, 5e-4)
    s = RS.Settings(rho_top=RT, rho_bottom=RB, audit_n=0, max_polish=40)
    res = SC.run_scan(d[:, 0], d[:, 1], d[:, 2], s, C=Cn)
    check('NX with the sidecar: certified minima accepted', len(res.accepted) > 0 and
          all(res.minima[i].certified for i in res.accepted), '%d accepted' % len(res.accepted))
    check('the result says it used the covariance', res.summary().get('covariance') is True
          and any('GLS' in w for w in res.warnings))


def _scans_synthetic(seed, levels, scale=3e7):
    """A Lipid1-like 6-scan measurement: its q grid and seam positions, counting errors from
    the per-scan attenuation, and per-segment level offsets ``levels`` (fractions)."""
    from edpscan import grid as GR, parratt as PP
    rng = np.random.default_rng(seed)
    q = np.r_[np.arange(0.0268, 0.0328, 0.001), np.arange(0.0328, 0.0508, 0.002),
              np.arange(0.0508, 0.1708, 0.005), np.arange(0.1708, 0.5509, 0.01)]
    starts = [0.0288, 0.0408, 0.0908, 0.1508, 0.4508]
    att = [1.0, 0.25, 0.06, 0.012, 0.002, 0.0004]      # each new scan removes absorbers
    tg = GR.Grid(2, 1.0, RT, RB); tg.zpos = np.array([0.0, 16.0, 25.0]); tg.K = 2
    rr = tg.parratt_rrf(q, np.array([0.31, 0.16, -0.136]), 3.0, 0.0)
    raw = rr * PP.fresnel(q, RT, RB, PP.lam_from_E(10.0))
    seg = np.searchsorted(np.array(starts) - 1e-6, q)
    rel = 1.0 / np.sqrt(raw / np.array(att)[seg] * scale)
    lvl = (1.0 + np.asarray(levels, float))[seg]
    return q, rr * lvl * (1 + rel * rng.normal(size=len(q))), rel * rr, starts


def part_L():
    print('Part L: seams without metadata')
    from edpscan import seams as SM, grid as GR, scan as SC, results as RS
    path = os.path.join(FIXTURES, 'old_rrf.txt')
    if os.path.isfile(path):
        d = np.loadtxt(path)
        found = SM.detect(d[:, 0], d[:, 1], d[:, 2], RT, RB)
        true = [0.035, 0.09, 0.17]              # the joins, from the LSS_Reader2 sidecar of the same scans
        dq = np.median(np.diff(d[:, 0]))
        check('legacy NX file: every true join detected (within 2 points)',
              all(min(abs(f - t) for f in found) <= 2.5 * dq for t in true), 'found %s' % found)
    q = np.linspace(0.03, 0.3, 30); r = np.linspace(1, 0.1, 30); e = 0.01 * r
    C = SM.stitch_covariance(q, r, e, [0.1, 0.2], step=0.02)
    i, j = 25, 28                                # both in segment 2
    check_close('stitch covariance: same segment 2 -> r_i r_j s^2 * 2', C[i, j], r[i] * r[j] * 0.02 ** 2 * 2, 1e-15)
    check_close('stitch covariance: segment 0 is the anchor', C[0, 5], 0.0, 1e-18)
    Ks = list(range(4, 14))
    def kin_best(q, r, e, C=None):
        st = RS.Settings(rho_top=RT, rho_bottom=RB, qmin=0.026)
        dz = np.pi / (1.25 * q.max())
        nz = GR.Noise(C=C) if C is not None else GR.Noise(e=e)
        out = {}
        for K in Ks:
            g = GR.Grid(K, dz, RT, RB)
            sols = GR.afit_basins(q, r, nz, g, (1.0, 8.0), (-1e-3, 1e-3))
            if sols:
                out[K] = min(s_['chi2'] for s_ in sols) + 2 * (K + 3)
        return min(out, key=out.get)
    from edpscan import data as DA
    mk = lambda C, sc: DA.Prepared(q=np.zeros(3), r=np.zeros(3), e=np.ones(3), dataset='', path='', model='',
                                   rho_top=0, rho_bottom=0.334, E=10, normalised_here=False, lateral='coherent',
                                   C=C, sidecar=sc)
    check('seam policy: detect with no sidecar', DA.seam_policy(mk(None, ''))[0])
    check('seam policy: not with a sidecar in use', not DA.seam_policy(mk(np.eye(3), 'x.cov.json'))[0])
    check('seam policy: not with a sidecar attached-but-unused or beside the file',
          not DA.seam_policy(mk(None, 'x.cov.json'))[0])
    nx = FIXTURES
    if os.path.isdir(nx):
        check('the sidecar beside new_rrf.txt is found; none beside old_rrf.txt',
              DA.sidecar_next_to(os.path.join(nx, 'new_rrf.txt')).endswith('new_rrf.cov.json')
              and DA.sidecar_next_to(os.path.join(nx, 'old_rrf.txt')) == '')
    lv = [-0.0164, -0.0206, -0.0102, -0.0129, 0.0, 0.0186]   # the segment levels fitted on Lipid1_Data1
    q, r0, e0, starts = _scans_synthetic(2, [0.0] * 6)
    q, r, e, starts = _scans_synthetic(2, lv)
    found = SM.detect(q, r, e, RT, RB)
    check('synthetic: every seam detected', all(any(abs(f - s_) < 1e-9 for f in found) for s_ in starts),
          'found %s, true %s' % (np.round(found, 4).tolist(), starts))
    k_clean = kin_best(q, r0, e0)
    k_steps = kin_best(q, r, e)
    k_model = kin_best(q, r, e, SM.stitch_covariance(q, r, e, found, 0.02))
    print('    AIC-best K: clean %d, with steps %d, with steps + seams modelled %d' % (k_clean, k_steps, k_model))
    check('modelling the seams brings K back near the clean choice', abs(k_model - k_clean) <= 1 and k_steps > k_model,
          'clean %d / steps %d / modelled %d' % (k_clean, k_steps, k_model))



def part_M():
    """The 2026-12-14 fixes to the real-data campaign's problems P1-P7."""
    print('Part M: real-data campaign fixes')
    from scipy.optimize import minimize
    from edpscan import seams as SM, grid as GR, scan as SC, results as RS
    # P6: the constrained a-fit is exact (LSI -> NNLS), not SLSQP
    rng = np.random.default_rng(11)
    E = rng.normal(size=(60, 8)); f = rng.normal(size=60); G = rng.normal(size=(40, 8))
    G *= np.sign(G @ rng.normal(size=8))[:, None]       # a cone with an interior
    x = GR._lsi(E, f, G)
    # KKT certificate: feasible, and the gradient is a non-negative combination of the active
    # constraint normals (SLSQP is no reference: on this problem it did not converge once)
    from scipy.optimize import nnls as _nnls
    gx = G @ x
    act = np.abs(gx) < 1e-9 * max(1.0, np.max(np.abs(gx)))
    grad = E.T @ (E @ x - f)
    if act.any():
        lam, resn = _nnls(G[act].T, grad)
    else:
        lam, resn = np.zeros(0), float(np.linalg.norm(grad))
    check('LSI: KKT point (feasible; gradient = active normals x lambda >= 0)',
          np.min(gx) > -1e-9 and 0 < act.sum() < len(gx) and resn < 1e-8 * max(1.0, np.linalg.norm(E.T @ f)),
          'min Gx %.2g, %d active, |x| %.3g, KKT residual %.2g' % (np.min(gx), int(act.sum()), np.linalg.norm(x), resn))
    d = np.loadtxt(os.path.join(FIXTURES, 'old_rrf.txt'))
    q, r, e = d[:, 0], d[:, 1], d[:, 2]
    k = q > 0.03
    q, r, e = q[k], r[k], e[k]
    dz = np.pi / (1.25 * q.max())
    g = GR.Grid(14, dz, RT, RB)
    obj = []
    for s_ in 5.0 + 1e-8 * np.arange(6):
        a = GR.afit(q, r, e, g, s_, 2e-4)
        obj.append(a['chi2'])
        infeas = not a['feasible_unconstrained']
    check('a-fit chi2 is stable under 1e-8 changes of sigma (SLSQP swung 60 -> 15000 on hTIM3_A2)',
          (max(obj) - min(obj)) / min(obj) < 1e-6, 'spread %.3g, constrained %s' % (max(obj) - min(obj), infeas))
    best, prev = {}, []
    for K in range(6, 12):
        sols = GR.afit_basins(q, r, e, GR.Grid(K, dz, RT, RB), (1.0, 8.0), (-1e-3, 1e-3), starts=prev)
        best[K] = min(s_['obj'] for s_ in sols)
        prev = [(s_['sigma'], s_['qoff']) for s_ in sols]
    check('nested grids: the best kinematic chi2 never rises with K',
          all(best[K + 1] <= best[K] * (1 + 1e-9) for K in range(6, 11)),
          ', '.join('%d: %.2f' % kv for kv in best.items()))
    # P7: a re-measured point (same q, smaller error) is not a seam; a persistent drop is
    qs = np.linspace(0.05, 0.3, 40)
    rs = np.exp(-qs * 8)
    es = 0.02 * rs
    qd = np.insert(qs, 20, qs[20]); rd = np.insert(rs, 20, rs[20]); ed = np.insert(es, 20, 0.3 * es[20])
    check('seams: a duplicate-q re-measurement is not flagged', SM.detect(qd, rd, ed, rrf=False) == [],
          str(SM.detect(qd, rd, ed, rrf=False)))
    ej = es.copy(); ej[25:] *= 0.3
    check('seams: a persistent drop is flagged at its first point',
          SM.detect(qs, rs, ej, rrf=False) == [float(qs[25])], str(SM.detect(qs, rs, ej, rrf=False)))
    # P3: the seam step is estimated from the data
    lv = [-0.0164, -0.0206, -0.0102, -0.0129, 0.0, 0.0186]
    qq, r0, e0, starts = _scans_synthetic(3, [0.0] * 6)
    _, r1, e1, _ = _scans_synthetic(3, lv)
    tg = GR.Grid(2, 1.0, RT, RB); tg.zpos = np.array([0.0, 16.0, 25.0]); tg.K = 2
    truth = tg.parratt_rrf(qq, np.array([0.31, 0.16, -0.136]), 3.0, 0.0)
    s_steps, _ = SM.estimate_step(qq, r1, e1, starts, truth)
    s_none, info0 = SM.estimate_step(qq, r0, e0, starts, truth)
    steps = np.diff(np.log1p(lv))
    rms = float(np.sqrt(np.mean(steps ** 2)))
    check('seam step estimate: of the order of the injected steps (rms %.4f)' % rms, 0.3 * rms < s_steps < 3 * rms,
          'estimated %.4f' % s_steps)
    check('seam step estimate: small when there are no steps', s_none < 0.3 * s_steps,
          'estimated %.4f (with steps %.4f)' % (s_none, s_steps))
    # P5: the density ceiling follows the bulks
    check('auto rho_hi: 0.62 over water, 0.85 on Si',
          abs(SC.auto_rho_hi(0.0, 0.334) - 0.62) < 1e-12 and abs(SC.auto_rho_hi(0.334, 0.70) - 0.85) < 1e-12)
    # P2: interior rails are flagged; a vacuum-like top run is not
    st = RS.Settings(rho_hi=0.62)
    check('interior rail: counted inside the film only',
          SC._interior_rails([-0.02, -0.02, 0.3, 0.62, -0.02, 0.4], st) == 2
          and SC._interior_rails([-0.02, 0.3, 0.45, 0.4], st) == 0)


def part_N():
    """Exact (dynamical) homometric families: zero flips of the continued Parratt amplitude."""
    print('Part N: exact families')
    from edpscan import grid as GR, exact as EX, parratt as PP
    q = np.linspace(0.026, 0.55, 70)
    dz = np.pi / (1.25 * q.max())
    # 12 cells with an empty leading cell and a slow tail: like the protein films (K 12-17). On coarse
    # grids an exact partner is often NOT a one-sigma grid profile (measured: K 6, 4/16 exact; K 10, 21/64;
    # K 12, 64/64), which is why the scan polishes 'near' partners and lets acceptance decide.
    grid = GR.Grid(12, dz, RT, RB)
    cells = np.array([0.0, 0.29, 0.30, 0.31, 0.44, 0.46, 0.40, 0.38, 0.36, 0.35, 0.34, 0.335])
    g = grid.g_from_cells(cells)
    sig, qo = 2.5, 2e-4
    amp = EX.amplitude(grid, g, sig, q + qo)
    R = grid.parratt_rrf(q, g, sig, qo) * PP.fresnel(q, RT, RB, grid.lam)
    check_close('amplitude: |r|^2 == the grid Parratt (max rel)', float(np.max(np.abs(np.abs(amp) ** 2 / R - 1))), 0, 1e-9)
    rho = grid.profile(g, sig, z=grid.zs)
    full = EX._amp(np.ascontiguousarray(q + qo), np.zeros(len(q)), grid.slab, 4 * np.pi * EX.R_E * (rho - RT),
                   4 * np.pi * EX.R_E * (RB - RT))
    check_close('amplitude: dropping pure-bulk slices changes nothing (complex, max abs)',
                float(np.max(np.abs(amp - full))), 0, 1e-12)
    z0 = 0.2 - 0.05j
    h = 1e-6
    f = lambda w: EX.amplitude(grid, g, sig, np.array([w]))[0]
    dx = (f(z0 + h) - f(z0 - h)) / (2 * h)
    dy = (f(z0 + 1j * h) - f(z0 - 1j * h)) / (2 * h)
    check_close('amplitude is analytic at complex q (Cauchy-Riemann, rel)', abs(dx + 1j * dy) / abs(dx), 0, 1e-5)
    units = [dict(kind='pair', q_dyn=0.21 - 0.03j), dict(kind='single', q_dyn=-0.05j)]
    B = EX.flip_factor(q, units, (1, 1))
    check_close('flip factors: modulus 1 on the real axis', float(np.max(np.abs(np.abs(B) - 1))), 0, 1e-12)
    check_close('flip factors: B(0) = 1 (r(0) = -1 preserved; a raw single factor is -1 there)',
                abs(EX.flip_factor(np.array([0.0]), units, (1, 1))[0] - 1), 0, 1e-12)
    e = 0.01 * (R / PP.fresnel(q, RT, RB, grid.lam)) + 1e-5
    rr = R / PP.fresnel(q, RT, RB, grid.lam)
    fam = EX.family(grid, g, sig, qo, q, rr, e, -0.02, 0.62, (1.0, 8.0))
    M = fam['members']
    print('    %d units (%d lost), %d patterns, %d exact, %d near, %d physical'
          % (len(fam['units']), len(fam['lost']), fam['n_patterns'], sum(m_['ok'] for m_ in M),
             sum(m_['near'] for m_ in M), sum(m_['ok'] and m_['phys'] for m_ in M)))
    check('every zero tracked from the weak-scattering limit', not fam['lost'], str([u['q_kin'] for u in fam['lost']]))
    check('every flip pattern inverts onto the same grid (exact, K 12)', all(m_['ok'] for m_ in M),
          'max residual %.3g' % max(m_['resid'] for m_ in M))
    dev = 0.0
    for m_ in M:
        if m_['ok']:
            Rp = grid.parratt_rrf(q, grid.g_from_cells(m_['cells']), m_['sigma'], qo) * PP.fresnel(q, RT, RB, grid.lam)
            dev = max(dev, float(np.max(np.abs(Rp / R - 1))))
    check('every inverted partner has the parent\'s reflectivity (max rel < 1 %, inside 1 % errors)', dev < 1e-2,
          '%.2e' % dev)
    check('an empty leading cell (root at x = 0) is not a flip unit', all(np.isfinite(u['q_kin']) for u in fam['units']))
    shift = max(abs(u['q_dyn'] - u['q_kin']) for u in fam['live'])
    check('dynamical zeros sit near the kinematic roots (< 0.01 1/A)', shift < 0.01, '%.4f' % shift)


def part_O(res):
    """v2 model order: bounded scale, Patterson floor, stopping rule, nested seeds."""
    print('Part O: v2 model order')
    from edpscan import grid as GR, certify as CE, results as RS, scan as SC
    q, r, e, tg, st_ = _synthetic()
    grid = GR.Grid(6, np.pi / (1.25 * q.max()), RT, RB)
    lo, hi = CE.bounds_for(grid, RS.Settings(rho_hi=0.62))
    u = np.r_[0.30, 0.31, 0.45, 0.42, 0.37, 0.35, 3.0, 0.0]
    rs = 1.3 * grid.parratt_rrf(q, grid.g_from_cells(u[:6]), 3.0, 0.0)      # data 1.3x this model
    free = CE.Objective(q, rs, 0.01 * rs, grid, lo, hi)
    bnd = CE.Objective(q, rs, 0.01 * rs, grid, lo, hi, ys_bounds=(0.95, 1.10))
    check('bounded scale: clipped at 1.10 when the data want more',
          abs(bnd.yscale(u) - 1.10) < 1e-12 and abs(free.yscale(u) - 1.3) < 1e-9 and bnd.chi2_data(u) > free.chi2_data(u),
          'free %.3f, bounded %.3f' % (free.yscale(u), bnd.yscale(u)))
    if res is None:
        print('    needs part B for the scan checks; skipped')
        return
    mo = res.audit.get('model_order') or {}
    check('model order recorded (floor, cap, K*, kept)', all(k in mo for k in ('K_floor', 'K_hard', 'K_star', 'kept')),
          str(mo))
    if not mo:
        return
    aic = {int(k): v for k, v in mo['aic'].items()}
    check('the scan starts at the Patterson floor ceil(span/dz)',
          min(aic) == max(2, int(np.ceil(res.span / res.dz))), 'first K %d, floor %d' % (min(aic), mo['K_floor']))
    Ks = sorted(aic)
    best, stall, kstar = None, 0, None
    for K in Ks:
        if best is None or aic[K] < best - res.settings.K_daic:
            best, kstar, stall = aic[K], K, 0
        else:
            stall += 1
    check('K* follows the stopping rule (last improvement by >= 2)', kstar == mo['K_star'],
          'rule %s, scan %s; AIC %s' % (kstar, mo['K_star'], {k: round(v, 1) for k, v in aic.items()}))
    check('stopped after K_stall grid sizes without improvement (or reached the cap)',
          mo['reached_cap'] or stall == res.settings.K_stall, 'stall %d' % stall)
    check('K* is kept', mo['K_star'] in mo['kept'])
    chi_by_K = {}
    for m in res.minima:
        if m.origin.startswith('order'):
            chi_by_K[m.K] = min(chi_by_K.get(m.K, np.inf), m.chi2)
    ks = sorted(chi_by_K)
    check('nested seeds: the best model-order chi2 never rises with K',
          all(chi_by_K[ks[i + 1]] <= chi_by_K[ks[i]] * (1 + 1e-6) + 1e-6 for i in range(len(ks) - 1)),
          ', '.join('%d: %.2f' % (k, chi_by_K[k]) for k in ks))
    fam = res.audit.get('families') or []
    check('exact families enumerated for the parents', len(fam) > 0 and all(f_['near'] > 0 for f_ in fam), str(fam))
    s = RS.Settings(rho_top=RT, rho_bottom=RB, qmin=0.026, audit_n=0, max_polish=20, K_min=5, K_max=5,
                    exact_family=False)
    r5 = SC.run_scan(q, r, e, s)
    check('a fixed K range is scanned as given (K_min = K_max = 5 -> kept [5])',
          r5.audit['model_order']['kept'] == [5] and set(r5.audit['model_order']['aic']) == {5},
          str(r5.audit['model_order']))


def part_P():
    print('Part P: large grids, cancellation, progress, live snapshots')
    from fastscan import _xrr_vendor as V
    from edpscan import scan as SC, results as RS
    rng = np.random.default_rng(7)
    # (1) a family over the cap: m is counted, 2 seed members are built, nothing else
    g = np.diff(np.r_[0.0, np.clip(0.33 + 0.12 * rng.standard_normal(37), 0.0, 0.62), RB])
    a = np.correlate(g, g, 'full')[len(g) - 1:]
    t = time.time()
    mem, m, info = V.spectral_members(a, g.sum(), return_info=True, max_units=10)
    dt = time.time() - t
    check('a family over the cap is not enumerated (m counted, <= 2 members, fast)',
          m > 10 and 1 <= len(mem) <= 2 and info.get('not_expanded') and not info['family_complete'] and dt < 5,
          'm %d, %d members, %.2f s' % (m, len(mem), dt))
    ac = [np.correlate(x, x, 'full')[len(x) - 1:] for x in mem]
    check('...and its seed members are homometric to the parent',
          all(np.max(np.abs(c - a)) < 1e-6 * a[0] for c in ac), str([float(np.max(np.abs(c - a))) for c in ac]))
    # (2) de-duplication: a mirror-symmetric profile has a doubled root pair, so flipping either
    # copy gives the same member; the duplicates collapse and none within dtol remain
    gs = np.r_[0.05, 0.25, 0.05]
    a2 = np.correlate(gs, gs, 'full')[len(gs) - 1:]
    mem2, m2, info2 = V.spectral_members(a2, gs.sum(), return_info=True)
    dtol = 1e-4 * np.sqrt(a2[0])
    close = [(i, j) for i in range(len(mem2)) for j in range(i) if np.max(np.abs(mem2[i] - mem2[j])) <= dtol]
    check('de-duplication: a palindromic profile collapses members, no near-duplicates remain',
          info2['n_after_dedupe'] < info2['n_before_dedupe'] and not close and len(mem2) == info2['n_after_dedupe'],
          '%d -> %d, m %d' % (info2['n_before_dedupe'], info2['n_after_dedupe'], m2))
    g3 = rng.uniform(-0.1, 0.3, 12)
    a3 = np.correlate(g3, g3, 'full')[len(g3) - 1:]
    mem3, m3, info3 = V.spectral_members(a3, g3.sum(), return_info=True)
    check('de-duplication: a generic profile keeps all 2^m members', len(mem3) == 2 ** m3 and info3['family_complete'],
          '%d members, m %d' % (len(mem3), m3))
    path = os.path.join(FIXTURES, 'new_rrf.txt')
    if not os.path.isfile(path):
        print('    fixture missing (%s), the scan checks of part P skipped' % path)
        return
    d = np.loadtxt(path)
    # (3) a fixed large K: the first polish is reached quickly, Cancel lands inside it
    st = RS.Settings(rho_top=RT, rho_bottom=RB, K_min=36, K_max=36, audit_n=0, exact_family=False, max_polish=8)
    ev = dict(t0=time.time(), t_first=None, t_cancel=None, fr=[])

    def prog(f, msg):
        ev['fr'].append(f)
        if ev['t_first'] is None and 'polish + certify' in msg:   # a batch of polishes has started
            ev['t_first'] = time.time()

    def canc():
        if ev['t_first'] is not None and time.time() - ev['t_first'] > 1.0:
            if ev['t_cancel'] is None:
                ev['t_cancel'] = time.time()
            return True
        return False
    stopped = None
    try:
        SC.run_scan(d[:, 0], d[:, 1], d[:, 2], st, dataset='dppc', progress=prog, cancel=canc)
    except SC.Cancelled:
        stopped = time.time()
    check('K = 36: the first polish starts within 120 s (the old code enumerated 2^m members first)',
          ev['t_first'] is not None and ev['t_first'] - ev['t0'] < 120,
          '%.1f s' % ((ev['t_first'] or np.nan) - ev['t0']))
    check('...and Cancel stops the scan inside the polish (< 2 s)',
          stopped is not None and ev['t_cancel'] is not None and stopped - ev['t_cancel'] < 2.0,
          'stopped %.2f s after the request' % ((stopped or np.nan) - (ev['t_cancel'] or np.nan)))
    check('...progress never decreased', all(b >= a for a, b in zip(ev['fr'], ev['fr'][1:])))
    # (3b) the K range: auto, a user K min (above and below the floor), a user K max
    S_ = lambda **k: RS.Settings(rho_top=RT, rho_bottom=RB, **k)
    check('K range: auto = floor .. max(floor + 6, 3 x floor)', SC.k_range(10, S_()) == (10, 30), str(SC.k_range(10, S_())))
    check('K range: a K min below the floor starts there, cap unchanged', SC.k_range(37, S_(K_min=12)) == (12, 111),
          str(SC.k_range(37, S_(K_min=12))))
    check('K range: a K min above the cap still gets 6 sizes above it', SC.k_range(5, S_(K_min=40)) == (40, 46),
          str(SC.k_range(5, S_(K_min=40))))
    check('K range: K min and K max fix the range', SC.k_range(37, S_(K_min=12, K_max=20)) == (12, 20))
    check('K range: only a K max below the floor scans that K', SC.k_range(37, S_(K_max=12)) == (12, 12))
    # (4) a short complete run: monotone progress to 1, snapshots of every kind
    st = RS.Settings(rho_top=RT, rho_bottom=RB, K_min=8, K_max=8, audit_n=4, exact_family=False, max_polish=10)
    fr, snaps = [], []
    res = SC.run_scan(d[:, 0], d[:, 1], d[:, 2], st, dataset='dppc', progress=lambda f, m: fr.append(f),
                      snapshot=snaps.append)
    kinds = [s_['kind'] for s_ in snaps]
    check('progress is monotone and ends at 1', all(b >= a for a, b in zip(fr, fr[1:])) and fr[-1] == 1.0,
          '%d ticks, last %.3f' % (len(fr), fr[-1]))
    mins = [s_ for s_ in snaps if s_['kind'] == 'minimum']
    check('snapshots: data and Patterson once, endpoints while running',
          kinds.count('data') == 1 and kinds.count('patterson') == 1 and len(mins) > 0,
          '%s (audit repeats included), %d endpoints in the result' % ({k: kinds.count(k) for k in set(kinds)},
                                                                       len(res.minima)))
    best_snap = min(s_['aic'] for s_ in mins)
    best_res = min(RS.ScanResult.aic(m_) for m_ in res.minima)
    check('endpoint snapshots: consistent arrays; every new best AIC was sent',
          all(len(s_['z']) == len(s_['rho']) and len(s_['qq']) == len(s_['model']) for s_ in mins)
          and best_snap <= best_res + 1e-6 * max(1.0, abs(best_res)),
          'best sent %.4f, best in the result %.4f' % (best_snap, best_res))


def part_Q():
    print('Part Q: penalties rank, the data accept')
    from edpscan import grid as GR, certify as CE, results as RS, scan as SC
    try:
        from edpscan import _vendor as V
    except ImportError:                          # XModJointFit: the vendored functions live in fastscan
        from fastscan import _xrr_vendor as V
    q = np.linspace(0.02, 0.5, 80)
    st = RS.Settings(rho_top=RT, rho_bottom=RB)
    gr = GR.Grid(1, 4.0, RT, RB)
    lo, hi = CE.bounds_for(gr, st)
    obj = CE.Objective(q, np.ones_like(q), np.full_like(q, 0.01), gr, lo, hi)
    r1 = obj.roughness(np.r_[RB, 2.0, 0.0])
    r2 = obj.roughness(np.r_[RB, 4.0, 0.0])
    check('roughness: one interface blurred at 1/q_max = 1; twice as broad = 1/8',
          abs(r1 - 1.0) < 1e-3 and abs(r2 - 0.125) < 1e-4, '%.5f, %.5f' % (r1, r2))
    rng = np.random.default_rng(3)
    K, dz = 10, 4.0
    cells = np.clip(0.33 + 0.15 * rng.standard_normal(K), 0.0, 0.6)
    g = np.diff(np.r_[RT, cells, RB])
    a = np.correlate(g, g, 'full')[len(g) - 1:]
    mem, m = V.spectral_members(a, g.sum())
    grK = GR.Grid(K, dz, RT, RB)
    loK, hiK = CE.bounds_for(grK, RS.Settings(rho_top=RT, rho_bottom=RB, rho_lo=-5, rho_hi=5))
    objK = CE.Objective(q, np.ones_like(q), np.full_like(q, 0.01), grK, loK, hiK, curvature=1.0)
    rs = [objK.roughness(np.r_[np.cumsum(x)[:-1] + RT, 1.5, 0.0]) for x in mem]
    dev = max(float(np.max(np.abs(np.cumsum(x)[:-1] - np.cumsum(g)[:-1]))) for x in mem)
    check('exact homometric partners have the same roughness (%d members that differ by up to %.2f e/A^3)'
          % (len(mem), dev), (max(rs) - min(rs)) < 1e-9 * max(rs), 'spread %.2e' % (max(rs) - min(rs)))
    path = os.path.join(FIXTURES, 'new_rrf.txt')
    if not os.path.isfile(path):
        print('    fixture missing (%s), the scan checks of part Q skipped' % path)
        return
    d = np.loadtxt(path)
    base = dict(rho_top=RT, rho_bottom=RB, K_min=8, K_max=8, audit_n=0, exact_family=False, max_polish=40)
    res = SC.run_scan(d[:, 0], d[:, 1], d[:, 2], RS.Settings(curvature=1.0, **base))
    acc = [res.minima[i] for i in res.accepted]
    win = res.chi2_window()
    check('with a penalty: aic is the data part, score adds the penalty',
          all(abs(RS.ScanResult.aic(m_) - (m_.chi2 + 2 * (m_.K + 3))) < 1e-9 and
              abs(RS.ScanResult.score(m_) - RS.ScanResult.aic(m_) - m_.penalty) < 1e-9 for m_ in res.minima)
          and any(m_.penalty > 0 for m_ in res.minima))
    acc_i = set(res.accepted)                 # indices: Minimum == compares arrays
    out = [i for i, m_ in enumerate(res.minima) if m_.certified and RS.ScanResult.aic(m_) <= win and i not in acc_i]
    check('acceptance = certified and DATA AIC within the window of the best fit (none left out)',
          not out and all(RS.ScanResult.aic(m_) <= win for m_ in acc), '%d accepted, %d left out' % (len(acc), len(out)))
    w = [res.prior_weight(m_) for m_ in acc]
    check('preferred = lowest score; prior weights in (0, 1] with 1 for the least penalised',
          res.best_minimum is min([m_ for m_ in res.minima if m_.certified], key=RS.ScanResult.score)
          and all(0 < x <= 1 for x in w) and abs(max(w) - 1) < 1e-12, '%.3g..%.3g' % (min(w), max(w)))
    ra = SC.run_scan(d[:, 0], d[:, 1], d[:, 2], RS.Settings(curvature_auto=True, **base))
    ci = ra.audit.get('curvature') or {}
    sc = ci.get('scan') or []
    ok_sc = bool(sc) and all(s_['dchi2'] <= ci['tol'] for s_ in sc if s_['lam'] <= ci['lam']) and \
        (sc[-1]['lam'] == ci['lam'] or sc[-1]['dchi2'] > ci['tol'])
    check('auto: the largest lambda in the scan within the chi2 tolerance', ok_sc and ra.settings.curvature == ci['lam'],
          'lambda %s, tol %.2f, scan %s' % (ci.get('lam'), ci.get('tol', np.nan),
                                            [(s_['lam'], round(s_['dchi2'], 2)) for s_ in sc]))
    check('auto: K and acceptance as without the regulator (data only)',
          ra.audit['model_order']['K_star'] == 8 and ra.best_fit is not None
          and all(RS.ScanResult.aic(ra.minima[i]) <= ra.chi2_window() for i in ra.accepted))
    # curvature mode: 'rank' polishes on the data alone (the minima are those of lambda 0, only scored);
    # 'fit' moves them; 'auto' + 'fit' polishes the model-order endpoints again under the chosen lambda
    r0 = SC.run_scan(d[:, 0], d[:, 1], d[:, 2], RS.Settings(**base))
    rk = SC.run_scan(d[:, 0], d[:, 1], d[:, 2], RS.Settings(curvature=1.0, curvature_mode='rank', **base))
    c0 = np.array([m_.chi2 for m_ in r0.minima]); ck = np.array([m_.chi2 for m_ in rk.minima])
    check('rank only: the same minima as without the penalty (data chi2 of every endpoint), now scored',
          len(c0) == len(ck) and np.allclose(c0, ck, rtol=1e-9, atol=1e-9) and all(m_.penalty > 0 for m_ in rk.minima)
          and rk.audit['penalties']['curvature_mode'] == 'rank',
          '%d vs %d endpoints, max |dchi2| %.2e' % (len(c0), len(ck), float(np.max(np.abs(c0 - ck))) if len(c0) == len(ck) else np.nan))
    # 'fit': the endpoints minimise data + curvature, so a data-only polish from the best one still goes
    # down (it is not a minimum of the data), and the set of endpoints differs from lambda 0 (some land
    # in other basins: index-wise data chi2 moves both ways, measured -39..+79 here)
    cf = np.array([m_.chi2 for m_ in res.minima])
    bf = res.best_fit
    gr1 = SC.grid_of(res, bf)
    ob0 = CE.Objective(res.q, res.r, SC.noise_of(res), gr1, *CE.bounds_for(gr1, res.settings),
                       ys_bounds=(res.settings.ys_lo, res.settings.ys_hi))
    u1 = np.r_[bf.rho_cells(RT), bf.sigma, bf.qoff]
    drop0 = ob0.chi2_data(u1) - ob0.chi2_data(CE.polish(ob0, u1).x)
    check('in the fit: the minima move (the best is not a minimum of the data alone; the endpoints differ from lambda 0)',
          drop0 > 1e-3 and (len(cf) != len(c0) or float(np.max(np.abs(cf - c0))) > 1e-3)
          and res.audit['penalties']['curvature_mode'] == 'fit', 'data-only polish drop %.3g' % drop0)
    ci = ra.audit.get('curvature') or {}
    mo = [m_ for m_ in ra.minima if m_.origin.startswith('order:')]
    grL = SC.grid_of(ra, mo[0])
    obL = CE.Objective(ra.q, ra.r, SC.noise_of(ra), grL, *CE.bounds_for(grL, ra.settings),
                       ys_bounds=(ra.settings.ys_lo, ra.settings.ys_hi), curvature=ci['lam'])
    drops = []
    for m_ in sorted([m_ for m_ in mo if m_.certified], key=RS.ScanResult.aic)[:3]:
        u_ = np.r_[m_.rho_cells(RT), m_.sigma, m_.qoff]
        drops.append(obL.chi2(u_) - obL.chi2(CE.polish(obL, u_).x))
    check('auto + in the fit: every model-order endpoint polished again, and is a minimum of the final objective',
          ci['lam'] > 0 and ci.get('repolished') == len(mo) and drops and max(drops) < 1e-2,
          'lambda %g, %d re-polished, polish drop %s' % (ci['lam'], ci.get('repolished', -1), ['%.1e' % x for x in drops]))
    rar = SC.run_scan(d[:, 0], d[:, 1], d[:, 2], RS.Settings(curvature_auto=True, curvature_mode='rank', **base))
    ca = np.array([m_.chi2 for m_ in rar.minima])
    cir = rar.audit.get('curvature') or {}
    check('auto + rank only: the same lambda, nothing re-polished, the minima of the data',
          cir.get('lam') == ci['lam'] and cir.get('repolished') == 0 and len(ca) == len(c0)
          and np.allclose(ca, c0, rtol=1e-9, atol=1e-9), 'lambda %s' % cir.get('lam'))


def part_R():
    print('Part R: exact-family parents -- auto, skipping known partners, on a saved result')
    import tempfile
    from edpscan import results as RS, scan as SC
    path = os.path.join(FIXTURES, 'new_rrf.txt')
    if not os.path.isfile(path):
        print('    fixture missing (%s), part R skipped' % path)
        return
    d = np.loadtxt(path)
    base = dict(rho_top=RT, rho_bottom=RB, K_min=8, K_max=8, audit_n=0, max_polish=40)
    r_nf = SC.run_scan(d[:, 0], d[:, 1], d[:, 2], RS.Settings(exact_family=False, **base))
    n_nf = len(r_nf.minima)
    t0 = time.time()
    rs = SC.add_exact_families(r_nf, parents=0)
    dt = time.time() - t0
    fp = rs.audit.get('family_parents') or {}
    par = [f_['parent'] for f_ in rs.audit['families']]
    check('saved result: the input is not modified; partners added without searching again',
          len(r_nf.minima) == n_nf and not r_nf.audit.get('families') and len(rs.minima) >= n_nf
          and fp.get('on_saved_result'), '%d -> %d endpoints, %.0f s' % (n_nf, len(rs.minima), dt))
    check('auto: every distinct accepted EDP is a candidate; each is enumerated or skipped',
          fp.get('mode') == 'auto' and fp.get('candidates') == len(r_nf.reps)
          and fp.get('parents') + len(fp.get('skipped') or []) == fp.get('candidates'),
          '%s candidates, %s parents, %d skipped' % (fp.get('candidates'), fp.get('parents'), len(fp.get('skipped') or [])))
    check('every candidate ends in a family; parents are their own family, skipped ones belong to another',
          all(rs.minima[i].family >= 0 for i in r_nf.reps) and all(rs.minima[i].family == i for i in par)
          and all(rs.minima[i].family != i for i in fp.get('skipped') or []))
    win = rs.chi2_window()
    acc = set(rs.accepted)
    out = [i for i, m_ in enumerate(rs.minima) if m_.certified and RS.ScanResult.aic(m_) <= win and i not in acc]
    check('acceptance recomputed with the new partners (none left out of the window)',
          not out and all(RS.ScanResult.aic(rs.minima[i]) <= win for i in rs.accepted),
          '%d accepted, %d distinct' % (len(rs.accepted), len(rs.reps)))
    fn = os.path.join(tempfile.mkdtemp(), 'r.edpscan')
    RS.save(rs, fn)
    rl = RS.load(fn)
    rr = SC.add_exact_families(rl, parents=0)
    fp2 = rr.audit.get('family_parents') or {}
    check('saved, loaded and run again: every candidate already known, nothing enumerated or added',
          fp2.get('parents') == 0 and len(rr.minima) == len(rs.minima), str({k: fp2.get(k) for k in ('candidates', 'parents')}))
    r2 = SC.add_exact_families(r_nf, parents=2)
    fp3 = r2.audit.get('family_parents') or {}
    p3 = [f_['parent'] for f_ in r2.audit['families']]
    check('fixed N: at most N parents, none a known partner of an earlier one',
          fp3.get('mode') == 'fixed' and len(p3) <= 2 and all(r2.minima[i].family == i for i in p3), str(p3))
    # the skip by profile: a cluster mate of the second candidate is marked as a partner of the first
    # (as a match from the first parent's flips would mark it); the second must then be skipped and
    # take that family, without being enumerated
    import copy
    rk = copy.deepcopy(r_nf)
    c1, c2 = rk.reps[0], rk.reps[1]
    mates = [i for i in rk.accepted if rk.minima[i].cluster == rk.minima[c2].cluster and i != c2]
    if mates:
        rk.minima[mates[0]].family, rk.minima[mates[0]].pattern = c1, 'x'
        rk2 = SC.add_exact_families(rk, parents=0)
        f2 = rk2.audit.get('family_parents') or {}
        check('a candidate whose profile matches a known partner is skipped and joins that family',
              c2 in (f2.get('skipped') or []) and rk2.minima[c2].family == c1 and rk2.minima[c2].pattern == 'x'
              and c2 not in [f_['parent'] for f_ in rk2.audit['families']], str(f2.get('skipped')))
    else:
        print('    no cluster mate of the second distinct EDP: the profile-skip check is skipped')
    ra = SC.run_scan(d[:, 0], d[:, 1], d[:, 2], RS.Settings(exact_family=True, family_parents=0, **base))
    pa = [f_['parent'] for f_ in ra.audit['families']]
    check('auto inside the scan = the same stage on the saved result (parents, endpoints, accepted, distinct)',
          pa == par and len(ra.minima) == len(rs.minima) and len(ra.accepted) == len(rs.accepted)
          and len(ra.reps) == len(rs.reps), 'scan %s / saved %s' % (pa, par))


def part_S():
    print('Part S: polish stall stop (certified early stop, same trajectory)')
    from edpscan import grid as GR, certify as CE, results as RS, scan as SC
    # synthetic: a K=14 grid fitted to noisy data from a random profile (no fixture needed)
    rng = np.random.default_rng(11)
    q = np.linspace(0.02, 0.5, 90)
    K, dz = 14, 4.0
    st = RS.Settings(rho_top=RT, rho_bottom=RB, rho_hi=SC.auto_rho_hi(RT, RB))
    gr = GR.Grid(K, dz, RT, RB)
    lo, hi = CE.bounds_for(gr, st)
    cells = np.clip(0.33 + 0.08 * rng.standard_normal(K), 0.05, 0.6)
    g = np.diff(np.r_[RT, cells, RB])
    r0 = gr.parratt_rrf(q, g, 3.0, 0.0)
    e0 = 0.03 * r0
    rd = r0 + e0 * rng.standard_normal(len(q))
    obj = CE.Objective(q, rd, e0, gr, lo, hi)
    check('the objective takes its stall from the settings default (%d)' % RS.Settings().polish_stall,
          obj.stall == RS.Settings().polish_stall == CE.STALL_ITERS)
    u0 = lo + rng.random(len(lo)) * (hi - lo)
    a = CE.polish(obj, u0, stall=0)
    b = CE.polish(obj, u0, stall=10 ** 9)
    check('stall on but never reached = the plain least_squares polish, bit for bit',
          np.array_equal(a.x, b.x) and a.nfev == b.nfev, 'max |dx| %.1e, nfev %d / %d'
          % (np.max(np.abs(a.x - b.x)), a.nfev, b.nfev))
    stop = None
    for W in (40, 20, 10, 5, 3):
        c = CE.polish(obj, u0, stall=W)
        if c.status == 5:
            stop = (W, c)
            break
    if stop is None:
        print('    no early stop on the synthetic case at W >= 3: the stop checks are skipped')
    else:
        W, c = stop
        cr = CE.certify(obj, c.x)
        check('an early stop is certified as converged (W=%d)' % W,
              c.cert['converged'] and cr['converged'] and cr['label'] == c.cert['label']
              and cr['decrement'] == c.cert['decrement'],
              '%s, decrement %.2g, %d of %d evaluations' % (c.cert['label'], c.cert['decrement'], c.nfev, a.nfev))
        check('the stop lies on the full trajectory: chi2 at or above the full polish, within %d x its tolerance'
              % 10, 2 * c.cost >= 2 * a.cost - 1e-9 and 2 * c.cost - 2 * a.cost <= 10 * CE.decrement_tol(obj, 2 * a.cost, len(u0)),
              'chi2 %.6f vs %.6f' % (2 * c.cost, 2 * a.cost))
        obj.stall = W
        u, c2, cert, note = CE.polish_and_certify(obj, u0)
        obj.stall = CE.STALL_ITERS
        check('polish_and_certify reuses the certificate of the stop',
              np.array_equal(u, c.x) and cert['decrement'] == c.cert['decrement'], cert['label'])
    d = RS.Settings().to_dict()
    d.pop('polish_stall')
    check('settings saved before the stall stop load with it on',
          RS.Settings(**d).polish_stall == CE.STALL_ITERS)
    path = os.path.join(FIXTURES, 'new_rrf.txt')
    if not os.path.isfile(path):
        print('    fixture missing (%s), the scan comparison of part S skipped' % path)
        return
    dd = np.loadtxt(path)
    base = dict(rho_top=RT, rho_bottom=RB, audit_n=0, max_polish=60, exact_family=False)
    t0 = time.time()
    r_old = SC.run_scan(dd[:, 0], dd[:, 1], dd[:, 2], RS.Settings(polish_stall=0, **base))
    t_old = time.time() - t0
    t0 = time.time()
    r_new = SC.run_scan(dd[:, 0], dd[:, 1], dd[:, 2], RS.Settings(**base))
    t_new = time.time() - t0
    mo, mn = r_old.audit['model_order'], r_new.audit['model_order']
    b_old = min(RS.ScanResult.aic(r_old.minima[i]) for i in r_old.accepted)
    b_new = min(RS.ScanResult.aic(r_new.minima[i]) for i in r_new.accepted)
    check('DPPC scan, stall stop on vs off: same K*, kept K and best AIC',
          mo['K_star'] == mn['K_star'] and mo['kept'] == mn['kept'] and abs(b_old - b_new) < 0.05,
          'K* %d/%d, best AIC %.3f/%.3f, distinct %d/%d, accepted %d/%d, %.0f s / %.0f s'
          % (mo['K_star'], mn['K_star'], b_old, b_new, len(r_old.reps), len(r_new.reps),
             len(r_old.accepted), len(r_new.accepted), t_old, t_new))


def part_T():
    print('Part T: the fast Parratt kernel and slab profile against the verbatim recursion')
    from edpscan import grid as GR, parratt as PP
    rng = np.random.default_rng(17)
    # generic layer stacks, absorption on, runs of identical layers inserted (the merge)
    worst = 0.0
    for t in range(40):
        n = int(rng.integers(3, 40))
        rho = np.r_[0.0, rng.uniform(0.0, 1.5, n), rng.uniform(0.2, 0.8)]
        beta = np.r_[0.0, rng.uniform(0.0, 2e-6, n), rng.uniform(0.0, 2e-6)]
        d = np.r_[0.0, rng.uniform(0.5, 30.0, n), 1.0]
        for _ in range(3):                        # duplicate a random interior layer in place
            i = int(rng.integers(1, len(d) - 1))
            rho, beta, d = np.insert(rho, i, rho[i]), np.insert(beta, i, beta[i]), np.insert(d, i, d[i])
        q = np.linspace(0.003, 0.6, 150)
        a = PP.parratt_numba(q, 1.54, d, rho, beta)
        b = PP.parratt_fast(q, 1.54, d, rho, beta)
        worst = max(worst, float(np.max(np.abs(b - a) / a)))
    check('parratt_fast = parratt_numba on 40 absorbing stacks with repeated layers', worst < 1e-10, 'max rel %.1e' % worst)
    d2 = np.array([0.0, 20.0, 1.0]); r2 = np.array([0.0, 0.5, 0.3]); b2 = np.zeros(3)
    d3 = np.array([0.0, 7.0, 13.0, 1.0]); r3 = np.array([0.0, 0.5, 0.5, 0.3]); b3 = np.zeros(4)
    q = np.linspace(0.003, 0.6, 150)
    e1 = np.max(np.abs(PP.parratt_fast(q, 1.54, d3, r3, b3) / PP.parratt_numba(q, 1.54, d2, r2, b2) - 1))
    check('a layer split in two identical parts reflects as the whole layer (the merge is exact)', e1 < 1e-12, '%.1e' % e1)
    wp, wr = 0.0, 0.0
    q = np.linspace(0.005, 0.5, 120)               # through the critical edge (q_c ~ 0.022)
    for K in (2, 12, 36):
        gr = GR.Grid(K, 5.585, RT, RB, sig_hi=8.0)
        for sig in (0.8, 3.5, 8.0):
            g = gr.g_from_cells(np.clip(0.33 + 0.15 * rng.standard_normal(K), -0.1, 1.2))
            wp = max(wp, float(np.max(np.abs(PP.slab_profile(gr.zs, gr.zpos, g, sig, RT) - gr.profile(g, sig)))))
            qo = rng.uniform(-0.002, 0.002)
            a = gr.parratt_rrf_ref(q, g, sig, qo)
            wr = max(wr, float(np.max(np.abs(gr.parratt_rrf(q, g, sig, qo) - a) / a)))
    check('slab_profile = Grid.profile (K 2..36, sigma 0.8..8)', wp < 1e-14, 'max |drho| %.1e' % wp)
    check('Grid.parratt_rrf (fast) = parratt_rrf_ref (verbatim recursion) through the critical edge', wr < 1e-8,
          'max rel %.1e (1-ulp density changes, amplified where R ~ 1e-12)' % wr)
    gr = GR.Grid(36, 5.585, RT, RB, sig_hi=8.0)
    g = gr.g_from_cells(np.clip(0.33 + 0.15 * rng.standard_normal(36), 0.0, 1.0))
    qq = q[:80]
    tm = []
    for f in (gr.parratt_rrf_ref, gr.parratt_rrf):
        f(qq, g, 3.5, 0.0)
        t0 = time.time()
        for _ in range(200):
            f(qq, g, 3.5, 0.0)
        tm.append((time.time() - t0) / 200)
    check('the fast kernel is faster (K=36, 80 points)', tm[1] < tm[0],
          '%.2f ms -> %.2f ms (x%.2f)' % (1e3 * tm[0], 1e3 * tm[1], tm[0] / tm[1]))


def _rich_jac(f, u, lo, hi, rel=1e-3):
    """Richardson-extrapolated central differences, column by column (error O(h^4))."""
    u = np.asarray(u, float)
    cols = []
    for j in range(len(u)):
        h = rel * (hi[j] - lo[j])

        def c(hh):
            a, b = u.copy(), u.copy()
            a[j] += hh
            b[j] -= hh
            return (f(a) - f(b)) / (2.0 * hh)
        cols.append((4.0 * c(h / 2) - c(h)) / 3.0)
    return np.array(cols).T


def _colrel(A, B):
    return float(np.max(np.linalg.norm(A - B, axis=0) / np.maximum(np.linalg.norm(B, axis=0), 1e-300)))


def part_U():
    print('Part U: the analytic Jacobian (adjoint Parratt) against differences, and in the polish')
    from edpscan import grid as GR, parratt as PP, certify as CE, results as RS, scan as SC
    rng = np.random.default_rng(23)
    # 1. the kernel on generic absorbing stacks: R = parratt_fast, dR/drho and dR/dq = differences
    wr, wd, wq, wm = 0.0, 0.0, 0.0, 0.0
    for t in range(12):
        n = int(rng.integers(3, 25))
        rho = np.r_[0.0, rng.uniform(0.0, 1.5, n), rng.uniform(0.2, 0.8)]
        beta = np.r_[0.0, rng.uniform(0.0, 2e-6, n), rng.uniform(0.0, 2e-6)]
        d = np.r_[0.0, rng.uniform(0.5, 30.0, n), 1.0]
        q = np.linspace(0.01, 0.6, 60)
        fr = np.zeros(len(d), dtype=np.bool_)
        R, dR, dq = PP.parratt_grad(q, 1.54, d, rho, beta, fr)
        wr = max(wr, float(np.max(np.abs(R / PP.parratt_fast(q, 1.54, d, rho, beta) - 1))))
        fd = _rich_jac(lambda x: PP.parratt_fast(q, 1.54, d, x, beta), rho, np.zeros(len(rho)), np.ones(len(rho)),
                      rel=1e-4)   # 1e-3: O(h^4) truncation 6e-7 on 30 A layers
        wd = max(wd, _colrel(dR[:, 1:], fd[:, 1:]))
        fq = np.diag(_rich_jac(lambda x: PP.parratt_fast(x, 1.54, d, rho, beta), q, q * 0, q * 0 + 1e-3))
        wq = max(wq, float(np.linalg.norm(dq - fq) / np.linalg.norm(fq)))
        # frozen runs of identical layers: merging them leaves every other derivative unchanged
        i = int(rng.integers(1, len(d) - 1))
        rho2, beta2, d2 = np.insert(rho, i, rho[i]), np.insert(beta, i, beta[i]), np.insert(d, i, d[i])
        rho2, beta2, d2 = np.insert(rho2, i, rho[i]), np.insert(beta2, i, beta[i]), np.insert(d2, i, d[i])
        fz = np.zeros(len(d2), dtype=np.bool_)
        fz[i:i + 3] = True
        Ra, dRa, dqa = PP.parratt_grad(q, 1.54, d2, rho2, beta2, np.zeros(len(d2), dtype=np.bool_))
        Rb, dRb, dqb = PP.parratt_grad(q, 1.54, d2, rho2, beta2, fz)
        keep = ~fz
        wm = max(wm, float(np.max(np.abs(dRb[:, keep] - dRa[:, keep])) / np.max(np.abs(dRa[:, keep]))),
                 float(np.max(np.abs(dqb - dqa)) / np.max(np.abs(dqa))), float(np.max(np.abs(Rb / Ra - 1))))
    check('parratt_grad: R = parratt_fast (12 absorbing stacks)', wr < 1e-12, 'max rel %.1e' % wr)
    check('parratt_grad: dR/drho = Richardson differences', wd < 1e-6, 'max column rel %.1e' % wd)
    check('parratt_grad: dR/dq = Richardson differences', wq < 1e-6, 'rel %.1e' % wq)
    check('parratt_grad: merging frozen identical layers changes no other derivative', wm < 1e-12, '%.1e' % wm)
    # 2. the objective Jacobian in every configuration
    q = np.linspace(0.015, 0.5, 90)
    st = RS.Settings(rho_top=RT, rho_bottom=RB, rho_hi=SC.auto_rho_hi(RT, RB))
    n = len(q)
    A = rng.standard_normal((n, n)) * 0.1
    cases = [('plain', {}), ('band-limit', dict(bandlimit=0.3)), ('curvature', dict(curvature=1.0)),
             ('both penalties', dict(bandlimit=0.3, curvature=0.5)), ('correlated noise', dict(corr=True, bandlimit=0.2)),
             ('scale clipped', dict(ys_bounds=(0.999, 1.0)))]
    worst = {}
    for K in (4, 14):
        gr = GR.Grid(K, 5.0, RT, RB)
        lo, hi = CE.bounds_for(gr, st)
        g0 = gr.g_from_cells(np.clip(0.33 + 0.1 * rng.standard_normal(K), 0.05, 0.6))
        r0 = gr.parratt_rrf(q, g0, 3.0, 2e-4)
        e0 = 0.03 * r0
        rd = r0 + e0 * rng.standard_normal(n)
        for name, kw in cases:
            kw = dict(kw)
            noise = GR.Noise(C=np.diag(e0 ** 2) + (A @ A.T) * np.outer(e0, e0) / n) if kw.pop('corr', False) else e0
            obj = CE.Objective(q, rd, noise, gr, lo, hi, ys_bounds=kw.pop('ys_bounds', (st.ys_lo, st.ys_hi)), **kw)
            u = lo + (0.1 + 0.8 * rng.random(len(lo))) * (hi - lo)
            err = _colrel(obj.jac(u), _rich_jac(obj.resid, u, lo, hi))
            worst[name] = max(worst.get(name, 0.0), err)
    for name, _ in cases:
        check('Objective.jac = Richardson differences: %s (K 4, 14)' % name, worst[name] < 1e-6, 'max column rel %.1e' % worst[name])
    # 3. switch, default, old settings
    check('the polish Jacobian defaults to analytic (Settings, Objective)',
          RS.Settings().polish_jacobian == 'analytic' == CE.JACOBIAN and obj.jacobian == 'analytic')
    d = RS.Settings().to_dict()
    d.pop('polish_jacobian')
    check('settings saved before the analytic Jacobian load with it on', RS.Settings(**d).polish_jacobian == 'analytic')
    try:
        CE.Objective(q, rd, e0, gr, lo, hi, jacobian='exact')
        bad = False
    except ValueError:
        bad = True
    check('an unknown Jacobian name is refused', bad)
    # 4. the polish: same endpoint as with differences, fewer evaluations
    gr = GR.Grid(14, 5.0, RT, RB)
    lo, hi = CE.bounds_for(gr, st)
    obj_a = CE.Objective(q, rd, e0, gr, lo, hi)
    obj_f = CE.Objective(q, rd, e0, gr, lo, hi, jacobian='fd')
    same, worst_c = 0, 0.0
    for t in range(4):
        u0 = lo + rng.random(len(lo)) * (hi - lo)
        a, f = CE.polish(obj_a, u0), CE.polish(obj_f, u0)
        dc = abs(2 * a.cost - 2 * f.cost)
        worst_c = max(worst_c, dc)
        same += dc <= CE.decrement_tol(obj_a, 2 * f.cost, len(u0)) * 10
    check('polish with the analytic Jacobian ends where the differenced one does (4 starts, K=14)', same == 4,
          '%d/4 within 10x the decrement tolerance, max |dchi2| %.1e' % (same, worst_c))
    path = os.path.join(FIXTURES, 'new_rrf.txt')
    if not os.path.isfile(path):
        print('    fixture missing (%s), the scan comparison of part U skipped' % path)
        return
    dd = np.loadtxt(path)
    base = dict(rho_top=RT, rho_bottom=RB, audit_n=0, max_polish=60, exact_family=False)
    t0 = time.time()
    r_old = SC.run_scan(dd[:, 0], dd[:, 1], dd[:, 2], RS.Settings(polish_jacobian='fd', **base))
    t_old = time.time() - t0
    t0 = time.time()
    r_new = SC.run_scan(dd[:, 0], dd[:, 1], dd[:, 2], RS.Settings(**base))
    t_new = time.time() - t0
    mo, mn = r_old.audit['model_order'], r_new.audit['model_order']
    b_old = min(RS.ScanResult.aic(r_old.minima[i]) for i in r_old.accepted)
    b_new = min(RS.ScanResult.aic(r_new.minima[i]) for i in r_new.accepted)
    check('DPPC scan, analytic vs differenced Jacobian: same K*, kept K and best AIC',
          mo['K_star'] == mn['K_star'] and mo['kept'] == mn['kept'] and abs(b_old - b_new) < 0.05,
          'K* %d/%d, best AIC %.3f/%.3f, distinct %d/%d, accepted %d/%d, %.0f s / %.0f s'
          % (mo['K_star'], mn['K_star'], b_old, b_new, len(r_old.reps), len(r_new.reps),
             len(r_old.accepted), len(r_new.accepted), t_old, t_new))
    # speed: one Jacobian, best of 5 (a wall-clock scan comparison is at the mercy of machine load)
    gr = GR.Grid(36, 5.0, RT, RB)
    lo, hi = CE.bounds_for(gr, st)
    obj = CE.Objective(q, rd, e0, gr, lo, hi)
    u = lo + (0.1 + 0.8 * rng.random(len(lo))) * (hi - lo)
    f0 = obj.resid(u)
    obj.jac(u)
    ta, tf = [], []
    for _ in range(5):
        t0 = time.perf_counter(); obj.jac(u); ta.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        CE.approx_derivative(obj.resid, u, method='2-point', f0=f0, bounds=(lo, hi))
        tf.append(time.perf_counter() - t0)
    check('one analytic Jacobian is faster than 2-point differences (K=36, best of 5)', min(ta) < min(tf),
          '%.1f ms vs %.1f ms' % (1e3 * min(ta), 1e3 * min(tf)))
    # 5. the exact-family inversion: amplitude_jac = Richardson differences; a family with it = with differences
    from edpscan import exact as EX
    worst = 0.0
    for K in (6, 20):
        gr = GR.Grid(K, 5.0, RT, RB, sig_hi=8.0)
        cells = np.clip(0.33 + 0.12 * rng.standard_normal(K), 0.0, 0.9)
        Qa = np.linspace(0.03, 0.5, 60) + 1e-4
        xa = np.r_[cells, 3.0, 1.3]
        fa = lambda xv: EX.amplitude(gr, gr.g_from_cells(xv[:K]), xv[K], Qa, shift=xv[K + 1])
        _, Ja = EX.amplitude_jac(gr, gr.g_from_cells(cells), 3.0, Qa, 1.3)
        cols = []
        for j in range(len(xa)):
            h = 1e-5
            a, b, a2, b2 = xa.copy(), xa.copy(), xa.copy(), xa.copy()
            a[j] += h; b[j] -= h; a2[j] += h / 2; b2[j] -= h / 2
            cols.append((4 * (fa(a2) - fa(b2)) / h - (fa(a) - fa(b)) / (2 * h)) / 3)
        F = np.array(cols).T
        worst = max(worst, float(np.max(np.linalg.norm(Ja - F, axis=0) / np.maximum(np.linalg.norm(F, axis=0), 1e-300))))
    check('exact.amplitude_jac (adjoint of the transfer matrix) = Richardson differences (K 6, 20)', worst < 1e-5,
          'max column rel %.1e' % worst)
    m0 = r_new.minima[r_new.reps[0]]
    gr0 = SC.grid_of(r_new, m0)
    st0 = r_new.settings
    out = {}
    for an in (False, True):
        EX.ANALYTIC = an
        t0 = time.time()
        out[an] = (EX.family(gr0, m0.g, m0.sigma, m0.qoff, r_new.q, r_new.r, r_new.e, st0.rho_lo, st0.rho_hi,
                             (st0.sig_lo, st0.sig_hi), max_units=4)['members'], time.time() - t0)
    EX.ANALYTIC = True
    a_, f_ = out[True][0], out[False][0]
    check('an exact family with the analytic inversion = with differences (same partners, residuals)',
          len(a_) == len(f_) and all(x['ok'] == y['ok'] and x['near'] == y['near'] and abs(x['resid'] - y['resid']) < 1e-5
                                     for x, y in zip(a_, f_)),
          '%d patterns, %.1f s -> %.1f s' % (len(a_), out[False][1], out[True][1]))

def part_V():
    print('Part V: the certificate from the exact gradient (Hessian = differences of 2 J^T r)')
    from edpscan import grid as GR, certify as CE, results as RS, scan as SC

    class LS(object):
        """Residual toy with an exact Jacobian: takes the exact-gradient certificate path."""
        jacobian = 'analytic'

        def __init__(s, r, J, lo=(-2, -2), hi=(2, 2)):
            s._r, s._J, s.lo, s.hi = r, J, np.array(lo, float), np.array(hi, float)
            s.njev = 0

        def resid(s, u):
            return np.asarray(s._r(u), float)

        def jac(s, u):
            s.njev += 1
            return np.asarray(s._J(u), float)

        def chi2(s, u):
            r = s.resid(u)
            return float(r @ r)
    sad = LS(lambda u: [u[0], u[1] ** 2 - 0.5], lambda u: [[1.0, 0.0], [0.0, 2.0 * u[1]]])
    check('a residual toy with jac takes the exact-gradient path; a chi2-only one does not',
          CE.exact_gradient(sad) and not CE.exact_gradient(type('T', (), {'chi2': None})()))
    c0 = CE.certify(sad, np.zeros(2))
    He = np.diag([2.0, -2.0]) * 16.0                       # unit cube: span 4 on both axes
    check('planted saddle -> SADDLE, Hessian = the exact one', c0['label'] == 'SADDLE' and
          np.max(np.abs(c0['H'] - He)) / 32.0 < 1e-8, '%s max |dH| %.1e' % (c0['label'], np.max(np.abs(c0['H'] - He))))
    check('planted minimum -> MIN', CE.certify(sad, np.array([0.0, 2 ** -0.5]))['label'] == 'MIN')
    flat = LS(lambda u: [u[0] + u[1]], lambda u: [[1.0, 1.0]])
    check('flat direction -> DEGENERATE', CE.certify(flat, np.zeros(2))['label'] == 'DEGENERATE')
    cst = 1e6
    sc = np.sqrt(cst)
    stiff = lambda a: LS(lambda u: [sc * (u[0] + u[1] - a), u[1]], lambda u: [[sc, sc], [0.0, 1.0]])
    cr = CE.certify(stiff(3.0), np.array([2.0, cst / (cst + 1.0)]))
    check('railed stiff minimum: converged, no KKT excess', cr['label'] == 'MIN-BOUND' and cr['converged']
          and abs(cr['decrement']) < 1e-6 and cr['kkt'] == 0.0, '%s dec %.3g kkt %.3g' % (cr['label'], cr['decrement'], cr['kkt']))
    ck = CE.certify(stiff(1.0), np.array([2.0, -cst / (cst + 1.0)]))
    check('railed point with descent along a coupled valley is not converged (KKT)',
          not ck['converged'] and ck['kkt'] > 0.5 and ck['kkt_active'] == 1, 'dec %.3g kkt %.3g' % (ck['decrement'], ck['kkt']))
    lin = lambda a: LS(lambda u: [u[0] - a, u[1]], lambda u: [[1.0, 0.0], [0.0, 1.0]])
    ck2 = CE.certify(lin(1.0), np.array([2.0 - 1e-5, 0.0]))
    check('railed point with an inward descent slope is not converged (KKT)', not ck2['converged'] and ck2['kkt'] > 0.1,
          'dec %.3g kkt %.3g' % (ck2['decrement'], ck2['kkt']))
    ok_ = CE.certify(lin(3.0), np.array([2.0, 0.0]))
    check('railed point with an outward slope passes KKT', ok_['converged'] and ok_['kkt'] == 0.0,
          'dec %.3g kkt %.3g' % (ok_['decrement'], ok_['kkt']))
    # the real objective: same verdicts as the chi2-difference certificate, far better step agreement
    rng = np.random.default_rng(29)
    q = np.linspace(0.015, 0.5, 90)
    st = RS.Settings(rho_top=RT, rho_bottom=RB, rho_hi=SC.auto_rho_hi(RT, RB))
    gr = GR.Grid(14, 5.0, RT, RB)
    lo, hi = CE.bounds_for(gr, st)
    g0 = gr.g_from_cells(np.clip(0.33 + 0.1 * rng.standard_normal(14), 0.05, 0.6))
    r0 = gr.parratt_rrf(q, g0, 3.0, 2e-4)
    e0 = 0.03 * r0
    obj = CE.Objective(q, r0 + e0 * rng.standard_normal(len(q)), e0, gr, lo, hi, ys_bounds=(None, None))
    same, worst_dH, worst_ag, worst_old, nj, tn, to = 0, 0.0, 0.0, 0.0, [], 0.0, 0.0
    for t in range(4):
        u = CE.polish(obj, lo + rng.random(len(lo)) * (hi - lo), stall=0).x
        j0 = obj.njev
        t0 = time.time(); a = CE.certify(obj, u); tn += time.time() - t0
        nj.append(obj.njev - j0)
        obj.jacobian = 'fd'
        t0 = time.time(); f = CE.certify(obj, u); to += time.time() - t0
        obj.jacobian = 'analytic'
        same += a['label'] == f['label'] and a['converged'] == f['converged']
        fr = ~a['railed']
        worst_dH = max(worst_dH, float(np.max(np.abs(a['H'] - f['H'])[np.ix_(fr, fr)]) / np.max(np.abs(a['H'][np.ix_(fr, fr)]))))
        worst_ag, worst_old = max(worst_ag, a['agree']), max(worst_old, f['agree'])
    n = len(lo)
    check('real objective (K=14, scale free): same label and convergence as the chi2-difference certificate',
          same == 4, '%d/4' % same)
    check('... the two Hessians agree to the chi2-difference noise', worst_dH < 1e-4, 'max rel %.1e' % worst_dH)
    check('... step agreement of the exact-gradient Hessian far better', worst_ag < 1e-6 and worst_ag < 0.01 * worst_old,
          'agree %.1e (chi2 differences: %.1e)' % (worst_ag, worst_old))
    check('... at most 4n + 2 gradients per certificate, and faster', max(nj) <= 4 * n + 2 and tn < to,
          '%d gradients (n=%d), %.2f s vs %.2f s for 4' % (max(nj), n, tn, to))
    path = os.path.join(FIXTURES, 'new_rrf.txt')
    if not os.path.isfile(path):
        print('    fixture missing (%s), the scan comparison of part V skipped' % path)
        return
    dd = np.loadtxt(path)
    base = dict(rho_top=RT, rho_bottom=RB, audit_n=0, max_polish=60, exact_family=False)
    orig = CE.exact_gradient
    try:
        CE.exact_gradient = lambda o: False
        t0 = time.time()
        r_old = SC.run_scan(dd[:, 0], dd[:, 1], dd[:, 2], RS.Settings(**base))
        t_old = time.time() - t0
    finally:
        CE.exact_gradient = orig
    t0 = time.time()
    r_new = SC.run_scan(dd[:, 0], dd[:, 1], dd[:, 2], RS.Settings(**base))
    t_new = time.time() - t0
    mo, mn = r_old.audit['model_order'], r_new.audit['model_order']
    b_old = min(RS.ScanResult.aic(r_old.minima[i]) for i in r_old.accepted)
    b_new = min(RS.ScanResult.aic(r_new.minima[i]) for i in r_new.accepted)
    lab = lambda r: sorted(m.label for m in r.minima)
    check('DPPC scan, exact-gradient vs chi2-difference certificate: same K*, kept K, best AIC and labels',
          mo['K_star'] == mn['K_star'] and mo['kept'] == mn['kept'] and abs(b_old - b_new) < 0.05 and lab(r_old) == lab(r_new),
          'K* %d/%d, best AIC %.3f/%.3f, distinct %d/%d, accepted %d/%d, %.0f s / %.0f s'
          % (mo['K_star'], mn['K_star'], b_old, b_new, len(r_old.reps), len(r_new.reps),
             len(r_old.accepted), len(r_new.accepted), t_old, t_new))

def part_W():
    print('Part W: the process pool over polish starts (results identical to serial, cancel, cleanup)')
    import multiprocessing as mp
    from dataclasses import replace as _replace
    from edpscan import grid as GR, certify as CE, results as RS, scan as SC, workers as WK, exact as EX
    n_auto = WK.resolve_workers(0)
    check('workers: 0 = auto (cores - 1, at most %d), N = N; the default is auto' % WK.AUTO_MAX,
          n_auto == max(1, min(WK.AUTO_MAX, (os.cpu_count() or 2) - 1)) and WK.resolve_workers(3) == 3
          and RS.Settings().workers == 0, 'auto = %d' % n_auto)
    d = RS.Settings().to_dict()
    d.pop('workers')
    check('settings saved before the pool load with it (auto)', RS.Settings(**d).workers == 0)
    # a batch of polishes: pool = serial, task order kept
    rng = np.random.default_rng(31)
    q = np.linspace(0.015, 0.5, 90)
    st = RS.Settings(rho_top=RT, rho_bottom=RB, rho_hi=SC.auto_rho_hi(RT, RB))
    gr = GR.Grid(10, 5.0, RT, RB)
    g0 = gr.g_from_cells(np.clip(0.33 + 0.1 * rng.standard_normal(10), 0.05, 0.6))
    r0 = gr.parratt_rrf(q, g0, 3.0, 2e-4)
    e0 = 0.03 * r0
    rd = r0 + e0 * rng.standard_normal(len(q))
    noise = GR.Noise(e=e0)
    objective = lambda K, c: WK.make_objective(q, rd, noise, st, 5.0, K, c, None)
    lo, hi = CE.bounds_for(gr, st)
    tasks = [(10, 0.0, lo + rng.random(len(lo)) * (hi - lo)) for _ in range(6)]
    spec = dict(q=q, r=rd, noise=noise, st=st, dz=5.0)
    ser = WK.Polisher(spec, 1, lambda: None).run(objective, tasks)
    pol = WK.Polisher(spec, 3, lambda: None)
    try:
        par = pol.run(objective, tasks)
    finally:
        pol.close()
    same = all(np.array_equal(a[0], b[0]) and a[1] == b[1] and a[2]['label'] == b[2]['label']
               and np.array_equal(a[2]['H'], b[2]['H']) for a, b in zip(ser, par))
    check('6 polishes in 3 workers = the same 6 serially, in task order, bit for bit', same and len(par) == 6)
    # the exact family: the batched inversions (pool) = the one-by-one loop
    u = CE.polish(objective(10, 0.0), tasks[0][2], stall=0).x
    gg, sg, qg = objective(10, 0.0).unpack(u)
    fa = EX.family(gr, gg, sg, qg, q, rd, e0, st.rho_lo, st.rho_hi, (st.sig_lo, st.sig_hi), max_units=4)
    pol = WK.Polisher(spec, 3, lambda: None)
    try:
        fb = EX.family(gr, gg, sg, qg, q, rd, e0, st.rho_lo, st.rho_hi, (st.sig_lo, st.sig_hi), max_units=4,
                       invert_many=pol.invert_many)
    finally:
        pol.close()
    # Since the analytic inversion Jacobian (2026-12-21) its matrix products go through BLAS, whose
    # threading differs between this process and the single-threaded workers: rounding-level
    # differences (measured: cells 4e-7 along flat directions, residuals 5e-13; bit for bit with
    # one BLAS thread here). The verdicts must not differ.
    same = len(fa['members']) == len(fb['members']) and all(
        a['pattern'] == b['pattern'] and a['ok'] == b['ok'] and a['near'] == b['near'] and a['phys'] == b['phys']
        and float(np.max(np.abs(a['cells'] - b['cells']))) < 1e-5 and abs(a['resid'] - b['resid']) < 1e-9
        for a, b in zip(fa['members'], fb['members']))
    check('exact family with pooled inversions = the serial loop (same partners; values to rounding)', same,
          '%d patterns, max |dcells| %.1e' % (fa['n_patterns'], max(float(np.max(np.abs(a['cells'] - b['cells'])))
                                                                    for a, b in zip(fa['members'], fb['members']))))
    path = os.path.join(FIXTURES, 'new_rrf.txt')
    if not os.path.isfile(path):
        print('    fixture missing (%s), the scan checks of part W skipped' % path)
        return
    dd = np.loadtxt(path)
    base = dict(rho_top=RT, rho_bottom=RB, audit_n=8, max_polish=60, exact_family=True, family_parents=1)
    t0 = time.time()
    ra = SC.run_scan(dd[:, 0], dd[:, 1], dd[:, 2], RS.Settings(workers=1, **base))
    ta = time.time() - t0
    t0 = time.time()
    rb = SC.run_scan(dd[:, 0], dd[:, 1], dd[:, 2], RS.Settings(workers=4, **base))
    tb = time.time() - t0
    same = (len(ra.minima) == len(rb.minima) and all(
        np.array_equal(a.g, b.g) and a.chi2 == b.chi2 and a.label == b.label and a.origin == b.origin
        and a.family == b.family for a, b in zip(ra.minima, rb.minima)) and ra.accepted == rb.accepted
        and ra.reps == rb.reps)
    check('DPPC scan (audit + exact family) with 4 workers = serial, every minimum bit for bit', same,
          '%d minima, %d accepted; %.0f s serial, %.0f s with 4 workers' % (len(rb.minima), len(rb.accepted), ta, tb))
    print('    (timings in the line above are informational)')
    rs = _replace(ra, settings=_replace(ra.settings, workers=1))
    fa_, fb_ = SC.add_exact_families(rs, parents=2), SC.add_exact_families(_replace(rs, settings=_replace(rs.settings, workers=4)), parents=2)
    same = len(fa_.minima) == len(fb_.minima) and all(np.array_equal(a.g, b.g) and a.label == b.label
                                                    for a, b in zip(fa_.minima, fb_.minima)) and fa_.accepted == fb_.accepted
    check('exact families on a saved result: 4 workers = serial', same, '%d minima' % len(fb_.minima))
    # cancel inside a pooled batch: prompt, and no worker left behind
    flag = dict(t=None)

    def prog(f, msg):
        if flag['t'] is None and 'polish + certify' in msg and 'done' in msg:
            flag['t'] = time.time()
    lat = None
    try:
        SC.run_scan(dd[:, 0], dd[:, 1], dd[:, 2], RS.Settings(workers=4, **base), progress=prog,
                    cancel=lambda: flag['t'] is not None)
    except SC.Cancelled:
        lat = time.time() - flag['t']
    time.sleep(1.5)
    alive = len(mp.active_children())
    check('Cancel during a pooled batch stops the scan at once and leaves no worker running',
          lat is not None and lat < 1.0 and alive == 0,
          'stopped %s s after the request, %d workers alive 1.5 s later' % ('%.2f' % lat if lat is not None else '-', alive))

def part_X():
    print('Part X: the certificate at the scale bound (one smooth branch per Hessian)')
    from edpscan import grid as GR, certify as CE, results as RS, scan as SC
    rng = np.random.default_rng(37)
    q = np.linspace(0.015, 0.5, 90)
    st = RS.Settings(rho_top=RT, rho_bottom=RB, rho_hi=SC.auto_rho_hi(RT, RB))
    gr = GR.Grid(12, 5.0, RT, RB)
    lo, hi = CE.bounds_for(gr, st)
    g0 = gr.g_from_cells(np.clip(0.33 + 0.1 * rng.standard_normal(12), 0.05, 0.6))
    r0 = gr.parratt_rrf(q, g0, 3.0, 2e-4)
    e0 = 0.03 * r0
    rd = 1.05 * (r0 + e0 * rng.standard_normal(len(q)))
    free = CE.Objective(q, rd, e0, gr, lo, hi, ys_bounds=(None, None))
    u = CE.polish(free, lo + rng.random(len(lo)) * (hi - lo), stall=0).x
    raw = GR.profiled_yscale(free.model(u), rd, GR.Noise(e=e0))
    Hf = CE.certify(free, u)['H']

    def at(ys_hi):
        return CE.Objective(q, rd, e0, gr, lo, hi, ys_bounds=(None, ys_hi))
    # inside the bounds: the free branch, as before
    c_in = CE.certify(at(raw * 1.5), u)
    check('scale inside its bounds: state "free", the Hessian of the unbounded objective',
          c_in['scale'] == 'free' and np.max(np.abs(c_in['H'] - Hf)) <= 1e-9 * np.max(np.abs(Hf)), c_in['scale'])
    # just past the bound (chi2 changes by far less than the tolerance): on the kink
    ob = at(raw * (1 - 1e-7))
    labs, hs, states = [], [], []
    for rel in (1e-4, 1e-5, 1e-6):
        c = CE.certify(ob, u, rel=rel)
        labs.append(c['label']); hs.append(c['H']); states.append(c['scale'])
    spread = max(np.max(np.abs(h - hs[1])) for h in hs) / np.max(np.abs(hs[1]))
    check('scale 1e-7 past its bound: state "on bound", the FREE branch decides, at every step size',
          set(states) == {'on bound'} and len(set(labs)) == 1 and np.max(np.abs(hs[1] - Hf)) <= 1e-6 * np.max(np.abs(Hf)),
          '%s %s, Hessian spread over rel 1e-4..1e-6: %.1e' % (states[1], labs[1], spread))
    # well past it: the clipped branch (scale held) decides
    oc = at(raw * 0.95)
    cc = [CE.certify(oc, u, rel=rel) for rel in (1e-4, 1e-5, 1e-6)]
    held = CE.Objective(q, rd, e0, gr, lo, hi, ys_bounds=(raw * 0.95, raw * 0.95))
    hh = CE.certify(held, u)['H']
    check('scale 5 % past its bound: state "clipped", the Hessian with the scale held, at every step size',
          all(c['scale'] == 'clipped' for c in cc) and len({c['label'] for c in cc}) == 1
          and np.max(np.abs(cc[1]['H'] - hh)) <= 1e-6 * np.max(np.abs(hh)),
          '%s %s' % (cc[1]['scale'], cc[1]['label']))
    # the theory behind "the free branch decides": at the kink, held - free = a rank-1 PSD term
    ok_ = at(raw)
    span = ok_.hi - ok_.lo
    rl = np.zeros(len(u), dtype=bool)
    sg = np.ones(len(u))
    HH = {}
    for b in (float(raw), 'free'):              # each branch's Hessian, directly
        ok_.scale_branch = b
        HH[b] = CE._hessian_from_gradient(ok_, u, CE.REL_STEP * span, 0.5 * CE.REL_STEP * span, rl, sg)[0]
    ok_.scale_branch = None
    w = np.linalg.eigvalsh(HH[float(raw)] - HH['free'])
    check('at the kink: Hessian(scale held) - Hessian(scale free) is rank 1 and positive',
          w[-1] > 0 and np.max(np.abs(w[:-1])) <= 1e-6 * w[-1] and w[0] > -1e-6 * w[-1],
          'eigenvalues: top %.3g, rest within %.1e of 0' % (w[-1], np.max(np.abs(w[:-1]))))
    path = os.path.join(FIXTURES, 'new_rrf.txt')
    if not os.path.isfile(path):
        print('    fixture missing (%s), the DPPC check of part X skipped' % path)
        return
    dd = np.loadtxt(path)
    st2 = RS.Settings(rho_top=RT, rho_bottom=RB, rho_hi=SC.auto_rho_hi(RT, RB))
    idx, qmin, qmax = SC._window_index(dd[:, 0], dd[:, 1], dd[:, 2], st2)
    qq, rr, ee = dd[idx, 0], dd[idx, 1], dd[idx, 2]
    dz = np.pi / (st2.oversample * qmax)
    g24 = GR.Grid(24, dz, RT, RB, sig_hi=st2.sig_hi, E=st2.E)
    l24, h24 = CE.bounds_for(g24, st2)
    o24 = CE.Objective(qq, rr, GR.Noise(e=ee), g24, l24, h24, ys_bounds=(st2.ys_lo, st2.ys_hi))
    r1 = np.random.default_rng(1)
    for k in (12, 24):
        r1.random(k + 2)
    best = None
    for t in range(3):                         # the endpoints measured in doc 37 rail the scale at K=24
        uu = CE.polish(o24, l24 + r1.random(len(l24)) * (h24 - l24), stall=0).x
        c = CE.certify(o24, uu)
        if c['scale'] == 'on bound':
            best = (uu, c)
            break
    if best is None:
        print('    no DPPC K=24 endpoint on the scale bound from 3 starts; the DPPC check of part X skipped')
        return
    labs = {CE.certify(o24, best[0], rel=rel)['label'] for rel in (1e-4, 1e-5, 1e-6)}
    check('DPPC K=24 endpoint with the scale on its bound: the same label at rel 1e-4, 1e-5, 1e-6',
          len(labs) == 1, '%s' % sorted(labs))

def part_Y():
    print('Part Y: the dip filter and the result-only settings (reapply)')
    import copy as _copy
    from edpscan import grid as GR, results as RS, scan as SC
    q = np.linspace(0.02, 0.5, 60)
    gr = GR.Grid(6, 5.0, RT, RB)
    g1 = gr.g_from_cells(np.full(6, RB))                       # a single interface: no dip at all
    check('a single interface never dips between the points', SC.dip_of(gr, g1, 3.0, 0.0, q) < 0.05,
          '%.3f decades' % SC.dip_of(gr, g1, 3.0, 0.0, q))
    # a slab at half the bulk density: equal steps at both faces, so the amplitude has zeros
    # (Kiessig minima reaching ~0); two points half a fringe either side of one see none of it
    gf = gr.g_from_cells(np.r_[np.full(4, RB / 2), RB, RB])
    qq = np.linspace(0.1, 0.5, 8000)
    R = gr.parratt_rrf(qq, gf, 1.0, 0.0)
    k = int(np.argmin(R))
    half = 0.5 * np.pi / (4 * 5.0)
    qs = np.array([qq[k] - half, qq[k] + half])
    want = float(np.log10(min(gr.parratt_rrf(qs, gf, 1.0, 0.0)) / R[k]))
    d = SC.dip_of(gr, gf, 1.0, 0.0, qs)
    check('a deep minimum between two points is seen: the drop below the lower neighbour, in decades',
          d > 1.0 and d <= want + 0.05, '%.2f decades (a lower bound; a fine grid: %.2f)' % (d, want))
    # the compiled profile comparison (2026-12-21) = the plain loop; within() = its threshold test
    from edpscan import family as FA

    def _plain(p1, p2, ms, st_):
        best, n = np.inf, len(p1)
        ms = min(int(ms), (n - 1) // st_ * st_)
        for sh in range(-ms, ms + 1, st_):
            a, b = (p1[sh:], p2[:n - sh]) if sh >= 0 else (p1[:sh], p2[-sh:])
            best = min(best, float(np.max(np.abs(a - b))))
        return best
    rng = np.random.default_rng(43)
    bad = badw = 0
    for t in range(400):
        n = int(rng.integers(20, 300))
        p1 = np.cumsum(rng.standard_normal(n)) * 0.01
        p2 = p1 + 0.01 * rng.standard_normal(n) * rng.random()
        if t % 3 == 0:
            p2 = np.roll(p2, int(rng.integers(-10, 10)))
        ms, st_, tl = int(rng.integers(0, 60)), int(rng.integers(1, 9)), float(rng.random() * 0.03)
        a = _plain(p1, p2, ms, st_)
        bad += a != FA.aligned_deviation(p1, p2, ms, st_)
        badw += (a <= tl) != FA.within(p1, p2, ms, st_, tl)
    check('profile identity: the compiled aligned_deviation = the plain loop, within() = its <= tol (400 cases)',
          bad == 0 and badw == 0, '%d / %d mismatches' % (bad, badw))
    s = RS.Settings()
    check('the dip limit defaults to 1 decade; old settings load with it', s.dip_max == 1.0 and
          RS.Settings(**{k_: v for k_, v in s.to_dict().items() if k_ != 'dip_max'}).dip_max == 1.0)
    path = os.path.join(FIXTURES, 'new_rrf.txt')
    if not os.path.isfile(path):
        print('    fixture missing (%s), the scan checks of part Y skipped' % path)
        return
    dd = np.loadtxt(path)
    base = dict(rho_top=RT, rho_bottom=RB, audit_n=0, max_polish=60, exact_family=False)
    res = SC.run_scan(dd[:, 0], dd[:, 1], dd[:, 2], RS.Settings(**base))
    check('every endpoint of a scan carries its dip', all(np.isfinite(m.dip) for m in res.minima),
          'max %.2f decades' % max(m.dip for m in res.minima))
    check('no accepted endpoint dips beyond the limit', all(res.minima[i].dip <= res.settings.dip_max for i in res.accepted))
    same = SC.reapply(res)
    check('reapply with no change reproduces acceptance and clusters', same.accepted == res.accepted and
          same.reps == res.reps)
    off = SC.reapply(res, dip_max=0.0)
    check('dip limit off accepts a superset', set(res.accepted) <= set(off.accepted),
          '%d -> %d accepted' % (len(res.accepted), len(off.accepted)))
    tight = SC.reapply(res, accept_T=1.0)
    back = SC.reapply(tight, accept_T=res.settings.accept_T)
    check('a narrower window accepts a subset, and going back restores it', set(tight.accepted) <= set(res.accepted)
          and back.accepted == res.accepted, '%d / %d / %d' % (len(tight.accepted), len(res.accepted), len(back.accepted)))
    old = _copy.deepcopy(res)
    for m in old.minima:
        m.dip = float('nan')
    filled = SC.reapply(old)
    check('a result saved before the dip score gets its dips on reapply (the same values)',
          all(abs(a.dip - b.dip) < 1e-12 for a, b in zip(filled.minima, res.minima)) and filled.accepted == res.accepted)
    rk = SC.reapply(res, curvature=1.0)
    check('rank-only curvature on a result polished without it: penalties set, acceptance unchanged',
          set(rk.accepted) == set(res.accepted) and all(m.penalty > 0 for m in rk.minima if m.certified)
          and rk.audit['penalties']['curvature_mode'] == 'rank' and res.audit['penalties'].get('curvature', 0.0) == 0.0)
    fit_mode = _copy.deepcopy(res)
    fit_mode.audit['penalties'] = dict(curvature=2.0, curvature_mode='fit')
    try:
        SC.reapply(fit_mode, curvature=1.0)
        refused = False
    except ValueError:
        refused = True
    check('a new curvature lambda is refused for a result polished WITH the curvature (needs a rerun)', refused)
    try:
        SC.reapply(res, K_min=5)
        refused = False
    except ValueError:
        refused = True
    check('a search setting is refused by reapply', refused)
    inc = SC.reapply(res, lateral='incoherent')
    check('the lateral regime is result-only: its warning follows the setting',
          any(w_.startswith('lateral regime') for w_ in inc.warnings) and
          not any(w_.startswith('lateral regime') for w_ in SC.reapply(inc, lateral='coherent').warnings))


def part_Z():
    print('Part Z: the box screen (N-box models refitted to R, N by AIC)')
    from scipy.optimize._numdiff import approx_derivative
    from edpscan import grid as GR, results as RS, scan as SC, boxes as BX, edpfit as EF, workers as WK
    st = RS.Settings(rho_top=RT, rho_bottom=RB, rho_hi=SC.auto_rho_hi(RT, RB))
    q = np.linspace(0.02, 0.5, 90)
    rng = np.random.default_rng(41)
    worst = {}
    for per in (False, True):
        for N in (1, 4):
            ob = BX.BoxObjective(q, np.ones_like(q), np.ones_like(q), st, N, 4.0, 60.0, per_sigma=per)
            u = np.r_[rng.uniform(5, 15, N), rng.uniform(0.1, 0.5, N), rng.uniform(2, 5, ob.nsig), 2e-4]
            r0 = ob.model(u)
            ob = BX.BoxObjective(q, r0 * 1.02, 0.03 * r0, st, N, 4.0, 60.0, per_sigma=per)
            J = ob.jac(u)
            cols = []
            for j in range(len(u)):
                h = 1e-4 * (ob.hi[j] - ob.lo[j])

                def c(hh):
                    a, b = u.copy(), u.copy()
                    a[j] += hh
                    b[j] -= hh
                    return (ob.resid(a) - ob.resid(b)) / (2 * hh)
                cols.append((4 * c(h / 2) - c(h)) / 3)
            F = np.array(cols).T
            worst[per] = max(worst.get(per, 0.0), float(np.max(np.linalg.norm(J - F, axis=0) /
                                                                 np.maximum(np.linalg.norm(F, axis=0), 1e-300))))
    check('box-model Jacobian = Richardson differences (one roughness; N 1, 4)', worst[False] < 1e-6, '%.1e' % worst[False])
    check('box-model Jacobian = Richardson differences (roughness per interface)', worst[True] < 1e-6, '%.1e' % worst[True])
    # synthetic data from a 3-box model: the screen should want ~3 boxes
    ob = BX.BoxObjective(q, np.ones_like(q), np.ones_like(q), st, 3, 0.0, 60.0)
    u_true = np.r_[12.0, 8.0, 14.0, 0.45, 0.25, 0.40, 3.0, 0.0]
    r0 = ob.model(u_true)
    e0 = 0.02 * r0
    rd = r0 + e0 * rng.standard_normal(len(q))
    base = dict(rho_top=RT, rho_bottom=RB, audit_n=0, max_polish=40, exact_family=False, workers=1)
    res = SC.run_scan(q, rd, e0, RS.Settings(**base))
    i = res.reps[0]
    sc = BX.screen(res, i, n_max=6, per_sigma=False)
    win = res.settings.accept_T * max(1.0, res.minima[i].chi2 / max(len(res.q) - (res.minima[i].K + 3), 1))
    a3 = (sc['fits'][3]['aic'] - sc['edp_aic']) / win
    check('data from a 3-box film: the screen\'s lowest AIC is at 3 or 4 boxes, and 3 boxes fit like the EDP',
          sc['best'] in (3, 4) and a3 < 1.0, 'best N %d; AIC(3) - AIC(EDP) = %.3g windows' % (sc['best'], a3))
    nested = all(sc['fits'][n + 1]['aic'] <= sc['fits'][n]['aic'] + 2.0 * (2 if True else 0) + 1e-6
                 for n in sorted(sc['fits'])[:-1])
    check('with the nested starts chi2 never rises with N', all(sc['fits'][n + 1]['chi2'] <= sc['fits'][n]['chi2'] + 1e-6
                                                                for n in sorted(sc['fits'])[:-1]) and nested)
    pool = WK.Polisher(dict(q=res.q, r=res.r, noise=SC.noise_of(res), st=res.settings, dz=res.dz), 3, lambda: None)
    try:
        scp = BX.screen(res, i, n_max=6, per_sigma=False, pool=pool)
    finally:
        pool.close()
    check('the screen in 3 workers = serial, bit for bit', all(
        scp['fits'][n]['aic'] == sc['fits'][n]['aic'] and np.array_equal(scp['fits'][n]['d'], sc['fits'][n]['d'])
        for n in sc['fits']) and scp['best'] == sc['best'])
    pb = EF.propose_boxes(res, i, N=3, screen=sc)
    check('propose_boxes hands on the refitted 3 boxes (d, rho, one sigma per interface)',
          pb['N'] == 3 and len(pb['d']) == 3 and np.asarray(pb['sig']).shape == (4,) and abs(pb['aic'] - sc['fits'][3]['aic']) < 1e-9)
    func = _xlayers(q)
    f2 = EF.resized_layer_function(func, 3, pb, fix_sig=False)
    mkey = list(f2.__mpar__.keys())[0]
    sig = [f2.params['__%s_sig_%03d' % (mkey, k)] for k in range(5)]
    check('the resized XLayers takes one roughness per interface (fix_sig off, no ties, the screened values)',
          not f2.fix_sig and all(p_.expr is None for p_ in sig) and
          np.allclose([p_.value for p_ in sig[1:]], np.broadcast_to(pb['sig'], (4,))))
    fits = EF.fit_family(func, func.params, res, np.arange(-30, 80, 0.5), native=(res.q, res.r, res.e), resize=True,
                         which=[i], boxes={i: pb}, per_sigma=True, refine=False)
    check('fit_family uses the box count it is given', len(fits) == 1 and fits[0].n_layers == 3, str(fits[0].n_layers))
    # the hand-off to XLayers: the boxes' q offset and scale go with them, and the R refine starts
    # from the screened boxes (2026-12-21: qoff stayed 0, the scale absorbed it, refined chi2 3x the box fit)
    fr = EF.fit_family(_xlayers(q), _xlayers(q).params, res, np.arange(-30, 80, 0.5), native=(res.q, res.r, res.e),
                       resize=True, which=[i], boxes={i: pb}, per_sigma=True, refine=True)[0]
    check('the XLayers fit takes the boxes\' qoff and scale, and its R refine is as good as the box fit',
          abs(fr.refined['qoff'] - pb['qoff']) < 1e-9 and fr.chi2_R_refined <= pb['chi2'] * 1.001 + 1e-6,
          'qoff %+.5f (boxes %+.5f), yscale %.4f (boxes %.4f), chi2 %.4g (boxes %.4g)'
          % (fr.refined['qoff'], pb['qoff'], fr.refined['yscale'], pb['yscale'], fr.chi2_R_refined, pb['chi2']))

    # a kinematic solution whose factorisation builds no member still seeds a polish (2026-12-22:
    # film17 with seams off, m 18-19 over the cap, both extreme members lost roots -> 'no Parratt endpoint')
    from edpscan import family as FA
    qs, rs, es, _, _ = _synthetic()
    orig = FA.factor
    FA.factor = lambda a, contrast, max_units=None: ([], 20, dict(not_expanded=True, warnings=[]))
    try:
        rn = SC.run_scan(qs, rs, es, RS.Settings(rho_top=RT, rho_bottom=RB, qmin=0.026, K_min=6, K_max=6, audit_n=0,
                                                 exact_family=False, workers=1))
        ok, why = True, ''
    except Exception as ex:
        rn, ok, why = None, False, '%s: %s' % (type(ex).__name__, ex)
    finally:
        FA.factor = orig
    check('a K whose family builds no member is polished from a ramp, with a warning, not a crash',
          ok and any(m.certified for m in rn.minima) and any(w.startswith('no homometric family member') for w in rn.warnings),
          why or '%d minima' % len(rn.minima))

    # model-loaded covariance (Settings.cov_mode, 2026-12-22): a data-loaded multiplicative term is
    # Peelle's Pertinent Puzzle -- the GLS fit sits below the data (re-reduced film17: 105 of 110 points
    # above the best fit). The textbook case on a known film: two segments, each with a 10 % scale
    # uncertainty, the upper one measured 10 % high.
    from edpscan import seams as SM, grid as GR
    rng = np.random.default_rng(3)
    qm = np.linspace(0.026, 0.55, 110)
    tgm = GR.Grid(2, 1.0, RT, RB); tgm.zpos = np.array([0.0, 15.0, 23.5]); tgm.K = 2
    r0m = tgm.parratt_rrf(qm, np.array([0.30, 0.16, -0.126]), 3.2, 0.0)
    em = 0.004 * r0m + 1e-6
    seam = 0.2
    labm = (qm >= seam).astype(int)
    Wm = np.eye(2)[labm]
    rp = (r0m + rng.normal(0, em)) * np.where(labm == 1, 1.10, 1.0)
    Cof = lambda f: np.diag(em ** 2) + 0.01 * (f[:, None] * Wm) @ (f[:, None] * Wm).T
    bp = dict(rho_top=RT, rho_bottom=RB, qmin=0.026, K_min=6, K_max=6, audit_n=0, exact_family=False, workers=1)
    pd_ = SC.run_scan(qm, rp, em, RS.Settings(cov_mode='data', **bp), C=Cof(rp))
    pm_ = SC.run_scan(qm, rp, em, RS.Settings(cov_mode='model', **bp), C=Cof(rp), cov_model=Cof)
    seg = lambda res, k: float(np.median((res.r / SC.model_of(res, res.best_fit))[labm == k]))
    check('Peelle: loaded by the data the GLS fit sits below both segments, by the model between them',
          seg(pd_, 0) > 1.0 and seg(pd_, 1) > 1.0 and seg(pm_, 0) < 1.0 < seg(pm_, 1)
          and abs(np.log(seg(pm_, 0)) + np.log(seg(pm_, 1))) < 0.02,
          'data/model per segment: data mode %.4f %.4f, model mode %.4f %.4f'
          % (seg(pd_, 0), seg(pd_, 1), seg(pm_, 0), seg(pm_, 1)))
    # the scan's own seams (random walk, segment 0 anchored): a 4 % step is a real stitch error, left above
    rm = (r0m + rng.normal(0, em)) * np.where(qm >= seam, 1.04, 1.0)
    bm = dict(bp, seams=[seam])
    rd = SC.run_scan(qm, rm, em, RS.Settings(cov_mode='data', **bm))
    rmo = SC.run_scan(qm, rm, em, RS.Settings(cov_mode='model', **bm))
    above = lambda res: float(np.mean(res.r > SC.model_of(res, res.best_fit)))
    ci = rmo.cov_info or {}
    check('model mode records its rounds and converges, and says so in place of the data-mode note',
          ci.get('mode') == 'model' and ci.get('converged') and ci.get('rounds', 0) >= 1
          and any(w.startswith('covariance loaded by the MODEL') for w in rmo.warnings)
          and not any('GLS, data mode' in w for w in rmo.warnings)
          and rd.cov_info is None and rmo.audit.get('seam_step', {}).get('load') == 'model', str(ci))
    # a covariance builder handed to the scan is the same thing as the scan's own seams (fixed step)
    stp = 0.03
    ra = SC.run_scan(qm, rm, em, RS.Settings(cov_mode='model', seam_step=stp, seam_step_auto=False, **bm))
    rb = SC.run_scan(qm, rm, em, RS.Settings(cov_mode='model', **dict(bm, seams=None)),
                     cov_model=lambda f: SM.stitch_covariance(qm, f, em, [seam], stp))
    check('a cov_model builder gives the same model-mode scan as the modelled seams',
          abs(ra.best_fit.chi2 - rb.best_fit.chi2) < 1e-6 * max(1.0, ra.best_fit.chi2) and np.allclose(ra.C, rb.C),
          'chi2 %.6g vs %.6g' % (ra.best_fit.chi2, rb.best_fit.chi2))
    import tempfile
    tmp = os.path.join(tempfile.mkdtemp(), 'mm.edpscan')
    RS.save(rmo, tmp)
    back = RS.load(tmp)
    import json as _json
    dd_ = _json.load(open(tmp)); dd_['settings'].pop('cov_mode', None); _json.dump(dd_, open(tmp, 'w'))
    old_ = RS.load(tmp)
    check('cov_info survives save/load, and a file from before cov_mode loads as data mode',
          back.cov_info == rmo.cov_info and back.settings.cov_mode == 'model' and old_.settings.cov_mode == 'data')
    # the sidecar builder: loaded by the data it is the data-mode C; the multiplicative part scales as f^2
    path = os.path.join(FIXTURES, 'new_rrf.txt')
    if os.path.isfile(path) and os.path.isfile(os.path.join(FIXTURES, 'new_rrf.cov.json')):
        import covariance_core as cc
        from edpscan import data as DA
        dn = np.loadtxt(path)
        cv = cc.load_covariance(os.path.join(FIXTURES, 'new_rrf.cov.json'))
        ix = np.arange(len(dn))
        C0, y0, _ = DA.covariance_for(cv, dn[:, 0], dn[:, 1], ix)
        bld = DA.covariance_model_for(cv, dn[:, 0], dn[:, 1], ix)
        meas = np.diag(np.asarray(cv.subset(ix).sigma_meas, float) ** 2)
        check('the sidecar builder: loaded by the data it is the data-mode C, and its stitch part scales as f^2',
              bld is not None and np.allclose(bld(y0), C0, rtol=1e-12, atol=0)
              and np.allclose(bld(2 * y0) - meas, 4 * (C0 - meas), rtol=1e-10, atol=1e-30))
        rs_d = SC.run_scan(dn[:, 0], dn[:, 1], dn[:, 2], RS.Settings(rho_top=RT, rho_bottom=RB, audit_n=0, max_polish=60,
                                                                     exact_family=False, cov_mode='data'), C=C0)
        rs_m = SC.run_scan(dn[:, 0], dn[:, 1], dn[:, 2], RS.Settings(rho_top=RT, rho_bottom=RB, audit_n=0, max_polish=60,
                                                                     exact_family=False), C=C0, cov_model=bld)
        check('NX with the sidecar in model mode: certified minima, recorded as model-loaded, no further below '
              'the data than in data mode', len(rs_m.accepted) > 0 and (rs_m.cov_info or {}).get('source') == 'sidecar'
              and above(rs_m) <= above(rs_d) + 0.02, 'above the best fit: data %.2f, model %.2f' % (above(rs_d), above(rs_m)))

if __name__ == '__main__':
    parts = _parts()
    res = None
    if 'A' in parts: part_A()
    if 'B' in parts or 'I' in parts or 'O' in parts: res = part_B()
    if 'C' in parts: part_C()
    if 'D' in parts: part_D()
    if 'E' in parts: part_E()
    if 'F' in parts: part_F()
    if 'G' in parts: part_G()
    if 'H' in parts: part_H()
    if 'I' in parts: part_I(res)
    if 'J' in parts: part_J()
    if 'K' in parts: part_K()
    if 'L' in parts: part_L()
    if 'M' in parts: part_M()
    if 'N' in parts: part_N()
    if 'O' in parts: part_O(res)
    if 'P' in parts: part_P()
    if 'Q' in parts: part_Q()
    if 'R' in parts: part_R()
    if 'S' in parts: part_S()
    if 'T' in parts: part_T()
    if 'U' in parts: part_U()
    if 'V' in parts: part_V()
    if 'W' in parts: part_W()
    if 'X' in parts: part_X()
    if 'Y' in parts: part_Y()
    if 'Z' in parts: part_Z()
    sys.exit(finish())
