"""Orchestration: one curve in, the certified EDPs consistent with it out."""
import time
from dataclasses import replace
import numpy as np

from . import parratt as P
from . import grid as GR
from . import family as FA
from . import certify as CE
from .results import Settings, Minimum, ScanResult
from . import workers as WK
from .workers import Cancelled
from .results import admissible

SAMPLES_PER_CELL = 8          # profile sampling for identity: dz/8
K_CAP_EXTRA = 3               # v1 only: the old cap ceil(Patterson span / dz) + this (v2 uses model order)
WIDEN_MAX = 4                 # extra kinematic basins tried when the shortlist certifies nothing
RHO_HI_FLOOR = 0.62           # the auto density ceiling: max(this, densest bulk + RHO_HI_MARGIN)
RHO_HI_MARGIN = 0.15


def auto_rho_hi(rho_top, rho_bottom):
    """The default upper density bound: 0.62 over water, raised for dense substrates (the
    old fixed 0.62 sat below SiO2 0.66 and Si 0.70, so substrate profiles railed)."""
    return max(RHO_HI_FLOOR, max(float(rho_top), float(rho_bottom)) + RHO_HI_MARGIN)


def k_range(K_floor, st):
    """(K_lo, K_hard): the grid sizes the model order may try. Auto: from the Patterson floor
    up to max(floor + 6, K_hard_factor x floor). A user K min replaces the floor (and still gets
    6 sizes above it); a user K max caps the range; with only K max below the floor, K max alone."""
    K_hard = st.K_max if st.K_max is not None else max(K_floor + 6, int(np.ceil(st.K_hard_factor * K_floor)))
    if st.K_min is not None and st.K_max is None:
        K_hard = max(K_hard, st.K_min + 6)
    K_lo = max(1, min(st.K_min if st.K_min is not None else K_floor, K_hard))
    return K_lo, K_hard


def _window_index(q, r, e, st):
    """Indices (into the input arrays, q-sorted) of the points the scan fits."""
    q = np.asarray(q, float); r = np.asarray(r, float); e = np.asarray(e, float)
    o = np.argsort(q, kind='stable')
    qmin = st.qmin
    if qmin is None:
        qmin = max(float(q.min()), 1.15 * P.q_critical(st.rho_top, st.rho_bottom))
    qmax = float(q.max()) if st.qmax is None else float(st.qmax)
    qo, ro, eo = q[o], r[o], e[o]
    m = (qo >= qmin) & (qo <= qmax) & np.isfinite(ro) & np.isfinite(eo) & (eo > 0)
    return o[m], qmin, qmax


def _window(q, r, e, st):
    idx, qmin, qmax = _window_index(q, r, e, st)
    return np.asarray(q, float)[idx], np.asarray(r, float)[idx], np.asarray(e, float)[idx], qmin, qmax


# ------------------------------------------------------------------ shared stages ---
# The exact-family stage and acceptance run inside run_scan and again, on a saved result, in
# add_exact_families; both build their objectives and identity tests here.

ACCEPT_WARNINGS = ('no endpoint certified', 'COMPLETENESS:', 'the best minimum has cells on the density window',
                   'on the error column alone', 'DIPS:', 'every certified endpoint dips', 'lateral regime')
DIP_SAMPLES = 24              # model points inside each interval between neighbouring data points


def dip_of(grid, g, sigma, qoff, q, n=DIP_SAMPLES):
    """The deepest drop of the model R/R_F between two neighbouring data points, in decades below
    the lower of the two (0 = it never dips below its sampled neighbours). A LOWER bound: DIP_SAMPLES
    points per interval can miss the bottom of a sharp zero (a slab with an exact zero: 2.7 of
    6.1 decades), never add depth -- every dip beyond the limit it reports is real. 2026-12-21: on a film
    at K 55 most accepted EDPs dropped 2-4 decades between points in a trough, where chi2 cannot
    see it (a zero of the amplitude placed between samples); measured at q resolution
    sigma 3.8e-4 (0.08 of the point spacing) the dips stay, so the forward model is not the cure."""
    qs = np.sort(np.asarray(q, float))
    if len(qs) < 2:
        return 0.0
    t = np.arange(1, n + 1) / (n + 1.0)
    inner = qs[:-1, None] + (qs[1:] - qs[:-1])[:, None] * t[None, :]
    y_end = np.maximum(grid.parratt_rrf(qs, g, sigma, qoff), 1e-300)
    y_in = np.maximum(grid.parratt_rrf(inner.ravel(), g, sigma, qoff), 1e-300).reshape(inner.shape)
    d = np.log10(np.minimum(y_end[:-1], y_end[1:]) / y_in.min(axis=1))
    return float(max(np.max(d), 0.0))


class _Machinery(object):
    """``objective(K, curvature=None)`` (cached; None = the lambda inside the POLISHED objective:
    lam['c'] in 'fit' mode, 0 in 'rank' mode), ``polish_u`` (polish + certify one start into a
    Minimum, its penalty taken from the SCORING objective at lam['c']), and the batch forms
    ``polish_many`` (Minima) and ``raw_many`` (raw polish_and_certify results), which run in the
    process pool of ``edpscan.workers`` when ``st.workers`` allows it and return in task order.
    ``lam`` is a dict so a lambda chosen later (auto) reaches all of them. ``close()`` ends the pool."""

    def __init__(self, q, r, e, st, dz, lam, mode, chk, on_min=None):
        if mode not in ('fit', 'rank'):
            raise ValueError('curvature_mode must be "fit" or "rank", not %r' % mode)
        self.q, self.r, self.e, self.st, self.dz, self.lam, self.mode = q, r, e, st, dz, lam, mode
        self.chk, self.on_min = chk, on_min
        self._objs = {}
        self.pool = WK.Polisher(dict(q=q, r=r, noise=e, st=st, dz=dz), getattr(st, 'workers', 1), chk)

    def objective(self, K, curvature=None):
        c = (self.lam['c'] if self.mode == 'fit' else 0.0) if curvature is None else float(curvature)
        key = (K, c)
        if key not in self._objs:
            self._objs[key] = WK.make_objective(self.q, self.r, self.e, self.st, self.dz, K, c, self.chk)
        return self._objs[key]

    def make_min(self, K, raw, origin, basin=-1, extra_flags=()):
        u, chi2, cert, note = raw
        obj = self.objective(K)
        g1, s1, q1 = obj.unpack(u)
        cd = obj.chi2_data(u)
        obs = self.objective(K, self.lam['c'])   # the scoring objective ('rank': not the polished one)
        pen = chi2 - cd if obs is obj else obs.chi2(u) - cd
        mm = Minimum(K=K, dz=self.dz, g=g1, sigma=s1, qoff=q1, yscale=obj.yscale(u), chi2=cd, penalty=pen,
                     label=cert['label'], eigmin=cert['eigmin'], cond=cert['cond'],
                     decrement=cert['decrement'], agree=cert['agree'], converged=cert['converged'],
                     origin=origin, basin=basin, note=note, H=cert['H'], roughness=obj.roughness(u),
                     dip=dip_of(obj.grid, g1, s1, q1, self.q))
        mm.flags = _flags(mm, self.st, obj.grid.contrast) + list(extra_flags)
        return mm

    def _start(self, K, u0):
        obj = self.objective(K)
        return np.clip(np.asarray(u0, float), obj.lo + 1e-9, obj.hi - 1e-9), obj.curvature

    def polish_u(self, K, u0, origin, basin=-1, extra_flags=()):
        u0, _ = self._start(K, u0)
        mm = self.make_min(K, CE.polish_and_certify(self.objective(K), u0), origin, basin, extra_flags)
        if self.on_min is not None:
            self.on_min(mm)
        return mm

    def raw_many(self, tasks, progress=None):
        """[(K, u0), ...] polished as given (no clipping) with the polished objective at each K."""
        tasks = [(K, self.objective(K).curvature, u0) for K, u0 in tasks]
        done = None if progress is None else (lambda i, k, raw: progress(k, len(tasks)))
        return self.pool.run(self.objective, tasks, done)

    def polish_many(self, items, progress=None):
        """[(K, u0, origin, basin, flags), ...] -> Minima in item order (``polish_u`` on each);
        ``progress(n_done, n)`` after each finishes, the live preview fed as they arrive."""
        tasks = []
        for K, u0, origin, basin, fl in items:
            u0c, c = self._start(K, u0)
            tasks.append((K, c, u0c))
        out = [None] * len(items)

        def done(i, k, raw):
            K, _, origin, basin, fl = items[i]
            out[i] = self.make_min(K, raw, origin, basin, fl)
            if self.on_min is not None:
                self.on_min(out[i])
            if progress is not None:
                progress(k, len(items))
        self.pool.run(self.objective, tasks, done)
        return out

    def close(self):
        self.pool.close()


def _identity(minima, kin, dz, st):
    """``prof(m)``: the profile on a common z grid for translation-aligned identity tests, and
    the largest alignment shift."""
    Kmax = max([m.K for m in minima] + [s['K'] for s in kin])
    h = dz / SAMPLES_PER_CELL
    # the padding must exceed the largest alignment shift, or a shifted film slides out of
    # the compared overlap and two different profiles can look identical
    zpad = max(5.0 * st.sig_hi, (Kmax + 2) * dz)
    nz = int(np.ceil((Kmax * dz + 2 * zpad) / h)) + 1
    zid = -zpad + np.arange(nz) * h
    max_shift = SAMPLES_PER_CELL * (Kmax + 1)

    def prof(m):
        return GR.Grid(m.K, m.dz, st.rho_top, st.rho_bottom, sig_hi=st.sig_hi, E=st.E).profile(m.g, m.sigma, z=zid)

    return prof, max_shift


def _exact_families(minima, cand, n_max, q, r, e_fam, st, M, prof, max_shift, tick, frac0, frac1, cancel=None):
    """Exact (dynamical) zero-flip families, parents taken from ``cand`` in order.

    A candidate is SKIPPED when it is already known to belong to a family: tagged as a partner
    (``family >= 0``), or its profile matches any partner found so far (a member of a cluster
    whose matched partner was a different cluster member). Zero-flip families are closed, so a
    partner's own flips give back the same family. ``n_max`` caps the parents processed (None =
    every candidate not skipped). Returns (per-parent stats, warnings, skipped candidates)."""
    from . import exact as EX
    sig_b = (st.sig_lo, st.sig_hi)
    tol = st.dedup_tol
    al = lambda a, b: FA.within(a, b, max_shift, SAMPLES_PER_CELL, tol)
    all_prof = [prof(m) for m in minima]
    # profiles known to be in a family: (profile, family, pattern); tagged minima of an earlier
    # pass (a saved result) count too
    known = [(all_prof[i], m.family, m.pattern) for i, m in enumerate(minima) if m.family >= 0]
    stats_all, warns, skipped, pprof = [], [], [], []
    target = n_max if n_max else len(cand)
    for n_c, pi in enumerate(cand):
        n_done = len(stats_all)
        if n_max and n_done >= n_max:
            break
        pm = minima[pi]
        p = all_prof[pi]
        if pm.family >= 0:
            skipped.append(int(pi))
            continue
        hit = next((k for k in known if al(k[0], p)), None)
        if hit is not None:
            pm.family, pm.pattern = int(hit[1]), hit[2]
            skipped.append(int(pi))
            continue
        if any(al(pp, p) for pp in pprof):      # the same profile as an earlier parent
            skipped.append(int(pi))
            continue
        pprof.append(p)
        pm.family = int(pi)
        known.append((p, int(pi), pm.pattern))
        grid = M.objective(pm.K).grid
        pos = (n_done if n_max else n_c)

        def fprog(a, b, pos=pos, n_p=n_done):
            tick(frac0 + (frac1 - frac0) * (pos + a / max(b, 1)) / max(target, 1),
                 'exact family %d (parent %d of %s): pattern %d/%d'
                 % (n_p + 1, pos + 1, target if n_max else '%d candidates' % len(cand), a + 1, b))

        fam = EX.family(grid, pm.g, pm.sigma, pm.qoff, q, r, e_fam, st.rho_lo, st.rho_hi, sig_b,
                        max_units=st.family_max_units, progress=fprog, cancel=cancel,
                        invert_many=M.pool.invert_many)
        mem = fam['members']
        stats = dict(parent=int(pi), K=int(pm.K), units=len(fam['units']), lost=len(fam['lost']),
                     used=len(fam['live']), patterns=int(fam['n_patterns']),
                     inverted=int(sum(1 for m_ in mem if m_['ok'])),
                     near=int(sum(1 for m_ in mem if m_['near'])),
                     max_resid=float(max([m_['resid'] for m_ in mem] + [0.0])),
                     physical=0, added=0, matched=0,
                     zero_shift=float(max([abs(u['q_dyn'] - u['q_kin']) for u in fam['live']] + [0.0])))
        todo = [m_ for m_ in mem if any(m_['pattern']) and m_['near'] and m_['phys']]
        stats['physical'] = len(todo)
        mins = M.polish_many([(pm.K, np.r_[m_['cells'], m_['sigma'], pm.qoff], 'exact-flip', pm.basin, ())
                              for m_ in todo])
        for m_, mm in zip(todo, mins):     # matched in member order, as when polished one by one
            mm.family = int(pi)
            mm.pattern = ''.join(str(b_) for b_ in m_['pattern']) + ('' if m_['ok'] else '~')   # ~ = near
            pp_ = prof(mm)
            known.append((pp_, int(pi), mm.pattern))
            match = next((j for j, pq in enumerate(all_prof) if al(pq, pp_)), None)
            if match is not None:
                stats['matched'] += 1
                if minima[match].family < 0:
                    minima[match].family = int(pi)
                    minima[match].pattern = mm.pattern
                continue
            minima.append(mm)
            all_prof.append(pp_)
            stats['added'] += 1
        stats_all.append(stats)
        if fam['lost']:
            warns.append('exact family of parent %d (K=%d): %d zero(s) could not be tracked; their flips '
                         'were not enumerated' % (pi, pm.K, len(fam['lost'])))
        if stats['near'] < stats['patterns']:
            warns.append('exact family of parent %d (K=%d): %d of %d flip patterns are not representable on '
                         'this grid (inversion residual > %.1f/pt)'
                         % (pi, pm.K, stats['patterns'] - stats['near'], stats['patterns'], EX.INV_NEAR))
    return stats_all, warns, skipped


def _acceptance(minima, st, q, r, Cw, e_diag, prof, max_shift, audit, truncated=False):
    """Certified endpoints inside the DATA-AIC window of the best fit, in the preferred (score)
    order, clustered into distinct profiles. Returns (accepted, reps, nu, warnings); sets
    ``cluster`` on the accepted minima and the audit's completeness summary."""
    from .results import admissible, dips_too_far
    warns = []
    cert = [m for m in minima if m.certified]
    for m in minima:
        m.cluster = -1
    n_dip = sum(1 for m in cert if dips_too_far(m, st))
    if cert and n_dip == len(cert):
        warns.append('every certified endpoint dips more than %g decades between two neighbouring data points '
                     '(%d endpoints): nothing accepted -- lower K, add a penalty, or raise the dip limit'
                     % (st.dip_max, n_dip))
        return [], [], max(len(q) - 3, 1), warns
    if n_dip:
        warns.append('DIPS: %d certified endpoint(s) left out: their model drops more than %g decades between two '
                     'neighbouring data points (structure the points do not sample)' % (n_dip, st.dip_max))
    cert = [m for m in cert if not dips_too_far(m, st)]
    if not cert:
        nrail = sum(1 for m in minima if any(f.startswith('interior rail') for f in m.flags))
        warns.append('no endpoint certified as a converged minimum (%d endpoints, %d of them on the density '
                     'window inside the film%s): widen the rho window, model scan seams, or change the q range'
                     % (len(minima), nrail, '; the audit ran %d starts' % audit['n'] if audit.get('n') else ''))
        return [], [], max(len(q) - 3, 1), warns
    aic = ScanResult.aic
    bm = min(cert, key=aic)
    best = aic(bm)
    nu = max(len(q) - (bm.K + 3), 1)
    win = best + st.accept_T * max(1.0, bm.chi2 / nu)
    accepted = [i for i, m in enumerate(minima) if admissible(m, st) and aic(m) <= win]
    # in the preferred order (= data AIC with penalties off), so each identity cluster is
    # represented by its most preferred member
    accepted.sort(key=lambda i: (ScanResult.score(minima[i]), aic(minima[i])))
    profs = [prof(minima[i]) for i in accepted]
    rep_local, lab = FA.cluster_profiles(profs, st.dedup_tol, max_shift, SAMPLES_PER_CELL)
    for k, i in enumerate(accepted):
        minima[i].cluster = int(lab[k])
    reps = [accepted[j] for j in rep_local]
    # tolerance sweep (report which tolerance the count depends on)
    sweep = {}
    for t in (0.5 * st.dedup_tol, st.dedup_tol, 2.0 * st.dedup_tol, 4.0 * st.dedup_tol):
        rr, _ = FA.cluster_profiles(profs, t, max_shift, SAMPLES_PER_CELL)
        sweep['%.4g' % t] = len(rr)
    audit_only = [i for i in accepted if 'audit-only' in minima[i].flags]
    audit['audit_only'] = audit_only
    if audit_only:
        warns.append('COMPLETENESS: %d accepted minima were found only by the audit, not by '
                     'the enumeration%s' % (len(audit_only),
                                            ' -- most likely members the polish cap left unpolished: '
                                            'raise "max members polished"' if truncated else ''))
    audit['summary'] = dict(starts=audit.get('n', 0), audit_only_accepted=len(audit_only), dedup_sweep=sweep)
    per_K = {}
    for k, i in enumerate(accepted):
        per_K.setdefault(int(minima[i].K), set()).add(int(lab[k]))
    audit['summary']['distinct_per_K'] = {k: len(v) for k, v in sorted(per_K.items())}
    if 'interior rail' in ' '.join(bm.flags):
        warns.append('the best minimum has cells on the density window inside the film (%s): the cells are '
                     'not a structure -- read the profile, and treat a fit that needs a railed cell as a '
                     'sign of systematic error or too fine a grid' % ', '.join(bm.flags))
    if Cw is not None:
        # chi2 of the same models on the error column alone (P3): with a stitch covariance a
        # GLS chi2/N near 1 can hide a large misfit, so both are reported
        for i in accepted:
            m = minima[i]
            curve = GR.Grid(m.K, m.dz, st.rho_top, st.rho_bottom, sig_hi=st.sig_hi, E=st.E).parratt_rrf(
                q, m.g, m.sigma, m.qoff)
            ys = GR.profiled_yscale(curve, r, e_diag)
            m.chi2_diag = float(np.sum(((ys * curve - r) / e_diag) ** 2))
        if np.isfinite(bm.chi2_diag) and bm.chi2_diag > 2.0 * bm.chi2 and bm.chi2_diag / len(q) > 2.0:
            warns.append('on the error column alone the best fits at chi2/N %.2f (%.2f with the covariance): '
                         'the covariance absorbs much of the misfit -- check the reflectivity plot'
                         % (bm.chi2_diag / len(q), bm.chi2 / len(q)))
    return accepted, reps, nu, warns


def _family_candidates(minima, kept_K, auto, pre_reps=None):
    """Parent candidates in the preferred order: the distinct accepted EDPs (auto) or every
    certified minimum at the kept K."""
    if auto:
        return sorted(pre_reps, key=lambda i: (ScanResult.score(minima[i]), ScanResult.aic(minima[i])))
    return sorted((i for i, m in enumerate(minima) if m.certified and m.K in kept_K),
                  key=lambda i: ScanResult.score(minima[i]))


def _flags(m, st, grid_contrast):
    f = []
    cells = st.rho_top + np.cumsum(m.g)[:-1]
    span_s = st.sig_hi - st.sig_lo
    if min(m.sigma - st.sig_lo, st.sig_hi - m.sigma) < 1e-3 * span_s:
        f.append('sigma-railed')
    if st.qoff_max > 0 and abs(abs(m.qoff) - st.qoff_max) < 1e-3 * st.qoff_max:
        f.append('qoff-railed')
    if np.any(cells <= st.rho_lo + 1e-4) or np.any(cells >= st.rho_hi - 1e-4):
        f.append('rho-railed')
    if not (0.9 <= m.yscale <= 1.2):
        f.append('yscale %.3f' % m.yscale)
    if (st.ys_lo is not None and m.yscale <= st.ys_lo + 1e-9) or (st.ys_hi is not None and m.yscale >= st.ys_hi - 1e-9):
        f.append('scale on bound')
    inner = _interior_rails(cells, st)
    if inner:
        f.append('interior rail x%d' % inner)
    if m.sigma > m.dz and len(cells) > 2:
        # cells finer than the roughness: an alternation between neighbours is (nearly) erased
        # by the smoothing, so the cell values are not individually determined -- read the
        # profile, not the cells (P2 of the 2026-12-11 real-data campaign)
        f.append('cells unresolved (sigma > dz)')
    if FA.near_vacuum_top(cells, st.rho_top, contrast=grid_contrast):
        # not a defect on a grid (the film is shorter than K*dz); recorded because the
        # box-model pipeline treats the analogous "empty top box" as one
        f.append('empty leading cell')
    return f


def _interior_rails(cells, st, tol=1e-4):
    """Cells on the density window INSIDE the film: on rho_hi anywhere, or on rho_lo below
    the first cell that is not itself at rho_lo (a vacuum-like top run is a short film)."""
    cells = np.asarray(cells, float)
    lo = cells <= st.rho_lo + tol
    hi = cells >= st.rho_hi - tol
    top = 0
    while top < len(cells) and lo[top]:
        top += 1
    return int(np.sum(hi) + np.sum(lo[top:]))


def run_scan(q, r, e, settings=None, dataset='', progress=None, cancel=None, verbose=False, C=None,
             snapshot=None, cov_model=None):
    """Run the grid route on ``(q, R/R_F, err)`` (see ``_run_scan``); the polish pool, if any, is
    always shut down on return, error or Cancel.

    ``cov_model(f)``: the covariance (N x N, aligned with the inputs, R/R_F units) with its
    multiplicative terms loaded by the curve ``f`` on the input points -- an LSS_Reader2 sidecar's
    stitch term, say. With ``settings.cov_mode == 'model'`` and either ``cov_model`` or modelled
    scan seams, the covariance is loaded by the MODEL, not the data (:func:`_run_model_mode`):
    loading a multiplicative term by the measured values is Peelle's Pertinent Puzzle, and puts the
    GLS fit below the data (re-reduced film17, 2026-12-22: 105 of 110 points above the best fit,
    chi2/N 369 with the plateau in the window). ``C`` alone is a fixed, data-loaded covariance."""
    st = settings or Settings()
    machines = []
    try:
        if str(getattr(st, 'cov_mode', 'data')) == 'model' and (cov_model is not None or (C is None and st.seams)):
            return _run_model_mode(q, r, e, st, dataset, progress, cancel, verbose, cov_model, snapshot, machines)
        res = _run_scan(q, r, e, st, dataset, progress, cancel, verbose, C, snapshot, machines)
        return res
    finally:
        for M_ in machines:
            M_.close()


COV_DCHI2 = 1.0               # model mode: converged when the best fit's chi2 moves by less than this with C
                              # rebuilt at it (a change that cannot reorder the AIC acceptance window)


def _run_model_mode(q, r, e, st, dataset, progress, cancel, verbose, cov_model, snapshot, machines):
    """Model-loaded covariance (Settings.cov_mode 'model'), the scan-level analogue of the main
    fit's ``covariance_core.outer_iterate``:

    1. pilot: a reduced scan (no audit, no exact families) with independent errors ``e``, whose
       best fit is a model curve the covariance has not biased;
    2. a full scan with C loaded by that curve (the scan-seam step, when estimated, is estimated
       with the same loading);
    3. C rebuilt at the new best fit; when the best fit's chi2 moves by >= COV_DCHI2, another full
       scan with it, up to ``st.cov_rounds`` full scans.

    The result carries the C of its last scan (frozen at one curve, so every endpoint is ranked
    with the same covariance; the box screen and refines use it too) and ``cov_info``."""
    from . import seams as SM
    q_in, r_in, e_in = np.asarray(q, float), np.asarray(r, float), np.asarray(e, float)
    seams = None if cov_model is not None else list(st.seams or [])
    idx = _window_index(q_in, r_in, e_in, st)[0]
    t0 = time.time()
    span = dict(lo=0.0, hi=0.15, prefix='covariance pilot (independent errors): ', last=0.0)

    def prog(frac, msg):
        f = span['lo'] + (span['hi'] - span['lo']) * float(frac)
        span['last'] = f = max(f, span['last'])
        if progress is not None:
            progress(f, span['prefix'] + msg)
        elif verbose:
            print('[%5.1f%%] %s' % (100 * f, span['prefix'] + msg), flush=True)

    def close_pools():
        for M_ in machines:
            M_.close()
        del machines[:]

    def step_for(f):
        if seams and st.seam_step_auto:
            s_, info = SM.estimate_step(q_in[idx], r_in[idx], e_in[idx], seams, f[idx], load=f[idx])
            return float(s_), info
        return float(st.seam_step), None

    def build(f, step):
        if cov_model is not None:
            return np.asarray(cov_model(f), float)
        return SM.stitch_covariance(q_in, f, e_in, seams, step)

    pilot = _run_scan(q_in, r_in, e_in, replace(st, seams=None, audit_n=0, exact_family=False), dataset,
                      prog, cancel, False, None, None, machines)
    close_pools()
    pb = pilot.best_fit or pilot.best_minimum
    if pb is None:
        # nothing to load the covariance by: the data-loaded scan, with the reason
        span.update(lo=span['last'], hi=1.0, prefix='')
        C0 = None if cov_model is None else np.asarray(cov_model(r_in), float)
        res = _run_scan(q_in, r_in, e_in, replace(st, cov_mode='data'), dataset, prog, cancel, False, C0,
                        snapshot, machines)
        res.warnings.append('model-loaded covariance not possible (the independent-errors pilot found no '
                            'certified fit): the covariance was loaded by the data (Peelle bias possible)')
        return res
    f = model_of(pilot, pb, q=q_in)
    rounds, converged, dchi2, res, step, sinfo = 0, False, float('nan'), None, None, None
    for rounds in range(1, max(1, int(st.cov_rounds)) + 1):
        step, sinfo = step_for(f)
        Ck = build(f, step)
        span.update(lo=span['last'], hi=1.0 if rounds == 1 else span['last'] + 0.5 * (1.0 - span['last']),
                    prefix='' if rounds == 1 else 'model round %d: ' % rounds)
        res = _run_scan(q_in, r_in, e_in, replace(st, seam_step=step) if seams else st, dataset, prog, cancel,
                        False, Ck, snapshot, machines, cov_label='model-loaded')
        close_pools()
        m = res.best_fit or res.best_minimum
        if m is None:
            break
        f_new = model_of(res, m, q=q_in)
        C_new = build(f_new, step_for(f_new)[0])[np.ix_(idx, idx)]
        rr = res.r - model_of(res, m)
        dchi2 = float(rr @ np.linalg.solve(C_new, rr)) - float(m.chi2)
        f = f_new
        if abs(dchi2) < COV_DCHI2:
            converged = True
            break
    res.cov_info = dict(mode='model', rounds=int(rounds), converged=bool(converged), dchi2=float(dchi2),
                        pilot_K=int(pb.K), pilot_s=float(pilot.timings.get('total', 0.0)),
                        source='sidecar' if cov_model is not None else 'scan seams')
    res.timings['covariance_pilot'] = float(pilot.timings.get('total', 0.0))
    res.timings['total_model_mode'] = time.time() - t0
    note = ('covariance loaded by the MODEL, not the data (Peelle: data loading puts a GLS fit below the data): '
            'pilot with independent errors (best K %d), then %d full scan(s); rebuilt at the best fit its chi2 '
            'moved by %.2f%s' % (pb.K, rounds, dchi2, '' if converged else
                                 ' -- NOT converged (>= %g after %d scans): read the chi2 with care' % (COV_DCHI2, rounds)))
    res.warnings = [w for w in res.warnings if not w.startswith('fitted with the full covariance')] + [note]
    if seams:
        res.audit['seam_step'] = dict(prior=float(st.seam_step), estimated=float(step),
                                      at_bound=bool((sinfo or {}).get('at_bound')), load='model')
        res.warnings.append('scan seams modelled as a stitch covariance: %d seam(s) at q = %s, step %.2f %% per join '
                            '(%s, loaded by the model; no sidecar)'
                            % (len(seams), ', '.join('%.4f' % s_ for s_ in seams), 100 * step,
                               'estimated from the data' if sinfo is not None else 'fixed'))
    return res


def _run_scan(q, r, e, settings, dataset, progress, cancel, verbose, C, snapshot, machines,
              cov_label='data mode'):
    """Run the grid route on ``(q, R/R_F, err)``. Returns a :class:`ScanResult`.

    ``C`` (N x N, aligned with the input arrays, R/R_F units): the full covariance, e.g. an
    LSS_Reader2 sidecar assembled with ``data.covariance_for``. When given, every residual is
    whitened by its Cholesky factor (GLS) and ``e`` is only used to pick the window.

    ``progress(frac, msg)``: frac never decreases. ``cancel()``: polled on every objective
    evaluation and every kinematic a-fit, so a True return stops the scan (``Cancelled``)
    within about one Parratt evaluation. ``snapshot(dict)``: live results while the scan runs,
    for plotting -- ``kind`` 'data' (windowed q, R/R_F, err, seams), 'patterson' (z, G, span)
    and 'minimum' (one polished endpoint: K, chi2n, aic, label, certified, stage, z, rho, qq,
    model), the latter throttled to a new best AIC or one every 0.5 s."""
    st = settings or Settings()
    t_start = time.time()
    timings = {}
    warnings = []

    last = [0.0]

    def chk(*_):
        if cancel is not None and cancel():
            raise Cancelled()

    def tick(frac, msg):
        chk()
        frac = max(float(frac), last[0])     # never moves backwards
        last[0] = frac
        if progress is not None:
            progress(frac, msg)
        if verbose:
            print('[%5.1f%%] %s' % (100 * frac, msg), flush=True)

    if st.rho_hi is None:
        st = replace(st, rho_hi=auto_rho_hi(st.rho_top, st.rho_bottom))
    idx, qmin, qmax = _window_index(q, r, e, st)
    q_in, r_in, e_in = np.asarray(q, float), np.asarray(r, float), np.asarray(e, float)
    q, r = q_in[idx], r_in[idx]
    e_diag = e_in[idx]
    if len(q) < 10:
        raise ValueError('fewer than 10 points left in the q window (%.4g..%.4g)' % (qmin, qmax))
    seam_note = None
    seam_info = None
    modelled_seams = C is None and bool(st.seams)
    if modelled_seams:
        from . import seams as SM
        C = SM.stitch_covariance(q_in, r_in, e_in, st.seams, st.seam_step)
    if C is not None:
        Cw = np.asarray(C, float)[np.ix_(idx, idx)]
        e = GR.Noise(C=Cw)
    else:
        Cw = None
        e = GR.Noise(e=e_diag)
    tick(0.0, 'Patterson')
    pat = GR.patterson_span(q, r, e)
    span = pat['span']
    if snapshot is not None:
        snapshot(dict(kind='data', q=q.copy(), r=r.copy(), e=e_diag.copy(), seams=list(st.seams or [])))
        snapshot(dict(kind='patterson', z=np.asarray(pat['z']), G=np.asarray(pat['G']), span=float(span)))
    if pat['faint_outer']:
        warnings.append('the outermost Patterson peak is faint; the span (%.1f A) is uncertain' % span)
    dz = np.pi / (st.oversample * qmax)
    # v2 (2026-12-15): the Patterson span is a FLOOR, not a cap. Its 5 %-peak rule measures the
    # distance between the strongest steps (24-44 A on protein films) rather than the film (55-66 A).
    # Model order comes from Parratt AIC with the scale bounded, stopping after K_stall grid sizes
    # without improving the best AIC by K_daic. Measured on 7 protein scans: picks 12-18, within
    # -3..+1 cells of the grid that holds the recorded XLayersPDB EDP, where the v1 cap was 9-14.
    K_floor = max(2, int(np.ceil(span / dz)))
    fixed_range = st.K_min is not None and st.K_max is not None
    K_lo, K_hard = k_range(K_floor, st)
    qoff_b = (-st.qoff_max, st.qoff_max)
    sig_b = (st.sig_lo, st.sig_hi)
    ys_b = (st.ys_lo, st.ys_hi)
    kaic = lambda s: s['obj'] + 2.0 * (s['K'] + 3)           # same AIC ranking as acceptance

    def kin_at(K, noise, starts, report=None):
        """``report(sub, msg)``: progress inside this K, sub in [0, 1)."""
        grid = GR.Grid(K, dz, st.rho_top, st.rho_bottom, sig_hi=st.sig_hi, E=st.E)
        ck = [0.0]

        def hook(done, total, phase):
            chk()
            now = time.time()
            if report is None or now - ck[0] < 0.25:
                return
            ck[0] = now
            if phase == 'grid':
                report(0.7 * done / max(total, 1), 'K=%d: kinematic scan %d/%d' % (K, done + 1, total))
            else:
                report(0.7 + 0.3 * done / max(total, 1), 'K=%d: kinematic basin %d/%d' % (K, done + 1, total))

        sols = GR.afit_basins(q, r, noise, grid, sig_b, qoff_b, starts=starts, checkpoint=hook)
        for s_ in sols:
            s_['grid'] = grid
        return sols

    # -- scan-seam step (maximum likelihood on a short kinematic run) ----------------------------
    t0 = time.time()
    if modelled_seams and st.seam_step_auto:
        # The seam step is estimated from the data, not taken from the fixed prior: the 2 % prior
        # inflated the effective errors 2.3-6.4x on the real-data campaign, so seam-mode chi2 hid
        # misfits (P3).
        prior = float(st.seam_step)
        used = prior
        info = {}
        for _ in range(2):
            kin0, prev0 = [], []
            Ks0 = list(range(K_lo, min(K_lo + 3, K_hard) + 1))
            for n0, K in enumerate(Ks0):
                sols = kin_at(K, e, prev0, report=lambda sub, msg, n0=n0, n=len(Ks0):
                              tick(0.03 * (n0 + sub) / n, 'seam step: ' + msg))
                kin0.extend(sols)
                prev0 = [(s_['sigma'], s_['qoff']) for s_ in sols] or prev0
            if not kin0:
                break
            kb0 = min(kin0, key=kaic)
            model = GR.kin_design(q, kb0['grid'], kb0['sigma'], kb0['qoff']) @ kb0['c']
            s_hat, info = SM.estimate_step(q_in[idx], r, e_diag, st.seams, model)
            converged = abs(np.log(s_hat / used)) < np.log(1.25)
            used = s_hat
            Cw = SM.stitch_covariance(q_in, r_in, e_in, st.seams, used)[np.ix_(idx, idx)]
            e = GR.Noise(C=Cw)
            if converged:
                break
        seam_info = dict(prior=prior, estimated=float(used), at_bound=bool(info.get('at_bound')))
        st = replace(st, seam_step=float(used))
    if modelled_seams:
        seam_note = ('scan seams modelled as a stitch covariance: %d seam(s) at q = %s, step %.2f %% per join (%s; '
                     'no sidecar)' % (len(st.seams), ', '.join('%.4f' % s_ for s_ in st.seams), 100 * st.seam_step,
                                      'estimated from the data' if seam_info else 'fixed'))
        if seam_info and seam_info['at_bound']:
            seam_note += ' -- the estimate sits on its bound (%.1f-%.0f %%)' % tuple(100 * b_ for b_ in SM.STEP_BOUNDS)
    if Cw is not None and e.jitter:
        warnings.append('the covariance was not numerically positive definite: diagonal jitter %.3g added'
                        % e.jitter)
    timings['seams'] = time.time() - t0

    # -- shared machinery -------------------------------------------------------------------------
    minima = []
    # the curvature lambda in force: with "auto" the model order runs without it and the strength
    # is chosen from the data after K* is known (below)
    lam = dict(c=0.0 if st.curvature_auto else float(st.curvature))
    mode = str(getattr(st, 'curvature_mode', 'fit') or 'fit')
    M = _Machinery(q, r, e, st, dz, lam, mode, chk, on_min=lambda mm: snap_min(mm))
    machines.append(M)

    live = dict(best=np.inf, t=0.0)

    def snap_min(mm, force=False):
        """Live preview of one endpoint (see ``snapshot`` in the docstring)."""
        if snapshot is None:
            return
        a = float(ScanResult.score(mm))
        now = time.time()
        if not (force or a < live['best'] or now - live['t'] >= 0.5):
            return
        live['best'] = min(live['best'], a)
        live['t'] = now
        gr = GR.Grid(mm.K, dz, st.rho_top, st.rho_bottom, sig_hi=st.sig_hi, E=st.E)
        z = np.arange(-4.0 * st.sig_hi, mm.K * dz + 4.0 * st.sig_hi, dz / 4.0)
        qq = np.linspace(q.min(), q.max(), 300)
        snapshot(dict(kind='minimum', K=int(mm.K), chi2n=float(mm.chi2) / len(q), aic=a, label=mm.label,
                      certified=bool(mm.certified), stage=mm.origin, sigma=float(mm.sigma),
                      z=z, rho=gr.profile(mm.g, mm.sigma, z=z),
                      qq=qq, model=mm.yscale * gr.parratt_rrf(qq, mm.g, mm.sigma, mm.qoff)))

    capped_K = {}                    # K -> largest m of a family too large to expand
    no_member_K = {}                 # K -> kinematic solutions whose factor built no member (ramp start)

    def members_of(s):
        """Polish starts from a kinematic solution: its physical members, or every member
        clipped into the window when none is physical (dense films: f7, p1o2, Tim4_F2 have no
        physical member at small K, and v1 then seeded nothing -- the empty Tim4_F2 result)."""
        if 'members' in s:
            return s['members']
        mem, m, info = FA.factor(s['a'], s['grid'].contrast, max_units=st.m_cap)
        s['m'] = m
        s['family_size'] = len(mem)
        s['family_complete'] = bool(info.get('family_complete', True))
        s['factor_warnings'] = list(info.get('warnings', []))
        if m > st.m_cap:
            # only the unflipped and the fully flipped member were built (factor's cap); they
            # are still starts, so a large K is fitted instead of having nothing to polish
            capped_K[s['K']] = max(capped_K.get(s['K'], 0), m)
        if not mem:
            # 2026-12-22 (film17, seams off, K 38, m 18-19): over the cap the factor builds only the
            # two extreme members, and both can fail its degree check (roots lost in grouping), which
            # left the K with no start and the scan raising 'no Parratt endpoint'. The solution still
            # seeds a polish, from the linear ramp between the bulks at its (sigma, qoff).
            K_ = s['grid'].K
            mem = [np.full(K_ + 1, float(s['grid'].contrast) / (K_ + 1))]
            no_member_K[K_] = no_member_K.get(K_, 0) + 1
        phys = FA.physical_members(mem, st.rho_top, st.rho_lo, st.rho_hi)
        s['n_physical'] = len(phys)
        s['members'] = [(g_, False) for g_ in phys] if phys else [(g_, True) for g_ in mem]
        return s['members']

    # -- model order (Parratt, bounded scale) ------------------------------------------------------
    t0 = time.time()
    kin = []
    order, order_cert, order_adm, best_at = {}, {}, {}, {}
    polished = set()                 # (kin index, member index) already polished as a model-order seed
    prev_sq = []
    best_aic, K_star, stall = np.inf, None, 0
    K = K_lo

    def mo_tick(K, sub, msg):
        # The loop ends K_stall grid sizes after the best AIC so far (or at K_hard), so that
        # is the expected end; the bar measures against it and moves inside each K as well.
        k_end = K_hard if fixed_range else min(K_hard, (K_star if K_star is not None else K) + st.K_stall)
        f = (K - K_lo + min(max(sub, 0.0), 0.999)) / max(k_end - K_lo + 1, 1)
        tick(0.03 + 0.42 * min(f, 1.0), 'model order [K %d..%d]: %s' % (K_lo, k_end, msg))

    while K <= K_hard:
        mo_tick(K, 0.0, 'K=%d' % K)
        sols = kin_at(K, e, prev_sq, report=lambda sub, msg, K=K: mo_tick(K, 0.25 * sub, msg))
        for s_ in sols:
            s_['index'] = len(kin)
            kin.append(s_)
        prev_sq = [(s_['sigma'], s_['qoff']) for s_ in sols] or prev_sq
        obj = M.objective(K)
        starts = []
        pb = best_at.get(K - 1)
        if pb is not None:
            # nested: the K-1 best padded by an empty top cell or a bulk bottom cell (the same profile)
            c = pb.rho_cells(st.rho_top)
            starts.append((np.r_[st.rho_top, c, pb.sigma, pb.qoff], 'order:nested', -1, ()))
            starts.append((np.r_[c, st.rho_bottom, pb.sigma, pb.qoff], 'order:nested', -1, ()))
        for nb, s_ in enumerate(sorted(sols, key=lambda t: t['obj'])[:st.n_kin_basins]):
            mo_tick(K, 0.25 + 0.05 * nb, 'K=%d: homometric family of basin %d' % (K, nb + 1))
            sc = []
            for j, (g_, clipped) in enumerate(members_of(s_)):
                u0 = np.clip(np.r_[obj.grid.cells_from_g(g_), s_['sigma'], s_['qoff']], obj.lo + 1e-9, obj.hi - 1e-9)
                sc.append((obj.chi2(u0), j, u0, clipped))
            sc.sort(key=lambda t: t[0])
            for _, j, u0, clipped in sc[:st.n_kin_starts]:
                polished.add((s_['index'], j))
                starts.append((u0, 'order:kinematic', s_['index'], ('clipped start',) if clipped else ()))
        mo_tick(K, 0.4, 'K=%d, polish + certify %d starts' % (K, len(starts)))
        here = M.polish_many([(K, u0, origin, basin, fl) for u0, origin, basin, fl in starts],
                             progress=lambda k, n, K=K: mo_tick(K, 0.4 + 0.6 * k / max(n, 1),
                                                                'K=%d, polish + certify %d/%d done' % (K, k, n)))
        minima.extend(here)
        # admissible = certified and not dipping between the data points (dip_max): a K whose fits
        # all dip is not an improvement, however low its AIC (2026-12-21: film17 grew to K 55 on such fits)
        adm = [m_ for m_ in here if admissible(m_, st)]
        pool = adm or [m_ for m_ in here if m_.certified] or here
        if pool:
            bm_ = min(pool, key=ScanResult.aic)
            best_at[K] = bm_
            order[K] = float(ScanResult.aic(bm_))
            order_cert[K] = any(m_.certified for m_ in here)
            order_adm[K] = bool(adm)
            if not fixed_range:
                if adm and (K_star is None or order[K] < best_aic - st.K_daic):
                    best_aic, K_star, stall = order[K], K, 0
                else:
                    stall += 1
                    if stall >= st.K_stall:
                        break
        K += 1
    reached_cap = (not fixed_range) and K > K_hard and stall < st.K_stall
    if not order:
        raise ValueError('no Parratt endpoint at any K (%d..%d)' % (K_lo, K_hard))
    if fixed_range or K_star is None:
        pref = {k: v for k, v in order.items() if order_adm.get(k)} or order
        K_star = min(pref, key=pref.get)
    if fixed_range:
        kept_K = sorted(order)
    else:
        kept_K = sorted({K_star} | {k for k in (K_star - 1, K_star + 1)
                                    if k in order and order[k] <= order[K_star] + st.K_keep_daic})
    if reached_cap:
        warnings.append('MODEL ORDER: K reached its hard cap (%d) while Parratt AIC was still improving; '
                        'raise K max' % K_hard)
    bstar = best_at[K_star]
    if (st.ys_lo is not None and bstar.yscale <= st.ys_lo + 1e-9) or \
            (st.ys_hi is not None and bstar.yscale >= st.ys_hi - 1e-9):
        warnings.append('the best fit at K*=%d has its scale on the bound (%.3f): a normalisation or systematics '
                        'problem, not structure -- check R/R_F, or widen the scale bounds' % (K_star, bstar.yscale))
    timings['model_order'] = time.time() - t0

    # -- curvature strength from the data ("auto") ----------------------------------------------
    # The largest lambda whose regularised fit of the K* best stays within one standard deviation
    # of chi2 (sqrt(2 nu), scaled by chi2/nu when the fit is worse than the errors) of the
    # unregularised one: smoother than that and the data notice. K was chosen without it.
    curv_info = None
    if st.curvature_auto:
        t0 = time.time()
        obj0 = M.objective(K_star, 0.0)
        u0 = np.r_[bstar.rho_cells(st.rho_top), bstar.sigma, bstar.qoff]
        chi0 = obj0.chi2_data(u0)
        nu0 = max(len(q) - (K_star + 3), 1)
        tol = np.sqrt(2.0 * nu0) * max(1.0, chi0 / nu0)
        chosen, uprev, log = 0.0, u0, []
        grid_l = (0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)
        for n_l, L in enumerate(grid_l):
            tick(0.45, 'curvature strength: lambda %g (%d/%d)' % (L, n_l + 1, len(grid_l)))
            objL = M.objective(K_star, L)
            uL = CE.polish(objL, uprev).x
            d = objL.chi2_data(uL) - chi0
            log.append(dict(lam=L, dchi2=float(d), roughness=float(objL.roughness(uL))))
            if d > tol:
                break
            chosen, uprev = L, uL
        lam['c'] = chosen
        st = replace(st, curvature=float(chosen))
        curv_info = dict(auto=True, lam=float(chosen), tol=float(tol), K=int(K_star), mode=mode,
                         roughness0=float(obj0.roughness(u0)), scan=log, repolished=0)
        if mode == 'fit' and chosen > 0:
            # The model-order endpoints were polished before lambda was known. In "fit" mode every
            # endpoint must minimise the same objective, or the table compares unlike fits and an
            # unpenalised endpoint (data chi2 lower by up to tol) sets the acceptance window: polish
            # each again from where it stopped, under the final lambda. K stays as chosen (data only).
            mo = [i for i, m_ in enumerate(minima) if m_.origin.startswith('order:')]
            again = M.polish_many([(minima[i].K, np.r_[minima[i].rho_cells(st.rho_top), minima[i].sigma, minima[i].qoff],
                                    minima[i].origin, minima[i].basin,
                                    [f for f in minima[i].flags if f == 'clipped start']) for i in mo],
                                  progress=lambda k, n: tick(0.45 + 0.02 * k / max(n, 1),
                                                             'curvature lambda %g: model-order endpoints polished again '
                                                             '%d/%d' % (chosen, k, n)))
            for i, mm in zip(mo, again):
                minima[i] = mm
            curv_info['repolished'] = len(mo)
        timings['curvature'] = time.time() - t0

    # -- enumeration at the kept K (kinematic families, v1 machinery) -------------------------------
    t0 = time.time()
    kin_kept = [s_ for s_ in kin if s_['K'] in kept_K]
    keep = []
    if kin_kept:
        kb = min(kin_kept, key=kaic)
        nu_kin = max(len(q) - (kb['K'] + 3), 1)
        kin_win = kaic(kb) + st.kin_T * max(1.0, kb['chi2'] / nu_kin)
        keep = sorted((s_['index'] for s_ in kin_kept if kaic(s_) <= kin_win), key=lambda i: kaic(kin[i]))
    for s_ in kin:
        s_['kept'] = s_['index'] in keep

    def todo_for(indices):
        per = [[(i, j, g_, c_) for j, (g_, c_) in enumerate(members_of(kin[i])) if (i, j) not in polished]
               for i in indices]
        out = []
        # shared round-robin budget, physical members before clipped starts (v1: one basin's 1024
        # clipped starts used the whole budget on the Si/DOPC bilayer)
        for want_clipped in (False, True):
            lists = [[t for t in p_ if t[3] == want_clipped] for p_ in per]
            for k in range(max([len(l_) for l_ in lists] + [0])):
                out.extend(l_[k] for l_ in lists if k < len(l_))
        return out

    todo = todo_for(keep)
    truncated = len(todo) > st.max_polish
    if truncated:
        n_phys = sum(1 for t in todo if not t[3])
        warnings.append('%d polish starts (%d physical members); only %d were polished, shared across the %d '
                        'kinematic basins with physical members first -- raise "max members polished" for more'
                        % (len(todo), n_phys, st.max_polish, len(keep)))
        todo = todo[:st.max_polish]

    def polish_all(items, frac0, frac1):
        batch = []
        for i, j, g_, clipped in items:
            s_ = kin[i]
            polished.add((i, j))
            batch.append((s_['K'], np.r_[s_['grid'].cells_from_g(g_), s_['sigma'], s_['qoff']], 'enumeration', i,
                          ('clipped start',) if clipped else ()))
        tick(frac0, 'polish + certify %d starts' % len(batch))
        minima.extend(M.polish_many(batch, progress=lambda k, n: tick(frac0 + (frac1 - frac0) * k / max(n, 1),
                                                                      'polish + certify %d/%d done' % (k, n))))

    polish_all(todo, 0.45, 0.6)
    widened = []
    if not any(m_.certified for m_ in minima if m_.K in kept_K):
        # P1 of the real-data campaign: nothing certified. Try further kinematic basins at the kept K.
        rest = [s_['index'] for s_ in sorted(kin_kept, key=kaic) if s_['index'] not in keep]
        for i in rest[:WIDEN_MAX]:
            extra = todo_for([i])[:max(st.max_polish // WIDEN_MAX, 8)]
            if not extra:
                continue
            kin[i]['widened'] = True
            widened.append(i)
            polish_all(extra, 0.6, 0.62)
            if any(m_.certified for m_ in minima if m_.K in kept_K):
                break
        if widened:
            warnings.append('nothing certified at the kept K; %d further basin(s) were tried (K = %s)%s'
                            % (len(widened), ', '.join(str(kin[i]['K']) for i in widened),
                               '' if any(m_.certified for m_ in minima if m_.K in kept_K)
                               else ', still without a certified minimum'))
    timings['polish'] = time.time() - t0
    if capped_K:
        warnings.append('homometric families too large to enumerate (2^m > 2^%d) at K = %s (m up to %d): each '
                        'was seeded from 2 members (no flip, all flipped), so the enumeration at those K is '
                        'not exhaustive -- the audit and the exact families still apply'
                        % (st.m_cap, ', '.join(str(k) for k in sorted(capped_K)), max(capped_K.values())))
    if no_member_K:
        warnings.append('no homometric family member could be built for %d kinematic solution(s) at K = %s (the '
                        'factorisation lost roots): each was polished from a linear ramp between the bulks instead, '
                        'so its kinematic shape was not used' % (sum(no_member_K.values()),
                                                                 ', '.join(str(k) for k in sorted(no_member_K))))

    # -- identity machinery --------------------------------------------------------------
    prof, max_shift = _identity(minima, kin, dz, st)

    # -- audit ---------------------------------------------------------------------------------
    audit = dict(n=0, seed=st.audit_seed, per_K={}, audit_only=[], summary=None, k_probe=None,
                 seam_step=seam_info, curvature=curv_info,
                 penalties=dict(bandlimit=float(st.bandlimit), curvature=float(lam['c']), curvature_mode=mode),
                 widened=[int(kin[i]['K']) for i in widened],
                 model_order=dict(aic={int(k): v for k, v in order.items()},
                                  certified={int(k): bool(v) for k, v in order_cert.items()},
                                  admissible={int(k): bool(v) for k, v in order_adm.items()},
                                  K_floor=int(K_floor), K_hard=int(K_hard), K_star=int(K_star),
                                  kept=[int(k) for k in kept_K], reached_cap=bool(reached_cap),
                                  fixed_range=bool(fixed_range), ys_bounds=[st.ys_lo, st.ys_hi]),
                 families=[])
    if st.audit_n > 0:
        from scipy.stats import qmc
        t0 = time.time()
        Ks = list(kept_K)
        if not any(m.certified for m in minima if m.K in kept_K):
            audit['uncertified_run'] = True
        enum_prof = [prof(m) for m in minima]
        tot = len(Ks) * st.audit_n
        # every K's Sobol starts in one batch (the pool's), matched below K by K in start order
        tasks = []
        for Ka in Ks:
            grid = GR.Grid(Ka, dz, st.rho_top, st.rho_bottom, sig_hi=st.sig_hi, E=st.E)
            lo, hi = CE.bounds_for(grid, st)
            sob = qmc.Sobol(d=Ka + 2, scramble=True, seed=st.audit_seed + Ka)
            tasks.extend((Ka, lo + uu * (hi - lo)) for uu in sob.random(st.audit_n))
        tick(0.62, 'audit: %d starts' % tot)
        raws_all = M.raw_many(tasks, progress=lambda k, n: tick(0.62 + 0.18 * k / max(n, 1), 'audit %d/%d' % (k, n)))
        for n_a, Ka in enumerate(Ks):
            grid = GR.Grid(Ka, dz, st.rho_top, st.rho_bottom, sig_hi=st.sig_hi, E=st.E)
            obj = M.objective(Ka)
            hits = 0
            raws = raws_all[n_a * st.audit_n:(n_a + 1) * st.audit_n]
            for u, chi2, cert, note in raws:
                g1, s1, q1 = obj.unpack(u)
                mm = Minimum(K=Ka, dz=dz, g=g1, sigma=s1, qoff=q1, yscale=obj.yscale(u), chi2=obj.chi2_data(u), penalty=chi2 - obj.chi2_data(u),
                             label=cert['label'], eigmin=cert['eigmin'], cond=cert['cond'],
                             decrement=cert['decrement'], agree=cert['agree'], converged=cert['converged'],
                             origin='audit', note=note, H=cert['H'], dip=dip_of(obj.grid, g1, s1, q1, q))
                snap_min(mm)
                p = prof(mm)
                match = None
                for j, pe in enumerate(enum_prof):
                    if minima[j].origin != 'audit' and \
                            FA.within(pe, p, max_shift, SAMPLES_PER_CELL, st.dedup_tol):
                        match = j
                        break
                if match is not None:
                    hits += 1
                    if not minima[match].origin.endswith('+audit'):
                        minima[match].origin += '+audit'
                    continue
                # an audit endpoint the enumeration did not produce: keep it, once
                dup = False
                for j in range(len(minima)):
                    if minima[j].origin == 'audit' and \
                            FA.within(enum_prof[j], p, max_shift, SAMPLES_PER_CELL, st.dedup_tol):
                        dup = True
                        break
                if not dup:
                    mm.flags = _flags(mm, st, grid.contrast) + ['audit-only']
                    minima.append(mm)
                    enum_prof.append(p)
            audit['per_K'][int(Ka)] = dict(starts=st.audit_n, matched=hits)
        audit['n'] = tot
        timings['audit'] = time.time() - t0

    # every endpoint's penalties and roughness under the FINAL lambdas, from the scoring objective
    # ('rank' polishes without the curvature term): the preferred ranking compares like with like.
    # Acceptance and K never use them.
    for m_ in minima:
        ob_ = M.objective(m_.K, lam['c'])
        u_ = np.r_[m_.rho_cells(st.rho_top), m_.sigma, m_.qoff]
        m_.penalty = float(ob_.chi2(u_) - ob_.chi2_data(u_)) if (ob_.curvature > 0 or len(ob_.qu)) else 0.0
        m_.roughness = float(ob_.roughness(u_))

    # -- exact (dynamical) families ------------------------------------------------------------
    # Parents in the preferred order, skipping any already known to be a partner of an earlier
    # parent. family_parents 0 = auto: every distinct ACCEPTED EDP is a candidate (acceptance is
    # cheap, so it runs once here to pick them and again below to take in the new partners).
    if st.exact_family:
        t0 = time.time()
        auto_p = not st.family_parents
        pre = _acceptance(minima, st, q, r, Cw, e_diag, prof, max_shift, dict(audit), truncated)[1] if auto_p else None
        cand = _family_candidates(minima, kept_K, auto_p, pre)
        fstats, fwarn, fskip = _exact_families(minima, cand, None if auto_p else int(st.family_parents), q, r, e.e,
                                               st, M, prof, max_shift, tick, 0.8, 0.98, cancel)
        audit['families'] = fstats
        audit['family_parents'] = dict(mode='auto' if auto_p else 'fixed', candidates=len(cand),
                                       parents=len(fstats), skipped=fskip)
        warnings.extend(fwarn)
        timings['families'] = time.time() - t0

    # -- acceptance + identity clusters --------------------------------------------------------
    # Ranked by AIC = chi2 + 2p, p = K cells + sigma + qoff + yscale: across grid sizes a
    # larger K always lowers raw chi2, so raw chi2 would let the most over-resolved grid
    # define "best" (measured on the NX DPPC fixture). The adaptive-K stop uses the same
    # 2-per-cell rule, so the two are consistent.
    accepted, reps, nu, awarn = _acceptance(minima, st, q, r, Cw, e_diag, prof, max_shift, audit, truncated)
    warnings.extend(awarn)
    if seam_note:
        warnings.append(seam_note)
    elif Cw is not None:
        warnings.append('fitted with the full covariance (GLS, %s): chi2 is r^T C^-1 r' % cov_label)
    warnings.extend(_lateral_warning(st))
    timings['total'] = time.time() - t_start
    tick(1.0, 'done')
    return ScanResult(settings=st, dataset=dataset, q=q, r=r, e=e.e, dz=dz, span=span, C=Cw,
                      patterson_z=pat['z'], patterson_G=pat['G'],
                      kin=[{k: v for k, v in s_.items() if k not in ('grid', 'members')} for s_ in kin],
                      minima=minima, accepted=accepted, reps=reps, audit=audit,
                      warnings=warnings, timings=timings, nu=nu)


def add_exact_families(res, parents=0, progress=None, cancel=None):
    """Run the exact-family stage on a finished (e.g. loaded) result, without searching again.

    Parents as in run_scan (``parents`` 0 = every distinct accepted EDP; N = the best N distinct
    certified minima at the kept K), skipping any already in a family -- including families of an
    earlier pass, so running it again only extends the coverage. The objective is rebuilt from
    the result (data, covariance, settings, the curvature lambda and mode in force). Returns a NEW
    ScanResult with the partners added and acceptance recomputed; ``res`` is not modified."""
    import copy
    st = res.settings
    last = [0.0]

    def chk(*_):
        if cancel is not None and cancel():
            raise Cancelled()

    def tick(frac, msg):
        chk()
        frac = max(float(frac), last[0])
        last[0] = frac
        if progress is not None:
            progress(frac, msg)

    t0 = time.time()
    tick(0.0, 'exact families: preparing')
    q, r, e_diag = np.asarray(res.q, float), np.asarray(res.r, float), np.asarray(res.e, float)
    Cw = None if getattr(res, 'C', None) is None else np.asarray(res.C, float)
    e = noise_of(res)
    pn = res.audit.get('penalties') or {}
    lam = dict(c=float(pn.get('curvature', st.curvature)))
    mode = str(pn.get('curvature_mode', getattr(st, 'curvature_mode', 'fit')) or 'fit')
    minima = copy.deepcopy(res.minima)
    audit = copy.deepcopy(res.audit)
    kept_K = list((audit.get('model_order') or {}).get('kept') or sorted({minima[i].K for i in res.accepted}))
    prof, max_shift = _identity(minima, res.kin, res.dz, st)
    auto_p = not parents
    cand = _family_candidates(minima, kept_K, auto_p, list(res.reps))
    n0 = len(minima)
    M = _Machinery(q, r, e, st, res.dz, lam, mode, chk)
    try:
        fstats, fwarn, fskip = _exact_families(minima, cand, None if auto_p else int(parents), q, r, e.e, st,
                                               M, prof, max_shift, tick, 0.02, 0.97, cancel)
    finally:
        M.close()
    audit['families'] = list(audit.get('families') or []) + fstats
    audit['family_parents'] = dict(mode='auto' if auto_p else 'fixed', candidates=len(cand), parents=len(fstats),
                                   skipped=fskip, on_saved_result=True)
    tick(0.98, 'exact families: acceptance')
    accepted, reps, nu, awarn = _acceptance(minima, st, q, r, Cw, e_diag, prof, max_shift, audit)
    warnings = [w for w in res.warnings if not w.startswith(ACCEPT_WARNINGS)] + fwarn + awarn + _lateral_warning(st)
    timings = dict(res.timings)
    timings['families_saved'] = time.time() - t0
    tick(1.0, 'done: %d parents, %d new partners' % (len(fstats), len(minima) - n0))
    return replace(res, settings=replace(st, exact_family=True), minima=minima, accepted=accepted, reps=reps,
                   audit=audit, warnings=warnings, timings=timings, nu=nu)


def _lateral_warning(st):
    if st.lateral in ('incoherent', 'unknown'):
        return ['lateral regime "%s": these are EFFECTIVE profiles whose kinematic |F|^2 matches '
                'the data; for an incoherent mixture they are neither the area average nor any '
                'phase' % st.lateral]
    return []


# Settings that act on a FINISHED result (``reapply``): none changes a polished endpoint
RESULT_SETTINGS = ('accept_T', 'dedup_tol', 'dip_max', 'curvature', 'lateral')


def rank_curvature_allowed(res):
    """True when the endpoints were polished WITHOUT a curvature term ('rank' mode, or no curvature),
    so a new curvature lambda only re-scores them; in 'fit' mode with lambda > 0 it needs a rerun."""
    pn = res.audit.get('penalties') or {}
    mode = str(pn.get('curvature_mode', getattr(res.settings, 'curvature_mode', 'fit')) or 'fit')
    lam = float(pn.get('curvature', res.settings.curvature) or 0.0)
    return mode == 'rank' or lam == 0.0


def reapply(res, **changes):
    """A NEW ScanResult with the result-only settings (``RESULT_SETTINGS``) changed and acceptance,
    clusters and the preferred ranking recomputed from the saved endpoints -- no polish, no rerun.

    ``curvature`` re-scores the endpoints with that lambda ('rank only': the endpoints stay as
    polished); refused (ValueError) when they were polished with a curvature term (see
    ``rank_curvature_allowed``). Dips missing from a result saved before 2026-12-21 are computed
    here. ``res`` is not modified."""
    import copy
    bad = [k for k in changes if k not in RESULT_SETTINGS]
    if bad:
        raise ValueError('not a result-only setting (needs a rerun): %s' % ', '.join(bad))
    st0 = res.settings
    changes = {k: v for k, v in changes.items() if v is not None}
    st = replace(st0, **changes)
    minima = copy.deepcopy(res.minima)
    audit = copy.deepcopy(res.audit)
    q, r = np.asarray(res.q, float), np.asarray(res.r, float)
    e_diag = np.asarray(res.e, float)
    Cw = None if getattr(res, 'C', None) is None else np.asarray(res.C, float)
    for m in minima:
        if not np.isfinite(getattr(m, 'dip', float('nan'))):
            m.dip = dip_of(grid_of(res, m), m.g, m.sigma, m.qoff, q)
    pn = dict(audit.get('penalties') or {})
    lam_old = float(pn.get('curvature', st0.curvature) or 0.0)
    if 'curvature' in changes and float(changes['curvature']) != lam_old:
        if not rank_curvature_allowed(res):
            raise ValueError('the endpoints were polished with curvature lambda %g ("in the fit"): a new '
                             'lambda changes the endpoints -- rerun the scan' % lam_old)
        lam = float(changes['curvature'])
        noise = noise_of(res)
        objs = {}
        for m in minima:
            if m.K not in objs:
                objs[m.K] = WK.make_objective(q, r, noise, st, res.dz, m.K, lam, None)
            ob_ = objs[m.K]
            u_ = np.r_[m.rho_cells(st.rho_top), m.sigma, m.qoff]
            m.penalty = float(ob_.chi2(u_) - ob_.chi2_data(u_)) if (ob_.curvature > 0 or len(ob_.qu)) else 0.0
            m.roughness = float(ob_.roughness(u_))
        pn.update(curvature=lam, curvature_mode='rank' if lam > 0 else pn.get('curvature_mode', 'fit'))
        audit['penalties'] = pn
        st = replace(st, curvature_auto=False)
    prof, max_shift = _identity(minima, res.kin, res.dz, st)
    accepted, reps, nu, awarn = _acceptance(minima, st, q, r, Cw, e_diag, prof, max_shift, audit)
    warnings = [w for w in res.warnings if not w.startswith(ACCEPT_WARNINGS)] + awarn + _lateral_warning(st)
    return replace(res, settings=st, minima=minima, accepted=accepted, reps=reps, audit=audit,
                   warnings=warnings, nu=nu)


def grid_of(res, m):
    """The Grid a minimum lives on."""
    st = res.settings
    return GR.Grid(m.K, m.dz, st.rho_top, st.rho_bottom, sig_hi=st.sig_hi, E=st.E)


def profile_of(res, m, z):
    return grid_of(res, m).profile(m.g, m.sigma, z=z)


def model_of(res, m, q=None):
    q = res.q if q is None else q
    return m.yscale * grid_of(res, m).parratt_rrf(q, m.g, m.sigma, m.qoff)


def noise_of(res):
    return GR.Noise(C=res.C) if getattr(res, 'C', None) is not None else GR.Noise(e=res.e)


def band_of(res, m, z):
    st = res.settings
    gr = grid_of(res, m)
    lo, hi = CE.bounds_for(gr, st)
    obj = CE.Objective(res.q, res.r, noise_of(res), gr, lo, hi)
    u = np.r_[gr.cells_from_g(m.g), m.sigma, m.qoff]
    if m.H is None:
        return np.zeros_like(z)
    return CE.profile_band(obj, u, np.asarray(m.H), z, chi2_scale=m.chi2 / max(res.nu, 1))
