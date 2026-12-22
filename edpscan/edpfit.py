"""Fit a model's EDP to an enumerated EDP (z-space), and propose a layer count.

The residual is (rho_model(z - z0) - rho_target(z)) * w(z) on a fixed z grid, with a
free translation z0 (reflectivity does not fix the origin). Parameters come from a COPY
of the host's lmfit Parameters (vary/min/max/expr as in the tables); parameters the EDP
does not depend on (qoff, yscale, bkg, ...) are frozen by a finite-difference probe.
Least squares is scipy TRF with ``x_scale='jac'`` (it stalls without it, see the
trf-needs-xscale-jac note). A smooth adapter's endpoint is certified like a grid minimum.

The honest check: each EDP-fit endpoint is also evaluated against the REFLECTIVITY data
with the model's own forward model (yscale profiled), because a good EDP match is not a
good reflectivity fit.
"""
import copy
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
from scipy.optimize import least_squares
from scipy.ndimage import gaussian_filter1d

from . import adapters as AD

PROBE_REL = 1e-4


@dataclass
class EDPFit:
    target_index: int
    values: Dict[str, float]          # every parameter after the fit (expr evaluated)
    free: List[str]
    z0: float
    rms: float                        # weighted rms EDP misfit (e/A^3 when unweighted)
    chi2_edp: float
    label: str                        # MIN / SADDLE / ... or UNCERTIFIED
    eigmin: Optional[float]
    railed: List[str]
    chi2_R: Optional[float] = None    # reflectivity chi2 of these params (yscale profiled)
    yscale_R: Optional[float] = None
    refined: Optional[Dict[str, float]] = None      # after a local refit to R (on a copy), yscale included
    chi2_R_refined: Optional[float] = None
    func: object = None                             # the (possibly resized) function copy
    bounds: Dict[str, tuple] = field(default_factory=dict)  # (min, max) the EDP fit used, free params
    n_layers: Optional[int] = None
    notes: List[str] = field(default_factory=list)


# ---------------------------------------------------------------- layer proposal --
def plateaus(cells, dz, rho_top, rho_bottom, tol=0.05, edge_frac=0.2):
    """Merge adjacent grid cells closer than ``tol`` into boxes.

    Leading cells within ``edge_frac`` of the contrast from the top bulk, and trailing
    cells as close to the bottom bulk, are dropped (they are translation / padding, and
    z0 absorbs them). Returns (thicknesses, densities, offset) where ``offset`` is the z
    of the first kept cell."""
    cells = np.asarray(cells, float)
    c = abs(rho_bottom - rho_top) or 1.0
    i0, i1 = 0, len(cells)
    while i0 < i1 and abs(cells[i0] - rho_top) < edge_frac * c:
        i0 += 1
    while i1 > i0 and abs(cells[i1 - 1] - rho_bottom) < edge_frac * c:
        i1 -= 1
    if i1 <= i0:
        return np.array([]), np.array([]), 0.0
    boxes = [[cells[i0]]]
    for v in cells[i0 + 1:i1]:
        if abs(v - np.mean(boxes[-1])) < tol:
            boxes[-1].append(v)
        else:
            boxes.append([v])
    d = np.array([len(b) * dz for b in boxes])
    rho = np.array([np.mean(b) for b in boxes])
    return d, rho, i0 * dz


def _merge_thin(d, rho, dmin):
    """Merge boxes thinner than ``dmin`` into the neighbour of closer density (thickness-
    weighted), thinnest first: a box thinner than the roughness is not resolved."""
    d, rho = list(map(float, d)), list(map(float, rho))
    while len(d) > 1:
        k = int(np.argmin(d))
        if d[k] >= dmin:
            break
        if k == 0:
            j = 1
        elif k == len(d) - 1:
            j = k - 1
        else:
            j = k - 1 if abs(rho[k - 1] - rho[k]) <= abs(rho[k + 1] - rho[k]) else k + 1
        w = d[j] + d[k]
        rho[j] = (rho[j] * d[j] + rho[k] * d[k]) / w
        d[j] = w
        del d[k], rho[k]
    return np.array(d), np.array(rho)


def cell_means(minimum, rho_top, rho_bottom, sig_hi=8.0, per_cell=8):
    """The smoothed profile averaged over each grid cell. When sigma exceeds the cell size,
    the raw cell values are not individually determined (an alternation between neighbours
    is erased by the smoothing); their profile averages are."""
    from .grid import Grid
    K, dz = int(minimum.K), float(minimum.dz)
    z = (np.arange(K * per_cell) + 0.5) * dz / per_cell
    p = Grid(K, dz, rho_top, rho_bottom, sig_hi=sig_hi).profile(minimum.g, minimum.sigma, z=z)
    return p.reshape(K, per_cell).mean(axis=1)


def propose_layers(minimum, rho_top, rho_bottom, tol=0.05):
    """Boxes for a grid EDP: plateaus of its cells, read from the smoothed profile when the
    cells are finer than the roughness, and boxes thinner than 1.5 sigma merged. The raw
    cells over-segmented protein films into one box per cell (7-11 boxes on K 9-12 grids,
    real-data campaign 2026-12-11)."""
    resolved = minimum.sigma <= 0.5 * minimum.dz
    cells = minimum.rho_cells(rho_top) if resolved else cell_means(minimum, rho_top, rho_bottom)
    # edge cells are dropped only within tol/2 of the bulk: the default 0.2 x contrast
    # (0.067 over water) also dropped protein layers at 0.35-0.38
    c = abs(rho_bottom - rho_top) or 1.0
    d, rho, off = plateaus(cells, minimum.dz, rho_top, rho_bottom, tol, edge_frac=min(0.2, 0.5 * tol / c))
    if len(d) > 1:
        d, rho = _merge_thin(d, rho, 1.5 * float(minimum.sigma))
    return dict(N=len(d), d=d, rho=rho, sig=float(minimum.sigma), offset=off)


def segmentations(x, N_max):
    """Optimal splits of the sequence ``x`` into 1..N_max contiguous segments (least squares about
    each segment's mean), by one dynamic programme. Returns ``edges(N)``: the N+1 segment edges."""
    x = np.asarray(x, float)
    n = len(x)
    N_max = max(1, min(int(N_max), n))
    c1 = np.r_[0.0, np.cumsum(x)]
    c2 = np.r_[0.0, np.cumsum(x * x)]
    a_ = np.arange(n + 1)
    D = np.full((N_max + 1, n + 1), np.inf)
    P = np.zeros((N_max + 1, n + 1), int)
    D[0, 0] = 0.0
    for k in range(1, N_max + 1):
        for b in range(k, n + 1):
            a = a_[k - 1:b]                          # last segment x[a:b]
            m = b - a
            v = D[k - 1, a] + (c2[b] - c2[a] - (c1[b] - c1[a]) ** 2 / m)
            j = int(np.argmin(v))
            D[k, b], P[k, b] = v[j], a[j]

    def edges(N):
        N = max(1, min(int(N), N_max))
        out = [n]
        for k in range(N, 0, -1):
            out.append(int(P[k, out[-1]]))
        return out[::-1]
    return edges


def propose_boxes(res, i, N=None, screen=None, pool=None, per_sigma=True):
    """Boxes for EDP ``res.minima[i]`` from the box screen (``boxes.screen``, 2026-12-21): the N-box
    model refitted to the REFLECTIVITY with the lowest AIC, or the forced count ``N``. ``screen``
    reuses a screen already run. Returns the :func:`propose_layers` dict (N, d, rho, sig, offset)
    of the refitted boxes plus ``chi2``, ``aic`` and ``screen``."""
    from . import boxes as BX
    sc = screen if screen is not None else BX.screen(res, i, pool=pool, per_sigma=per_sigma)
    if not sc['fits']:
        return dict(N=0, d=np.array([]), rho=np.array([]), sig=float(res.minima[i].sigma), offset=0.0,
                    chi2=np.nan, aic=np.nan, screen=sc)
    n = int(N) if N else sc['best']
    if n not in sc['fits']:
        m = res.minima[i]
        from . import scan as SC
        d0, rho0, off, _ = BX.seed(res, i, n)
        sc['fits'][n] = BX.box_fit(res.q, res.r, SC.noise_of(res), res.settings, m.K, m.dz, m.qoff, m.sigma,
                                   d0, rho0, off, 400, bool(per_sigma))
    f = sc['fits'][n]
    return dict(N=int(n), d=np.asarray(f['d']), rho=np.asarray(f['rho']), sig=np.asarray(f['sig'], float),
                offset=float(f['offset']), chi2=float(f['chi2']), aic=float(f['aic']), qoff=float(f['qoff']),
                yscale=float(f['yscale']), screen=sc)


def resized_layer_function(func, N, seed=None, fix_sig=None):
    """A deep copy of an XLayers-family ``func`` whose first table has N boxes
    (N+2 rows: top medium, N boxes, bulk), parameters re-initialised and the scalar
    parameters copied from ``func``. Box d/rho/sig are seeded from ``seed`` when given
    (a :func:`propose_layers` / :func:`propose_boxes` dict; ``sig`` one value or one per
    interface, N+1) and set to vary. ``fix_sig`` (None = as ``func``) sets the copy's one-roughness
    switch: False = a roughness per interface."""
    f = copy.deepcopy(func)
    if fix_sig is not None and hasattr(f, 'fix_sig'):
        f.fix_sig = bool(fix_sig)
    mkey = list(f.__mpar__.keys())[0]
    tab = f.__mpar__[mkey]
    old = {k: list(v) for k, v in tab.items()}
    n_old = len(old['d'])
    new = {}
    for k, v in old.items():
        if k == 'Layers':
            new[k] = [v[0]] + ['L%d' % (i + 1) for i in range(N)] + [v[-1]]
        else:
            top, bot = v[0], v[-1]
            mid = v[1] if n_old > 2 else (v[0] if k != 'd' else 10.0)
            new[k] = [top] + [mid] * N + [bot]
    if seed is not None and len(seed['d']) == N:
        new['d'][1:-1] = list(map(float, seed['d']))
        new['rho'][1:-1] = list(map(float, seed['rho']))
        if 'sig' in new:
            sg = np.broadcast_to(np.asarray(seed['sig'], float), (N + 1,))
            new['sig'][1:] = list(map(float, sg))
    f.__mpar__[mkey] = new
    f.__mkeys__ = list(f.__mpar__.keys())
    oldp = func.params
    f.init_params()
    for k in f.params:
        if not k.startswith('__') and k in oldp:
            p = oldp[k]
            f.params[k].set(value=p.value, vary=p.vary, min=p.min, max=p.max, expr=p.expr)
    # box parameters free, bulk/top fixed; carry the user's bounds where a row existed
    for i in range(N + 2):
        for key in ('d', 'rho', 'sig', 'mu'):
            if key not in new:
                continue
            name = '__%s_%s_%03d' % (mkey, key, i)
            if i == 0:
                si = 0
            elif i == N + 1:
                si = n_old - 1
            else:
                si = min(i, n_old - 2) if n_old > 2 else n_old - 1
            src = '__%s_%s_%03d' % (mkey, key, si)
            lo, hi = (oldp[src].min, oldp[src].max) if src in oldp else (0.0, np.inf)
            vary = 1 <= i <= N and key in ('d', 'rho')
            if key == 'sig':
                vary = (i == 1) if getattr(f, 'fix_sig', False) else (1 <= i <= N + 1)
            f.params[name].set(value=new[key][i], vary=vary, min=lo, max=hi, expr=None)
    if getattr(f, 'fix_sig', False):
        for i in range(2, N + 2):
            f.params['__%s_sig_%03d' % (mkey, i)].expr = '__%s_sig_%03d' % (mkey, 1)
    return f


# ---------------------------------------------------------------- the z-space fit --
def _free_names(params):
    return [k for k in params if params[k].vary and not params[k].expr]


def free_box_parameters(func, params):
    """For an XLayers-family table with NO free layer parameter (stock XModFit's default
    table is all fixed), free the box d and rho and the roughness (sig_001 alone when
    fix_sig ties the rest). The top medium and the bulk stay fixed. Returns the names
    freed (empty when the user had already freed something)."""
    mkey = list(func.__mpar__.keys())[0]
    n = len(func.__mpar__[mkey]['d'])
    layer = [k for k in params if k.startswith('__%s_' % mkey)]
    if any(params[k].vary and not params[k].expr for k in layer):
        return []
    freed = []
    for i in range(1, n - 1):
        for key in ('d', 'rho'):
            nm = '__%s_%s_%03d' % (mkey, key, i)
            if nm in params and not params[nm].expr:
                params[nm].set(vary=True)
                freed.append(nm)
    sig = range(1, 2) if getattr(func, 'fix_sig', False) else range(1, n)
    for i in sig:
        nm = '__%s_sig_%03d' % (mkey, i)
        if nm in params and not params[nm].expr:
            params[nm].set(vary=True)
            freed.append(nm)
    return freed


def sensitive_names(adapter, params, z, names):
    p0 = adapter.edp(params, z)
    keep = []
    for k in names:
        par = params[k]
        h = PROBE_REL * max(abs(par.value), 1.0)
        pp = copy.deepcopy(params)
        v = par.value + h
        if np.isfinite(par.max) and v > par.max:
            v = par.value - h
        pp[k].value = v
        if np.max(np.abs(adapter.edp(pp, z) - p0)) > 1e-10:
            keep.append(k)
    return keep


def apply_default_bounds(params, names, b):
    """Where a free layer parameter has an INFINITE bound, use the tool's physical default
    (degrade and report: the change is returned as a note). Finite bounds the user set are
    kept, except a sigma minimum <= 0, which is treated as unset (sigma = 0 divides by zero
    in XModFit's erf profile). ``b`` = dict(rho=(lo, hi), d=(lo, hi), sig=(lo, hi))."""
    changed = []
    for k in names:
        if not k.startswith('__'):
            continue
        key = k.rsplit('_', 2)[-2]
        if key not in b:
            continue
        lo, hi = b[key]
        par = params[k]
        new_lo = par.min if np.isfinite(par.min) else lo
        if key == 'sig' and new_lo <= 0:
            # a roughness of exactly 0 is a division by zero in XModFit's erf profile: a
            # table minimum of 0 on sigma is treated as "no bound set"
            new_lo = lo
        new_hi = par.max if np.isfinite(par.max) else hi
        if (new_lo, new_hi) != (par.min, par.max):
            par.set(min=new_lo, max=new_hi, value=float(np.clip(par.value, new_lo, new_hi)))
            changed.append(k)
    return ['bounded for the EDP fit (table had no bound): ' + ', '.join(changed)] if changed else []


def fit_edp(adapter, params, z, target, w=None, z0=0.0, blur_sigma=0.0, nfev=3000, certify=True,
            target_index=-1, default_bounds=None):
    """Least-squares fit of ``adapter``'s EDP to ``target`` on ``z``. Returns EDPFit.

    ``w`` is a per-point weight (None = uniform). Measured on the lipid benchmark:
    uniform weighting gives the best reflectivity chi2 of the resulting box models;
    1/band weighting and whitening in the certified-Hessian metric were both worse (the
    linearised metric is only valid near the grid manifold, and box EDPs are not)."""
    params = copy.deepcopy(params)
    z = np.asarray(z, float)
    target = np.asarray(target, float)
    w = np.ones_like(z) if w is None else np.asarray(w, float)
    hstep = float(z[1] - z[0]) if len(z) > 1 else 1.0
    free = sensitive_names(adapter, params, z, _free_names(params))
    frozen = [k for k in _free_names(params) if k not in free]
    notes = []
    if frozen:
        notes.append('frozen (no EDP dependence): ' + ', '.join(frozen))
    if default_bounds is not None:
        notes.extend(apply_default_bounds(params, free, default_bounds))
    lo = np.array([params[k].min for k in free] + [-np.inf], float)
    hi = np.array([params[k].max for k in free] + [np.inf], float)
    x0 = np.array([params[k].value for k in free] + [z0], float)
    with np.errstate(invalid='ignore'):
        x0 = np.clip(x0, np.where(np.isfinite(lo), lo + 1e-9 * np.maximum(abs(lo), 1), -np.inf),
                     np.where(np.isfinite(hi), hi - 1e-9 * np.maximum(abs(hi), 1), np.inf))

    def model(x):
        for k, v in zip(free, x[:-1]):
            params[k].value = float(v)
        p = adapter.edp(params, z - x[-1])
        if blur_sigma > 0:
            p = gaussian_filter1d(p, blur_sigma / hstep, mode='nearest')
        return p

    def resid(x):
        return (model(x) - target) * w

    res = least_squares(resid, x0, bounds=(lo, hi), method='trf', x_scale='jac', max_nfev=nfev,
                        xtol=1e-12, ftol=1e-14, gtol=1e-12)
    x = res.x
    rr = resid(x)
    chi2 = float(rr @ rr)
    label, eigmin = 'UNCERTIFIED', None
    railed = [k for k, v, a, b in zip(free, x[:-1], lo[:-1], hi[:-1])
              if (np.isfinite(a) and v - a < 1e-6 * max(1, abs(a))) or (np.isfinite(b) and b - v < 1e-6 * max(1, abs(b)))]
    if certify and adapter.smooth:
        from fastscan.modes import classify
        from .certify import fd_hessian
        scale = np.array([(b - a) if np.isfinite(a) and np.isfinite(b) else max(abs(v), 1.0)
                          for v, a, b in zip(x, lo, hi)])
        f = lambda xx: float(resid(xx) @ resid(xx))
        h = 1e-5 * scale
        idx = [i for i, k in enumerate(free + ['z0']) if k not in railed]
        xc = x.copy()
        H = fd_hessian(f, xc, h)
        S = np.diag(scale)
        Hs = (S @ H @ S)[np.ix_(idx, idx)]
        label, eigmin, _, _ = classify(Hs)
        if railed:
            label += '-BOUND'
    for k, v in zip(free, x[:-1]):
        params[k].value = float(v)
    values = {k: float(params[k].value) for k in params}
    raw = model(x) - target
    return EDPFit(target_index=target_index, values=values, free=free, z0=float(x[-1]),
                  rms=float(np.sqrt(np.mean(raw ** 2))), chi2_edp=chi2, label=label, eigmin=eigmin,
                  railed=railed, notes=notes,
                  bounds={k: (float(params[k].min), float(params[k].max)) for k in free})


def reflectivity_check(func, values, q, y, e):
    """chi2 of the model's own forward model at ``values`` against (q, y, e), yscale
    profiled. Runs on a COPY; returns (chi2, yscale)."""
    f = copy.deepcopy(func)
    AD._sync(f, values)
    from .grid import as_noise, profiled_yscale
    nz = as_noise(e)
    f.x = np.asarray(q, float)
    f.__fit__ = False
    m = np.asarray(f.y(), float)
    y = np.asarray(y, float)
    ys = profiled_yscale(m, y, nz)
    rr = nz.w(ys * m - y)
    return float(rr @ rr), ys


def refine_R(func, values, q, y, e, db=None, nfev=400):
    """Local least-squares refit of the model's OWN forward model to the reflectivity,
    from ``values``, on a copy (the host is untouched). The free set is the table's free
    set (plus yscale, profiled analytically). Not certified: XModFit's own XLayers forward
    model re-grids with d and sigma, so its objective is piecewise. Returns
    (values, chi2)."""
    import lmfit
    f = copy.deepcopy(func)
    AD._sync(f, values)
    params = copy.deepcopy(f.params)
    free = [k for k in params if params[k].vary and not params[k].expr and k not in ('yscale',)]
    if db is not None:
        apply_default_bounds(params, free, db)
    from .grid import as_noise, profiled_yscale
    nz = as_noise(e)
    q = np.asarray(q, float); y = np.asarray(y, float)
    f.x = q
    lo = np.array([params[k].min for k in free], float)
    hi = np.array([params[k].max for k in free], float)
    x0 = np.array([np.clip(params[k].value, lo[i], hi[i]) for i, k in enumerate(free)], float)

    def resid(x):
        for k, v in zip(free, x):
            params[k].value = float(v)
        AD._sync(f, {k: params[k].value for k in params})
        f.__fit__ = False
        m = np.asarray(f.y(), float)
        return nz.w(profiled_yscale(m, y, nz) * m - y)

    with np.errstate(all='ignore'):
        res = least_squares(resid, x0, bounds=(lo, hi), method='trf', x_scale='jac', max_nfev=nfev)
    rr = resid(res.x)
    out = {k: float(params[k].value) for k in params}
    if 'yscale' in params:
        # the residual profiles yscale analytically; hand the main window that value, so a
        # pushed model sits at the data's level (the table's yscale is usually fixed at 1)
        AD._sync(f, out)
        f.__fit__ = False
        m = np.asarray(f.y(), float)
        out['yscale'] = float(params['yscale'].value) * profiled_yscale(m, y, nz)
    return out, float(rr @ rr)


def target_profile(res, i, z):
    from .scan import profile_of, band_of
    m = res.minima[i]
    return profile_of(res, m, z), band_of(res, m, z)


def fit_family(func, params, res, z, native=None, weighting='uniform', resize=False, blur_sigma=0.0,
               progress=None, cancel=None, which=None, refine=True, boxes='aic', per_sigma=None):
    """Fit ``func`` to every representative EDP of ``res``. Returns a list of EDPFit.

    ``native`` = (q, y, e) of the dataset in the model's own convention, for the
    reflectivity check. With ``resize`` (XLayers only) each target gets its own layer
    count: ``boxes`` = 'aic' (default, :func:`propose_boxes`: the box screen's lowest-AIC count, its
    boxes refitted to R), 'plateaus' (:func:`propose_layers`, the rule before 2026-12-21), an int
    (that many boxes), or a dict {minimum index: count, or a propose_boxes dict}; missing ones use
    'aic'. ``which`` = the minima indices to fit (default: every distinct EDP). ``per_sigma``
    (None = as ``func``): True gives each resized table a roughness per interface (fix_sig off)."""
    out = []
    targets = res.reps if which is None else list(which)
    for n, i in enumerate(targets):
        if cancel is not None and cancel():
            break
        if progress is not None:
            progress(n / max(len(targets), 1), 'EDP fit %d/%d' % (n + 1, len(targets)))
        m = res.minima[i]
        tgt, band = target_profile(res, i, z)
        w = 1.0 / np.maximum(band, 1e-3) if weighting == 'band' else None
        f = func
        nl = None
        z0 = 0.0
        prop = None
        if resize and type(func).__name__ in AD.LAYER_MODELS:
            nb = boxes.get(i, 'aic') if isinstance(boxes, dict) else boxes
            if isinstance(nb, dict):
                prop = nb
            elif nb == 'plateaus':
                prop = propose_layers(m, res.settings.rho_top, res.settings.rho_bottom)
            else:
                prop = propose_boxes(res, i, N=None if nb == 'aic' else int(nb),
                                     per_sigma=True if per_sigma is None else bool(per_sigma))
            if prop['N'] >= 1:
                f = resized_layer_function(func, prop['N'], prop,
                                           fix_sig=None if per_sigma is None else (not per_sigma))
                nl = prop['N']
                z0 = prop['offset']
        if f is func and type(func).__name__ in AD.LAYER_MODELS:
            f = copy.deepcopy(func)
            freed = free_box_parameters(f, f.params)
        else:
            freed = []
        if f is func:
            f = copy.deepcopy(func)
        # the q offset and intensity scale of the EDP (or of its refitted boxes): neither enters the
        # z-space fit, and before 2026-12-21 the model kept its own (qoff 0), so the scale absorbed
        # the offset and the R refine started far off (DPPC: chi2/N 1.4 refined vs 0.34 for the boxes)
        src = prop if (prop is not None and 'qoff' in prop) else None
        for key, val in (('qoff', src['qoff'] if src else m.qoff), ('yscale', src.get('yscale', m.yscale) if src else m.yscale)):
            if key in f.params and not f.params[key].expr and np.isfinite(val):
                p_ = f.params[key]
                lo_ = min(p_.min, val) if np.isfinite(p_.min) else p_.min
                hi_ = max(p_.max, val) if np.isfinite(p_.max) else p_.max
                p_.set(value=float(val), min=lo_, max=hi_)
                if hasattr(f, key):
                    try:
                        setattr(f, key, float(val))
                    except Exception:                # noqa: BLE001
                        pass
        ad = AD.adapter_for(f)
        st = res.settings
        db = dict(rho=(max(st.rho_lo, 0.0), st.rho_hi), d=(1.0, 100.0), sig=(st.sig_lo, st.sig_hi))
        r = fit_edp(ad, f.params, z, tgt, w=w, z0=z0, blur_sigma=blur_sigma, target_index=i,
                    default_bounds=db)
        r.n_layers = nl if nl is not None else _n_layers(f)
        r.func = f
        if freed:
            r.notes.append('the table had no free layer parameter: box d, rho and sigma freed for '
                           'the EDP fit (and pushed as free)')
        if native is not None:
            try:
                r.chi2_R, r.yscale_R = reflectivity_check(f, r.values, *native)
                if 'yscale' in r.values:
                    r.values['yscale'] = r.values['yscale'] * r.yscale_R
            except Exception as exc:          # degrade and report
                r.notes.append('reflectivity check failed: %s' % exc)
            if refine and ad.thread_safe:
                start = r.values
                if src is not None:
                    # the screened boxes were already fitted to R; the z-space fit pulls them back
                    # toward the EDP's own shape (DPPC: R chi2/N 0.34 -> 65), so refine from
                    # whichever of the two is better against R
                    try:
                        seed_vals = {k: float(f.params[k].value) for k in f.params}
                        c_seed, ys_seed = reflectivity_check(f, seed_vals, *native)
                        if 'yscale' in seed_vals:
                            seed_vals['yscale'] = seed_vals['yscale'] * ys_seed
                        if r.chi2_R is None or c_seed < r.chi2_R:
                            start = seed_vals
                            r.notes.append('R refine started from the screened boxes (R chi2/N %.3g; the z-space '
                                           'fit %.3g)' % (c_seed / len(native[0]), (r.chi2_R or np.nan) / len(native[0])))
                    except Exception as exc:          # degrade and report
                        r.notes.append('box-fit start not checked (%s)' % exc)
                try:
                    r.refined, r.chi2_R_refined = refine_R(f, start, *native, db=db)
                except Exception as exc:
                    r.notes.append('reflectivity refine failed: %s' % exc)
        out.append(r)
    if progress is not None:
        progress(1.0, 'EDP fits done')
    return out


def _n_layers(func):
    mp = getattr(func, '__mpar__', None)
    if not mp:
        return None
    return len(mp[list(mp.keys())[0]]['d']) - 2


def spread(fits):
    """Per-parameter min/max/std over a batch -- which parameters the family pins."""
    keys = sorted(set().union(*[set(f.free) for f in fits])) if fits else []
    out = {}
    for k in keys:
        v = np.array([f.values[k] for f in fits if k in f.values])
        if len(v):
            out[k] = dict(min=float(v.min()), max=float(v.max()), std=float(v.std()), n=len(v))
    return out
