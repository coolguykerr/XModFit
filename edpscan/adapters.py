"""Model EDP evaluation for XModFit functions, for fitting a model to a target EDP.

Every adapter works on its OWN deep copy of the host's function instance, so an EDP fit
never mutates the live model. ``smooth`` says whether the EDP is a smooth function of the
parameters (required to certify an EDP-fit minimum):

* XLayers family, Biphasic, Triphasic: the analytic erf sum of the layer table evaluated
  directly at the requested z. The models' own ``calcProfile`` builds a z grid whose
  LENGTH depends on d and sigma (piecewise objective) and clips negative densities, so it
  is deliberately not used.
* XLayersPDB_XPR: Julia's smeared EDP on its fixed lattice (``xpr_backend.edp``), cubic-
  spline interpolated in z. Smooth. NOT thread safe (one process-wide Julia slot).
* everything else (classic XLayersPDB family, unknown models): the model's own
  ``Model_EDP``/``*_EDP`` output after ``y()``. Generic, UNCERTIFIED.
"""
import copy
import math

import numpy as np
from scipy.special import erf

LAYER_MODELS = ('XLayers',)                        # one table, the whole EDP
MIXTURE_MODELS = ('XLayers_Biphasic', 'XLayers_Triphasic')
XPR_MODELS = ('XLayersPDB_XPR',)


def _sync(func, values):
    """Write parameter values into a function instance the way Fit.residual does."""
    for k, v in values.items():
        if k in func.params:
            func.params[k].value = v
        if not k.startswith('__') and hasattr(func, k):
            try:
                setattr(func, k, v)
            except Exception:
                pass


def layer_arrays(func, params, mkey):
    """(d, rho, sig) of one layer table from a Parameters object (expr evaluated)."""
    n = len(func.__mpar__[mkey]['d'])
    get = lambda key, i: float(params['__%s_%s_%03d' % (mkey, key, i)].value)
    d = np.array([get('d', i) for i in range(n)])
    rho = np.array([get('rho', i) for i in range(n)])
    sig = np.array([get('sig', i) for i in range(n)])
    if getattr(func, 'fix_sig', False):
        sig[1:] = sig[1]
    return d, rho, sig


def erf_profile(d, rho, sig, z):
    """XLayers' sldCalFun without the clip: interfaces at cumsum(d)[i], roughness sig[i+1]."""
    z = np.asarray(z, float)
    out = np.full_like(z, rho[0])
    pos = np.cumsum(d)
    for i in range(len(d) - 1):
        s = max(float(sig[i + 1]), 1e-6)
        out += (rho[i + 1] - rho[i]) * 0.5 * (1.0 + erf((z - pos[i]) / (math.sqrt(2.0) * s)))
    return out


class Adapter(object):
    name = 'generic'
    smooth = False
    thread_safe = True
    whole_profile_is_layers = False          # True when the layer table IS the EDP

    def __init__(self, func):
        self.func = copy.deepcopy(func)
        self.kind = type(func).__name__

    def edp(self, params, z):
        raise NotImplementedError

    def describe(self):
        return '%s adapter (%s%s)' % (self.name, 'smooth' if self.smooth else 'NON-smooth: fits uncertified',
                                      '' if self.thread_safe else ', main thread only')


class LayerAdapter(Adapter):
    name = 'analytic layer'
    smooth = True
    whole_profile_is_layers = True

    def edp(self, params, z):
        mkey = list(self.func.__mpar__.keys())[0]
        d, rho, sig = layer_arrays(self.func, params, mkey)
        return erf_profile(d, rho, sig, z)


class MixtureAdapter(Adapter):
    """Area-weighted average EDP of a Biphasic/Triphasic model, phases bottom-aligned as
    in the models' own ``aveed`` branch. Meaningful only for the COHERENT regime."""
    name = 'analytic mixture average'
    smooth = True

    def weights(self, params):
        mk = list(self.func.__mpar__.keys())
        c1 = float(params['cov1'].value)
        if len(mk) == 2:
            return [c1, 1.0 - c1]
        c2 = float(params['cov2'].value)
        return [c1, c2, 1.0 - c1 - c2]

    def phase_profiles(self, params, z):
        mk = list(self.func.__mpar__.keys())
        lens, arrs = [], []
        for k in mk:
            d, rho, sig = layer_arrays(self.func, params, k)
            arrs.append((d, rho, sig))
            lens.append(float(np.sum(d[:-1])))
        L = max(lens)
        return [erf_profile(d, rho, sig, np.asarray(z, float) - (L - Lk))
                for (d, rho, sig), Lk in zip(arrs, lens)]

    def edp(self, params, z):
        w = self.weights(params)
        return sum(wi * p for wi, p in zip(w, self.phase_profiles(params, z)))


class XPRAdapter(Adapter):
    name = 'XPR (Julia)'
    smooth = True
    thread_safe = False

    def edp(self, params, z):
        from scipy.interpolate import CubicSpline
        from Functions import xpr_backend as xb
        _sync(self.func, {k: params[k].value for k in params})
        self.func.x = np.atleast_1d(np.asarray(getattr(self.func, 'x', [0.1]), float))
        p = self.func._prepare()[0]
        zz, rr = xb.edp(p)
        cs = CubicSpline(zz, rr, extrapolate=True)
        zq = np.asarray(z, float)
        out = cs(np.clip(zq, zz[0], zz[-1]))
        out[zq < zz[0]] = rr[0]
        out[zq > zz[-1]] = rr[-1]
        return out


class GenericAdapter(Adapter):
    name = 'model output (Model_EDP)'
    smooth = False

    def edp(self, params, z):
        f = self.func
        _sync(f, {k: params[k].value for k in params})
        f.__fit__ = False
        f.y()
        op = getattr(f, 'output_params', {}) or {}
        key = None
        for cand in ('Model_EDP',) + tuple(k for k in op if k.endswith('_EDP') and 'step' not in k
                                           and 'dEDP' not in k):
            if cand in op:
                key = cand
                break
        if key is None:
            raise RuntimeError('%s exposes no *_EDP output' % self.kind)
        zz = np.asarray(op[key]['x'], float)
        rr = np.asarray(op[key]['y'], float)
        o = np.argsort(zz)
        return np.interp(np.asarray(z, float), zz[o], rr[o])


def adapter_for(func):
    kind = type(func).__name__
    if kind in LAYER_MODELS:
        return LayerAdapter(func)
    if kind in MIXTURE_MODELS:
        return MixtureAdapter(func)
    if kind in XPR_MODELS:
        return XPRAdapter(func)
    return GenericAdapter(func)
