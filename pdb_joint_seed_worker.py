"""
Parallel worker for JOINT-fit XLayersPDB MCMC seeding (both-shared orientation).

The both-shared joint seeding scans a single shared (theta, phi) over the orientation
grid; at each cell it profiles out ALL the remaining master parameters -- including
any SHARED nuisance such as the insertion depth ``protins`` -- with a single
``least_squares`` over the FULL concatenated joint residual, so only orientations
consistent with the shared parameters survive. The cells are independent and each
re-profiles the shared params jointly, so distributing cells across processes yields
the SAME chi^2 map as the serial in-``Minimizer.emcee`` joint scan -- just faster.

This mirrors ``pdb_seed_worker`` (single model) but ships ALL per-dataset models +
data and reconstructs ``JointFit.residual``'s PLAIN (no-covariance) branch, reusing
the picklable machinery from ``pdb_joint_logprob`` (init_worker + per-curve
max-normalised residual). Under the covariance (``cov=True``, spec 34 5.4) the scan
residual is the covariance branch instead: ``lik.whitened(r, f)`` of the frozen
``covariance_core.FrozenGaussian``, then the prior rows, as in JointFit.residual.
"""
import os
import sys
import numpy as np
from scipy.optimize import least_squares

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

# reuse the joint model-shipping + per-curve normalised residual
from pdb_joint_logprob import init_worker, _scale_residual_norm, _W
from pdb_joint_logprob import prepare_datas as _prepare   # (x,y,e[,imask[,yfit_masked]])

_G = {}  # per-worker: the scan objective + profiled start values


class JointSeedScan:
    """Picklable joint cost-scan objective. Reconstructs JointFit.residual (no-cov)
    over the master params, fixing the shared (theta, phi) per cell and profiling the
    rest. Models/data are shipped separately via ``init_worker`` (dropped on pickle)."""

    def __init__(self, var_names, param_map, fit_scale, master_params, priors,
                 theta_key='theta', phi_key='phi', models=None, datas=None,
                 cov=False, lik=None, cov_mask=None):
        self.var_names = list(var_names)
        self.param_map = {k: list(v) for k, v in param_map.items()}
        self.fit_scale = fit_scale
        self.master_params = master_params           # lmfit Parameters (picklable)
        self.priors = dict(priors) if priors else {}
        self.theta_key = theta_key
        self.phi_key = phi_key
        # profiled = every varying master param except the fixed shared theta/phi
        self.prof_names = [k for k in self.var_names if k not in (theta_key, phi_key)]
        self.cov = bool(cov)
        self._models = models
        self._datas = None
        self._fitsel = None
        # serial use: the likelihood + frozen mask (dropped on pickle; a worker reads _W)
        self._lik = lik
        self._cov_mask = None if cov_mask is None else np.asarray(cov_mask, bool)
        if models is not None:
            self._datas, self._fitsel = _prepare(datas)
            init_worker(models, datas, lik, cov_mask)

    def __getstate__(self):
        st = self.__dict__.copy()
        st['_models'] = None
        st['_datas'] = None
        st['_fitsel'] = None
        st['_lik'] = None
        st['_cov_mask'] = None
        return st

    def _resolve_cov(self):
        if self._lik is not None:
            return self._lik, self._cov_mask
        return _W.get('lik'), _W.get('cov_mask')

    def _resolve(self):
        if self._models is not None:
            return self._models, self._datas, self._fitsel
        return _W['models'], _W['datas'], _W.get('fitsel') or [None] * len(_W['datas'])

    def start_vals(self):
        return np.array([self.master_params[k].value for k in self.prof_names], dtype=float)

    def residual(self, fvars, theta, phi):
        p = self.master_params
        for name, val in zip(self.prof_names, fvars):
            p[name].value = val
        p[self.theta_key].value = float(theta)
        p[self.phi_key].value = float(phi)
        p.update_constraints()
        models, datas, fitsel = self._resolve()
        # push master -> per-objective (mirror JointFit.push_params)
        for mkey, targets in self.param_map.items():
            v = p[mkey].value
            for (idx, lkey) in targets:
                mdl = models[idx]
                mdl.__dict__[lkey] = v
                lp = mdl.params[lkey]
                if lp.expr:
                    lp.expr = None
                lp.value = v
        if self.cov:
            # JointFit._assemble_residual's covariance branch: window, imask, concatenate,
            # frozen cov_mask, then (Log) the log, then whitening; priors after
            lik, m = self._resolve_cov()
            d, f = [], []
            for mdl, (x, y, e), sel in zip(models, datas, fitsel):
                fit = np.asarray(mdl.y(), dtype=float).ravel()
                if sel is not None:
                    fit = fit[sel]
                d.append(np.asarray(y, dtype=float))
                f.append(fit)
            d, f = np.concatenate(d), np.concatenate(f)
            if m is not None:
                d, f = d[m], f[m]
            r = d - f if self.fit_scale == 'Linear' else np.log(d) - np.log(f)
            resid = lik.whitened(r, f)
        else:
            parts = []
            for mdl, (x, y, e), sel in zip(models, datas, fitsel):
                fit = np.asarray(mdl.y()).ravel()
                if sel is not None:
                    fit = fit[sel]
                parts.append(_scale_residual_norm(y, fit, e, self.fit_scale))
            resid = np.concatenate(parts)
        if self.priors:
            extra = [(p[k].value - mu) / sig for k, (mu, sig) in self.priors.items()]
            resid = np.concatenate([resid, np.asarray(extra, dtype=float)])
        return resid


def _init(scan, models, datas, lik=None, cov_mask=None):
    init_worker(models, datas, lik, cov_mask)   # applies imask (prepare_datas)
    _G['scan'] = scan
    _G['start'] = scan.start_vals()


def cell_cost(cell):
    """cell = (thetameshind, phimeshind, theta, phi) -> (ti, pi, cost=chi^2/2)."""
    ti, pi, theta, phi = cell
    scan = _G['scan']
    try:
        ret = least_squares(scan.residual, _G['start'], args=(float(theta), float(phi)))
        cost = float(ret.cost)
        if not np.isfinite(cost):
            cost = np.inf
    except Exception:
        cost = np.inf
    return (ti, pi, cost)


def _chunk_costs(task):
    """task = (scan, cells) -> [(ti, pi, cost), ...]. The scan travels with each chunk
    (it pickles small); the models are the worker's, from ``init_worker``."""
    scan, cells = task
    start = scan.start_vals()
    out = []
    for (ti, pi, theta, phi) in cells:
        try:
            ret = least_squares(scan.residual, start, args=(float(theta), float(phi)))
            cost = float(ret.cost)
            if not np.isfinite(cost):
                cost = np.inf
        except Exception:
            cost = np.inf
        out.append((ti, pi, cost))
    return out


def walker_refit(task):
    """task = (scan, theta, phi, start_vals) -> dict(x, jac, fun, cost): the per-walker
    profile refit of the joint seeding (spec 34 5.4), the same ``least_squares`` as a scan
    cell, started at ``start_vals``."""
    scan, theta, phi, start = task
    ret = least_squares(scan.residual, np.asarray(start, dtype=float),
                        args=(float(theta), float(phi)))
    return {'x': np.asarray(ret.x), 'jac': np.asarray(ret.jac), 'fun': np.asarray(ret.fun),
            'cost': float(ret.cost)}


def map_cell_costs(cells, scan, models, datas, workers, pool=None):
    """Return [(ti, pi, cost), ...] aligned to ``cells``. Spawn Pool when workers>1.

    ``datas`` entries are ``(x, y, e)`` or ``(x, y, e, imask, yfit_masked)``; see
    ``_prepare``. ``pool``: a joint MCMC run's pool (workers initialised by
    ``pdb_joint_logprob.init_worker``); chunks of ``(scan, cells)`` are mapped over it,
    about four per worker, and the pool is left open."""
    if pool is not None:
        nproc = max(1, int(getattr(pool, '_processes', None) or workers or 1))
        size = max(1, -(-len(cells) // (4 * nproc)))
        chunks = [cells[i:i + size] for i in range(0, len(cells), size)]
        parts = pool.map(_chunk_costs, [(scan, ch) for ch in chunks])
        return [c for part in parts for c in part]
    lik, cmask = getattr(scan, '_lik', None), getattr(scan, '_cov_mask', None)
    if workers is None or workers <= 1:
        _init(scan, models, datas, lik, cmask)
        return [cell_cost(c) for c in cells]
    import multiprocessing as mp
    ctx = mp.get_context('spawn')
    chunk = max(1, len(cells) // (workers * 4))
    with ctx.Pool(workers, initializer=_init,
                  initargs=(scan, models, datas, lik, cmask)) as pool:
        return pool.map(cell_cost, cells, chunksize=chunk)
