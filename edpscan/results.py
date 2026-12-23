"""Result records, ``.edpscan`` save/load, and text export."""
import json
import os
from dataclasses import dataclass, field, asdict
from typing import List, Optional

import numpy as np

FORMAT_VERSION = 2                       # 2: v2 model order + exact families (old files still load)


@dataclass
class Settings:
    rho_top: float = 0.0
    rho_bottom: float = 0.334
    E: float = 10.0                      # keV
    qmin: Optional[float] = None         # None -> max(window min, 1.15 q_c)
    qmax: Optional[float] = None         # None -> data max
    oversample: float = 1.25             # dz = pi / (oversample * q_max); measured default
    K_min: Optional[int] = None          # None -> the Patterson floor ceil(span/dz)
    K_max: Optional[int] = None          # None -> model order by Parratt AIC (K_stall rule), hard cap K_hard_factor x floor
    sig_lo: float = 1.0
    sig_hi: float = 8.0
    qoff_max: float = 1e-3               # the XPR bound
    rho_lo: float = -0.02
    rho_hi: Optional[float] = None       # None -> scan.auto_rho_hi: 0.62, or densest bulk + 0.15
    accept_T: float = 10.0               # accept AIC <= best AIC + T * max(1, chi2_best/nu)
    kin_T: float = 30.0                  # kinematic shortlist window (same scaling)
    m_cap: int = 14                      # refuse to expand families beyond 2^m_cap
    max_polish: int = 600                # cap on members polished per run
    dedup_tol: float = 0.01              # e/A^3, translation-aligned max deviation
    audit_n: int = 64                    # Sobol starts per K (0 = no audit)
    audit_seed: int = 2024
    lateral: str = 'coherent'            # 'coherent' | 'incoherent' | 'unknown'
    bandlimit: float = 0.0               # lambda of the band-limit penalty on (q_max, pi/dz]; 0 = off
    curvature: float = 0.0               # lambda of the curvature penalty lambda * N * roughness; 0 = off
    curvature_auto: bool = False         # choose lambda from the data (largest with dchi2 <= the chi2 spread)
    curvature_mode: str = 'fit'          # 'fit': the term is in every polish, so it moves and merges minima;
                                         # 'rank': polish on the data alone, the term only scores the endpoints
    seams: Optional[List[float]] = None  # first q of each new scan segment (no sidecar); None = not modelled
    seam_step: float = 0.02              # log step per seam (random walk), see edpscan.seams: the
                                         # starting value when seam_step_auto, else the step itself
    seam_step_auto: bool = True          # estimate the step from the data (maximum likelihood)
    K_cap: bool = False                  # v1 only (Patterson cap); ignored by v2, kept so old files load
    # -- v2 (2026-12-15): model order by Parratt AIC, bounded scale, exact families ----------
    ys_lo: Optional[float] = 0.95        # profiled scale bounds in every Parratt stage (None = free)
    ys_hi: Optional[float] = 1.10
    K_stall: int = 3                     # stop after this many K without improving the best AIC by K_daic
    K_daic: float = 2.0
    K_hard_factor: float = 3.0           # hard cap = max(floor + 6, factor x floor)
    K_keep_daic: float = 2.0             # K*-1 / K*+1 are kept too when within this AIC of K*
    n_kin_basins: int = 3                # model-order seeds: kinematic basins per K ...
    n_kin_starts: int = 4                # ... and family members per basin (best unpolished)
    exact_family: bool = True            # exact zero-flip families of the best distinct parents
    family_parents: int = 3              # parents enumerated, partners of earlier ones skipped; 0 = auto (every
                                         # distinct accepted EDP is a candidate)
    family_max_units: int = 10           # flip units per parent (2^units patterns)
    polish_stall: int = 100              # stop a polish once chi2 has stalled this many iterations AND the
                                         # certificate already passes (0 = run to the tight tolerances, the
                                         # behaviour before 2026-12-17)
    polish_jacobian: str = 'analytic'    # the polish's Jacobian: 'analytic' (exact, adjoint Parratt) or 'fd'
                                         # (scipy 2-point differences, the behaviour before 2026-12-18)
    workers: int = 0                     # processes polishing independent starts in parallel (edpscan.workers):
                                         # 0 = auto (cores - 1, at most 16), 1 = serial in the calling process
    dip_max: float = 1.0                 # decades: an endpoint whose model R/R_F drops further than this between
                                         # two neighbouring data points is not accepted and does not set K
                                         # (0 = off; scan.dip_of). Applies to a finished result (scan.reapply)
    cov_mode: str = 'model'              # how a multiplicative covariance term (sidecar stitch term, modelled scan
                                         # seams) is loaded: 'model' (C from the fitted curve, scan.run_scan; avoids
                                         # Peelle's bias, the GLS fit sitting below the data) or 'data' (C from the
                                         # measured values, the behaviour before 2026-12-22)
    cov_rounds: int = 3                  # model mode: full scans after the pilot, at most (stops when the best
                                         # fit's chi2 moves by < 1 with C rebuilt at it; an estimated seam step
                                         # took 3 on the synthetic check, a fixed one 2)

    def to_dict(self):
        return asdict(self)


@dataclass
class Minimum:
    K: int
    dz: float
    g: np.ndarray
    sigma: float
    qoff: float
    yscale: float
    chi2: float
    label: str
    eigmin: Optional[float]
    cond: Optional[float]
    decrement: float
    agree: float
    converged: bool
    origin: str                          # 'order:nested' | 'order:kinematic' | 'enumeration' | 'exact-flip'
                                         # | 'audit'; '+audit' appended when the audit re-found it
    basin: int = -1                      # index of the kinematic solution it came from
    cluster: int = -1                    # translation-aligned identity cluster
    note: str = ''
    flags: List[str] = field(default_factory=list)
    H: Optional[np.ndarray] = None       # unit-cube Hessian (for bands)
    penalty: float = 0.0                 # all penalties at the endpoint under the run's final lambdas
                                         # (chi2 is the data part); never used for acceptance or K
    roughness: float = float('nan')      # int rho''^2 / that of one interface blurred at 1/q_max (scale-free)
    chi2_diag: float = float('nan')      # with a covariance: chi2 of the same model on the error column alone
    family: int = -1                     # v2: index (into minima) of the parent whose exact family contains it
    pattern: str = ''                    # v2: flip pattern relative to that parent ('' = the parent itself)
    dip: float = float('nan')            # deepest drop of the model between neighbouring data points, decades
                                         # (scan.dip_of; nan in results saved before 2026-12-21)

    def rho_cells(self, rho_top):
        return float(rho_top) + np.cumsum(self.g)[:-1]

    @property
    def certified(self):
        return self.label in ('MIN', 'MIN-BOUND') and self.converged


@dataclass
class ScanResult:
    settings: Settings
    dataset: str
    q: np.ndarray
    r: np.ndarray
    e: np.ndarray
    dz: float
    span: float
    patterson_z: np.ndarray
    patterson_G: np.ndarray
    kin: List[dict]                      # kinematic (K, sigma, qoff) solutions
    minima: List[Minimum]
    accepted: List[int]                  # indices into minima: certified and inside the window
    reps: List[int]                      # one representative per identity cluster (accepted only)
    audit: dict
    warnings: List[str]
    timings: dict
    nu: int = 0
    C: Optional[np.ndarray] = None       # covariance of the fitted points (None: independent errors e)
    cov_info: Optional[dict] = None      # model-mode covariance: rounds, convergence, pilot (None: data mode / none)

    @staticmethod
    def aic(m):
        """DATA chi2 + 2p, p = K cells + sigma + qoff + yscale: model order and acceptance.

        Penalties never enter it (2026-12-16): a regulator may rank solutions the data cannot tell
        apart, but must not decide which ones fit the data."""
        return m.chi2 + 2.0 * (m.K + 3)

    @staticmethod
    def score(m):
        """aic + penalties: the regularised (preferred) ranking; equals aic with penalties off."""
        return m.chi2 + getattr(m, 'penalty', 0.0) + 2.0 * (m.K + 3)

    def admissible(self, m):
        """Certified, and not dipping between the data points by more than ``settings.dip_max``."""
        return admissible(m, self.settings)

    @property
    def best_minimum(self):
        """The preferred admissible minimum (lowest score); the best fit when penalties are off."""
        c = [m for m in self.minima if self.admissible(m)]
        return min(c, key=self.score) if c else None

    @property
    def best_fit(self):
        """The admissible minimum with the lowest data AIC (defines the acceptance window)."""
        c = [m for m in self.minima if self.admissible(m)]
        return min(c, key=self.aic) if c else None

    def prior_weight(self, m):
        """exp(-(penalty - smallest accepted penalty)/2): the regulator's preference for m among the
        accepted solutions (likelihood x prior with chi2 = -2 ln L). 1 = most preferred."""
        pens = [getattr(self.minima[i], 'penalty', 0.0) for i in self.accepted] or [0.0]
        return float(np.exp(-0.5 * (getattr(m, 'penalty', 0.0) - min(pens))))

    @property
    def best_chi2(self):
        b = self.best_minimum
        return b.chi2 if b is not None else np.nan

    def chi2_window(self):
        """the acceptance window, in (data) AIC units"""
        b = self.best_fit
        if b is None:
            return np.nan
        return self.aic(b) + self.settings.accept_T * max(1.0, b.chi2 / max(self.nu, 1))

    def summary(self):
        """The reporting discipline: never a count without q range, dz, K and the spread."""
        acc = [self.minima[i] for i in self.accepted]
        rep = [self.minima[i] for i in self.reps]
        spread = (min(m.chi2 for m in acc), max(m.chi2 for m in acc)) if acc else (np.nan, np.nan)
        return dict(dataset=self.dataset, n_points=len(self.q), q_min=float(self.q.min()),
                    q_max=float(self.q.max()), dz=self.dz, span=self.span,
                    oversample=self.settings.oversample,
                    K=sorted(set(int(m.K) for m in acc)), n_kin=len(self.kin),
                    n_minima=len(self.minima), n_accepted=len(acc), n_distinct=len(rep),
                    chi2n_spread=(spread[0] / len(self.q), spread[1] / len(self.q)),
                    dchi2_spread=spread[1] - spread[0], window_aic=self.chi2_window(),
                    lateral=self.settings.lateral, audit=self.audit.get('summary'),
                    covariance=getattr(self, 'C', None) is not None)


def dips_too_far(m, st):
    """True when ``m``'s model drops more than ``st.dip_max`` decades between two neighbouring data
    points (unknown dips, nan, never count)."""
    dmax = float(getattr(st, 'dip_max', 0.0) or 0.0)
    d = float(getattr(m, 'dip', float('nan')))
    return dmax > 0 and np.isfinite(d) and d > dmax


def admissible(m, st):
    return m.certified and not dips_too_far(m, st)


# ------------------------------------------------------------------ persistence ---
def _min_to_dict(m):
    d = dict(m.__dict__)
    d['g'] = np.asarray(m.g).tolist()
    d['H'] = None if m.H is None else np.asarray(m.H).tolist()
    return d


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


def save(res, path):
    """``<path>`` (JSON, human-readable). Arrays are stored as lists; small enough."""
    kin = []
    for k in res.kin:
        kk = {kk_: v for kk_, v in k.items() if kk_ not in ('grid',)}
        kin.append(kk)
    payload = dict(format='edpscan', version=FORMAT_VERSION, settings=res.settings.to_dict(),
                   dataset=res.dataset, q=res.q, r=res.r, e=res.e, dz=res.dz, span=res.span,
                   patterson_z=res.patterson_z, patterson_G=res.patterson_G, kin=kin,
                   minima=[_min_to_dict(m) for m in res.minima], accepted=res.accepted,
                   reps=res.reps, audit=res.audit, warnings=res.warnings, timings=res.timings,
                   nu=res.nu, C=None if getattr(res, 'C', None) is None else np.asarray(res.C),
                   cov_info=getattr(res, 'cov_info', None))
    with open(path, 'w') as f:
        json.dump(_jsonable(payload), f)
    return path


def load(path):
    with open(path) as f:
        d = json.load(f)
    if d.get('format') != 'edpscan':
        raise ValueError('%s is not an .edpscan file' % path)
    sd = dict(d['settings'])
    sd.setdefault('cov_mode', 'data')       # files before 2026-12-22 were fitted with data-loaded covariances
    st = Settings(**sd)
    mins = []
    for m in d['minima']:
        m = dict(m)
        m['g'] = np.asarray(m['g'], float)
        m['H'] = None if m.get('H') is None else np.asarray(m['H'], float)
        mins.append(Minimum(**m))
    kin = d['kin']
    for k in kin:
        for key in ('a', 'c'):
            if k.get(key) is not None:
                k[key] = np.asarray(k[key], float)
    return ScanResult(settings=st, dataset=d['dataset'], q=np.asarray(d['q']), r=np.asarray(d['r']),
                      e=np.asarray(d['e']), dz=d['dz'], span=d['span'],
                      patterson_z=np.asarray(d['patterson_z']), patterson_G=np.asarray(d['patterson_G']),
                      kin=kin, minima=mins, accepted=d['accepted'], reps=d['reps'], audit=d['audit'],
                      warnings=d['warnings'], timings=d['timings'], nu=d.get('nu', 0),
                      C=None if d.get('C') is None else np.asarray(d['C'], float),
                      cov_info=d.get('cov_info'))


def default_path(dataset_path):
    base, _ = os.path.splitext(dataset_path)
    return base + '.edpscan'


def export_profiles(res, path, z=None, which='reps'):
    """Text table: z, then rho(z) (and band columns) for each representative."""
    from .grid import Grid
    idx = res.reps if which == 'reps' else res.accepted
    if z is None:
        L = max(res.minima[i].K * res.minima[i].dz for i in idx) if idx else 40.0
        z = np.arange(-20.0, L + 20.0, 0.25)
    cols = [z]
    names = ['z(A)']
    for n, i in enumerate(idx):
        m = res.minima[i]
        gr = Grid(m.K, m.dz, res.settings.rho_top, res.settings.rho_bottom, sig_hi=res.settings.sig_hi,
                  E=res.settings.E)
        cols.append(gr.profile(m.g, m.sigma, z=z))
        names.append('rho_%d(chi2/N=%.3f)' % (n, m.chi2 / len(res.q)))
    np.savetxt(path, np.column_stack(cols), header='\t'.join(names), delimiter='\t')
    return path
