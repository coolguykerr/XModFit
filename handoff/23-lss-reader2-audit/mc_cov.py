"""Monte Carlo audit of LSS_Reader2's exported stitching covariance (read-only use of its code).

For each method and plan: draw synthetic scans with known truth, reduce with the method, and test
whether the exported covariance describes the actual error of the stitched curve (on the anchor's
scale, before normalisation, so no free parameter is needed).
"""
import sys, os, warnings, json
import numpy as np

ROOT = sys.argv[1]
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'tests'))
warnings.filterwarnings('ignore')
from lss_core import covariance_export as ce  # noqa
from synthetic import xrr, xrr_scans as xs  # noqa

SEEDS = int(sys.argv[2]) if len(sys.argv) > 2 else 300
TRUTH = (25.0, 0.39, 3.5)
PLANS = {
    'standard4': lambda: xs.standard_plan(4),
    'staggered4': lambda: xs.standard_plan(4, grid='staggered'),
    'nx_like': xs.nx_like_plan,
    'reach_back': xs.reaching_back_plan,
}
METHODS = ('joint', 'legacy', 'corrected', 'stitched')


def reduce(r, method):
    if method in ('joint', 'legacy'):
        return ce.tracked_chain(r.per_scan, r.order, method=method).covdata('legacy')
    if method == 'corrected':
        return ce.corrected_chain(r.per_scan, r.order).covdata('total')
    return ce.joint_covdata(r.per_scan, r.order)


out = {}
bl = xs.Beamline(**xs.REAL_MONITOR)
for pname, plan in PLANS.items():
    for method in METHODS:
        D, Cs, F, T, M, PHI, SIG = [], [], [], [], [], [], []
        x0 = None
        fails = 0
        for seed in range(SEEDS):
            r = xs.measure(xrr.film(*TRUTH), plan(), beamline=bl, seed=seed, errors='counting+monitor')
            try:
                cd = reduce(r, method)
            except Exception as e:
                fails += 1
                continue
            s = r.true_scales()
            s0 = s[r.order[0]]
            t = r.truth(cd.x) / s0
            if x0 is None:
                x0 = cd.x.copy()
            if len(cd.x) != len(x0) or not np.allclose(cd.x, x0):
                fails += 1
                continue
            d = np.log(cd.y) - np.log(t)
            C = cd.covariance('log')
            D.append(d)
            Cs.append(C)
            F.append((cd.y - t) / cd.error_column())
            T.append((cd.y - t) / cd.sigma_total())
            M.append((cd.y - t) / cd.sigma_meas)
            # scan-level log-scale truth vs estimate: phi_m = ln(fac_m) estimated; truth ln(s_m/s0)
            fac = np.array(cd.provenance.get('fac', [np.nan]), float)
            tru = np.array([s[k] / s0 for k in r.order])
            PHI.append(np.log(fac) - np.log(tru))
            SIG.append(np.sqrt(np.clip(np.diag(cd.Sigma), 0, None)))
        D = np.array(D); n = D.shape[1]
        chi_full = np.array([d @ np.linalg.solve(C, d) for d, C in zip(D, Cs)])
        Cmean = np.mean(Cs, axis=0)
        Cemp = np.cov(D.T)
        # whitened with the mean model covariance
        L = np.linalg.cholesky(Cmean)
        Z = np.linalg.solve(L, D.T).T
        Zc = np.cov(Z.T)
        ev = np.linalg.eigvalsh(Zc)
        bias = D.mean(0) / np.sqrt(np.diag(Cmean))
        PHI = np.array(PHI); SIG = np.array(SIG)
        with np.errstate(invalid='ignore', divide='ignore'):
            phipull = PHI / SIG
        res = dict(N=n, seeds=len(D), fails=fails,
                   chi2_full_per_N=float(chi_full.mean() / n),
                   chi2_full_var_over_2N=float(chi_full.var() / (2 * n)),
                   chi2_filecol_per_N=float(np.mean(np.sum(np.array(F) ** 2, 1)) / n),
                   chi2_total_per_N=float(np.mean(np.sum(np.array(T) ** 2, 1)) / n),
                   chi2_meas_per_N=float(np.mean(np.sum(np.array(M) ** 2, 1)) / n),
                   empvar_over_model_diag_median=float(np.median(np.diag(Cemp) / np.diag(Cmean))),
                   empvar_over_model_diag_min=float(np.min(np.diag(Cemp) / np.diag(Cmean))),
                   empvar_over_model_diag_max=float(np.max(np.diag(Cemp) / np.diag(Cmean))),
                   whitened_eig_max=float(ev.max()), whitened_eig_min=float(ev.min()),
                   whitened_top3=[float(v) for v in ev[-3:]],
                   bias_absmax_sigma=float(np.max(np.abs(bias))),
                   bias_rms_sigma=float(np.sqrt(np.mean(bias ** 2))),
                   phi_pull_sd=[float(v) for v in np.nanstd(phipull, 0)],
                   phi_pull_mean=[float(v) for v in np.nanmean(phipull, 0)],
                   phi_sd_emp=[float(v) for v in PHI.std(0)],
                   phi_sd_model=[float(v) for v in SIG.mean(0)])
        out['%s/%s' % (pname, method)] = res
        print(pname, method, json.dumps({k: (round(v, 3) if isinstance(v, float) else
                                            [round(u, 3) for u in v] if isinstance(v, list) else v)
                                        for k, v in res.items()}), flush=True)
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'mc_cov_out.json'), 'w'), indent=1)
