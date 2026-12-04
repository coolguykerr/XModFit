"""The factors the patch window shows (averaged chain: each scan against the merged curve so far) against those the
stitched output uses (each scan against the previous scan's own points). Run from the lss2 clone."""
import sys, os
import numpy as np
sys.path.insert(0, os.path.join(os.getcwd(), 'tests'))
import synth  # noqa
from lss_core import reflectivity as refl, stitching, covariance_export as ce
from synthetic import xrr, xrr_scans as xs

PLANS = {'nx_like': xs.nx_like_plan, 'standard4': lambda: xs.standard_plan(4),
         'staggered': lambda: xs.standard_plan(4, grid='staggered'), 'reaching_back': xs.reaching_back_plan}
for name, plan in PLANS.items():
    diffs = []
    for seed in range(40):
        r = xs.measure(xrr.film(25.0, 0.39, 3.5), plan(), beamline=xs.Beamline(**xs.REAL_MONITOR), seed=seed,
                       errors='counting+monitor')
        ps, order = r.per_scan, r.order
        data = np.array(ps[order[0]], float)
        win = [1.0]
        for key in order[1:]:
            new = np.array(ps[key], float)
            f, e, note = refl.join_factor(data[:, :3], new[:, :3])
            win.append(f)
            data = stitching.join(data, new, mtype='merge', factor=(f, e))
        cd = ce.joint_covdata(ps, order)
        prov = cd.provenance if hasattr(cd, 'provenance') else None
        fac = np.array(prov['fac']) if prov else None
        sig = np.sqrt(np.diag(np.asarray(cd.Sigma)))
        d = (np.log(np.array(win)) - np.log(fac))
        diffs.append(np.c_[d, sig])
    D = np.array(diffs)        # seeds x K x 2
    K = D.shape[1]
    print('%-14s' % name, ' '.join('scan%d: |dlnf| med %.2f%% max %.2f%%, in sigma med %.2f max %.2f'
                                    % (k, 100 * np.median(abs(D[:, k, 0])), 100 * abs(D[:, k, 0]).max(),
                                       np.median(abs(D[:, k, 0]) / D[:, k, 1]), (abs(D[:, k, 0]) / D[:, k, 1]).max())
                                    for k in range(1, K)))
