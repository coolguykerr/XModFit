import sys, os, time, warnings, numpy as np
sys.path.insert(0, 'lss2'); sys.path.insert(0, 't374'); warnings.filterwarnings('ignore')
from lss_core import patching as P, uncertainty as U, covariance_export as ce
import remedies as R; R.init(P, U)
z = np.load('t374/real_perscan.npz'); order = sorted(z.files, key=int)
scans = [P.Scan(*np.asarray(z[k], float)[:, :3].T) for k in order]
per = {k: np.asarray(z[k], float)[:, :3] for k in order}
def t(f, n=3):
    best = 1e9
    for _ in range(n):
        t0 = time.perf_counter(); f(); best = min(best, time.perf_counter() - t0)
    return best
print('one joint_factor (guard) per join, ms:', ['%.1f' % (1e3 * t(lambda: P.joint_factor(scans[m-1], scans[m]), 20)) for m in range(1, 7)])
print('one _fit_once (4,2), ms: %.2f' % (1e3 * t(lambda: P.rung_fit(scans[0], scans[1], 4, 2), 50)))
print('guard chain, 6 joins: %.3f s' % t(lambda: P.chain(scans)))
print('legacy-merge tracked chain (window sidecar path): %.3f s' % t(lambda: ce.tracked_chain(per, [int(k) for k in order] if False else order, method='joint')))
for nb in (100, 200, 400):
    f = R.make_boot(nb, 'guard')
    print('boot2 chain nboot=%d: %.2f s' % (nb, t(lambda: P.chain(scans, fitter=f), 1)))
