"""#374 diagnosis: per-join step pulls on synthetic plans, split by the guard's chosen rung,
and the same with the rung fixed (no selection). Read-only use of LSS_Reader2."""
import sys, os, warnings, json, time, collections
import numpy as np
ROOT = sys.argv[1]
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, 'tests'))
warnings.filterwarnings('ignore')
from lss_core import patching as P
from synthetic import xrr, xrr_scans as xs

SEEDS = int(sys.argv[2]) if len(sys.argv) > 2 else 400
PLAN = sys.argv[3] if len(sys.argv) > 3 else 'nx_like'
PLANS = {'nx_like': xs.nx_like_plan, 'standard4': lambda: xs.standard_plan(4),
         'standard5': lambda: xs.standard_plan(5), 'staggered4': lambda: xs.standard_plan(4, grid='staggered'),
         'reach_back': xs.reaching_back_plan}
bl = xs.Beamline(**xs.REAL_MONITOR)
rows = []
t0 = time.time()
for seed in range(SEEDS):
    r = xs.measure(xrr.film(25.0, 0.39, 3.5), PLANS[PLAN](), beamline=bl, seed=seed, errors='counting+monitor')
    scans = [P.Scan(*np.asarray(r.per_scan[k], float)[:, :3].T) for k in r.order]
    s = r.true_scales(); tru = np.log([s[k] / s[r.order[0]] for k in r.order])
    dtrue = np.diff(tru)
    for m in range(1, len(scans)):
        a, b = scans[m - 1], scans[m]
        g = P.joint_factor(a, b)
        row = dict(seed=seed, join=m, order=g.order, n_ext=g.n_ext, d=g.delta - dtrue[m - 1], err=g.err,
                   errc=g.err_counting)
        rungs = {}
        for (o, e) in P.guard_ladder(a, b):
            try:
                rf = P.rung_fit(a, b, o, e)
            except Exception:
                continue
            rungs['%d,%d' % (o, e)] = (rf.delta - dtrue[m - 1], rf.err, rf.chi2, rf.dof)
        row['rungs'] = rungs
        rows.append(row)
print('time %.1f s' % (time.time() - t0), flush=True)

for m in sorted({r['join'] for r in rows}):
    R = [r for r in rows if r['join'] == m]
    d = np.array([r['d'] for r in R]); e = np.array([r['err'] for r in R])
    print('\njoin %d: guard pull SD %.3f  mean %.3f  (emp SD %.4g, mean err %.4g)' %
          (m, np.std(d / e), np.mean(d / e), np.std(d), np.mean(e)))
    cnt = collections.Counter('%d,%d' % (r['order'], r['n_ext']) for r in R)
    for k, n in cnt.most_common():
        sub = [r for r in R if '%d,%d' % (r['order'], r['n_ext']) == k]
        dd = np.array([r['d'] for r in sub]); ee = np.array([r['err'] for r in sub])
        print('   chosen %-5s n=%3d  pull SD %.3f mean %+.3f' % (k, n, np.std(dd / ee), np.mean(dd / ee)))
    # fixed rungs, no selection
    keys = sorted({k for r in R for k in r['rungs']}, key=lambda s: (-int(s.split(',')[1]), int(s.split(',')[0])))
    for k in keys:
        v = np.array([r['rungs'][k] for r in R if k in r['rungs']])
        if len(v) < 50:
            continue
        print('   fixed  %-5s n=%3d  pull SD %.3f mean %+.3f  emp SD %.4g mean err %.4g' %
              (k, len(v), np.std(v[:, 0] / v[:, 1]), np.mean(v[:, 0] / v[:, 1]), np.std(v[:, 0]), np.mean(v[:, 1])))
json.dump(rows, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'diag374_%s.json' % PLAN), 'w'))
