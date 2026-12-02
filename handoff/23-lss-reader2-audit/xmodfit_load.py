"""Contract tests 5 (oracle) and 6 (loads in XModFit) for LSS_Reader2 output, run outside both repos."""
import sys, os, warnings
import numpy as np

LSS, XMF, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, LSS)
sys.path.insert(0, os.path.join(LSS, 'tests'))
warnings.filterwarnings('ignore')
from lss_core import covariance_export as ce  # noqa
from synthetic import xrr, xrr_scans as xs  # noqa
sys.path.append(XMF)
sys.path.append(os.path.join(XMF, 'tests'))
import covariance_core as cc  # noqa
import lss_reference as ref  # noqa

os.makedirs(OUT, exist_ok=True)
bl = xs.Beamline(**xs.REAL_MONITOR)
plans = {'standard4': lambda: xs.standard_plan(4), 'staggered4': lambda: xs.standard_plan(4, grid='staggered'),
         'nx_like': xs.nx_like_plan, 'reach_back': xs.reaching_back_plan}
for pname, plan in plans.items():
    r = xs.measure(xrr.film(25.0, 0.39, 3.5), plan(), beamline=bl, seed=3, errors='counting+monitor')
    for method in ('joint', 'legacy', 'corrected', 'stitched'):
        for nf in (None, 0.97):
            if method in ('joint', 'legacy'):
                cd = ce.tracked_chain(r.per_scan, r.order, method=method).covdata('legacy')
            elif method == 'corrected':
                cd = ce.corrected_chain(r.per_scan, r.order).covdata('total')
            else:
                cd = ce.joint_covdata(r.per_scan, r.order)
            refc, rrfc = ce.finish(cd, 0.0217, 0.0003, nf, True)
            name = os.path.join(OUT, '%s_%s_%s' % (pname, method, 'nf' if nf else 'plain'))
            paths = ce.save(name, refc, rrfc)
            msgs = []
            for tag in ('ref', 'rrf'):
                c = cc.load_covariance(name + '_%s.cov.json' % tag)
                d = np.loadtxt(name + '_%s.txt' % tag)
                p = c.match_problems(d[:, 0], d[:, 1])
                if p:
                    msgs.append('%s: %s' % (tag, p))
            print(pname, method, 'nf' if nf else 'plain', 'OK' if not msgs else msgs)
    # oracle (contract test 5) for the corrected chain: XModJointFit's lss_reference (linear error interp)
    scans = [dict(x=r.per_scan[k][:, 0], y=r.per_scan[k][:, 1], sigma=r.per_scan[k][:, 2]) for k in r.order]
    o = ref.reduce(scans)
    tc = ce.corrected_chain(r.per_scan, r.order)
    same_x = len(o['x']) == len(tc.data) and np.allclose(o['x'], tc.data[:, 0], rtol=0, atol=0)
    if same_x:
        rel = lambda a, b: float(np.max(np.abs(np.asarray(a) - np.asarray(b)) / np.maximum(np.abs(np.asarray(b)), 1e-300)))
        print(pname, 'oracle: x exact', same_x, 'W exact', np.array_equal(o['weights'], tc.W),
              'y rel', '%.2g' % rel(tc.data[:, 1], o['y']), 'sigma_meas rel', '%.2g' % rel(tc.sigma_meas, o['sigma_meas']),
              'Sigma maxabs diff', '%.2g' % float(np.max(np.abs(tc.Sigma - o['Sigma']))),
              'fac rel', '%.2g' % rel([j.fac for j in tc.joins], o['fac'][1:]))
    else:
        print(pname, 'oracle: merged x differs', len(o['x']), len(tc.data))
