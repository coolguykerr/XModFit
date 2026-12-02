"""Monte Carlo test of the #374 remedies on LSS_Reader2's synthetic plans, through the stitched export
(``covariance_export.joint_covdata`` with a custom ``fitter``). Acceptance of #374: factor pull SD in
[0.95, 1.05]; full-covariance chi2/N in [0.97, 1.03].
usage: mc374.py <LSS_Reader2> <seeds> <plan,plan,...> <fitter,fitter,...> [nboot]"""
import sys, os, warnings, json, time
import numpy as np
from multiprocessing import Pool

ROOT = sys.argv[1]
HERE = os.path.dirname(os.path.abspath(__file__))


def setup():
    sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, 'tests')); sys.path.insert(0, HERE)
    warnings.filterwarnings('ignore')
    from lss_core import patching, uncertainty
    import remedies
    remedies.init(patching, uncertainty)
    return remedies


def one(args):
    plan, fname, seed, nboot = args
    remedies = setup()
    from lss_core import covariance_export as ce
    from synthetic import xrr, xrr_scans as xs
    plans = {'nx_like': xs.nx_like_plan, 'standard4': lambda: xs.standard_plan(4),
             'standard5': lambda: xs.standard_plan(5), 'staggered4': lambda: xs.standard_plan(4, grid='staggered'),
             'reach_back': xs.reaching_back_plan}
    fitters = {'guard': remedies.guard, 'ma': remedies.ma, 'boot': remedies.make_boot(nboot),
               'ma_boot': remedies.make_ma_boot(nboot), 'ma2': remedies.ma2,
            'ma2_boot': remedies.make_ma2_boot(nboot), 'boot2': remedies.make_boot(nboot, 'guard'),
            'boot2n': remedies.make_boot(nboot, 'guard', inflate=False),
            'boot3': remedies.make_boot3()}
    r = xs.measure(xrr.film(25.0, 0.39, 3.5), plans[plan](), beamline=xs.Beamline(**xs.REAL_MONITOR), seed=seed,
                   errors='counting+monitor')
    try:
        cd = ce.joint_covdata(r.per_scan, r.order, fitter=fitters[fname])
    except Exception as e:
        return None
    s = r.true_scales(); s0 = s[r.order[0]]
    tru = np.log([s[k] / s0 for k in r.order])
    t = r.truth(cd.x) / s0
    d = np.log(cd.y) - np.log(t)
    C = cd.covariance('log')
    phi = np.log(np.array(cd.provenance['fac'], float))
    js = cd.provenance['joins']
    return dict(x=cd.x.tolist(), chi2=float(d @ np.linalg.solve(C, d)), n=len(d),
                phi_res=(phi - tru).tolist(), phi_sd=np.sqrt(np.diag(cd.Sigma)).tolist(),
                step_res=[j['delta'] - dt for j, dt in zip(js, np.diff(tru))], step_err=[j['err'] for j in js],
                diag_res=(d ** 2 / np.diag(C)).tolist())


def summarise(res):
    res = [r for r in res if r is not None]
    n = res[0]['n']
    PR = np.array([r['phi_res'] for r in res]); PS = np.array([r['phi_sd'] for r in res])
    SR = np.array([r['step_res'] for r in res]); SE = np.array([r['step_err'] for r in res])
    chi = np.array([r['chi2'] / r['n'] for r in res])
    return dict(draws=len(res), N=n, chi2_per_N=float(chi.mean()),
                phi_pull_sd=[float(v) for v in np.std(PR[:, 1:] / PS[:, 1:], 0)],
                phi_pull_mean=[float(v) for v in np.mean(PR[:, 1:] / PS[:, 1:], 0)],
                step_pull_sd=[float(v) for v in np.std(SR / SE, 0)],
                step_emp_sd=[float(v) for v in np.std(SR, 0)], step_err_mean=[float(v) for v in SE.mean(0)],
                step_bias_over_sd=[float(v) for v in SR.mean(0) / SR.std(0)])


if __name__ == '__main__':
    seeds = int(sys.argv[2]); plans = sys.argv[3].split(','); fns = sys.argv[4].split(',')
    nboot = int(sys.argv[5]) if len(sys.argv) > 5 else 200
    out_path = os.path.join(HERE, 'mc374_out.json')
    out = json.load(open(out_path)) if os.path.exists(out_path) else {}
    with Pool(max(1, os.cpu_count() - 1)) as pool:
        for plan in plans:
            for fn in fns:
                t0 = time.time()
                res = pool.map(one, [(plan, fn, s, nboot) for s in range(seeds)], chunksize=4)
                sm = summarise(res); sm['seconds'] = round(time.time() - t0, 1); sm['nboot'] = nboot
                out['%s/%s' % (plan, fn)] = sm
                print(plan, fn, json.dumps({k: (round(v, 3) if isinstance(v, float) else
                                                [round(u, 3) for u in v] if isinstance(v, list) else v)
                                            for k, v in sm.items()}), flush=True)
                json.dump(out, open(out_path, 'w'), indent=1)
