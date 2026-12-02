"""#374 on the real NX school series (2025dec, 20251211 scans 15-21, DPPC on water).
A: each join of the measured series under each fitter.
B: semi-synthetic Monte Carlo on this series' layout: its own Qz grids and per-point errors, a smooth truth
   fitted to its stitched curve, the scans' levels set to the fitted factors; scored as mc374.py.
usage: real374.py <LSS_Reader2> <real_perscan.npz> A|B [draws] [nboot]"""
import sys, os, warnings, json, time
import numpy as np
from multiprocessing import Pool

ROOT = sys.argv[1]; NPZ = sys.argv[2]
HERE = os.path.dirname(os.path.abspath(__file__))
FITTERS = ('guard', 'boot2', 'boot3')


def setup():
    sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
    warnings.filterwarnings('ignore')
    from lss_core import patching, uncertainty
    import remedies
    remedies.init(patching, uncertainty)
    return remedies, patching


def load():
    z = np.load(NPZ)
    order = sorted(z.files, key=int)
    return order, {k: np.asarray(z[k], float)[:, :3] for k in order}


def fitters(remedies, nboot):
    return {'guard': remedies.guard, 'ma': remedies.ma, 'boot': remedies.make_boot(nboot),
            'ma_boot': remedies.make_ma_boot(nboot), 'ma2': remedies.ma2,
            'ma2_boot': remedies.make_ma2_boot(nboot), 'boot2': remedies.make_boot(nboot, 'guard'),
            'boot2n': remedies.make_boot(nboot, 'guard', inflate=False),
            'boot3': remedies.make_boot3()}


def truth_model():
    """Smooth truth from the guard's stitched real curve: a weighted smoothing spline in ln(R/R_F)."""
    from scipy.interpolate import UnivariateSpline
    remedies, P = setup()
    order, ps = load()
    scans = [P.Scan(*ps[k].T) for k in order]
    res = P.chain(scans)
    st = res.stitch(scans, merge='coincident')
    q, y, s = st.q, st.y, st.sigma_meas
    ok = y > 0
    L = np.log(y[ok] / P.fresnel(q[ok]))
    w = (y[ok] / s[ok])
    w = np.minimum(w, 200.0)        # do not let the brightest points pin the spline
    sp = UnivariateSpline(q[ok], L, w=w, s=ok.sum())
    chi = np.sum(((np.exp(sp(q) ) * P.fresnel(q) - y) / s) ** 2) / len(q)
    return order, ps, res.phi, sp, chi


def draw(args):
    fname, seed, nboot = args
    remedies, P = setup()
    from lss_core import covariance_export as ce
    order, ps, phi_true, sp, _ = TRUTH
    rng = np.random.default_rng(10_000 + seed)
    per = {}
    for m, k in enumerate(order):
        q, y, s = ps[k].T
        mu = np.exp(sp(q)) * P.fresnel(q) * np.exp(-phi_true[m])      # on the scan's own scale
        vk = s ** 2 / np.maximum(np.abs(y), s)                          # the real point's variance law
        v = vk * mu
        yy = mu + rng.standard_normal(len(q)) * np.sqrt(v)
        ss = np.sqrt(vk * np.maximum(np.abs(yy), np.sqrt(v)))
        per[k] = np.column_stack([q, yy, ss])
    try:
        cd = ce.joint_covdata(per, order, fitter=fitters(remedies, nboot)[fname])
    except Exception:
        return None
    t = np.exp(sp(cd.x)) * P.fresnel(cd.x)
    d = np.log(np.abs(cd.y)) - np.log(t)
    good = cd.y > 0
    C = cd.covariance('log')
    Cg = C[np.ix_(good, good)]
    phi = np.log(np.array(cd.provenance['fac'], float))
    js = cd.provenance['joins']
    return dict(chi2=float(d[good] @ np.linalg.solve(Cg, d[good])), n=int(good.sum()),
                phi_res=(phi - phi_true).tolist(), phi_sd=np.sqrt(np.diag(cd.Sigma)).tolist(),
                step_res=[j['delta'] - dt for j, dt in zip(js, np.diff(phi_true))], step_err=[j['err'] for j in js],
                rung=['%d,%d' % (j['order'], j['n_ext']) for j in js])


def _init_truth():
    global TRUTH
    TRUTH = truth_model()


if __name__ == '__main__':
    part = sys.argv[3]
    if part == 'A':
        remedies, P = setup()
        order, ps = load()
        scans = [P.Scan(*ps[k].T, label='S%s' % k) for k in order]
        F = fitters(remedies, int(sys.argv[5]) if len(sys.argv) > 5 else 400)
        out = {}
        for fn in FITTERS:
            res = P.chain(scans, fitter=F[fn])
            out[fn] = dict(phi=res.phi.tolist(), phi_sd=np.sqrt(np.diag(res.Sigma)).tolist(),
                           joins=[dict(delta=j.delta, err=j.err, err_counting=j.err_counting, order=j.order,
                                       n_ext=j.n_ext, chi2_dof=j.chi2 / max(j.dof, 1), p=j.p_chi2, flags=j.flags)
                                  for j in res.joins])
        print('step error %, final candidates:          guard  boot2  boot3')
        for m in range(len(order) - 1):
            print('  join %d %s->%s  rung (%d,%d) p %.2f     %6.3f  %6.3f  %6.3f' % (m + 1, order[m], order[m + 1],
                  out['guard']['joins'][m]['order'], out['guard']['joins'][m]['n_ext'], out['guard']['joins'][m]['p'],
                  *[100 * out[fn]['joins'][m]['err'] for fn in ('guard', 'boot2', 'boot3')]))
        for m in []:
            g = out['guard']['joins'][m]
            e = {fn: 100 * out[fn]['joins'][m]['err'] for fn in FITTERS}
            sh = (out['ma2']['joins'][m]['delta'] - g['delta']) / g['err']
            print('%d   %s->%s   (%d,%d)      %5.2f   %.2f  |              %6.3f  %6.3f  %6.3f  %6.3f  %6.3f  %6.3f |  %+.2f  %s'
                  % (m + 1, order[m], order[m + 1], g['order'], g['n_ext'], g['chi2_dof'], g['p'],
                     e['guard'], e['boot'], e['ma'], e['ma_boot'], e['ma2'], e['ma2_boot'], sh,
                     out['ma2']['joins'][m]['flags']))
        print('\nsqrt(Sigma_mm) %, scan by scan:')
        for fn in FITTERS:
            print('  %-8s' % fn, ' '.join('%6.3f' % (100 * v) for v in out[fn]['phi_sd']))
        json.dump(out, open(os.path.join(HERE, 'real374_A.json'), 'w'), indent=1)
    else:
        draws = int(sys.argv[4]); nboot = int(sys.argv[5])
        _init_truth()
        order, ps, phi_true, sp, chi = TRUTH
        print('truth spline: chi2/N of the real stitched curve about it %.2f' % chi, flush=True)
        sys.path.insert(0, HERE)
        from mc374 import summarise
        out = {}
        with Pool(max(1, os.cpu_count() - 1), initializer=_init_truth) as pool:
            for fn in FITTERS:
                t0 = time.time()
                res = pool.map(draw, [(fn, s, nboot) for s in range(draws)], chunksize=4)
                ok = [r for r in res if r is not None]
                sm = summarise(ok)
                sm['fails'] = len(res) - len(ok); sm['seconds'] = round(time.time() - t0, 1)
                import collections
                sm['rungs'] = [dict(collections.Counter(r['rung'][m] for r in ok).most_common(4))
                               for m in range(len(order) - 1)]
                out[fn] = sm
                print(fn, json.dumps({k: (round(v, 3) if isinstance(v, float) else
                                          [round(u, 3) if isinstance(u, float) else u for u in v]
                                          if isinstance(v, list) else v) for k, v in sm.items()}), flush=True)
                json.dump(out, open(os.path.join(HERE, 'real374_B.json'), 'w'), indent=1)
