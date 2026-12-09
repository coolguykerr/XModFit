"""Homometric pipeline (xrr.py stages A-D) under three error treatments.

GLS is folded in by whitening: the data become L^-1 y with unit errors, and every forward
model the pipeline calls (kinematic and Parratt) is wrapped to return L^-1 R(q) on the fit
window. Because whitening is linear, the pipeline's own analytic yscale profile becomes the
GLS one and its Fisher matrix becomes J^T C^-1 J, with no change to the pipeline's logic.
"""
import sys, io, contextlib, json
import numpy as np
import os
# xrr.py is the homometric pipeline (the xrr-homometric-pipeline skill's scripts/xrr.py); it is not vendored here.
SK = os.environ.get('XRR_PIPELINE_DIR')
if not SK:
    raise ImportError("set XRR_PIPELINE_DIR to the folder holding the pipeline's xrr.py")
sys.path.insert(0, SK)
import xrr
import engine as E

xrr.RHO_HI = 0.60                     # the same density ceiling as the XModFit fits
LAM = xrr.LAM

def parratt_vec(q, lam, d, rho, beta):
    """Vectorised copy of xrr.parratt_py (same recursion, same conventions)."""
    q = np.asarray(q, float); d = np.asarray(d, float); rho = np.asarray(rho, float); beta = np.asarray(beta, float)
    f1 = 16.0 * np.pi * 2.818e-5; f2 = -32.0 * np.pi ** 2 / lam ** 2
    Nl = len(d); r = np.zeros(len(q), complex)
    for it in range(1, Nl):
        i = Nl - it
        k1 = np.sqrt(q ** 2 - f1 * (rho[i - 1] - rho[0]) + 1j * f2 * beta[i - 1])
        k2 = np.sqrt(q ** 2 - f1 * (rho[i] - rho[0]) + 1j * f2 * beta[i])
        X = (k1 - k2) / (k1 + k2)
        fact = np.exp(1j * k2.real * d[i]) * np.exp(-k2.imag * d[i])
        r = (X + r * fact) / (1.0 + X * r * fact)
    return np.abs(r) ** 2

def sld_vec(d, y, sigma, x):
    from scipy.special import erf
    x = np.asarray(x, float); s = np.zeros_like(x)
    for i in range(len(d) - 1):
        pos = np.sum(d[:i + 1])
        s += erf((x - pos) / sigma[i + 1] / np.sqrt(2)) * (y[i + 1] - y[i])
    return np.maximum((s + y[0] + y[-1]) / 2, 0)

def calcProfile_vec(d, rho, mu, sig, dz):
    d = np.array(d); sig = np.array(sig)
    maxsig = max(abs(np.max(sig[1:])), 3)
    Nl = int((np.sum(d[:-1]) + 10 * maxsig) / dz)
    hs = (np.sum(d[:-1]) + 10 * maxsig) / 2 / Nl
    z = np.linspace(-5 * maxsig + hs, np.sum(d[:-1]) + 5 * maxsig - hs, Nl)
    dd = np.append(np.diff(z), np.diff(z)[-1])
    return z, dd, sld_vec(d, rho, sig, z), sld_vec(d, mu, sig, z)

xrr.parratt_py = parratt_vec
xrr.calcProfile = calcProfile_vec
_kin0, _par0 = xrr.kin_RoRF, xrr.parratt_RoRF

QBASE = None          # the window's nominal q; set by run()

def _rf(qq):
    return parratt_vec(qq, LAM, (0.0, 1.0), (E.RT, E.RB), (0.0, 0.0))

def set_whitening(L, n):
    """Wrap both forward models (on length-n inputs) so that
    1. qoff follows XModFit's convention: data are R/R_F(q_nominal), so a q offset gives
       R(q+qoff)/R_F(q), not R/R_F evaluated at q+qoff (xrr's own convention);
    2. with L given, the model is whitened, L^-1 R."""
    from scipy.linalg import solve_triangular
    def wrap(f0):
        def f(qq, *a):
            R = f0(qq, *a)
            if len(R) != n:
                return R
            dq = float(qq[0] - QBASE[0])
            if abs(dq) > 0:
                R = R * _rf(qq) / _rf(QBASE)
            return solve_triangular(L, R, lower=True) if L is not None else R
        return f
    xrr.kin_RoRF, xrr.parratt_RoRF = wrap(_kin0), wrap(_par0)

def unwrap():
    xrr.kin_RoRF, xrr.parratt_RoRF = _kin0, _par0

def phase_deficit(g):
    g = np.trim_zeros(np.asarray(g, float), 'b')
    if len(g) < 2 or abs(g[0]) < 1e-12:
        return np.nan
    r = np.roots(g[::-1])
    return float(abs(g[-1]) * np.prod(np.maximum(np.abs(r), 1.0)) / abs(g[0]))

def write_window(path, y, s, win):
    np.savetxt(path, np.c_[E.q[win], y[win], s[win]])

def run(treat, N, win, workdir, rt=E.RT, rb=E.RB, npolish=8):
    """treat: 'old' (old file, sigma_old), 'diag' (new file, sigma_new), 'gls' (new file, C)."""
    y = E.old[:, 1] if treat == 'old' else E.new[:, 1]
    s = E.old[:, 2] if treat == 'old' else E.new[:, 2]
    path = '%s/%s_win.rrf' % (workdir, 'old' if treat == 'old' else 'new')
    write_window(path, y, s, win)
    with contextlib.redirect_stdout(io.StringIO()):
        pat = xrr.resolve_patterson(path)
    global QBASE
    qq, L, dz = pat['q'], pat['span'], pat['dz']
    QBASE = qq.copy()
    assert np.allclose(qq, E.q[win])
    n = len(qq)
    if treat == 'gls':
        from scipy.linalg import cholesky, solve_triangular
        Lc = cholesky(E.build_C(E.new[:, 1])[np.ix_(win, win)], lower=True)
        r_, e_ = solve_triangular(Lc, y[win], lower=True), np.ones(n)
        set_whitening(Lc, n)
    else:
        r_, e_ = y[win], s[win]
        set_whitening(None, n)
    try:
        basin0 = xrr.scan_basin(qq, r_, e_, N, L, dz, rt, rb, kind='kin')
        out = []
        for _, th0, _, _ in basin0[:npolish]:
            try:
                thp, ssr, ys, qo = xrr.refine_spanbounded(qq, r_, e_, th0, N, L, rt, rb, kind='parratt', nfev=400,
                                                          span_lo=xrr.SPAN_LO, span_hi=xrr.SPAN_HI, rho_hi=xrr.RHO_HI)
            except Exception:
                continue
            if not np.isfinite(ssr):
                continue
            bad, flags = xrr.on_boundary(thp, N, L, rt, rb)
            zpos, rbx, sg, span = xrr._unpack_sb(thp, N)
            rail = [i for i in range(N) if abs(rbx[i] - xrr.RHO_HI) < 2e-3]
            ev, V = xrr.fim_full(qq, e_, thp, N, rt, rb, kind='parratt')
            soft = int(np.sum(ev < 1e-2 * ev[0]))
            try:
                mem, g, sgg, m = xrr.homometric_family(thp, N, dz, rt, rb)
                phys = xrr.physical_members(mem, rt, dz, rho_hi=0.62)
                Ds = [phase_deficit(gg) for gg in phys]
                D = phase_deficit(g)
            except Exception as ex:
                mem, phys, m, D, Ds, g = [], [], 0, np.nan, [], None
            out.append(dict(chi2=float(ssr), th=thp.tolist(), zpos=zpos.tolist(), rho=rbx.tolist(), sigma=float(sg),
                            span=float(span), yscale=float(ys), qoff=float(qo), boundary=flags, railed=rail,
                            nsoft=soft, fam=len(mem), fam_phys=len(phys), m=int(m), D=D,
                            Drange=[float(np.nanmin(Ds)), float(np.nanmax(Ds))] if Ds else None,
                            g=None if g is None else g.tolist()))
        out.sort(key=lambda c: c['chi2'])
        uniq = []
        for c in out:
            if not any(abs(c['chi2'] - u['chi2']) < 0.05 * u['chi2'] * 0.02 + 0.2 and
                       np.allclose(c['zpos'], u['zpos'], atol=0.5) for u in uniq):
                uniq.append(c)
    finally:
        unwrap()
    return dict(treat=treat, N=N, n=n, span=float(L), dz=float(dz), res=float(pat['res']),
                peaks=np.round(pat['zpk'], 2).tolist(), cands=uniq)

def run_all(wd):
    import time
    win = E.q >= 0.03
    res = {}
    for N in (2, 3):
        for t in ('old', 'diag', 'gls'):
            t0 = time.time()
            r = run(t, N, win, wd)
            res['%s_N%d' % (t, N)] = r
            print('== %s N=%d  span %.1f dz %.2f  peaks %s  (%.0fs)' % (t, N, r['span'], r['dz'], r['peaks'], time.time() - t0))
            for c in r['cands'][:6]:
                d = np.diff(c['zpos'])
                print('   chi2 %7.2f  d=%s rho=%s sig %.2f ys %.3f qoff %+.4f  soft %d  fam %d (phys %d, m=%d) D %.2f %s rail %s'
                      % (c['chi2'], np.round(d, 2), np.round(c['rho'], 3), c['sigma'], c['yscale'], c['qoff'], c['nsoft'],
                         c['fam'], c['fam_phys'], c['m'], c['D'], c['boundary'], c['railed']))
            sys.stdout.flush()
    json.dump(res, open(wd + '/pipe_results.json', 'w'), indent=1, default=float)
    return res

if __name__ == '__main__':
    run_all(sys.argv[1])
