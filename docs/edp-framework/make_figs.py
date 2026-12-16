"""Figures for the EDP-framework explainer (edp_framework.tex). Every curve is computed with edpscan
(stock export) on synthetic films or the real TIM scans; nothing is drawn by hand except the
flowchart. Run with the cmc-py39 interpreter: python make_figs.py
"""
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

HERE = os.path.dirname(os.path.abspath(__file__))
STOCK = r'C:\Users\kerr\Documents\GitHub\XModFit-edpscan'
TESTS = os.path.join(STOCK, 'edpscan_tests')
sys.path.insert(0, STOCK); sys.path.insert(0, TESTS)
OUT = os.path.join(HERE, 'figs'); os.makedirs(OUT, exist_ok=True)

from edpscan import grid as GR, parratt as PP, family as FA, exact as EX, results as RS, scan as SC

# palette (dataviz reference instance, light mode; first three validate all-pairs)
C1, C2, C3, C4 = '#257de0', '#f47230', '#00b894', '#6a4ce2'
INK, INK2, GRID = '#191919', '#666666', '#d9d9d9'
plt.rcParams.update({'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9.5, 'legend.fontsize': 8,
                     'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.5, 'lines.linewidth': 1.5,
                     'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
                     'figure.dpi': 150, 'savefig.bbox': 'tight', 'font.family': 'DejaVu Sans'})
RT, RB = 0.0, 0.334


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + '.pdf'))
    fig.savefig(os.path.join(OUT, name + '.png'), dpi=160)
    plt.close(fig)
    print('wrote', name)


def lipid_grid():
    """A lipid-monolayer-like 2-box film on a free-position grid (tails 15 A at 0.30, heads 8.5 A at 0.46)."""
    tg = GR.Grid(2, 1.0, RT, RB)
    tg.zpos = np.array([0.0, 15.0, 23.5]); tg.K = 2
    g = np.array([0.30, 0.16, -0.126])
    return tg, g


def born_rrf(grid, g, sigma, q):
    return grid.kin_rrf(q, g, sigma, 0.0)


# ------------------------------------------------------------------ fig 1: EDP -> R/R_F, Born vs Parratt
def fig_basics():
    tg, g = lipid_grid()
    q = np.linspace(0.005, 0.6, 600)
    z = np.linspace(-15, 45, 600)
    rho = tg.profile(g, 3.0, z=z)
    drho = np.gradient(rho, z)
    qc = PP.q_critical(RT, RB)
    par = tg.parratt_rrf(q, g, 3.0)
    born = born_rrf(tg, g, 3.0, q)
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 2.9))
    ax[0].plot(z, rho, color=C1)
    ax[0].axhline(RB, color=INK2, lw=0.8, ls=':')
    ax[0].text(40, RB + 0.012, 'water 0.334', color=INK2, ha='right', fontsize=8)
    ax[0].text(-13, 0.02, 'air 0', color=INK2, fontsize=8)
    ax[0].text(7.5, 0.31, 'tails', ha='center', color=INK2, fontsize=8)
    ax[0].text(19.2, 0.452, 'heads', ha='center', color=INK2, fontsize=8)
    ax[0].set(xlabel='z (Å)', ylabel=r'$\rho(z)$ (e/Å$^3$)', title='(a) electron-density profile', ylim=(-0.02, 0.5))
    ax[1].plot(z, drho, color=C2)
    ax[1].set(xlabel='z (Å)', ylabel=r"$d\rho/dz$ (e/Å$^4$)", title="(b) its gradient: where the steps are")
    ax[2].semilogy(q, par, color=C1, label='exact (Parratt)')
    ax[2].semilogy(q, born, color=C2, ls='--', label='kinematic (Born)')
    ax[2].axvline(qc, color=INK2, lw=0.8, ls=':')
    ax[2].text(qc * 1.3, 2.5, r'$q_c$', color=INK2)
    ax[2].set(xlabel=r'$q$ (Å$^{-1}$)', ylabel=r'$R/R_F$', title='(c) normalised reflectivity', ylim=(1e-2, 5))
    ax[2].legend(loc='lower center')
    fig.tight_layout()
    save(fig, 'f1_basics')


# ------------------------------------------------------------------ fig 2: Patterson, strongest steps vs film extent
def fig_patterson():
    import homcheck as H
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.1))
    # (a) lipid synthetic
    tg, g = lipid_grid()
    q = np.linspace(0.026, 0.55, 120)
    r = tg.parratt_rrf(q, g, 3.0); e = 0.01 * r
    p = GR.patterson_span(q, r, e)
    k = (p['z'] >= 0) & (p['z'] <= 80)
    ax[0].plot(p['z'][k], p['G'][k] / np.max(np.abs(p['G'][k])), color=C1, label='lipid monolayer (synthetic)')
    # (b) protein film i2
    d, v, st, qd, rd, ed, dz, zr, rho_rec, Krec = H.setup('i2_tim3_1000')
    pd = GR.patterson_span(qd, rd, ed)
    k2 = (pd['z'] >= 0) & (pd['z'] <= 80)
    ax[0].plot(pd['z'][k2], pd['G'][k2] / np.max(np.abs(pd['G'][k2])), color=C2, label='protein film i2 (data)')
    ax[0].axvline(p['span'], color=C1, lw=0.9, ls='--')
    ax[0].axvline(pd['span'], color=C2, lw=0.9, ls='--')
    ax[0].axhline(0.05, color=INK2, lw=0.6, ls=':'); ax[0].axhline(-0.05, color=INK2, lw=0.6, ls=':')
    ax[0].text(31, 0.75, 'outermost peak above\nthe 5 %% lines: %.0f Å' % pd['span'], color=C2, fontsize=8)
    ax[0].text(48, 0.09, 'protein tail: weak, below 5 %', color=C2, fontsize=8)
    ax[0].set(xlabel='z (Å)', ylabel='Patterson G(z) (normalised)', title='(a) Patterson functions', xlim=(0, 80))
    ax[0].legend(loc='lower right')
    zz = np.asarray(zr); rr = np.asarray(rho_rec)
    ax[1].plot(zz - zz[np.argmax(rr > 0.05)], rr, color=C2, label='XLayersPDB fit of i2')
    film = np.flatnonzero((np.abs(rr - RB) > 0.005) & (rr > 0.005))
    z0 = zz[np.argmax(rr > 0.05)]
    a, b = zz[film[0]] - z0, zz[film[-1]] - z0
    ax[1].annotate('', xy=(a, 0.06), xytext=(a + pd['span'], 0.06), arrowprops=dict(arrowstyle='<->', color=C2))
    ax[1].text(a + pd['span'] / 2, 0.075, 'Patterson span %.0f Å' % pd['span'], ha='center', color=C2, fontsize=8)
    ax[1].annotate('', xy=(a, 0.02), xytext=(b, 0.02), arrowprops=dict(arrowstyle='<->', color=INK))
    ax[1].text((a + b) / 2, 0.033, 'film extent %.0f Å' % (b - a), ha='center', color=INK, fontsize=8)
    ax[1].axhline(RB, color=INK2, lw=0.8, ls=':')
    ax[1].set(xlabel='z (Å)', ylabel=r'$\rho(z)$ (e/Å$^3$)', title='(b) the slow protein tail adds little to G(z)')
    fig.tight_layout()
    save(fig, 'f2_patterson')


# ------------------------------------------------------------------ fig 3: kinematic homometry and zero flips
def fig_kin_homometry():
    q = np.linspace(0.026, 0.55, 300)
    dz = np.pi / (1.25 * q.max())
    grid = GR.Grid(6, dz, RT, RB)
    cells = np.array([0.30, 0.31, 0.45, 0.42, 0.37, 0.35])
    g = grid.g_from_cells(cells)
    a = np.correlate(g, g, 'full')[grid.K:]
    mem, m, _ = FA.factor(a, grid.contrast)
    phys = FA.physical_members(mem, RT, -0.02, 0.62)
    # pick the parent and the most different physical partner
    def dist(x):
        return np.max(np.abs(np.cumsum(x) - np.cumsum(g)))
    others = sorted([x for x in phys if dist(x) > 1e-6], key=dist)
    p2 = others[-1] if others else mem[1]
    z = np.linspace(-12, grid.K * dz + 12, 500)
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.0))
    ax[0].plot(z, grid.profile(g, 3.0, z=z), color=C1, label='profile A')
    ax[0].plot(z, grid.profile(p2, 3.0, z=z), color=C2, ls='--', label='profile B')
    ax[0].set(xlabel='z (Å)', ylabel=r'$\rho(z)$ (e/Å$^3$)', title='(a) two different films ...')
    ax[0].legend(loc='lower right')
    ax[1].semilogy(q, grid.kin_rrf(q, g, 3.0), color=C1, label='A, kinematic')
    ax[1].semilogy(q, grid.kin_rrf(q, p2, 3.0), color=C2, ls='--', label='B, kinematic')
    ax[1].set(xlabel=r'$q$ (Å$^{-1}$)', ylabel=r'$R/R_F$ (Born)', title='(b) ... identical kinematic $R/R_F$')
    ax[1].legend(loc='lower left')
    # zeros in the complex x = e^{iq dz} plane
    xa = np.roots(g[::-1]); xb = np.roots(p2[::-1])
    t = np.linspace(0, 2 * np.pi, 400)
    ax[2].plot(np.cos(t), np.sin(t), color=INK2, lw=0.8)
    ax[2].scatter(xa.real, xa.imag, s=36, facecolor='none', edgecolor=C1, lw=1.4, label='zeros of A', zorder=3)
    ax[2].scatter(xb.real, xb.imag, s=14, color=C2, label='zeros of B', zorder=4)
    for x1 in xa:
        x2 = 1 / np.conj(x1)
        if np.min(np.abs(xb - x2)) < 1e-6 and abs(abs(x1) - 1) > 1e-3 and np.min(np.abs(xb - x1)) > 1e-6:
            ax[2].add_patch(FancyArrowPatch((x1.real, x1.imag), (x2.real, x2.imag), arrowstyle='->',
                                            color=INK, lw=0.8, mutation_scale=8, zorder=2))
    ax[2].set_aspect('equal')
    ax[2].set(xlabel=r'Re $x$', ylabel=r'Im $x$', title=r'(c) zeros of $\sum g_i x^i$, $x=e^{iq\,dz}$')
    ax[2].text(0.75, -1.15, 'unit circle\n= real q', color=INK2, fontsize=7.5)
    ax[2].legend(loc='upper right', fontsize=7)
    fig.tight_layout()
    save(fig, 'f3_kin_homometry')
    return len(mem), len(phys)


# ------------------------------------------------------------------ fig 4: where Born fails (real data, i2)
def fig_born_fail():
    import homcheck as H
    d, v, st, q, r, e, dz, zr, rho_rec, Krec = H.setup('i2_tim3_1000')
    res = RS.load(os.path.join(TESTS, 'runs', 'i2_tim3_1000__homK.edpscan'))
    b = res.best_minimum
    g = GR.Grid(b.K, dz, RT, RB, sig_hi=st.sig_hi, E=st.E)
    par = g.parratt_rrf(q, b.g, b.sigma, b.qoff)
    kin = g.kin_rrf(q, b.g, b.sigma, b.qoff)
    ysp = GR.profiled_yscale(par, r, GR.Noise(e=e)); ysk = GR.profiled_yscale(kin, r, GR.Noise(e=e))
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.0), gridspec_kw=dict(width_ratios=[1.2, 1]))
    ax[0].errorbar(q, r, e, fmt='o', ms=2.5, color=INK2, lw=0.6, label='data (i2)', zorder=1)
    ax[0].plot(q, ysp * par, color=C1, label=r'Parratt, $\chi^2/N$ = %.2f' % (np.sum(((ysp * par - r) / e) ** 2) / len(q)))
    ax[0].plot(q, ysk * kin, color=C2, ls='--', label=r'Born, same profile, $\chi^2/N$ = %.1f' % (np.sum(((ysk * kin - r) / e) ** 2) / len(q)))
    ax[0].set_yscale('log'); ax[0].set(xlabel=r'$q$ (Å$^{-1}$)', ylabel=r'$R/R_F$', title='(a) one profile, two theories')
    ax[0].legend(loc='lower left')
    ax[1].plot(q, (ysk * kin - ysp * par) / e, color=C2)
    ax[1].axhspan(-1, 1, color=GRID, alpha=0.6, lw=0)
    ax[1].text(0.5, 1.6, '±1 error bar', color=INK2, fontsize=8, ha='right')
    ax[1].set(xlabel=r'$q$ (Å$^{-1}$)', ylabel='(Born − Parratt) / error', title='(b) the Born error lives at low q')
    fig.tight_layout()
    save(fig, 'f4_born_fail')


# ------------------------------------------------------------------ fig 5: zeros of the exact amplitude (i2)
def fig_zero_tracks():
    import homcheck as H
    d, v, st, q, r, e, dz, zr, rho_rec, Krec = H.setup('i2_tim3_1000')
    b = RS.load(os.path.join(TESTS, 'runs', 'i2_tim3_1000__homK.edpscan')).best_minimum
    g = GR.Grid(b.K, dz, RT, RB, sig_hi=st.sig_hi, E=st.E)
    x, units = EX.units_from_g(b.g, dz)
    lams = np.r_[np.geomspace(0.01, 0.2, 10), np.linspace(0.25, 1.0, 16)]
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.4), gridspec_kw=dict(width_ratios=[1.35, 1]))
    qc = PP.q_critical(RT, RB)
    for u in units:
        path = []
        zc = u['q_kin']
        ok = True
        for lam in lams:
            f = lambda w, l=lam: EX.amplitude(g, b.g, b.sigma, np.array([w]), scale=l)[0]
            zc, ok = EX._newton(f, zc)
            if not ok:
                break
            path.append(zc)
        path = np.array(path)
        for sgn in (1, -1):                         # the symmetric partner -q*
            pp = path if sgn == 1 else -np.conj(path)
            ax[0].plot(pp.real, pp.imag, color=C1, lw=1.0)
            ax[0].scatter([u['q_kin'].real * sgn], [u['q_kin'].imag], s=30, facecolor='none', edgecolor=C2, zorder=3)
            ax[0].scatter([pp[-1].real], [pp[-1].imag], s=14, color=C1, zorder=4)
    ax[0].plot([-qc, qc], [0, 0], color=C4, lw=3, solid_capstyle='butt')
    ax[0].axhline(0, color=INK2, lw=0.6)
    ax[0].axvspan(-q.max(), -q.min(), color=GRID, alpha=0.35, lw=0)
    ax[0].axvspan(q.min(), q.max(), color=GRID, alpha=0.35, lw=0)
    ax[0].text(0.36, 0.01, 'measured band', color=INK2, fontsize=8)
    ax[0].text(0.0, 0.012, 'cut $|q|<q_c$', color=C4, fontsize=8, ha='center')
    ax[0].scatter([], [], s=30, facecolor='none', edgecolor=C2, label='kinematic root (weak scattering)')
    ax[0].scatter([], [], s=14, color=C1, label='exact zero of $r(q)$ (full density)')
    ax[0].legend(loc='lower left', fontsize=7)
    ax[0].set(xlabel=r'Re $q$ (Å$^{-1}$)', ylabel=r'Im $q$ (Å$^{-1}$)', title='(a) zeros of the complex amplitude, i2 film')
    # (b) a flip factor: modulus 1, phase changes
    qq = np.linspace(-0.6, 0.6, 1000)
    u = sorted([u for u in units if u['kind'] == 'pair' and 0.05 < u['q_kin'].real < q.max()],
               key=lambda u: abs(u['q_kin'].imag))[0]
    u2 = dict(u); u2['q_dyn'], _ = EX.track(g, b.g, b.sigma, u['q_kin'])
    B = EX.flip_factor(qq, [u2], (1,))
    ax[1].plot(qq, np.abs(B), color=C1, label='|B(q)|')
    ax[1].plot(qq, np.unwrap(np.angle(B)) / np.pi, color=C2, label='phase of B / π')
    ax[1].axvline(u2['q_dyn'].real, color=INK2, lw=0.6, ls=':'); ax[1].axvline(-u2['q_dyn'].real, color=INK2, lw=0.6, ls=':')
    ax[1].set(xlabel=r'real $q$ (Å$^{-1}$)', title='(b) a flip multiplies r(q) by B(q)')
    ax[1].legend(loc='lower left')
    fig.tight_layout()
    save(fig, 'f5_zero_tracks')


# ------------------------------------------------------------------ fig 6: an exact family on real data (i2)
def fig_exact_family():
    import homcheck as H
    d, v, st, q, r, e, dz, zr, rho_rec, Krec = H.setup('i2_tim3_1000')
    res = RS.load(os.path.join(TESTS, 'runs', 'i2_tim3_1000__homK.edpscan'))
    b = res.best_minimum
    g = GR.Grid(b.K, dz, RT, RB, sig_hi=st.sig_hi, E=st.E)
    fam = EX.family(g, b.g, b.sigma, b.qoff, q, r, e, -0.02, res.settings.rho_hi, (1.0, 8.0))
    M = [m for m in fam['members'] if m['ok']]
    phys_all = [m for m in M if m['phys'] and any(m['pattern'])]
    unph = [m for m in M if not m['phys']]
    # merge partners that are the same profile within the identity tolerance (different flip patterns can invert to
    # the same in-band profile when one of the flipped zeros lies outside the measured q range)
    zz_ = np.linspace(-15, b.K * dz + 15, 600)
    phys, labels = [], []
    for m in phys_all:
        pm_ = g.profile(g.g_from_cells(m['cells']), m['sigma'], z=zz_)
        for k_, m2 in enumerate(phys):
            p2_ = g.profile(g.g_from_cells(m2['cells']), m2['sigma'], z=zz_)
            if FA.aligned_deviation(p2_, pm_, 200, 1) < 0.01:
                labels[k_] += ' = ' + ''.join(map(str, m['pattern']))
                break
        else:
            phys.append(m)
            labels.append(''.join(map(str, m['pattern'])))
    z = np.linspace(-15, b.K * dz + 15, 600)
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.0))
    p0 = g.profile(b.g, b.sigma, z=z)
    ax[0].plot(z, p0, color=C1, lw=2.0, label='parent')
    cols = [C2, C3, C4]
    for k, m in enumerate(phys[:3]):
        pm = g.profile(g.g_from_cells(m['cells']), m['sigma'], z=z)
        sh = FA.best_shift(p0, pm, 200, 1)
        zs = z + sh * (z[1] - z[0])                      # align by shifting the axis, not by wrapping
        ax[0].plot(zs, pm, color=cols[k], lw=1.4, ls=['--', '-', ':'][k], label='partner %s' % labels[k])
    ax[0].axhline(RB, color=INK2, lw=0.7, ls=':')
    ax[0].set(xlabel='z (Å)', ylabel=r'$\rho(z)$ (e/Å$^3$)', title='(a) exact partners (physical)', xlim=(z[0], z[-1]))
    ax[0].legend(loc='lower right', fontsize=7)
    if unph:
        m = max(unph, key=lambda m: np.max(np.abs(m['cells'] - np.clip(m['cells'], -0.02, 0.62))))
        ax[1].plot(z, p0, color=C1, lw=2.0, label='parent')
        ax[1].plot(z, g.profile(g.g_from_cells(m['cells']), m['sigma'], z=z), color=C2, lw=1.2, label='an unphysical partner')
        ax[1].axhline(0, color=INK2, lw=0.7)
        ax[1].set(xlabel='z (Å)', title='(b) most partners need negative density')
        ax[1].legend(loc='lower right', fontsize=7)
    R0 = g.parratt_rrf(q, b.g, b.sigma, b.qoff)
    for k, m in enumerate(phys[:3]):
        Rm = g.parratt_rrf(q, g.g_from_cells(m['cells']), m['sigma'], b.qoff)
        ax[2].plot(q, (Rm - R0) / e, color=cols[k], lw=1.0)
    ax[2].axhspan(-1, 1, color=GRID, alpha=0.6, lw=0)
    ax[2].set(xlabel=r'$q$ (Å$^{-1}$)', ylabel='(partner − parent) / error', title='(c) same reflectivity, within noise',
              ylim=(-2, 2))
    fig.tight_layout()
    save(fig, 'f6_exact_family')
    return len(fam['members']), len(M), len(phys) + 1


# ------------------------------------------------------------------ fig 7: model order
def fig_model_order():
    names = [('i2_tim3_1000', 'i2'), ('d6_tim3_1000', 'd6'), ('p3r2_tim3', 'p3r2'), ('f7_tim1_1500', 'f7'),
             ('p1o2_tim1', 'p1o2'), ('Tim4_F2', 'Tim4_F2'), ('hTIM4_F2', 'hTIM4_F2')]
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.2), gridspec_kw=dict(width_ratios=[1.4, 1]))
    cols = [C1, C2, C3, C4, '#ec4647', '#008a17', '#f2a600']
    for (fn, lab), c in zip(names, cols):
        p = os.path.join(TESTS, 'runs_fix', 'modorder_%s.json' % fn)
        if not os.path.isfile(p):
            continue
        dd = json.load(open(p))
        rows = dd['rows']
        K = np.array([rw['K'] for rw in rows]); A = np.array([rw['chi2_bounded'] + 2 * (rw['K'] + 3) for rw in rows])
        best, stall, ks = None, 0, None
        for k_, a_ in zip(K, A):
            if best is None or a_ < best - 2:
                best, ks, stall = a_, k_, 0
            else:
                stall += 1
                if stall == 3:
                    break
        Am = A - A[K == ks][0]
        ax[0].plot(K, Am, color=c, lw=1.2, marker='o', ms=2.5)
        ax[0].scatter([ks], [0], s=40, facecolor='none', edgecolor=c, lw=1.5, zorder=4)
        ax[0].text(K[-1] + 0.2, Am[-1], lab, color=c, fontsize=7.5, va='center')
    ax[0].set_yscale('symlog', linthresh=10)
    ax[0].axhline(0, color=INK2, lw=0.7)
    ax[0].set(xlabel='grid size K (cells of π/(1.25 q_max) ≈ 4.6 Å)', ylabel='AIC − AIC(K*)',
              title='(a) Parratt model order: circles = chosen K*')
    p = os.path.join(TESTS, 'runs_fix', 'modorder_Tim4_F2.json')
    if os.path.isfile(p):
        dd = json.load(open(p)); rows = dd['rows']
        K = np.array([rw['K'] for rw in rows])
        Ab = np.array([rw['chi2_bounded'] + 2 * (rw['K'] + 3) for rw in rows])
        Af = np.array([rw['chi2_free'] + 2 * (rw['K'] + 3) for rw in rows])
        ys = np.array([rw['ys_free'] for rw in rows])
        ax[1].plot(K, Ab, color=C1, marker='o', ms=2.5, label='scale bounded [0.95, 1.10]')
        ax[1].plot(K, Af, color=C2, marker='o', ms=2.5, ls='--', label='scale free')
        for k_, a_, y_ in zip(K[-3:], Af[-3:], ys[-3:]):
            ax[1].text(k_, a_ - 9, '%.2f' % y_, color=C2, fontsize=7, ha='center')
        ax[1].set(xlabel='grid size K', ylabel='AIC', title='(b) a free scale keeps "paying" (Tim4_F2)', ylim=(100, 200))
        ax[1].legend(loc='upper right')
    fig.tight_layout()
    save(fig, 'f7_model_order')


# ------------------------------------------------------------------ fig 8: the complex-q picture (schematic from a real case)
def fig_flip_sketch():
    qc = PP.q_critical(RT, RB)
    fig, ax = plt.subplots(figsize=(5.2, 3.3))
    ax.axhline(0, color=INK, lw=0.8)
    ax.plot([-qc, qc], [0, 0], color=C4, lw=4, solid_capstyle='butt')
    ax.text(0, -0.012, 'total reflection\n$|q|<q_c$: branch cut', color=C4, fontsize=8, ha='center', va='top')
    qj = 0.29 - 0.03j
    for s in (1, -1):
        p = qj if s == 1 else -np.conj(qj)
        ax.scatter([p.real], [p.imag], s=40, color=C1, zorder=3)
        ax.scatter([p.real], [-p.imag], s=40, facecolor='none', edgecolor=C1, zorder=3)
        ax.add_patch(FancyArrowPatch((p.real, p.imag), (p.real, -p.imag), arrowstyle='->', color=INK2,
                                     connectionstyle='arc3,rad=0.5' if s == 1 else 'arc3,rad=-0.5', mutation_scale=9))
    ax.text(qj.real + 0.02, qj.imag, r'$q_j$', color=C1); ax.text(qj.real + 0.02, -qj.imag, r'$q_j^*$', color=C1)
    ax.text(-qj.real - 0.11, qj.imag, r'$-q_j^*$', color=C1); ax.text(-qj.real - 0.1, -qj.imag, r'$-q_j$', color=C1)
    qs = -0.05j
    ax.scatter([0], [qs.imag], s=40, color=C2, zorder=3); ax.scatter([0], [-qs.imag], s=40, facecolor='none', edgecolor=C2)
    ax.text(0.015, qs.imag - 0.004, 'self-paired zero\n(flips alone)', color=C2, fontsize=7.5, va='top')
    ax.text(0.12, 0.004, 'data live here (real $q$)', color=INK2, fontsize=8)
    ax.set(xlim=(-0.45, 0.45), ylim=(-0.075, 0.065), xlabel=r'Re $q$', ylabel=r'Im $q$',
           title='flip = move a zero pair to its mirror image')
    ax.grid(False)
    fig.tight_layout()
    save(fig, 'f8_flip_sketch')


if __name__ == '__main__':
    fig_basics()
    fig_patterson()
    n_mem, n_phys = fig_kin_homometry()
    fig_born_fail()
    fig_zero_tracks()
    fam = fig_exact_family()
    fig_model_order()
    fig_flip_sketch()
    json.dump(dict(kin_family=n_mem, kin_physical=n_phys, exact_family=fam), open(os.path.join(OUT, 'numbers.json'), 'w'))
    print('numbers', n_mem, n_phys, fam)
