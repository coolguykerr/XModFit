"""Figures and numbers for legacy_vs_covariance.tex (run with the cmc-py39 environment, ~1 min).

Legacy = the old reader's file fitted with independent errors (XModFit before covariance support).
New    = the new reader's file fitted with its covariance sidecar (model mode).
Everything is computed here from ../data, with XModFit's XLayers model (via ../part2/engine.py),
except the head-thickness profiles, which are read from ../part2/results/part2_results.json.
"""
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.linalg import cholesky, solve_triangular
from scipy.special import erf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'part2'))
import engine as E

FIG = os.path.join(HERE, 'figures'); os.makedirs(FIG, exist_ok=True)
LEG, NEW = '#257de0', '#00b894'
INK, INK2, GRID = '#191919', '#666666', '#e7e7e7'
BLUES = LinearSegmentedColormap.from_list('b', ['#ffffff', '#cce3fd', '#84b9f3', '#338ced', '#2370cd', '#1757ac', '#0e3d7e'])
plt.rcParams.update({'font.size': 8.5, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.5,
                     'axes.spines.top': False, 'axes.spines.right': False, 'lines.linewidth': 1.4,
                     'legend.frameon': False, 'savefig.bbox': 'tight', 'font.family': 'serif'})
q, old, new, W, Sigma, labels, scan_of, K = E.q, E.old, E.new, E.W, E.Sigma, E.labels, E.scan_of, E.K
sig_meas = E.sig_meas
XMIN = 0.03; win = q >= XMIN
NUM = {}

def bands(ax, text=True):
    for k, lab in enumerate(labels):
        i = np.flatnonzero(scan_of == k); lo, hi = q[i[0]], q[i[-1]]
        if k % 2: ax.axvspan(lo, hi, color='#f3f3f3', zorder=0, lw=0)
        if text: ax.text((lo + hi) / 2, 1.01, lab, transform=ax.get_xaxis_transform(), ha='center', va='bottom', color=INK2, fontsize=7.5)

# ---------------------------------------------------------------- the two fits
A0 = [15.6, 8.3, 0.327, 0.465, 3.24, 1.05, -4e-4]
w_leg = E.Weight('diag', old[:, 1], win, old[:, 2])
f_leg = E.fit(w_leg, 2, A0)                                   # the start XModFit's default reaches (family A)
f_legB = E.fit(w_leg, 2, [17.9, 4.0, 0.335, 0.58, 3.5, 1.05, -4e-4])
w_new = E.Weight('gls', new[:, 1], win, model_mode=True)
f_new = E.multistart(w_new, 2, [A0, [17.9, 4.0, 0.335, 0.58, 3.5, 1.06, -3e-4]])
nu = win.sum() - 7
red = f_leg['chi2'] / nu
NUM['legacy'] = dict(chi2=f_leg['chi2'], chi2B=f_legB['chi2'], red=red, th=f_leg['th'].tolist(),
                     err_reported=(f_leg['err'] * np.sqrt(red)).tolist(), err_abs=f_leg['err'].tolist())
NUM['new'] = dict(chi2=f_new['chi2'], red=f_new['chi2'] / nu, th=f_new['th'].tolist(), err=f_new['err'].tolist(), rounds=f_new['rounds'])
m_leg = E.model(f_leg['th'], 2); m_new = E.model(f_new['th'], 2)

# ---------------------------------------------------------------- Fig 1: the data
fig, axs = plt.subplots(2, 1, figsize=(6.2, 3.9), sharex=True, gridspec_kw={'height_ratios': [2.3, 1]})
ax = axs[0]
ax.errorbar(q, old[:, 1], old[:, 2], fmt='o', ms=4.2, mfc='none', mew=0.9, color=LEG, elinewidth=0.8, label='legacy reduction')
ax.errorbar(q + 0.0015, new[:, 1], new[:, 2], fmt='s', ms=2.0, color=NEW, elinewidth=0.8, label=r'new reduction (bars $=\sqrt{\mathrm{diag}\,C}$; drawn $+0.0015$ in $Q_z$)')
ax.set_ylabel(r'$R/R_F$'); ax.legend(loc='upper right', fontsize=7.5); bands(ax)
ax = axs[1]
ax.plot(q, 100 * (new[:, 1] / old[:, 1] - 1), 'o-', ms=2.5, color=INK2, lw=1)
ax.axhline(0, color=INK2, lw=0.6); ax.set_ylabel(r'new/legacy $-1$ (%)'); ax.set_xlabel(r'$Q_z$ (Å$^{-1}$)'); bands(ax, False)
fig.savefig(os.path.join(FIG, 'fig1_data.pdf')); plt.close(fig)
ii = [np.flatnonzero((scan_of == k) & (W.max(1) > 0.999)) for k in range(K)]
NUM['value_shift_pct'] = [float(100 * np.median(new[i, 1] / old[i, 1] - 1)) for i in ii]

# ---------------------------------------------------------------- Fig 2: the error budget
fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.6), gridspec_kw={'width_ratios': [1.7, 1]})
ax = axs[0]
ax.semilogy(q, 100 * old[:, 2] / old[:, 1], 'o-', ms=2.5, color=LEG, lw=1, label=r'legacy $\sigma$')
ax.semilogy(q, 100 * new[:, 2] / new[:, 1], 's-', ms=2.5, color=NEW, lw=1, label=r'new, total $\sqrt{\mathrm{diag}\,C}$')
ax.semilogy(q, 100 * sig_meas / new[:, 1], '^-', ms=2.5, color=INK2, lw=0.8, label=r'new, counting only $\sigma_\mathrm{meas}$')
ax.set_ylabel(r'relative error (%)'); ax.set_xlabel(r'$Q_z$ (Å$^{-1}$)'); bands(ax)
ax.set_yticks([0.1, 0.2, 0.5, 1, 2]); ax.set_yticklabels(['0.1', '0.2', '0.5', '1', '2']); ax.set_ylim(0.1, 3)
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.22), ncol=3, fontsize=6.5)
ax = axs[1]
leg_scale = [float(np.median(np.sqrt(np.maximum(old[i, 2] ** 2 - sig_meas[i] ** 2, 0)) / old[i, 1])) for i in ii]
new_scale = list(np.sqrt(np.diag(Sigma)))
x = np.arange(K)
ax.bar(x - 0.19, 100 * np.array(leg_scale), 0.36, color=LEG, label='legacy (implied)')
ax.bar(x + 0.19, 100 * np.array(new_scale), 0.36, color=NEW, label=r'new ($\sqrt{\Sigma_{kk}}$)')
ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylabel('scan scale uncertainty (%)'); ax.legend(loc='upper left', fontsize=7)
ax.grid(axis='x', visible=False)
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'fig2_errors.pdf')); plt.close(fig)
NUM['scale_unc_pct'] = dict(legacy=[100 * v for v in leg_scale], new=[100 * float(v) for v in new_scale])
joins = E.term['provenance']['joins']
NUM['joins'] = [dict(err=j['err'], prior_used=j['prior_used'], why=j['why']) for j in joins]
C_data = E.build_C(new[:, 1]); share = 1 - sig_meas ** 2 / np.diag(C_data)
NUM['stitch_share_max'] = float(share.max())

# ---------------------------------------------------------------- Fig 3: correlation matrix
sd = np.sqrt(np.diag(C_data)); Rho = C_data / np.outer(sd, sd)
fig, ax = plt.subplots(figsize=(3.3, 2.9))
im = ax.imshow(Rho, cmap=BLUES, vmin=0, vmax=1, interpolation='nearest')
for e in [np.flatnonzero(scan_of == k)[0] - 0.5 for k in range(1, K)]:
    ax.axhline(e, color=INK2, lw=0.5); ax.axvline(e, color=INK2, lw=0.5)
t = [np.flatnonzero(scan_of == k).mean() for k in range(K)]
ax.set_xticks(t); ax.set_xticklabels(labels); ax.set_yticks(t); ax.set_yticklabels(labels); ax.grid(False)
fig.colorbar(im, ax=ax, fraction=0.046, label=r'correlation $\rho_{ij}$')
fig.savefig(os.path.join(FIG, 'fig3_correlation.pdf')); plt.close(fig)
i9 = np.flatnonzero(scan_of == 3)
NUM['corr_S9_S9'] = float(Rho[np.ix_(i9, i9)][~np.eye(len(i9), dtype=bool)].mean())

# ---------------------------------------------------------------- Fig 4: offset vs zig-zag
Cw = C_data[np.ix_(win, win)]; L = cholesky(Cw, lower=True); qw = q[win]; sdw = np.sqrt(np.diag(Cw)); in9 = scan_of[win] == 3
fig, axs = plt.subplots(2, 2, figsize=(6.4, 3.5), sharex=True)
NUM['offset_zigzag'] = {}
for j, (name, r) in enumerate((('a scan-wide offset', np.where(in9, sdw, 0.0)),
                               ('a point-to-point zig-zag', np.where(in9, sdw * (-1.0) ** np.arange(win.sum()), 0.0)))):
    z = solve_triangular(L, r, lower=True)
    axs[0, j].bar(qw, r / sdw, width=0.0035, color=INK2); axs[0, j].set_ylim(-1.5, 1.5)
    axs[0, j].set_title('residual: %s in S9' % name, loc='left', fontsize=8.5, color=INK)
    axs[1, j].plot(qw, np.cumsum((r / sdw) ** 2), color=LEG, label=r'independent errors')
    axs[1, j].plot(qw, np.cumsum(z ** 2), color=NEW, label=r'covariance')
    for v, c in ((np.sum((r / sdw) ** 2), LEG), (np.sum(z ** 2), NEW)):
        axs[1, j].text(qw[-1] + 0.005, v, '%.0f' % v, color=c, va='center', fontsize=8)
    axs[1, j].set_xlabel(r'$Q_z$ (Å$^{-1}$)'); axs[1, j].set_xlim(0.15, 0.48)
    NUM['offset_zigzag'][name] = [float(np.sum((r / sdw) ** 2)), float(np.sum(z ** 2))]
axs[0, 0].set_ylabel(r'$r_i/\sigma_i$'); axs[1, 0].set_ylabel(r'cumulative $\chi^2$'); axs[1, 0].legend(loc='upper left', fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'fig4_offset_zigzag.pdf')); plt.close(fig)

# ---------------------------------------------------------------- Fig 5: the fits and residuals
qq = np.linspace(XMIN, q[-1], 400)
Cm = E.build_C(m_new)[np.ix_(win, win)]; Lm = cholesky(Cm, lower=True)
z_new = solve_triangular(Lm, new[win, 1] - m_new[win], lower=True)
fig, axs = plt.subplots(3, 1, figsize=(6.2, 4.9), sharex=True, gridspec_kw={'height_ratios': [2.2, 1, 1]})
ax = axs[0]
ax.errorbar(q[win], old[win, 1], old[win, 2], fmt='o', ms=2.4, color=LEG, elinewidth=0.7, alpha=0.8)
ax.errorbar(q[win] + 0.001, new[win, 1], new[win, 2], fmt='s', ms=2.2, color=NEW, elinewidth=0.7, alpha=0.8)
ax.plot(qq, E.model(f_leg['th'], 2, x=qq), color=LEG, label='legacy fit')
ax.plot(qq, E.model(f_new['th'], 2, x=qq), '--', color=NEW, label='covariance fit')
ax.set_ylabel(r'$R/R_F$'); ax.legend(loc='upper right', fontsize=7.5); bands(ax)
axs[1].plot(q[win], (old[win, 1] - m_leg[win]) / old[win, 2], 'o-', ms=2.2, lw=0.8, color=LEG)
axs[1].set_ylabel('legacy\n' + r'$(y-f)/\sigma$')
axs[2].plot(q[win], z_new, 's-', ms=2.2, lw=0.8, color=NEW); axs[2].set_ylabel('covariance\n' + r'whitened $z$')
for a in axs[1:]: a.axhline(0, color=INK2, lw=0.6); bands(a, False)
axs[2].set_xlabel(r'$Q_z$ (Å$^{-1}$)')
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'fig5_fits.pdf')); plt.close(fig)

# ---------------------------------------------------------------- Fig 6: parameters
P = [(0, r'$d_t$ (Å)'), (2, r'$\rho_t$ (e/Å$^3$)'), (1, r'$d_h$ (Å)'), (3, r'$\rho_h$ (e/Å$^3$)'), (4, r'$\sigma$ (Å)'), (5, 'yscale')]
fig, axs = plt.subplots(1, len(P), figsize=(7.0, 1.9))
el = np.array(NUM['legacy']['err_reported']); ea = np.array(NUM['legacy']['err_abs']); en = np.array(NUM['new']['err'])
for ax, (k, lab) in zip(axs, P):
    ax.errorbar([0], [f_leg['th'][k]], [el[k]], fmt='o', color=LEG, capsize=2, ms=4)
    ax.errorbar([1], [f_new['th'][k]], [en[k]], fmt='s', color=NEW, capsize=2, ms=4)
    ax.set_xlim(-0.8, 1.8); ax.set_xticks([0, 1]); ax.set_xticklabels(['legacy', 'new'], fontsize=6.5)
    ax.set_title(lab, fontsize=8, color=INK); ax.grid(axis='x', visible=False); ax.tick_params(axis='y', labelsize=7)
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'fig6_parameters.pdf')); plt.close(fig)

# ---------------------------------------------------------------- Fig 7: electron-density profiles
zz = np.linspace(-15, 45, 600)
def edp(th):
    d, rho, s = th[:2], th[2:4], th[4]; z = np.concatenate([[0], np.cumsum(d)]); lev = np.concatenate([[E.RT], rho, [E.RB]])
    o = np.full_like(zz, E.RT)
    for zi, a, b in zip(z, lev[:-1], lev[1:]): o += (b - a) * 0.5 * (1 + erf((zz - zi) / (np.sqrt(2) * s)))
    return o
fig, ax = plt.subplots(figsize=(4.2, 2.3))
ax.plot(zz, edp(f_leg['th']), color=LEG, label='legacy'); ax.plot(zz, edp(f_new['th']), '--', color=NEW, label='covariance')
ax.axhline(E.RB, color=INK2, lw=0.6, ls=':'); ax.set_xlabel(r'$z$ (Å), air $\rightarrow$ water'); ax.set_ylabel(r'$\rho$ (e/Å$^3$)')
ax.legend(loc='upper left', fontsize=7.5)
fig.savefig(os.path.join(FIG, 'fig7_edp.pdf')); plt.close(fig)
NUM['edp_max_diff'] = float(np.max(np.abs(edp(f_leg['th']) - edp(f_new['th']))))

# ---------------------------------------------------------------- Fig 8: the head-thickness profile
R2 = json.load(open(os.path.join(HERE, '..', 'part2', 'results', 'part2_results.json')))
fig, ax = plt.subplots(figsize=(4.2, 2.4))
for t, c, ls, lab in (('old', LEG, '-', 'legacy'), ('gls', NEW, '--', 'covariance')):
    a = np.array(R2['land_dh'][t]); ok = a[:, 1] < a[:, 1].min() + 40
    ax.plot(a[ok, 0], a[ok, 1] - a[:, 1].min(), ls, color=c, label=lab)
ax.set_ylim(-0.5, 13); ax.set_xlabel(r'head thickness $d_h$ held fixed (Å)'); ax.set_ylabel(r'$\Delta\chi^2$, all else refitted')
for x, s, ha in ((4.0, ' B: thin, dense head', 'left'), (9.2, 'A: whole head', 'center')):
    ax.axvline(x, color=GRID, lw=2, zorder=0); ax.text(x, 11.6, s, ha=ha, fontsize=7, color=INK)
ax.legend(loc='center left', fontsize=7.5)
fig.savefig(os.path.join(FIG, 'fig8_head_profile.pdf')); plt.close(fig)

# ---------------------------------------------------------------- tension
T = E.tension(f_new['th'], 2, win)
NUM['tension'] = dict(eps_pct=(100 * T['eps']).tolist(), pull=T['pull_prior'].tolist())
json.dump(NUM, open(os.path.join(HERE, 'numbers.json'), 'w'), indent=1)
print(json.dumps(NUM, indent=1))
