"""Example outputs of the v2 tool (runs/<name>__v2seam.edpscan from edpscan_tests/run_v2.py NAME seam): one figure per
dataset plus examples.tex (table + figures) for edp_framework.tex. Run with cmc-py39: python make_examples.py"""
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
STOCK = r'C:\Users\kerr\Documents\GitHub\XModFit-edpscan'
TESTS = os.path.join(STOCK, 'edpscan_tests')
sys.path.insert(0, STOCK); sys.path.insert(0, TESTS)
OUT = os.path.join(HERE, 'figs'); os.makedirs(OUT, exist_ok=True)
from edpscan import results as RS, scan as SC, family as FA

C1, C2, C3, C4 = '#257de0', '#f47230', '#00b894', '#6a4ce2'
INK, INK2, GRID = '#191919', '#666666', '#d9d9d9'
plt.rcParams.update({'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9.5, 'legend.fontsize': 7.5,
                     'axes.edgecolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.grid': True,
                     'grid.color': GRID, 'grid.linewidth': 0.5, 'lines.linewidth': 1.4, 'axes.spines.top': False,
                     'axes.spines.right': False, 'legend.frameon': False, 'savefig.bbox': 'tight',
                     'font.family': 'DejaVu Sans'})

LABELS = {'dppc': 'DPPC monolayer (in-tree fixture)', 'i2_tim3_1000': 'TIM3 i2', 'f7_tim1_1500': 'TIM1 f7',
          'p3r2_tim3': 'TIM3 p3r2', 'Tim4_F2': 'TIM4 F2', 'hTIM4_F2': 'hTIM4 F2'}
ORDER = ['dppc', 'i2_tim3_1000', 'f7_tim1_1500', 'p3r2_tim3', 'Tim4_F2', 'hTIM4_F2']


def recorded(name):
    p = os.path.join(TESTS, 'recorded_pdb_edp.json')
    if not os.path.isfile(p):
        return None
    d = json.load(open(p))
    v = d.get(name)
    return None if v is None else (np.asarray(v['z']), np.asarray(v['rho']))


def one(name):
    p = os.path.join(TESTS, 'runs', '%s__v2seam.edpscan' % name)
    if not os.path.isfile(p):
        return None
    res = RS.load(p)
    st = res.settings
    b = res.best_minimum
    N = len(res.q)
    acc = [res.minima[i] for i in res.accepted]
    reps = [res.minima[i] for i in res.reps]
    Kmax = max(m.K for m in acc)
    dz = res.dz
    z = np.arange(-25, (Kmax + 2) * dz + 25, dz / 8)
    pb = SC.profile_of(res, b, z)
    fig, ax = plt.subplots(1, 3, figsize=(10.8, 3.1), gridspec_kw=dict(width_ratios=[1.25, 1.15, 0.8]))
    # (a) EDPs: accepted envelope, distinct representatives, best, recorded
    al = []
    for m in acc:
        pm = SC.profile_of(res, m, z)
        sh = FA.best_shift(pb, pm, len(z) // 3, 1)
        al.append(np.interp(z, z + sh * (z[1] - z[0]), pm))
    al = np.array(al)
    ax[0].fill_between(z, al.min(0), al.max(0), color=C1, alpha=0.15, lw=0, label='all %d accepted EDPs' % len(acc))
    for m in reps[:6]:
        if m is b:
            continue
        pm = SC.profile_of(res, m, z)
        sh = FA.best_shift(pb, pm, len(z) // 3, 1)
        ax[0].plot(z + sh * (z[1] - z[0]), pm, color=C1, lw=0.7, alpha=0.6)
    ax[0].plot(z, pb, color=C1, lw=2.0, label=r'best ($\chi^2/N$ %.2f, K %d)' % (b.chi2 / N, b.K))
    # exact partners: any minimum carrying a flip pattern whose AIC is inside the acceptance window,
    # certified or not (a partner in an ill-conditioned valley can stop just short of the
    # convergence test); drop "partners" that are the best EDP itself (reached from another parent)
    win = max(res.aic(m) for m in acc)
    fam, devs = [], []
    for m in res.minima:
        if m.pattern and m is not b and res.aic(m) <= win:
            d = FA.aligned_deviation(pb, SC.profile_of(res, m, z), len(z) // 3, 1)
            if d >= 0.01:
                fam.append(m); devs.append(d)
    info = dict(n_partner=len(fam), n_partner_cert=sum(m.certified for m in fam))
    if fam:
        k = int(np.argmax(devs))
        m = fam[k]
        fam = [m]
        info.update(dev=float(devs[k]), cert=bool(m.certified), pattern=m.pattern)
        pm = SC.profile_of(res, m, z)
        sh = FA.best_shift(pb, pm, len(z) // 3, 1)
        ax[0].plot(z + sh * (z[1] - z[0]), pm, color=C2, lw=1.3, ls='--',
                   label='exact partner%s (max diff %.2f)' % ('' if m.certified else ', uncertified', devs[k]))
    rec = recorded(name)
    if rec is not None:
        zr, rr = rec
        zi = np.interp(z, zr, rr, left=st.rho_top, right=st.rho_bottom)
        sh = FA.best_shift(pb, zi, len(z) // 3, 1)
        ax[0].plot(z + sh * (z[1] - z[0]), zi, color=INK, lw=1.1, ls=':', label='XLayersPDB fit')
    ax[0].axhline(st.rho_bottom, color=INK2, lw=0.6, ls=':')
    ax[0].set(xlabel='z (Å)', ylabel=r'$\rho(z)$ (e/Å$^3$)', title='(a) %s: distinct EDPs' % LABELS.get(name, name),
              xlim=(z[0] + 10, z[-1] - 10))
    lo_, hi_ = ax[0].get_ylim(); ax[0].set_ylim(lo_, lo_ + 1.45 * (hi_ - lo_))
    ax[0].legend(loc='upper left', fontsize=6.8, ncol=1)
    # (b) data and fit
    q = res.q
    ax[1].errorbar(q, res.r, res.e, fmt='o', ms=2.2, color=INK2, lw=0.5, label='data', zorder=1)
    qq = np.linspace(q.min(), q.max(), 400)
    ax[1].plot(qq, SC.model_of(res, b, qq), color=C1, label='best EDP')
    if fam:
        ax[1].plot(qq, SC.model_of(res, fam[0], qq), color=C2, ls='--', lw=1.1, label='exact partner')
    ax[1].set_yscale('log')
    ax[1].set(xlabel=r'$q$ (Å$^{-1}$)', ylabel=r'$R/R_F$', title='(b) fit to the data')
    ax[1].legend(loc='lower left')
    # (c) model order
    mo = res.audit['model_order']
    aic = {int(k): v for k, v in mo['aic'].items()}
    Ks = sorted(aic)
    A = np.array([aic[k] for k in Ks])
    ax[2].plot(Ks, A - aic[mo['K_star']], color=C1, marker='o', ms=3)
    ax[2].scatter([mo['K_star']], [0], s=50, facecolor='none', edgecolor=C2, lw=1.6, zorder=4, label='K* = %d' % mo['K_star'])
    ax[2].axvline(mo['K_floor'], color=INK2, lw=0.7, ls=':')
    ax[2].text(mo['K_floor'] + 0.1, 0.8, 'Patterson\nfloor', color=INK2, fontsize=7, transform=ax[2].get_xaxis_transform())
    ax[2].set_yscale('symlog', linthresh=10)
    ax[2].set(xlabel='grid size K', ylabel='AIC − AIC(K*)', title='(c) model order')
    ax[2].legend(loc='upper right')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'ex_%s.pdf' % name)); fig.savefig(os.path.join(OUT, 'ex_%s.png' % name), dpi=150)
    plt.close(fig)
    fams = res.audit.get('families') or []
    return dict(name=name, label=LABELS.get(name, name), q=(float(q.min()), float(q.max())), N=N, dz=dz,
                floor=mo['K_floor'], kstar=mo['K_star'], kept=mo['kept'], chi2n=b.chi2 / N, ys=b.yscale,
                acc=len(acc), distinct=len(reps), fams=fams, time=res.timings.get('total', np.nan),
                flags=list(b.flags), warnings=list(res.warnings), partner=info,
                seams=list(st.seams or []), step=(res.audit.get('seam_step') or {}).get('estimated', np.nan),
                step_bound=bool((res.audit.get('seam_step') or {}).get('at_bound', False)),
                diag=(b.chi2_diag / N if np.isfinite(b.chi2_diag) else b.chi2 / N))


def main():
    rows = [r for r in (one(n) for n in ORDER) if r is not None]
    json.dump(rows, open(os.path.join(OUT, 'examples.json'), 'w'), indent=1, default=float)
    L = [r'Each dataset below was run through the v2 tool with the dialog defaults, except 16 audit starts per kept grid size, '
         r'at most 300 polished members, and three exact families. The TIM scans use the $q$ window of their recorded XLayersPDB '
         r'fits. \textbf{Scan seams are modelled}, as the dialog does by default for files without stitching metadata: the joins '
         r'between attenuator scans are found from abrupt drops in the relative error, and each join gets an unknown multiplicative '
         r'step entered as a covariance (a random walk of log steps), whose size is estimated from the data by maximum likelihood. '
         r'The fit is then a generalised least-squares fit with that covariance; the table also gives the best EDP\textquotesingle s '
         r'$\chi^2/N$ on the error column alone, which is higher by however much of the misfit the seams absorb. '
         r'In each figure: (a) all accepted EDPs (shaded envelope), up to six distinct representatives (thin), the best one '
         r'(thick), the exact-flip partner that differs most from the best one (dashed; legend gives the largest density difference in e/\AA$^3$), and the published XLayersPDB profile '
         r'(dotted), all aligned by translation. A partner is any polished flip whose AIC lies inside the acceptance window and whose profile differs from the best by at least the identity tolerance (0.01~e/\AA$^3$); (b) the data (error-column bars) with the best EDP\textquotesingle s reflectivity (and the partner\textquotesingle s, '
         r'which lies on top of it); (c) the Parratt model-order curve.',
         r'', r'\begin{center}\footnotesize\resizebox{\linewidth}{!}{%', r'\begin{tabular}{lccccccccccl}', r'\toprule',
         r'dataset & $q$ range (\AA$^{-1}$) & joins & step/join & floor & $K^*$ & $\chi^2/N$ & $\chi^2/N$ (error col.) & scale & accepted & distinct & exact families: patterns/exact/near/physical \\',
         r'\midrule']
    for r in rows:
        fam = '; '.join('%d/%d/%d/%d' % (f['patterns'], f['inverted'], f.get('near', f['inverted']) - f['inverted'],
                                          f['physical']) for f in r['fams']) or '--'
        step = ('%.2f\\%%%s' % (100 * r['step'], '$^\\dagger$' if r['step_bound'] else '')) if np.isfinite(r['step']) else '--'
        L.append(r'%s & %.3f--%.3f & %d & %s & %d & %d & %.2f & %.2f & %.3f & %d & %d & %s \\' % (
            r['label'], r['q'][0], r['q'][1], len(r['seams']), step, r['floor'], r['kstar'], r['chi2n'], r['diag'], r['ys'],
            r['acc'], r['distinct'], fam))
    L += [r'\bottomrule', r'\end{tabular}}', r'\end{center}',
          r'{\footnotesize $^\dagger$ on the lower bound of the step (0.1\%): the data show no measurable seam steps.}', '']
    for r in rows:
        L.append(r'\begin{figure}[h]\centering\includegraphics[width=\linewidth]{ex_%s}' % r['name'])
        p = r['partner']
        if p['n_partner']:
            note = ' Exact-flip partners distinct from the best EDP and inside the window: %d (%d certified).' % (
                p['n_partner'], p['n_partner_cert'])
        else:
            note = ' No exact-flip partner distinct from the best EDP fell inside the window.'
        if r['flags']:
            note += ' Flags on the best EDP: %s.' % ', '.join(r['flags']).replace('_', r'\_').replace('%', r'\%')
        L.append(r'\caption{%s: $K^*=%d$ (Patterson floor %d), best $\chi^2/N = %.2f$, %d accepted EDPs, %d distinct; run time %.0f~min.%s}'
                 % (r['label'], r['kstar'], r['floor'], r['chi2n'], r['acc'], r['distinct'], r['time'] / 60, note))
        L.append(r'\end{figure}')
        L.append('')
    open(os.path.join(HERE, 'examples.tex'), 'w', encoding='utf-8').write('\n'.join(L))
    for r in rows:
        print('%-14s floor %d K* %d kept %s chi2/N %.3f ys %.3f acc %d distinct %d fams %s t %.0f s' % (
            r['name'], r['floor'], r['kstar'], r['kept'], r['chi2n'], r['ys'], r['acc'], r['distinct'],
            [(f['patterns'], f['inverted'], f.get('near'), f['physical'], f['added']) for f in r['fams']], r['time']))


if __name__ == '__main__':
    main()
