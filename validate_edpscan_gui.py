"""validate_edpscan_gui.py -- the EDP enumerator against a REAL XModFit widget.

Pins the Qt surface validate_edpscan.py cannot: the Tools-menu registration, the
plugin contract, readiness against the live host, the result views, the EDP-fit tab,
and the push into the REAL parameter tables -- including a layer-table resize through
the host's own add/remove machinery, that update_plot does not revert the pushed layer
values, and that "Revert push" restores both the row count and the values.

The scan itself runs synchronously here on the in-tree NX DPPC fixture with a small
polish budget (validate_edpscan.py covers the numerics).

Two traps, as in validate_fastscan_gui.py: pass >= 2 files to addData (one file blocks
on a modal exec_()), and report through a dup of fd 1 taken before xmodfit is imported
(the console dock's IPython kernel hijacks stdout).

Run:  "C:/Users/kerr/.conda/envs/cmc-py39/python.exe" validate_edpscan_gui.py
"""
import os
import sys
import types

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'Functions'))

try:
    from xraydb import XrayDB as _R  # noqa: F401
except Exception:
    _xr = types.ModuleType('xraydb')

    class _XrayDB(object):
        def __init__(self, *a, **k):
            pass

        def __getattr__(self, name):
            return lambda *a, **k: 0
    _xr.XrayDB = _XrayDB
    _xr.f0 = lambda *a, **k: 0
    _xr.__path__ = []
    sys.modules['xraydb'] = _xr

import numpy as np
from edpscan.grid import Noise
from importlib import import_module
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QApplication

FAIL = []
_FD = os.dup(1)


def say(msg=''):
    os.write(_FD, (msg + chr(10)).encode('utf-8', 'replace'))


def ok(name, cond, detail=''):
    say('  %-62s %s%s' % (name, 'PASS' if cond else 'FAIL', ('  ' + detail) if detail else ''))
    if not cond:
        FAIL.append(name)
    return bool(cond)


def _menu_actions(menu, path=()):
    out = []
    for a in menu.actions():
        if a.menu() is not None:
            out += _menu_actions(a.menu(), path + (a.text(),))
        else:
            out.append(path + (a.text(),))
    return out


def main():
    app = QApplication.instance() or QApplication(sys.argv)
    import xmodfit

    class _MB(object):
        Ok = Yes = No = 1
        Warning = Information = Question = 1

        @staticmethod
        def warning(*a, **k):
            say('      [QMessageBox.warning] %s' % (str(a[2])[:200 if 'Traceback' not in str(a[2]) else 4000] if len(a) > 2 else ''))
            return 1

        information = question = critical = staticmethod(lambda *a, **k: 1)
    xmodfit.QMessageBox = _MB

    class _FRD(object):
        def __init__(self, *a, **k):
            pass

        def exec_(self):
            return 0

        def __getattr__(self, n):
            return lambda *a, **k: None
    xmodfit.FitResultDialog = _FRD

    say('\n--- G1  host, data, XLayers ---')
    w = xmodfit.XModFit()
    d1 = os.path.join(ROOT, 'handoff', '36-walkthrough', 'data', 'new_rrf.txt')
    d2 = os.path.join(ROOT, 'handoff', '36-walkthrough', 'data', 'old_rrf.txt')
    if not (os.path.isfile(d1) and os.path.isfile(d2)):
        say('SKIP: the NX DPPC fixtures are missing')
        return 77
    w.addData(fnames=[d1, d2])
    ok('datasets loaded', w.dataListWidget.count() == 2)
    w.dataListWidget.clearSelection()
    w.dataListWidget.setCurrentRow(0)
    w.dataListWidget.item(0).setSelected(True)
    mb = w.menuBar() if callable(w.menuBar) else w.menuBar
    acts = _menu_actions(mb)
    ok('Tools menu carries ModelIndependent > EDPEnumerator',
       any(a[-1].replace('&', '') == 'EDPEnumerator' and 'ModelIndependent' in ''.join(a) for a in acts),
       str([a for a in acts if 'EDP' in a[-1]]))
    cat = w.categoryListWidget.findItems('XRR', Qt.MatchExactly)
    w.categoryListWidget.setCurrentItem(cat[0])
    it = w.funcListWidget.findItems('XLayers', Qt.MatchExactly)
    w.funcListWidget.clearSelection()
    w.funcListWidget.setCurrentItem(it[0])
    it[0].setSelected(True)
    app.processEvents()
    ok('XLayers is live', type(w.fit.func).__name__ == 'XLayers')
    mkey = w.mfitParamTabWidget.tabText(0)
    rows0 = w.mfitParamTableWidget[mkey].rowCount()
    att = w.attach_covariance_to(w.sfnames[-1], d1.replace('.txt', '.cov.json'))
    ok('the NX sidecar attaches through the host (Load covariance)', bool(att))

    say('\n--- G2  the tool through the Tools loader ---')
    mod = import_module('Tools.ModelIndependent.EDPEnumerator')
    dlg = getattr(mod, 'EDPEnumerator')(w)
    ok('constructed with the real host', dlg.host is w)
    why = dlg._not_ready()
    ok('ready against the live host', why is None, (why or '')[:80])
    dlg.refresh()
    ok('body shown', dlg.body.isVisibleTo(dlg))
    ttl = lambda pw: dlg.caption_of(pw)
    ok('before any run the reflectivity tab previews the fitted R/R_F', ttl(dlg.rPlot).startswith('PREVIEW')
       and 'points the scan fits' in ttl(dlg.rPlot), ttl(dlg.rPlot)[:120])
    ok('...and the Patterson tab its span and the starting K', 'Patterson' in ttl(dlg.patPlot)
       and 'model order starts at K =' in ttl(dlg.patPlot), ttl(dlg.patPlot)[:140])
    dlg.views.setCurrentWidget(dlg.rPlot)
    app.processEvents()
    ok('the caption under the tabs shows the current plot\'s description (wrapped, not a clipped title)',
       dlg.caption.text() == dlg.caption_of(dlg.rPlot) and dlg.caption.wordWrap()
       and (mod.pg is None or not dlg.rPlot.getPlotItem().titleLabel.text), dlg.caption.text()[:100])
    dlg.logChk.setChecked(False)
    lin = mod.pg is None or not dlg.rPlot.getPlotItem().ctrl.logYCheck.isChecked()
    dlg.logChk.setChecked(True)
    ok('the log R/R_F switch toggles the reflectivity axis', lin and
       (mod.pg is None or dlg.rPlot.getPlotItem().ctrl.logYCheck.isChecked()))
    has_cov = w.sfnames[-1] in getattr(w, 'covariances', {})
    ok('the host holds the sidecar for this dataset', has_cov)
    ok('the tool picked the sidecar up (full C on the fitted points)',
       dlg.prep.C is not None and dlg.prep.C.shape == (len(dlg.prep.q),) * 2, dlg.prep.cov_source)
    ok('seam controls are off while the sidecar is used', not dlg.seamGroup.isEnabled() and dlg._seams() is None)
    dlg.covChk.setChecked(False)
    ok('unticking "use the covariance" falls back to the error column', dlg.prep.C is None)
    ok('...but with the sidecar attached no seams are detected or modelled (no double counting)',
       dlg.seamGroup.isEnabled() and not dlg.seamChk.isChecked() and dlg._seams() is None
       and any('sidecar exists' in n for n in dlg.prep.notes), dlg.seamEdit.text() or '(empty)')
    dlg.seamChk.setChecked(True)
    dlg.seamEdit.setText('0.035, 0.09, 0.17')
    ok('seams the user types in are still honoured', dlg._seams() == [0.035, 0.09, 0.17])

    def _select(row):
        w.dataListWidget.clearSelection()
        w.dataListWidget.setCurrentRow(row)
        w.dataListWidget.item(row).setSelected(True)
        app.processEvents()
        dlg.refresh()
    seams_new = dlg.seamEdit.text()
    _select(1)                                  # old_rrf.txt: no sidecar, the field held new_rrf's seams
    sm = dlg._seams()
    ok('switching to old_rrf.txt detects its own seams (the three joins among them)',
       dlg.prep.path.endswith('old_rrf.txt') and sm is not None and len(sm) >= 3
       and all(any(abs(x - t) < 0.006 for x in sm) for t in (0.035, 0.09, 0.17)) and dlg.seamEdit.text() != seams_new,
       dlg.seamEdit.text())
    detected_old = dlg.seamEdit.text()
    dlg.seamEdit.setText('0.05, 0.1')
    _select(0)
    ok('back on new_rrf.txt its own seams field returns', dlg.prep.path.endswith('new_rrf.txt')
       and dlg.seamEdit.text() == seams_new, dlg.seamEdit.text())
    _select(1)
    ok('old_rrf.txt keeps the seams typed for it', dlg.seamEdit.text() == '0.05, 0.1', dlg.seamEdit.text())
    dlg.seamBtn.click()
    ok('Detect restores the detected list', dlg.seamEdit.text() == detected_old, dlg.seamEdit.text())
    _select(0)
    st_ = dlg._settings()
    ok('the settings carry the seams, the scale bounds and the exact-family switch',
       st_.seams == dlg._seams() and (st_.ys_lo, st_.ys_hi) == (0.95, 1.10) and st_.exact_family is True
       and st_.family_parents == 3)
    dlg.kminSpin.setValue(9); dlg.blSpin.setValue(1.0)
    ok('K min and the band-limit penalty reach the settings', dlg._settings().K_min == 9
       and dlg._settings().bandlimit == 1.0 and dlg._settings().K_max is None,
       'K_min %s, bandlimit %s' % (dlg._settings().K_min, dlg._settings().bandlimit))
    dlg.kminSpin.setValue(0); dlg.blSpin.setValue(0.0)
    ok('...and their "auto"/"off" settings give None / 0', dlg._settings().K_min is None and dlg._settings().bandlimit == 0.0)
    dlg.curvSpin.setValue(2.5)
    ok('the curvature penalty reaches the settings', dlg._settings().curvature == 2.5 and not dlg._settings().curvature_auto)
    dlg.curvAuto.setChecked(True)
    ok('...and "auto" too (the lambda box is then disabled)', dlg._settings().curvature_auto and not dlg.curvSpin.isEnabled())
    ok('curvature acts: "in the fit" by default, "rank only" reaches the settings',
       dlg._settings().curvature_mode == 'fit' and (dlg.curvMode.setCurrentIndex(1) or True)
       and dlg._settings().curvature_mode == 'rank')
    dlg.curvMode.setCurrentIndex(0)
    dlg.famSpin.setValue(0)
    ok('exact-family parents: 0 shows "auto" and reaches the settings as 0',
       dlg.famSpin.text() == 'auto' and dlg._settings().family_parents == 0, dlg.famSpin.text())
    dlg.famSpin.setValue(3)
    ok('"Exact families on this result" is disabled before there is a result',
       dlg.res is not None or not dlg.famResBtn.isEnabled())
    dlg.curvAuto.setChecked(False); dlg.curvSpin.setValue(0.0)
    ok('worker processes: 0 shows "auto" and reaches the settings as 0; N reaches them as N',
       dlg.workersSpin.text() == 'auto' and dlg._settings().workers == 0
       and (dlg.workersSpin.setValue(3) or True) and dlg._settings().workers == 3, dlg.workersSpin.text())
    dlg.workersSpin.setValue(0)                 # the runs below use the pool (auto), from the worker thread
    dlg.seamEdit.setText('')
    dlg.seamChk.setChecked(False)
    dlg.covChk.setChecked(True)
    ok('bulks read from the layer table', abs(dlg.rbSpin.value() - w.fit.fit_params['__%s_rho_%03d' % (mkey, rows0 - 1)].value) < 1e-9)

    say('\n--- G3  run (synchronously), views ---')
    from edpscan import scan as SC, edpfit as EF
    st = dlg._settings()
    st.audit_n = 0
    st.max_polish = 24
    st.family_parents = 1                       # one exact family: exercises the path, keeps the run short
    p = dlg.prep
    snaps = []
    res = SC.run_scan(p.q, p.r, p.e, st, dataset='dppc', C=p.C, snapshot=snaps.append)
    ok('the scan ran with the covariance', res.summary().get('covariance') is True)
    kinds = [d['kind'] for d in snaps]
    ok('live snapshots sent while running (data, Patterson, endpoints)',
       'data' in kinds and 'patterson' in kinds and 'minimum' in kinds, str({k: kinds.count(k) for k in set(kinds)}))
    mod = sys.modules[type(dlg).__module__]
    dlg._reset_live()
    for d in snaps:
        dlg._on_snapshot(d)
    title = lambda: dlg.caption_of(dlg.edpPlot)
    ok('...the dialog draws them (EDP tab shows the running best)', mod.pg is None or 'RUNNING' in title(), title()[:100])
    dlg._scan_done(res)
    ok('...and the final result replaces the live view', dlg._live is None and 'RUNNING' not in title(), title()[:100])
    ok('solution table = distinct EDPs', dlg.table.rowCount() == len(res.reps) and len(res.reps) > 0,
       '%d rows' % dlg.table.rowCount())
    dlg.table.selectRow(0)
    app.processEvents()
    ok('report written', 'distinct EDPs' in dlg.report.toPlainText())
    dlg.showAll.setChecked(True)
    ok('show-all lists every endpoint', dlg.table.rowCount() == len(res.minima))
    dlg.showAll.setChecked(False)
    mo = res.audit.get('model_order') or {}
    ok('K chosen by Parratt AIC (model order in the report)',
       mo.get('K_star') in (mo.get('kept') or []) and 'Model order (Parratt AIC' in dlg.report.toPlainText(),
       str({k: mo.get(k) for k in ('K_floor', 'K_star', 'kept', 'K_hard')}))
    fam = res.audit.get('families') or []
    ok('one exact family enumerated, reported, and shown in the family column',
       len(fam) == 1 and 'Exact family of #' in dlg.report.toPlainText()
       and dlg.table.horizontalHeaderItem(9).text() == 'family'
       and dlg.table.horizontalHeaderItem(11).text() == 'roughness' and dlg.table.horizontalHeaderItem(12).text() == 'prior wt',
       str(fam))

    ok('"Exact families on this result" is enabled once there is one', dlg.famResBtn.isEnabled())
    rf = SC.add_exact_families(res, parents=0)
    dlg._families_done(rf)
    fp = rf.audit.get('family_parents') or {}
    ok('...the exact families (auto) on the shown result, without a new search, reach the views',
       dlg.res is rf and fp.get('on_saved_result') and fp.get('mode') == 'auto' and fp.get('candidates') == len(res.reps)
       and 'Exact-family parents (auto, on a saved result)' in dlg.report.toPlainText()
       and dlg.table.rowCount() == len(rf.reps) and 'exact families:' in dlg.status.text(), dlg.status.text())
    res = rf

    say('\n--- G4  EDP fit (synchronously) ---')
    ok('fit button enabled for a coherent result', dlg.fitBtn.isEnabled())
    import copy
    func = copy.deepcopy(w.fit.func)
    params = copy.deepcopy(w.fit.fit_params)
    func.params = params
    fits = EF.fit_family(func, params, res, dlg._zgrid(), native=dlg._native(), resize=True,
                         which=res.reps[:3])
    dlg._fits_done(fits)
    ok('fit table populated', dlg.fitTable.rowCount() == len(fits) and len(fits) > 0)
    dlg.fitTable.selectRow(0)
    app.processEvents()
    ft = dlg._selected_fit()
    ok('a fit is selected', ft is not None)

    say('\n--- G5  push with a layer resize, then revert ---')
    before = {k: w.fit.fit_params[k].value for k in w.fit.fit_params}
    dlg.useRefined.setChecked(True)
    dlg._push(False)
    tab = w.mfitParamTableWidget[mkey]
    want_rows = ft.n_layers + 2
    ok('layer table resized to N+2 rows', tab.rowCount() == want_rows, '%d vs %d' % (tab.rowCount(), want_rows))
    vals = dict(ft.refined if ft.refined else ft.values)
    dlg._off_bounds(vals, ft)                # the push moves on-bound free values 1e-4 of range inside
    names = [k for k in vals if k.startswith('__%s_' % mkey) and k in w.fit.fit_params
             and not w.fit.fit_params[k].expr]
    bad = [k for k in names if abs(w.fit.fit_params[k].value - vals[k]) > 1e-4 * max(1, abs(vals[k]))]
    ok('pushed layer values survive update_plot', not bad, ', '.join(bad[:5]))
    cell_bad = []
    for row in range(tab.rowCount()):
        for col in range(1, tab.columnCount()):
            pk = tab.horizontalHeaderItem(col).text()
            nm = '__%s_%s_%03d' % (mkey, pk, row)
            if nm in vals and abs(float(tab.item(row, col).text()) - vals[nm]) > 1e-3 * max(1, abs(vals[nm])):
                cell_bad.append(nm)
    ok('table cells show the pushed values', not cell_bad, ', '.join(cell_bad[:5]))
    fp = w.fit.fit_params
    ties = [fp['__%s_sig_%03d' % (mkey, i)].expr for i in range(tab.rowCount())]
    ok('roughness ties sane after the resize (sig_001 free, rest tied to it)',
       ties[1] is None and all(t == '__%s_sig_001' % mkey for t in ties[2:]), str(ties))
    box = [k for k in fp if k.startswith('__%s_' % mkey) and (('_d_' in k) or ('_rho_' in k))
           and 0 < int(k[-3:]) < tab.rowCount() - 1]
    ok('the box d/rho are free after the push (the EDP fit free set)',
       box and all(fp[k].vary for k in box), '%d box parameters' % len(box))
    ok('their checkboxes are ticked', all(
        tab.item(int(k[-3:]), [tab.horizontalHeaderItem(c).text() for c in range(tab.columnCount())]
                 .index(k.split('_')[-2])).checkState() == Qt.Checked for k in box))
    ok('the bulk and top rows stay fixed', not fp['__%s_rho_000' % mkey].vary
       and not fp['__%s_rho_%03d' % (mkey, tab.rowCount() - 1)].vary)
    # the pushed yscale must be the one profiled over the MAIN window (critical edge included)
    from fastscan.core import active_arrays
    from edpscan import edpfit as EF2
    qh, yh, eh = active_arrays(w.fit, w.xmin[w.sfnames[-1]], w.xmax[w.sfnames[-1]])
    chk = dict(vals); chk['yscale'] = fp['yscale'].value
    _, ys_left = EF2.reflectivity_check(ft.func, chk, qh, yh, Noise(C=dlg.prep.C_native) if dlg.prep.C_native is not None
                                        else np.maximum(eh, 1e-12))
    ok('the pushed yscale is profiled over the main window (critical edge included)',
       abs(ys_left - 1.0) < 1e-6 and abs(fp['yscale'].value - 1.0) > 1e-6,
       'pushed %.4f, tool-window %.4f, residual factor %.2e' % (fp['yscale'].value, vals['yscale'], ys_left - 1))
    ok('revert enabled after a resize', dlg.revertBtn.isEnabled())
    dlg._do_revert()
    ok('revert restores the row count', tab.rowCount() == rows0, '%d vs %d' % (tab.rowCount(), rows0))
    rb = [k for k, v in before.items() if k in w.fit.fit_params and abs(w.fit.fit_params[k].value - v) > 1e-9]
    ok('revert restores the values', not rb, ', '.join(rb[:5]))
    ok('revert restores the all-fixed table', not any(p_.vary for k, p_ in w.fit.fit_params.items()
                                                      if k.startswith('__')))

    say('\n--- G5b  "Push + fit" refines what was fitted, on the all-fixed table ---')
    pushed = dict(vals)
    dlg._push(False)                       # "Push + fit" = this push, then the host's doFit
    app.processEvents()
    try:
        chi0 = float(np.sum(np.asarray(w.fit.residual(w.fit.fit_params, w.fitScaleComboBox.currentText())) ** 2))
    except Exception as exc:               # noqa: BLE001
        chi0 = np.nan
        say('      (pre-fit chi2 not available: %s)' % exc)
    w.doFit()
    app.processEvents()
    fp = w.fit.fit_params
    nfree = sum(1 for k in fp if fp[k].vary and not fp[k].expr)
    ok('the main-window fit has free parameters', nfree > 0, '%d free' % nfree)
    moved = [k for k in pushed if k in fp and fp[k].vary and abs(fp[k].value - pushed[k]) > 1e-9]
    ok('doFit moved the free parameters (it ran)', len(moved) > 0, '%d moved' % len(moved))
    res_ = getattr(w.fit, 'result', None)
    chi1 = float(getattr(res_, 'chisqr', np.nan))
    ok('the main-window fit improves on the pushed start', np.isfinite(chi0) and chi1 < chi0,
       'chi2 %.1f -> %.1f' % (chi0, chi1))
    ok('the main-window fit completed with a finite chi2', res_ is not None and np.isfinite(getattr(res_, 'chisqr', np.nan))
       and getattr(res_, 'nvarys', 0) == nfree, 'chi2 %s, nvarys %s' % (getattr(res_, 'chisqr', None), getattr(res_, 'nvarys', None)))
    newly = [k for k in fp if k.startswith('__%s_sig_' % mkey) and fp[k].vary and not fp[k].expr]
    ok('a freed roughness got the EDP fit bounds (not [0, inf))', newly and all(fp[k].min >= 0.5 and np.isfinite(fp[k].max) for k in newly),
       ', '.join('%s [%g, %g]' % (k, fp[k].min, fp[k].max) for k in newly))
    dlg._do_revert()
    ok('revert after a main-window fit restores the row count', w.mfitParamTableWidget[mkey].rowCount() == rows0,
       '%d vs %d' % (w.mfitParamTableWidget[mkey].rowCount(), rows0))

    say('\n--- G6a  the Result box (no new run), the dip column, several EDPs selected ---')
    WARNINGS = []                        # warning boxes raised by the dialog from here on
    _qmb = sys.modules[type(dlg).__module__].QMessageBox
    _qmb_warning = _qmb.warning
    _qmb.warning = staticmethod(lambda *a, **k: WARNINGS.append(str(a[2] if len(a) > 2 else a)))
    res0 = dlg.res
    cols = [dlg.table.horizontalHeaderItem(c).text() for c in range(dlg.table.columnCount())]
    ok('the EDP table shows each endpoint\'s dip and a box-count column', 'dip (dec)' in cols and 'boxes' in cols)
    ok('Apply to this result is enabled with a result shown', dlg.applyBtn.isEnabled())
    dlg.acceptSpin.setValue(1.0)
    dlg._apply_result()
    app.processEvents()
    narrow = dlg.res
    dlg.acceptSpin.setValue(res0.settings.accept_T)
    dlg._apply_result()
    app.processEvents()
    ok('a narrower accept window applied to the result accepts a subset; restoring it restores the result',
       set(narrow.accepted) <= set(res0.accepted) and dlg.res.accepted == res0.accepted,
       '%d / %d / %d accepted' % (len(narrow.accepted), len(res0.accepted), len(dlg.res.accepted)))
    dlg.lateralCombo.setCurrentIndex(1)
    dlg._apply_result()
    app.processEvents()
    ok('lateral regime incoherent (applied): the box fit is disabled', not dlg.fitBtn.isEnabled())
    dlg.lateralCombo.setCurrentIndex(0)
    dlg._apply_result()
    app.processEvents()
    ok('...and coherent again enables it', dlg.fitBtn.isEnabled())
    from PyQt5.QtCore import QItemSelectionModel
    dlg.table.clearSelection()
    sm = dlg.table.selectionModel()
    for r_ in (0, 1):
        sm.select(dlg.table.model().index(r_, 0), QItemSelectionModel.Select | QItemSelectionModel.Rows)
    app.processEvents()
    sel = dlg._selected_indices()
    ok('ctrl-click style selection gives two EDPs', len(sel) == 2, str(sel))

    say('\n--- G7  box screen, chosen N, fit, and a push that selects XLayers in the main window ---')
    res = dlg.res
    i0 = sel[0]
    info = dlg._screen_job(res, [i0], 4, True, 1, None, None)
    dlg._screen_done(info)
    app.processEvents()
    dlg.table.setCurrentCell(0, 0)
    app.processEvents()
    sc = dlg._screens.get(i0)
    ok('the screen ran (N 1..4, roughness per interface) and the table shows the box count',
       sc is not None and sorted(sc['fits']) == [1, 2, 3, 4] and sc['per_sigma']
       and dlg.table.item(0, cols.index('boxes')).text().startswith(str(sc['best'])),
       'best N %s' % (sc['best'] if sc else None))
    ok('the box panel follows the EDP shown (N spin on its lowest AIC)', dlg.boxNSpin.isEnabled() and
       dlg.boxNSpin.value() == sc['best'], dlg.boxInfo.text()[:120])
    n_pick = 2 if sc['best'] != 2 else 3
    dlg.boxNSpin.setValue(n_pick)
    app.processEvents()
    ok('choosing another N records it and the table says so', dlg._boxN.get(i0) == n_pick and
       dlg.table.item(0, cols.index('boxes')).text().startswith(str(n_pick)))
    # the main window on an unrelated function: the tool brings its own XLayers
    cat = w.categoryListWidget.findItems('PeakFunctions', Qt.MatchExactly)
    w.categoryListWidget.setCurrentItem(cat[0])
    it = w.funcListWidget.findItems('Gaussian', Qt.MatchExactly)
    w.funcListWidget.clearSelection()
    w.funcListWidget.setCurrentItem(it[0])
    it[0].setSelected(True)
    app.processEvents()
    dlg.refresh()
    app.processEvents()
    ok('with Gaussian in the main window the tool is still ready and offers XLayers',
       dlg._not_ready() is None and dlg._model_kind() == 'XLayers' and 'replacing Gaussian' in dlg.fitInfo.text(),
       dlg.fitInfo.text()[:160])
    func, params, native = dlg._fit_function()
    ok('the tool builds its own XLayers (R/R_F, roughness per interface)', type(func).__name__ == 'XLayers'
       and func.rrf and not func.fix_sig)
    prop = EF.propose_boxes(res, i0, N=n_pick, screen=sc, per_sigma=True)
    fits = EF.fit_family(func, params, res, dlg._zgrid(), native=native, resize=True, which=[i0],
                         boxes={i0: prop}, per_sigma=True)
    dlg._fits_done(fits)
    dlg.fitTable.selectRow(0)
    app.processEvents()
    n_warn = len(WARNINGS)
    dlg._push(False)
    app.processEvents()
    hf = w.fit.func
    mkey = w.mfitParamTabWidget.tabText(0)
    ok('the push selected XLayers in the main window', type(hf).__name__ == 'XLayers', dlg.status.text()[:200])
    ok('...with one roughness per interface, the data convention and the energy set',
       w.fit.params.get('fix_sig') is False and w.fit.params.get('rrf') == (not dlg.prep.normalised_here)
       and abs(float(w.fit.params.get('E', 0)) - res.settings.E) < 1e-9,
       'fix_sig %s rrf %s E %s' % (w.fit.params.get('fix_sig'), w.fit.params.get('rrf'), w.fit.params.get('E')))
    ok('...the layer table has the chosen box count', w.mfitParamTableWidget[mkey].rowCount() == n_pick + 2,
       '%d rows' % w.mfitParamTableWidget[mkey].rowCount())
    ft = dlg._selected_fit()
    vals = dict(ft.refined if ft.refined else ft.values)
    dlg._off_bounds(vals, ft)
    names = [k for k in vals if k.startswith('__%s_' % mkey) and k in w.fit.fit_params and not w.fit.fit_params[k].expr]
    bad = [k for k in names if abs(w.fit.fit_params[k].value - vals[k]) > 1e-4 * max(1, abs(vals[k]))]
    ok('...and the pushed values, no roughness tied', not bad and names and
       not any(w.fit.fit_params['__%s_sig_%03d' % (mkey, k)].expr for k in range(n_pick + 2)), ', '.join(bad[:5]))
    ok('no warning box during the switching push', len(WARNINGS) == n_warn, '; '.join(WARNINGS[n_warn:])[:200])
    _qmb.warning = _qmb_warning

    say('\n--- G6  guards ---')
    w.dataListWidget.clearSelection()
    app.processEvents()
    w.sfnames = []
    ok('no selection -> not ready', dlg._not_ready() is not None)
    dlg.close()
    return 1 if FAIL else 0


if __name__ == '__main__':
    rc = main()
    say('\n%s' % ('ALL PASS' if rc == 0 else ('SKIP' if rc == 77 else 'FAILURES: %s' % FAIL)))
    os._exit(rc)
