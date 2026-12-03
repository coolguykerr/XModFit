"""
validate_jointfit_gui.py -- headless regression for Phase-2 joint-fit GUI features:
seeding from individual fits, per-dataset joint view + plotting, .jpar save/load
(with a warn+skip for a missing dataset), .par-into-joint import, and Data-list
labeling. Runs offscreen in an env with the GUI deps (see cmc-py39). xraydb is
stubbed and modal dialogs neutralized (as in validate_perdataset_fit.py).

    QT_QPA_PLATFORM=offscreen python validate_jointfit_gui.py
"""
import os, sys, types, faulthandler
faulthandler.enable()

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
try:
    from xraydb import XrayDB as _R  # noqa
except Exception:
    _xr = types.ModuleType("xraydb")
    class _XrayDB:
        def __init__(self, *a, **k): pass
        def __getattr__(self, n): return lambda *a, **k: 0
    _xr.XrayDB = _XrayDB; _xr.f0 = lambda *a, **k: 0; _xr.__path__ = []
    sys.modules["xraydb"] = _xr
sys.path.insert(0, ROOT)

import numpy as np
from PyQt5.QtWidgets import QApplication
from PyQt5.QtCore import Qt

from tests.harness import check, finish


def main():
    app = QApplication.instance() or QApplication(sys.argv)
    import xmodfit
    import PyQt5.QtWidgets as _QtW
    class _MB:
        Ok = Yes = No = 0
        StandardButton = types.SimpleNamespace(Ok=0, Yes=0, No=0)   # scoped enums
        warning = question = information = staticmethod(lambda *a, **k: 0)
    xmodfit.QMessageBox = _MB
    _QtW.QMessageBox = _MB      # also covers joint_fit_panel's local `from ... import QMessageBox`
    class _Prog:
        def __init__(self, *a, **k): pass
        def wasCanceled(self): return False
        def __getattr__(self, n): return lambda *a, **k: None
    xmodfit.QProgressDialog = _Prog
    class _FRD:
        def __init__(self, *a, **k): pass
        def exec_(self): return 0
        def show(self): pass
    xmodfit.FitResultDialog = _FRD
    # a missing data file prompts for its new location (T12 resolve callback):
    # neutralised as "cancelled" unless a test queues an answer in FILE_ANSWERS
    class _FD:
        @staticmethod
        def getOpenFileName(*a, **k):
            FILE_PROMPTS.append(a[1] if len(a) > 1 else '')
            return (FILE_ANSWERS.pop(0) if FILE_ANSWERS else ''), ''
    xmodfit.QFileDialog = _FD

    w = xmodfit.XModFit()

    # two datasets
    d1 = os.path.join(os.environ.get("TEMP", ROOT), "jf_ds1.txt")
    d2 = os.path.join(os.environ.get("TEMP", ROOT), "jf_ds2.txt")
    q = np.linspace(0.02, 0.30, 40)
    for p, amp in ((d1, 1.0), (d2, 2.0)):
        np.savetxt(p, np.c_[q, amp * np.exp(-((q - 0.1) ** 2) / 0.002) + 0.01,
                            np.full_like(q, 0.02)], header="x y yerr")
    w.addData(fnames=[d1, d2])
    names = [w.dataListWidget.item(i).text() for i in range(w.dataListWidget.count())]
    check("two datasets loaded", len(names) == 2)

    w.categoryListWidget.setCurrentItem(w.categoryListWidget.findItems("XRR", Qt.MatchExactly)[0])
    w.funcListWidget.setCurrentItem(w.funcListWidget.findItems("XLayers", Qt.MatchExactly)[0])

    # ---- seeding from individual fits ----
    # select both (creates each dataset's store entry), THEN set distinct qoff values
    # directly on the stored funcs -- done LAST so no update_plot round-trip (which
    # reads the param tables) clobbers them before add reads the store.
    w.dataListWidget.clearSelection()
    w.dataListWidget.item(0).setSelected(True)
    w.dataListWidget.item(1).setSelected(True)
    for nm, val in ((names[0], 0.11), (names[1], 0.22)):
        f = w.dataset_fits[nm]
        f.func.params['qoff'].set(value=val, vary=1)
        f.func.__dict__['qoff'] = val
        f._is_fitted = True      # mark as "fitted" for labeling / comparison
    w.jointFitPanel.add_selected_datasets()
    spec = w.jointFitPanel.spec
    by = {e.name: e for e in spec.datasets}
    check("both datasets added to joint fit", len(spec.datasets) == 2)
    check("ds0 seeded from its individual fit (qoff=0.11)",
          abs(by[names[0]].model.params['qoff'].value - 0.11) < 1e-9)
    check("ds1 seeded from its individual fit (qoff=0.22)",
          abs(by[names[1]].model.params['qoff'].value - 0.22) < 1e-9)

    # ---- run the joint fit ----
    for e in spec.datasets:
        e.model.params['qoff'].set(vary=1)
    spec.set_shared('qoff')   # share qoff -> joint has fewer free params than the
                              # individuals, so the nested F-test has a real DOF difference
    w.fitIterationLineEdit.setText("20")
    w.jointFitEnabled = True
    w.run_joint_fit()
    jf = w.jointFit
    check("jointFit persisted with 2 objectives", jf is not None and len(jf.objectives) == 2)
    check("per-dataset objective models are independent",
          jf.objectives[0]["func"] is not jf.objectives[1]["func"])

    # ---- per-dataset joint VIEW + plot ----
    w.jointFitPanel._on_select_dataset(names[0])
    check("selecting a joint dataset activates the JointFit", w.fit is w.jointFit)
    check("joint fit curve drawn in main plot",
          any('[joint:' in k for k in getattr(w.plotWidget, 'data', {}).keys()))
    check("param tables show the current joint objective",
          w.fit.func is jf.objectives[jf._current]["func"])

    # ---- list-driven population + multi-select overlay ----
    jp = w.jointFitPanel
    def _sfit_val(key):
        for r in range(w.sfitParamTableWidget.rowCount()):
            if w.sfitParamTableWidget.item(r, 0).text() == key:
                return w.sfitParamTableWidget.item(r, 1).text()
        return None
    jp.datasetList.clearSelection()
    jp.datasetList.item(0).setSelected(True)
    check("joint list selection populates the Parameters tables", _sfit_val('qoff') is not None)
    jp.datasetList.item(1).setSelected(True)   # both selected -> overlay
    njoint = sum(1 for k in getattr(w.plotWidget, 'data', {}).keys() if '[joint:' in k)
    check("multi-select overlays both joint curves", njoint >= 2)

    # ---- Model Comparison (nested / non-nested / missing) ----
    # chi-square is computed BY EVALUATION now (no lmfit .result needed) -- a loaded
    # .par counts as fit via _is_fitted.
    for nm in names:
        w.dataset_fits[nm]._is_fitted = True
    w.computeModelComparison()                         # nested (XLayers, fname None on all)
    txt = w.compareTextEdit.toPlainText()
    check("model comparison (nested) shows the F-test", 'F =' in txt)
    check("model comparison shows AIC and BIC", 'AIC' in txt and 'BIC' in txt)
    w.dataset_fits[names[0]].func.fname = 'structA.pdb'   # force non-nested
    w.dataset_fits[names[1]].func.fname = 'structB.pdb'
    w.computeModelComparison()
    txt2 = w.compareTextEdit.toPlainText()
    check("model comparison detects non-nested (different PDBs)", 'NON-NESTED' in txt2)
    check("non-nested omits the F-test", 'F =' not in txt2)
    w.dataset_fits[names[0]]._is_fitted = False
    w.computeModelComparison()
    check("comparison aborts cleanly when an individual fit is missing",
          'INDIVIDUAL fit' in w.compareTextEdit.toPlainText())
    w.dataset_fits[names[0]]._is_fitted = True
    # incomplete .jpar -> specific 'redo' error
    jf._is_fitted = False; jf._jpar_incomplete = True
    w.computeModelComparison()
    check("incomplete-.jpar joint -> 'redo' comparison error",
          're-run' in w.compareTextEdit.toPlainText().lower() or 'incomplete' in w.compareTextEdit.toPlainText().lower())
    jf._is_fitted = True; jf._jpar_incomplete = False
    for nm in names:
        w.dataset_fits[nm].func.__dict__.pop('fname', None)

    # ---- fixed params forced-shared (incl the PDB) across the joint fit ----
    jf.objectives[0]['func'].__dict__['E'] = 10.0
    jf.objectives[1]['func'].__dict__['E'] = 8.0
    jf.objectives[0]['func'].fname = 'structA.pdb'
    jf.objectives[1]['func'].fname = 'structB.pdb'
    w.fit = jf
    w._sync_joint_fixed_params(jf.objectives[0]['func'])
    check("fixed scalar (E) shared across joint objectives", jf.objectives[1]['func'].E == 10.0)
    check("PDB fname shared across joint objectives", jf.objectives[1]['func'].fname == 'structA.pdb')
    jf.set_current(0)
    jf.objectives[0]['func'].__dict__['E'] = 5.0
    w._fan_fixed_to_objectives('E')
    check("editing a fixed param fans to all objectives", jf.objectives[1]['func'].E == 5.0)
    w.fit = jf

    # ---- load .par into joint (apply one file's values to all datasets) ----
    par_path = os.path.join(os.environ.get("TEMP", ROOT), "into_joint.par")
    with open(par_path, "w") as fh:
        fh.write("#File\n#Category: XRR\n#Function: XLayers\n#Xrange=np.linspace(0.0,1.0,100)\n"
                 "#Fit Range=0.02:0.3\n#Fit Method=leastsq\n#Fit Scale=Linear\n#Fit Iterations=1000\n"
                 "#Fixed Parameters:\n#param\tvalue\n"
                 "#Single fitting parameters:\n#param\tvalue\tfit\tmin\tmax\texpr\tbrute_step\n"
                 "qoff\t0.077\t1\t-inf\tinf\tNone\t0.1\n"
                 "#Multiple fitting parameters:\n#param\tvalue\tfit\tmin\tmax\texpr\tbrute_step\n")
    w.loadParIntoJoint(fname=par_path)
    check("load .par into joint applied to ds0",
          abs(by[names[0]].model.params['qoff'].value - 0.077) < 1e-9)
    check("load .par into joint applied to ds1",
          abs(by[names[1]].model.params['qoff'].value - 0.077) < 1e-9)

    # ---- data-list labeling ----
    w._refresh_data_labels()
    it0 = next(w.dataListWidget.item(i) for i in range(w.dataListWidget.count())
               if w.dataListWidget.item(i).text() == names[0])
    check("labeled dataset is bold", it0.font().bold())
    check("labeled dataset tooltip mentions individual fit",
          "individual fit" in it0.toolTip())
    check("data-list item text unchanged (still the dataset key)", it0.text() == names[0])

    # ---- save .jpar ----
    jpar = os.path.join(os.environ.get("TEMP", ROOT), "test.jpar")
    saved_qoff0 = by[names[0]].model.params['qoff'].value
    w.saveJointFit(fname=jpar)
    check(".jpar file written", os.path.exists(jpar))

    # ---- remove ds1 from Data, then load .jpar -> ds1 skipped, ds0 restored ----
    w.dataListWidget.clearSelection()
    for i in range(w.dataListWidget.count()):
        it = w.dataListWidget.item(i)
        it.setSelected(it.text() == names[1])
    w.removeData()
    check("ds1 removed from Data list", names[1] not in [w.dataListWidget.item(i).text()
                                                          for i in range(w.dataListWidget.count())])
    try:
        os.remove(d2)   # make ds1's file un-findable so the load-missing path warns+skips
    except OSError:
        pass
    w.loadJointFit(fname=jpar)   # prompt stubbed Yes -> tries disk -> not found -> skip
    spec2 = w.jointFitPanel.spec
    check("loadJointFit skipped the not-found dataset (only ds0 associated)",
          spec2.dataset_names == [names[0]])
    check("loadJointFit restored ds0's saved params",
          abs(spec2.datasets[0].model.params['qoff'].value - saved_qoff0) < 1e-6)

    # ==== Phase-4 checks ====
    from joint_fit_panel import display_name as _dn
    check("display_name shows 'num: basename'", _dn('3<>C:/x/foo.pdb') == '3: foo.pdb')
    it = w.dataListWidget.item(0)
    check("data-list item.text() is still the full key (delegate only paints)", '<>' in it.text())
    ck = it.text()
    c1, c2 = w._curve_color_for(ck, 'a'), w._curve_color_for(ck, 'a')
    check("_curve_color_for is stable + hex", c1 == c2 and str(c1).startswith('#'))
    _k0 = list(w.data[ck].keys())[0]
    check("data curve color matches _curve_color_for",
          w.data[ck][_k0].get('color') == w._curve_color_for(ck, _k0))
    jp2 = w.jointFitPanel
    if jp2.datasetList.count() > 0:
        # Item B2 selection model: PLAIN click = mutually exclusive lists (classic);
        # Ctrl+click = overlay individual (dashed) + joint (solid). Headless can't set
        # real keyboard state, so override the isolated modifier probe.
        dk = w.dataListWidget.item(0).text()
        if dk in w.dataset_fits:
            w.dataset_fits[dk]._is_fitted = True     # ensure an individual curve exists

        # ---- default (no modifier): lists stay MUTUALLY EXCLUSIVE ----
        w._overlay_modifier_active = lambda: False
        jp2.datasetList.clearSelection(); w.dataListWidget.clearSelection()
        for i in range(jp2.datasetList.count()):
            if jp2.datasetList.item(i).text() == dk:
                jp2.datasetList.item(i).setSelected(True)   # plain-select joint
        check("plain click: selecting joint clears the individual selection",
              len(w.dataListWidget.selectedItems()) == 0)
        w.dataListWidget.item(0).setSelected(True)          # plain-select individual
        check("plain click: selecting individual clears the joint selection",
              len(jp2.datasetList.selectedItems()) == 0)

        # ---- Ctrl held: OVERLAY (both lists coexist) ----
        w._overlay_modifier_active = lambda: True
        jp2.datasetList.clearSelection(); w.dataListWidget.clearSelection()
        for i in range(jp2.datasetList.count()):
            if jp2.datasetList.item(i).text() == dk:
                jp2.datasetList.item(i).setSelected(True)
        w.dataListWidget.item(0).setSelected(True)
        check("Ctrl+click keeps both selections (overlay enabled)",
              len(jp2.datasetList.selectedItems()) > 0 and len(w.dataListWidget.selectedItems()) > 0)
        # check the CURRENTLY-plotted curves for THIS dataset (individual-view fits also
        # use [indiv:N] keys now, so scan selDataNames for dk's fnum, not the whole dict)
        _fnum = dk.split('<>')[0]
        _plotted = list(getattr(w.plotWidget, 'selDataNames', []) or [])
        _iname = next((k for k in _plotted if ('[indiv:%s]' % _fnum) in k), None)
        check("Ctrl overlay draws individual+joint curves",
              _iname is not None and any(('[joint:%s]' % _fnum) in k for k in _plotted))
        check("overlaid individual curve is dashed",
              _iname is not None and w.plotWidget.linestyle.get(_iname) == Qt.DashLine)

        # ---- blank-click / deselect-all in the joint list clears the joint view ----
        w._overlay_modifier_active = lambda: False
        w.dataListWidget.clearSelection()      # nothing individual selected
        jp2.datasetList.clearSelection()       # -> _on_dataset_list_selection(empty) -> clear_joint_view
        check("blank-click in the joint list clears the plot (no curves shown)",
              len(getattr(w.plotWidget, 'selDataNames', [1])) == 0)
    # loading a .par marks the (individual) dataset already-fit
    w.dataListWidget.setCurrentRow(0)
    dk = w.dataListWidget.item(0).text()
    if dk in w.dataset_fits:
        w.dataset_fits[dk]._is_fitted = False
    w.loadParameters(fname=par_path)
    check("loading a .par sets individual _is_fitted",
          getattr(w.dataset_fits.get(w.dataListWidget.item(0).text()), '_is_fitted', False))
    # after a joint fit, the Fit button does an INDIVIDUAL fit (dispatch fix) and marks it
    _called = {'joint': False}
    _orig = w.run_joint_fit
    w.run_joint_fit = lambda *a, **k: _called.__setitem__('joint', True)
    w.dataListWidget.setCurrentRow(0)
    w.dataListWidget.item(0).setSelected(True)
    dk = w.dataListWidget.item(0).text()
    w.dataset_fits[dk].fit_params['qoff'].set(vary=1)
    w.dataset_fits[dk]._is_fitted = False
    try:
        w.doFit()
    except Exception:
        import traceback; traceback.print_exc()
    w.run_joint_fit = _orig
    check("Fit button does an individual fit when no joint dataset is selected", not _called['joint'])
    check("individual fit after a joint fit sets _is_fitted",
          getattr(w.dataset_fits.get(dk), '_is_fitted', False))

    # ==== Phase-5 checks ====
    # overlay: collapsible body + no separate dock
    check("joint panel has a collapsible body", hasattr(w.jointFitPanel, 'body'))
    check("no separate joint-fit dock (overlay under Data list)", not hasattr(w, 'jointFitDock'))
    w.jointFitPanel.enableCheck.setChecked(False)
    _off = w.jointFitPanel.body.isVisibleTo(w.jointFitPanel)
    w.jointFitPanel.enableCheck.setChecked(True)
    _on = w.jointFitPanel.body.isVisibleTo(w.jointFitPanel)
    check("enable checkbox expands/collapses the body", (not _off) and _on)

    # CI button reflects per-dataset fit status
    dk0 = w.dataListWidget.item(0).text()
    w.dataListWidget.setCurrentRow(0)
    w.dataset_fits[dk0]._is_fitted = True
    w._update_ci_button_state()
    check("CI button enabled for a fitted dataset", w.calcConfInterButton.isEnabled())
    w.fit = w.jointFit
    w._update_ci_button_state()
    check("CI button disabled for a joint active view", not w.calcConfInterButton.isEnabled())

    # CI baseline: par-loaded (result None) + a varying param -> runs a fit; none -> flag
    f0 = w.dataset_fits[dk0]
    w.fit = f0                       # ensure the individual fit is the active one
    w.sfnames = [dk0]
    f0.result = None
    f0.fit_params['qoff'].set(vary=1)
    ok, _msg = w._ensure_ci_baseline()
    check("CI baseline runs a fit when result is missing",
          ok and getattr(getattr(f0, 'result', None), 'redchi', None) is not None)
    for _p in f0.fit_params.values():
        _p.set(vary=0)
    f0.result = None
    ok2, msg2 = w._ensure_ci_baseline()
    check("CI baseline flags when there are no free parameters",
          (not ok2) and 'fittable' in msg2.lower())

    # fitCallback is JointFit-safe (drives the joint progress screen)
    import numpy as _np
    w.fit = w.jointFit
    w.fit_method = 'leastsq'
    w.showFitInfoDlg()
    w.fitData = []; w.tchisqr = 1e30
    try:
        w.fitCallback({}, 1, _np.zeros(20), 'Linear'); _jc = True
    except Exception:
        import traceback; traceback.print_exc(); _jc = False
    try:
        w.closeFitInfoDlg()
    except Exception:
        pass
    check("fitCallback is JointFit-safe (progress works for joint fits)", _jc and len(w.fitData) == 1)

    section_io5(xmodfit)
    return finish()


FILE_PROMPTS, FILE_ANSWERS = [], []


def section_io5(xmodfit):
    """IO5 (WS3 T12): GUI Save/Load Joint Fit on the shared .jpar code."""
    import shutil
    import joint_fit_io as jio
    calls = {'warning': [], 'information': [], 'question': []}

    class _SB:
        Ok, Yes, No = 0x400, 0x4000, 0x10000

    class _MB(_SB):
        StandardButton = _SB
        answer = [_SB.Yes]
        warning = staticmethod(lambda *a, **k: calls['warning'].append(a) or 0)
        information = staticmethod(lambda *a, **k: calls['information'].append(a) or 0)
        question = staticmethod(
            lambda *a, **k: calls['question'].append(a) or _MB.answer[0])

    def reset():
        for v in calls.values():
            del v[:]
        del FILE_PROMPTS[:]
        del FILE_ANSWERS[:]

    def info_text():
        return '\n'.join(str(a[2]) for a in calls['information'])

    saved_mb = xmodfit.QMessageBox
    xmodfit.QMessageBox = _MB
    try:
        tmp = os.path.join(os.environ.get("TEMP", ROOT), "jf_io5")
        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(os.path.join(tmp, "moved"))
        q = np.linspace(0.02, 0.30, 40)
        pa, pb = os.path.join(tmp, "io5_a.txt"), os.path.join(tmp, "io5_b.txt")
        for p, amp in ((pa, 1.0), (pb, 2.0)):
            np.savetxt(p, np.c_[q, amp * np.exp(-((q - 0.1) ** 2) / 0.002) + 0.01,
                                np.full_like(q, 0.02), np.arange(q.size)],
                       header="q R dR extra")
        w = xmodfit.XModFit()
        w.addData(fnames=[pa, pb])
        names = [w.dataListWidget.item(i).text() for i in range(w.dataListWidget.count())]
        w.categoryListWidget.setCurrentItem(w.categoryListWidget.findItems("XRR", Qt.MatchExactly)[0])
        w.funcListWidget.setCurrentItem(w.funcListWidget.findItems("XLayers", Qt.MatchExactly)[0])
        w.dataListWidget.clearSelection()
        for i in range(w.dataListWidget.count()):
            w.dataListWidget.item(i).setSelected(True)
        w.jointFitPanel.add_selected_datasets()
        spec = w.jointFitPanel.spec
        check("IO5 two datasets in the joint spec", len(spec.datasets) == 2)
        for e in spec.datasets:
            e.model.params['qoff'].set(vary=1)
        spec.set_shared('qoff')
        spec.datasets[0].fit_xmin, spec.datasets[0].fit_xmax = 0.0123456789, 0.2
        spec.rescale_errors, spec.rescale_inflate_only = 'per_dataset', False
        logx = 'np.logspace(-2, -0.5, 37)'
        w.dataset_fits[names[1]]._xmod_xexpr = logx
        cols = list(w.dlg_data[names[0]]['data'].columns)
        p = os.path.join(tmp, "io5.jpar")
        _sp = w.jointFitPanel.spec
        _before = [e.model.__dict__.get('_xmod_xexpr', 'unset') for e in _sp.datasets]
        reset()
        w.saveJointFit(fname=p)
        txt = open(p).read()
        check('IO5 save leaves the live models x expression as it was',
              [e.model.__dict__.get('_xmod_xexpr', 'unset') for e in _sp.datasets]
              == _before, _before)
        # the save sets each model's x expression for the write only; do the same here
        for e in _sp.datasets:
            e.model._xmod_xexpr = (getattr(w.dataset_fits.get(e.name), '_xmod_xexpr', None)
                                   or w.xLineEdit.text())
        _expect = jio.jpar_text(_sp, w._joint_settings(), base_dir=os.path.dirname(p))
        for e, b in zip(_sp.datasets, _before):
            if b == 'unset':
                e.model.__dict__.pop('_xmod_xexpr', None)
            else:
                e.model._xmod_xexpr = b
        check('IO5 same text as jpar_text', txt == _expect)
        check('IO5 full-precision window', '0.0123456789' in txt)
        check('IO5 rescale written', '#RescaleErrors: per_dataset' in txt)
        check('IO5 columns written', '#Columns=x:' in txt)
        check('IO5 columns are names, yerr offset by the None entry',
              '#Columns=x:%s;y:%s;yerr:%s' % (cols[0], cols[1], cols[2]) in txt,
              (cols, [l for l in txt.splitlines() if l.startswith('#Columns')]))
        check('IO5 the dataset x expression (logspace) is written',
              ('#Xrange=%s' % logx) in txt)
        check('IO5 relative dataset paths', '#Dataset: io5_a.txt' in txt
              and '#Dataset: io5_b.txt' in txt and '<>' not in txt)
        check('IO5 save shows the success box', len(calls['information']) == 1
              and not calls['warning'], calls)

        # a fresh window with no data: Yes -> both files are loaded into the Data list
        w2 = xmodfit.XModFit()
        reset()
        w2.loadJointFit(fname=p)
        s2 = w2.jointFitPanel.spec
        dl = [w2.dataListWidget.item(i).text() for i in range(w2.dataListWidget.count())]
        check('IO5 load asks once about the 2 unloaded files', len(calls['question']) == 1
              and '2 dataset(s)' in str(calls['question'][0][2]), calls['question'])
        check('IO5 both datasets loaded into the Data list and associated',
              len(dl) == 2 and s2.dataset_names == dl, (dl, s2.dataset_names))
        check('IO5 rescale applied to the spec',
              s2.rescale_errors == 'per_dataset' and not s2.rescale_inflate_only)
        jf2 = getattr(w2, 'jointFit', None)
        check('IO5 compiled JointFit installed, rescale on it',
              jf2 is not None and w2.fit is jf2 and len(jf2.objectives) == 2
              and jf2.rescale_errors == 'per_dataset')
        check('IO5 full-precision window reloaded',
              s2.datasets[0].fit_xmin == 0.0123456789 and s2.datasets[0].fit_xmax == 0.2)
        # (compile replaces model.x by the data x, so read the grid back headless)
        _hs = jio.spec_from_jpar(txt, tmp)[0]
        check('IO5 logspace model grid reloaded',
              np.array_equal(np.asarray(_hs.datasets[1].model.x), np.logspace(-2, -0.5, 37)))
        check('IO5 share group restored', len(s2.groups) == 1
              and len(s2.groups[0].endpoints) == 2)
        check('IO5 columns reloaded', getattr(s2.datasets[0], 'columns', None) ==
              {'x': cols[0], 'y': cols[1], 'yerr': cols[2]},
              getattr(s2.datasets[0], 'columns', None))
        check('IO5 message lists both files as loaded from disk',
              'Loaded from disk' in info_text() and 'io5_a.txt' in info_text()
              and 'io5_b.txt' in info_text(), info_text())
        check('IO5 no file prompt when every file exists', not FILE_PROMPTS)

        # declined (No): only the loaded dataset is associated; nothing is read
        # from disk or built for the declined one (it is unreadable here, and its
        # block carries a saved value the model lacks)
        pc = os.path.join(tmp, "io5_other.txt")      # two files: addData shows no dialog
        shutil.copy(pa, pc)
        lines = txt.splitlines()
        i_b = lines.index('#Dataset: io5_b.txt')
        i_s = lines.index('#Single fitting parameters:', i_b)
        lines.insert(i_s + 2, 'zzb\t1\t0\t-inf\tinf\tNone\t0.1')
        pno = os.path.join(tmp, "io5_no.jpar")
        open(pno, 'w').write('\n'.join(lines) + '\n')
        good_b = open(pb).read()
        open(pb, 'w').write('this is not a data file\n')
        w3 = xmodfit.XModFit()
        w3.addData(fnames=[pa, pc])
        reset()
        _orig_sfj, _got = jio.spec_from_jpar, []
        def _spy(*a, **k):
            r = _orig_sfj(*a, **k)
            _got.append(r)
            return r
        jio.spec_from_jpar = _spy
        _MB.answer[0] = _SB.No
        try:
            w3.loadJointFit(fname=pno)
        finally:
            jio.spec_from_jpar = _orig_sfj
            _MB.answer[0] = _SB.Yes
            open(pb, 'w').write(good_b)
        _rep = _got[0][3] if _got else None
        check('IO5 No: nothing read from disk, no build note for the declined dataset',
              _rep is not None and not _rep.loaded_from_disk
              and not any('zzb' in n for n in _rep.notes)
              and 'zzb' not in info_text() and 'could not read' not in info_text(),
              (None if _rep is None else (_rep.loaded_from_disk, _rep.notes), info_text()))
        check('IO5 No: the unreadable declined file is listed as not loaded',
              'Skipped (not loaded in the Data list):\n  io5_b.txt' in info_text(), info_text())
        s3 = w3.jointFitPanel.spec
        check('IO5 No: only the loaded dataset is associated',
              len(s3.datasets) == 1 and s3.dataset_names[0] in w3.data
              and 'io5_a.txt' in s3.dataset_names[0]
              and w3.dataListWidget.count() == 2, s3.dataset_names)
        check('IO5 No: the other is listed as skipped',
              'Skipped' in info_text() and 'io5_b.txt' in info_text(), info_text())

        # a moved AND renamed file: the prompt's answer is loaded and bound
        moved = os.path.join(tmp, "moved", "io5_b_renamed.txt")
        shutil.move(pb, moved)
        w4 = xmodfit.XModFit()
        reset()
        FILE_ANSWERS.append(moved)
        w4.loadJointFit(fname=p)
        s4 = w4.jointFitPanel.spec
        check('IO5 moved file: one prompt, naming the missing file',
              len(FILE_PROMPTS) == 1 and 'io5_b.txt' in str(FILE_PROMPTS[0]), FILE_PROMPTS)
        check('IO5 moved file: both associated, keys from the Data list',
              len(s4.datasets) == 2 and all(n in w4.data for n in s4.dataset_names)
              and any('io5_b_renamed' in n for n in s4.dataset_names), s4.dataset_names)
        check('IO5 moved file: compiled', getattr(w4, 'jointFit', None) is not None
              and len(w4.jointFit.objectives) == 2)
        # the moved-file prompt cancelled: listed as not found, the other still loads
        w6 = xmodfit.XModFit()
        w6.addData(fnames=[pa, pc])
        reset()
        w6.loadJointFit(fname=p)
        check('IO5 cancelled prompt: "Could NOT be found", one dataset associated',
              len(FILE_PROMPTS) == 1 and 'Could NOT be found' in info_text()
              and 'io5_b.txt' in info_text().split('Could NOT be found')[1]
              and len(w6.jointFitPanel.spec.datasets) == 1, info_text())
        shutil.move(moved, pb)

        # a covariance sidecar shared by two datasets and missing: asked about once
        lines = txt.splitlines()
        for i in [k for k, l in enumerate(lines) if l.startswith('#FitRange=')][::-1]:
            lines.insert(i + 1, '#Cov: gone.cov')
        pcov = os.path.join(tmp, "io5_cov.jpar")
        open(pcov, 'w').write('\n'.join(lines) + '\n')
        w7 = xmodfit.XModFit()
        w7.addData(fnames=[pa, pb])
        reset()
        w7.loadJointFit(fname=pcov)
        check('IO5 a shared missing sidecar is asked about once',
              len(FILE_PROMPTS) == 1 and 'gone.cov' in str(FILE_PROMPTS[0]), FILE_PROMPTS)

        # a model that cannot be built, and a saved value the model lacks
        bad = os.path.join(tmp, "io5_bad.jpar")
        lines = txt.splitlines()
        i_b = lines.index('#Dataset: io5_b.txt')
        lines[i_b + 2] = '#Function: NoSuchModel'
        i_s = lines.index('#Single fitting parameters:')
        lines.insert(i_s + 2, 'zz\t1\t0\t-inf\tinf\tNone\t0.1')
        open(bad, 'w').write('\n'.join(lines) + '\n')
        w5 = xmodfit.XModFit()
        w5.addData(fnames=[pa, pb])
        reset()
        w5.loadJointFit(fname=bad)
        check('IO5 build failure: dataset listed as (model build failed)',
              '(model build failed' in info_text() and 'NoSuchModel' in info_text(),
              info_text())
        check('IO5 build notes surfaced (the unknown parameter zz)',
              'zz' in info_text(), info_text())
        check('IO5 build failure: the other dataset still associated',
              len(w5.jointFitPanel.spec.datasets) == 1)

        # the moved helpers are wrappers over joint_fit_io
        check('IO5 _parse_fitrange delegates',
              w._parse_fitrange('0.0123456789:') == jio.parse_fitrange('0.0123456789:'))
        import io, contextlib
        _err = io.StringIO()
        with contextlib.redirect_stderr(_err):     # it prints the traceback, as before
            _m = w._build_joint_model({'func': 'NoSuchModel', 'category': 'XRR'})
        check('IO5 _build_joint_model: ModelBuildError -> None, traceback printed',
              _m is None and 'ModelBuildError' in _err.getvalue())
        check('IO5 _loaded_key_for_path uses the library rule',
              w._loaded_key_for_path(pa) == jio.loaded_key_for_path(w.data, pa) == names[0])
    finally:
        xmodfit.QMessageBox = saved_mb


if __name__ == "__main__":
    sys.exit(main())
