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
    # spy on the joint least-squares call: the Fit Iterations box must reach it as
    # maxiter (it was dropped, so every joint fit stopped at the 1000 default; A1.22)
    import Joint_Fit_Routines as _JFR
    _seen = {}
    _orig_pf = _JFR.JointFit.perform_fit
    def _spy_pf(self, *a, **k):
        _seen['maxiter'] = k.get('maxiter', 'absent')
        return _orig_pf(self, *a, **k)
    _JFR.JointFit.perform_fit = _spy_pf
    try:
        w.run_joint_fit()
    finally:
        _JFR.JointFit.perform_fit = _orig_pf
    check("joint fit honours the Fit Iterations box (maxiter=20) (A1.22)",
          _seen.get('maxiter') == 20, "saw maxiter=%r" % (_seen.get('maxiter'),))
    jf = w.jointFit
    check("jointFit persisted with 2 objectives", jf is not None and len(jf.objectives) == 2)
    check("no library open: the GUI fit has no library, parent or sources (G1)",
          getattr(jf, 'library', 1) is None and getattr(jf, 'library_parent', 1) is None
          and getattr(jf, 'library_sources', 1) is None)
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
    section_g1(xmodfit)
    section_g2(xmodfit)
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
        _expect = jio.jpar_text(_sp, w._joint_settings(), base_dir=None)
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
        _dlines = [l[len('#Dataset: '):] for l in txt.splitlines() if l.startswith('#Dataset: ')]
        check('IO5 absolute dataset paths (an older build can open the file; WS3 I3)',
              len(_dlines) == 2 and all(os.path.isabs(d) and os.path.exists(d) for d in _dlines)
              and [os.path.basename(d) for d in _dlines] == ['io5_a.txt', 'io5_b.txt']
              and '<>' not in txt, _dlines)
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
        # load still accepts relative paths (a library export, or a file from a WS3 build)
        prel = os.path.join(tmp, "io5_rel.jpar")
        open(prel, 'w').write(jio.jpar_text(_sp, w._joint_settings(), base_dir=tmp))
        check('IO5 the relative-path file really is relative',
              '#Dataset: io5_a.txt' in open(prel).read())
        w2r = xmodfit.XModFit()
        reset()
        w2r.loadJointFit(fname=prel)
        check('IO5 a relative-path .jpar loads (both datasets associated)',
              len(w2r.jointFitPanel.spec.datasets) == 2
              and all(n in w2r.data for n in w2r.jointFitPanel.spec.dataset_names),
              w2r.jointFitPanel.spec.dataset_names)

        # declined (No): only the loaded dataset is associated; nothing is read
        # from disk or built for the declined one (it is unreadable here, and its
        # block carries a saved value the model lacks)
        pc = os.path.join(tmp, "io5_other.txt")      # two files: addData shows no dialog
        shutil.copy(pa, pc)
        lines = txt.splitlines()
        i_b = next(k for k, l in enumerate(lines)
                   if l.startswith('#Dataset: ') and l.endswith('io5_b.txt'))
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
        i_b = next(k for k, l in enumerate(lines)
                   if l.startswith('#Dataset: ') and l.endswith('io5_b.txt'))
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


def section_g1(xmodfit):
    """G1 (WS3 T13): the File > Fit library submenu and autosave of GUI joint fits."""
    import shutil
    import PyQt5.QtWidgets as _QtW
    import joint_fit_library as jlib
    calls = {'warning': [], 'information': [], 'question': []}

    class _SB:
        Ok, Yes, No, Cancel = 0x400, 0x4000, 0x10000, 0x400000

    class _MB(_SB):
        StandardButton = _SB
        answer = [_SB.Yes]
        warning = staticmethod(lambda *a, **k: calls['warning'].append(a) or 0)
        information = staticmethod(lambda *a, **k: calls['information'].append(a) or 0)
        question = staticmethod(
            lambda *a, **k: calls['question'].append(a) or _MB.answer[0])

    items_asked, item_answers = [], []

    class _ID:                  # QInputDialog: getItem answers from item_answers
        @staticmethod
        def getItem(parent, title, label, items, current=0, editable=True, *a, **k):
            items_asked.append((label, list(items), current))
            if item_answers:
                return item_answers.pop(0)(list(items)), True
            return '', False

        @staticmethod
        def getText(*a, **k):
            return '', False

        @staticmethod
        def getMultiLineText(*a, **k):
            return '', False

    class _Settings:            # QSettings stand-in (the real one is the user's registry)
        store = {}

        def value(self, k, default=None):
            return self.store.get(k, default)

        def setValue(self, k, v):
            self.store[k] = v

    dir_prompts = []

    class _FD:
        @staticmethod
        def getOpenFileName(*a, **k):
            FILE_PROMPTS.append(a[1] if len(a) > 1 else '')
            return (FILE_ANSWERS.pop(0) if FILE_ANSWERS else ''), ''

        @staticmethod
        def getExistingDirectory(*a, **k):
            dir_prompts.append(a[2] if len(a) > 2 else k.get('directory'))
            return FILE_ANSWERS.pop(0) if FILE_ANSWERS else ''

    shown = []

    def reset():
        for v in calls.values():
            del v[:]
        del FILE_PROMPTS[:]
        del FILE_ANSWERS[:]
        del items_asked[:]
        del item_answers[:]

    def captured(fn, **kw):
        """Run ``fn(**kw)`` and return the text it sends to ``_showLibraryText``."""
        del shown[:]
        fn(**kw)
        return shown[-1][1] if shown else ''

    saved = xmodfit.QMessageBox, xmodfit.QFileDialog, _QtW.QInputDialog
    xmodfit.QMessageBox, xmodfit.QFileDialog, _QtW.QInputDialog = _MB, _FD, _ID
    try:
        tmp = os.path.join(os.environ.get("TEMP", ROOT), "jf_g1")
        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(tmp)
        q = np.linspace(0.02, 0.30, 40)
        pa, pb = os.path.join(tmp, "g1_a.txt"), os.path.join(tmp, "g1_b.txt")
        for p, amp in ((pa, 1.0), (pb, 2.0)):
            np.savetxt(p, np.c_[q, amp * np.exp(-((q - 0.1) ** 2) / 0.002) + 0.01,
                                np.full_like(q, 0.02), np.linspace(0.01, 0.05, q.size)],
                       header="q R dR dR2")
        w = xmodfit.XModFit()
        w._librarySettings = lambda: _Settings()
        w._showLibraryText = lambda title, text, **k: shown.append((title, text, k)) or text

        # the submenu, after "Load .par into Joint Fit"
        acts = [a.text() for a in w.fileMenu.actions()]
        sub = next((a.menu() for a in w.fileMenu.actions() if a.menu() is not None
                    and a.text() == 'Fit &library'), None)
        check('G1 Fit library submenu after Load .par into Joint Fit',
              sub is not None and acts.index('Fit &library') ==
              acts.index('Load .par &into Joint Fit') + 1, acts)
        sub_texts = [a.text() for a in sub.actions() if not a.isSeparator()] if sub else []
        sub_texts = [t.replace('&', '') for t in sub_texts]
        check('G1 submenu actions', len(sub_texts) == 14 and sub_texts[0].startswith('New')
              and any(t.startswith('Load values from library entry') for t in sub_texts)
              and any(t.startswith('Export dataset as .par') for t in sub_texts), sub_texts)
        check('G1 no library at start', w.fitLibrary is None)
        reset()
        w.storeJointFit(name='x')
        check('G1 store with no library warns, no raise', len(calls['warning']) == 1)

        w.addData(fnames=[pa, pb])
        names = [w.dataListWidget.item(i).text() for i in range(w.dataListWidget.count())]
        w.categoryListWidget.setCurrentItem(w.categoryListWidget.findItems("XRR", Qt.MatchExactly)[0])
        w.funcListWidget.setCurrentItem(w.funcListWidget.findItems("XLayers", Qt.MatchExactly)[0])
        w.dataListWidget.clearSelection()
        for i in range(w.dataListWidget.count()):
            w.dataListWidget.item(i).setSelected(True)
        # dataset b is plotted with the non-default error column dR2 (combo index 4:
        # the yerr combo starts with 'None'), and its model grid is a logspace
        cur = list(w.plotColIndex[names[1]].keys())[0]
        w.plotColIndex[names[1]][cur] = list(w.plotColIndex[names[1]][cur])
        w.plotColIndex[names[1]][cur][2] = 4
        cols = [str(c) for c in w.dlg_data[names[1]]['data'].columns]
        dr2 = np.asarray(w.dlg_data[names[1]]['data'][cols[3]], float)
        w.data[names[1]][cur]['yerr'] = dr2.copy()
        logx = 'np.logspace(-2, -0.5, 37)'
        w.dataset_fits[names[1]]._xmod_xexpr = logx
        w.jointFitPanel.add_selected_datasets()
        spec = w.jointFitPanel.spec
        for e in spec.datasets:
            e.model.params['qoff'].set(vary=1)
            e.model.params['bkg'].set(vary=1)       # per dataset: free x shared correlations
        spec.set_shared('qoff')
        w.fitIterationLineEdit.setText("20")
        w.jointFitEnabled = True

        libdir = os.path.join(tmp, 'g.jfits')
        reset()
        w.openFitLibrary(path=libdir)
        check('G1 library opened', w.fitLibrary is not None
              and os.path.normcase(w.fitLibrary.path) == os.path.normcase(libdir))
        check('G1 last folder remembered', _Settings.store.get('fitLibrary/last') == libdir,
              _Settings.store)
        w.run_joint_fit()                                   # 2 datasets, shared qoff
        lib = w.fitLibrary
        auto = lib.list(kind='autosaved')
        check('G1 autosaved', len(auto) == 1, [s.name for s in lib.list()])
        check('G1 the fit carries the library sources',
              isinstance(getattr(w.jointFit, 'library_sources', None), dict)
              and set(w.jointFit.library_sources) == set(names))
        rec = lib.get(auto[0].id) if auto else None
        check('G1 autosave: DatasetRef.columns from the plotted columns (yerr offset)',
              rec is not None and rec.datasets[1].columns == {'x': cols[0], 'y': cols[1], 'yerr': cols[3]}
              and rec.datasets[0].columns == {'x': cols[0], 'y': cols[1], 'yerr': cols[2]}
              and not rec.datasets[1].embedded,
              None if rec is None else [(d.columns, d.embedded) for d in rec.datasets])
        jtext = lib._jpar(auto[0].id) if auto else ''
        check('G1 autosave .jpar: #Columns= and the logspace #Xrange=',
              ('#Columns=x:%s;y:%s;yerr:%s' % (cols[0], cols[1], cols[3])) in jtext and ('#Xrange=%s' % logx) in jtext,
              [l for l in jtext.splitlines() if l.startswith(('#Columns', '#Xrange'))])
        check('G1 the live models keep their x expression',
              all(o['func'].__dict__.get('_xmod_xexpr') != logx
                  for o in w.jointFit.objectives))
        # reopened headless through live: the error column and the model grid come back
        lib2 = jlib.FitLibrary(libdir)
        jfh, reph = lib2.live(auto[0].id)
        check('G1 headless live reopen: dR2 errors, result restored',
              jfh is not None and np.array_equal(np.asarray(jfh.objectives[1]['yerr']), dr2)
              and jfh.result is not None, None if jfh is None else reph.notes)
        sph = lib2.spec(auto[0].id)[0]
        check('G1 headless reopen: the model grid is the logspace',
              np.array_equal(np.asarray(sph.datasets[1].model.x), np.logspace(-2, -0.5, 37)))

        reset()
        w.storeJointFit(name='kept', notes='n')
        kept = [s for s in lib.list() if s.name == 'kept']
        check('G1 stored', any(s.name == 'kept' and s.kind == 'saved' for s in lib.list()))
        kid = kept[0].id if kept else None
        check('G1 stored notes and columns', kid is not None and lib.get(kid).notes == 'n'
              and lib.get(kid).datasets[1].columns['yerr'] == cols[3])

        txt = captured(w.showFitLibrary)
        check('G1 contents text: table and ids', 'kept' in txt and 'auto' in txt
              and (kid or '?') in txt, txt)

        # reopen 'kept': installed as the current joint fit, bound to the Data list
        reset()
        jf_prev = w.jointFit
        w.reopenLibraryFit('kept')
        check('G1 reopened installed', w.jointFit is w.fit and w.fit.result is not None)
        check('G1 reopened: the installed fit is the entry reopened by live',
              w.jointFit is not jf_prev and getattr(w.jointFit, 'library_parent', None) == kid
              and getattr(getattr(w.jointFit, 'library_record', None), 'id', None) == kid)
        check('G1 reopened: bound to the loaded datasets, no prompt, no extra data',
              w.jointFitPanel.spec.dataset_names == names and not FILE_PROMPTS
              and w.dataListWidget.count() == 2, (w.jointFitPanel.spec.dataset_names, FILE_PROMPTS))
        check('G1 reopened: lineage remembered', w._library_parent == kid)
        _pd = w.jointFitPanel.spec.datasets
        check('G1 reopened: the panel spec holds the installed fit models',
              len(_pd) == len(w.jointFit.objectives) and all(
                  e.model is o['func'] for e, o in zip(_pd, w.jointFit.objectives)))
        # a table edit on the reopened fit is the next run's starting value
        w.fit.set_current(0)
        w.refresh_param_tables()
        _row = next(r for r in range(w.sfitParamTableWidget.rowCount())
                    if w.sfitParamTableWidget.item(r, 0).text() == 'bkg')
        w.sfitParamTableWidget.item(_row, 1).setText('0.0123')
        check('G1 reopened: the table edit reached the fit model',
              w.jointFit.objectives[0]['func'].params['bkg'].value == 0.0123)
        _starts, _real_cjg = [], w._compile_joint_guarded

        def _spy_cjg(sp):
            r = _real_cjg(sp)
            if r is not None:
                _starts.append({k: p.value for k, p in r.master_params.items()})
                _starts.append({k: v for k, v in r.param_map.items()})
            return r
        w._compile_joint_guarded = _spy_cjg
        before = len(lib.list(kind='autosaved'))
        try:
            w.run_joint_fit()
        finally:
            del w._compile_joint_guarded
        _mk = [k for k, eps in (_starts[1] if _starts else {}).items() if (0, 'bkg') in eps]
        check('G1 reopened: the edited value is the starting value of the next run',
              _mk and _starts[0][_mk[0]] == 0.0123, (_mk, _starts[:1]))
        newest = lib.list(kind='autosaved')[-1]
        check('G1 lineage', len(lib.list(kind='autosaved')) == before + 1
              and lib.get(newest.id).parent == kid)

        txt = captured(w.compareLibraryFits, names=['kept', newest.id])
        check('G1 compare text', 'Sum d' in txt or 'not comparable' in txt, txt)
        check('G1 compare of two shows the parameter diff', 'A: kept' in txt, txt)
        txt = captured(w.showDatasetHistory, dataset=pb, correlations=False)
        check('G1 history text', 'chi2/n' in txt, txt)
        check('G1 history offers the correlations toggle',
              shown and callable(shown[-1][2].get('toggle')), shown[-1][2] if shown else None)
        tog = shown[-1][2].get('toggle') if shown else None
        check('G1 history toggle re-renders with correlations',
              tog is not None and 'correlations of free with shared' in tog(True), tog and tog(True))
        txt = captured(w.showDatasetHistory, dataset=names[1], correlations=True)
        check('G1 history by Data-list key', 'chi2/n' in txt, txt)

        # the real text dialog: read-only monospace text, the checkbox re-renders
        dlg = xmodfit.XModFit._showLibraryText(w, 'History', 'plain',
                                               toggle=lambda c: 'with' if c else 'without')
        from PyQt5.QtWidgets import QPlainTextEdit, QCheckBox
        ed = dlg.findChild(QPlainTextEdit) if dlg is not None else None
        cb = dlg.findChild(QCheckBox) if dlg is not None else None
        ok = ed is not None and cb is not None and ed.isReadOnly() and ed.toPlainText() == 'plain'
        if cb is not None:
            cb.setChecked(True)
        check('G1 text dialog: read-only text and a correlations checkbox that re-renders',
              ok and ed.toPlainText() == 'with', None if ed is None else ed.toPlainText())
        if dlg is not None:
            dlg.close()

        # load values from an entry onto the joint fit: values only, no prompt
        for e in w.jointFitPanel.spec.datasets:
            e.model.params['qoff'].set(value=0.123)      # away from the entry's value
        want = lib.get(kid).params['qoff']['value']
        reset()
        txt = captured(w.loadValuesFromEntry, id_or_name='kept', settings=False, dataset_map={})
        check('G1 load values', 'copied' in txt and w.fit.result is None, txt)
        check('G1 load values: recompiled joint fit carries the entry value',
              w.fit is w.jointFit and abs(want - 0.123) > 1e-3
              and abs(w.fit.master_params['qoff'].value - want) < 1e-12,
              (w.fit.master_params['qoff'].value, want))
        check('G1 load values: both datasets identity-matched (non-default columns too)',
              '0 datasets unmatched' in txt, txt)
        # an ambiguous name warns, listing the matches, and changes nothing
        w.storeJointFit(name='kept', notes='')     # a fit with no snapshot: refused
        lib.update(newest.id, name='kept')
        reset()
        jf_before = w.jointFit
        w.reopenLibraryFit('kept')
        check('G1 ambiguous name warns with the matches, fit untouched',
              len(calls['warning']) == 1 and kid in str(calls['warning'][0][2])
              and newest.id in str(calls['warning'][0][2]) and w.jointFit is jf_before,
              calls['warning'])
        lib.update(newest.id, name='second')

        # load values from a .par: asks values only / plus settings, then which
        # source dataset for each unmatched target dataset (leave untouched default)
        par = os.path.join(tmp, 'g1.par')
        w.exportEntryPar(id_or_name='kept', dataset=0, fname=par)
        ptxt = open(par).read() if os.path.exists(par) else ''
        check('G1 export dataset as .par', '#Function: XLayers' in ptxt, ptxt[:200])
        ptxt = '\n'.join(('qoff\t0.0777\t1\t-inf\tinf\tNone\t0.1' if l.startswith('qoff\t')
                          else l) for l in ptxt.splitlines()) + '\n'
        open(par, 'w').write(ptxt)
        reset()
        _MB.answer[0] = _SB.Yes                    # values only
        item_answers.append(lambda items: items[1])   # first target <- source 0
        item_answers.append(lambda items: items[0])   # second: leave untouched
        txt = captured(w.loadValuesFromFile, fname=par)
        check('G1 load values asked values-only vs plus settings once',
              len(calls['question']) == 1, calls['question'])
        check('G1 which-source prompt per unmatched dataset, leave untouched default',
              len(items_asked) == 2 and items_asked[0][2] == 0
              and items_asked[0][1][0] == 'leave untouched', items_asked)
        sd = w.jointFitPanel.spec.datasets
        check('G1 .par values: mapped dataset copied, the other untouched',
              abs(sd[0].model.params['qoff'].value - 0.0777) < 1e-12 and 'unmatched' in txt
              and 'values only' in txt, (txt, [e.model.params['qoff'].value for e in sd]))

        # a recompile that is refused: the report says the fit was not recompiled
        w._compile_joint_guarded = lambda sp: None
        try:
            txt = captured(w.loadValuesFromEntry, id_or_name='kept', settings=False,
                           dataset_map={})
        finally:
            del w._compile_joint_guarded
        check('G1 load values, recompile refused: said so',
              'not recompiled' in txt and 'copied' in txt, txt)

        # onto an individual fit (no joint fit active): values plus settings
        reset()
        w.dataListWidget.clearSelection()
        w.dataListWidget.item(0).setSelected(True)
        w._activate_dataset_fit(w.dataset_fits[names[0]])
        txt = captured(w.loadValuesFromFile, fname=par, settings=True)
        check('G1 individual target: values plus settings applied to self.fit.func',
              not hasattr(w.fit, 'objectives')
              and abs(w.fit.func.params['qoff'].value - 0.0777) < 1e-12
              and 'values plus settings' in txt, txt)
        tv = None
        for r in range(w.sfitParamTableWidget.rowCount()):
            if w.sfitParamTableWidget.item(r, 0).text() == 'qoff':
                tv = w.sfitParamTableWidget.item(r, 1).text()
        check('G1 individual target: the table shows the value',
              tv is not None and abs(float(tv) - 0.0777) < 1e-6, tv)

        # entry edits
        reset()
        w.editLibraryEntry('promote', id_or_name=newest.id, value='promoted')
        check('G1 promote', lib.get(newest.id).kind == 'saved'
              and lib.get(newest.id).name == 'promoted')
        w.editLibraryEntry('rename', id_or_name='promoted', value='renamed')
        w.editLibraryEntry('notes', id_or_name='renamed', value='note 2')
        check('G1 rename and notes', lib.get(newest.id).name == 'renamed'
              and lib.get(newest.id).notes == 'note 2')
        exp = os.path.join(tmp, 'exported', 'r.jpar')
        w.editLibraryEntry('export', id_or_name='renamed', value=exp)
        check('G1 export', os.path.exists(exp))
        w.editLibraryEntry('remove', id_or_name='renamed', value=True)
        check('G1 remove', all(s.id != newest.id for s in lib.list()))
        check('G1 edits raised no warning', not calls['warning'], calls['warning'])
        reset()
        w.editLibraryEntry('rename', id_or_name='no such entry', value='z')
        check('G1 unknown entry warns', len(calls['warning']) == 1)

        # a reopen that cannot compile: the report is shown, the current fit kept
        reset()
        jf_before = w.jointFit
        real_live = lib.live

        def _bad_live(eid, **k):
            r = types.SimpleNamespace(notes=['the entry cannot be reopened as a live fit '
                                             '(KeyError: NoSuchModel)'],
                                      skipped=[], not_found=[])
            return (None, r, None, None) if k.get('with_spec') else (None, r)
        lib.live = _bad_live
        try:
            txt = captured(w.reopenLibraryFit, id_or_name='kept')
        finally:
            lib.live = real_live
        check('G1 reopen failure: report shown, current joint fit untouched',
              'NoSuchModel' in txt and w.jointFit is jf_before and len(shown) == 1
              and not calls['warning'], (txt, calls['warning']))

        # a .jpar loaded after a reopen is not a library entry: no parent for its fits
        check('G1 the reopened lineage is still current', w._library_parent == kid)
        pj = os.path.join(tmp, 'g1.jpar')
        w.saveJointFit(fname=pj)
        w.loadJointFit(fname=pj)
        w.run_joint_fit()
        last = lib.list(kind='autosaved')[-1]
        check('G1 a fit of a loaded .jpar has no library parent',
              w._library_parent is None and lib.get(last.id).parent is None,
              lib.get(last.id).parent)

        # switching libraries drops the lineage: an id of library A means nothing in B
        reset()
        w.reopenLibraryFit('kept')
        check('G1 switch: reopened from A', w._library_parent == kid
              and w.jointFit.library_parent == kid
              and getattr(w.jointFitPanel.spec, 'library_parent', None) == kid)
        libb = os.path.join(tmp, 'b.jfits')
        w.openFitLibrary(path=libb)
        check('G1 switch: lineage cleared on the window, the fit and the panel spec',
              w._library_parent is None and w.jointFit.library_parent is None
              and getattr(w.jointFitPanel.spec, 'library_parent', None) is None)
        w.storeJointFit(name='in B')
        w.run_joint_fit()
        lb = w.fitLibrary
        check('G1 switch: entries in B have no parent from A',
              len(lb.list()) == 2 and all(lb.get(s.id).parent is None for s in lb.list())
              and not lb.problems, ([lb.get(s.id).parent for s in lb.list()], lb.problems))
        w.openFitLibrary(path=libb)       # the same library again: nothing to clear
        w.openFitLibrary(path=libdir)
        lib = w.fitLibrary

        # a failed reopen removes the datasets it loaded from the Data list again
        w3 = xmodfit.XModFit()
        w3._librarySettings = lambda: _Settings()
        w3._showLibraryText = w._showLibraryText
        w3.openFitLibrary(path=libdir)
        _bl = w3.fitLibrary.live

        def _bad_live3(eid, **k):
            r = types.SimpleNamespace(notes=['cannot be reopened (test)'], skipped=[],
                                      not_found=[])
            return (None, r, None, None) if k.get('with_spec') else (None, r)
        w3.fitLibrary.live = _bad_live3
        try:
            reset()
            txt = captured(w3.reopenLibraryFit, id_or_name='kept')
        finally:
            w3.fitLibrary.live = _bl
        check('G1 failed reopen: the datasets it loaded are removed again',
              w3.dataListWidget.count() == 0 and not w3.data
              and 'Data list are unchanged' in txt and not calls['warning'],
              (w3.dataListWidget.count(), txt, calls['warning']))

        # New/Open library offers the remembered folder
        reset()
        w2 = xmodfit.XModFit()
        w2._librarySettings = lambda: _Settings()
        FILE_ANSWERS.append(os.path.join(tmp, 'other.jfits'))
        w2.openFitLibrary()
        check('G1 open dialog starts in the remembered folder',
              dir_prompts and dir_prompts[-1] == libdir and w2.fitLibrary is not None, dir_prompts)
    finally:
        xmodfit.QMessageBox, xmodfit.QFileDialog, _QtW.QInputDialog = saved


class _Any:
    """A stand-in widget: every attribute is another stand-in, and calling one returns
    a stand-in."""
    def __getattr__(self, name):
        return _Any()

    def __call__(self, *a, **k):
        return _Any()


def section_g2(xmodfit):
    """G2 (WS3 final review): a GUI fit on a non-default error column reopened in a
    FRESH window (C1), MCMC on the reopened fit autosaved (I2), Store of an unrefitted
    reopened fit (M5), lineage only while the datasets match (I4), and loadJointFit
    applying #Columns= to the files it loads (C1)."""
    import shutil
    import joint_fit_stats as jfst
    calls = {'warning': [], 'information': [], 'question': []}

    class _SB:
        Ok, Yes, No, Cancel = 0x400, 0x4000, 0x10000, 0x400000

    class _MB(_SB):
        StandardButton = _SB
        warning = staticmethod(lambda *a, **k: calls['warning'].append(a) or 0)
        information = staticmethod(lambda *a, **k: calls['information'].append(a) or 0)
        question = staticmethod(lambda *a, **k: calls['question'].append(a) or _SB.Yes)

    class _FD:
        @staticmethod
        def getOpenFileName(*a, **k):
            FILE_PROMPTS.append(a[1] if len(a) > 1 else '')
            return '', ''

        @staticmethod
        def getExistingDirectory(*a, **k):
            return ''

    class _Settings:
        store = {}

        def value(self, k, default=None):
            return self.store.get(k, default)

        def setValue(self, k, v):
            self.store[k] = v

    shown = []

    def window():
        w = xmodfit.XModFit()
        w._librarySettings = lambda: _Settings()
        w._showLibraryText = lambda title, text, **k: shown.append((title, text)) or text
        return w

    def reset():
        for v in calls.values():
            del v[:]
        del FILE_PROMPTS[:]
        del shown[:]

    def joint_of(w, paths, err_col=None):
        """Load ``paths`` (two files: no Data dialog), the second on error column
        ``err_col`` (a column index), XLayers, shared qoff; returns their keys."""
        w.addData(fnames=paths)
        names = [w.dataListWidget.item(i).text() for i in range(w.dataListWidget.count())]
        names = names[-len(paths):]
        w.categoryListWidget.setCurrentItem(w.categoryListWidget.findItems("XRR", Qt.MatchExactly)[0])
        w.funcListWidget.setCurrentItem(w.funcListWidget.findItems("XLayers", Qt.MatchExactly)[0])
        w.dataListWidget.clearSelection()
        for i in range(w.dataListWidget.count()):
            w.dataListWidget.item(i).setSelected(w.dataListWidget.item(i).text() in names)
        if err_col is not None:
            cur = list(w.plotColIndex[names[1]].keys())[0]
            w.plotColIndex[names[1]][cur] = list(w.plotColIndex[names[1]][cur])
            w.plotColIndex[names[1]][cur][2] = err_col + 1     # the combo starts with None
            cols = [str(c) for c in w.dlg_data[names[1]]['data'].columns]
            w.data[names[1]][cur]['yerr'] = np.asarray(
                w.dlg_data[names[1]]['data'][cols[err_col]], float).copy()
        w.jointFitPanel.add_selected_datasets()
        spec = w.jointFitPanel.spec
        for e in spec.datasets:
            e.model.params['qoff'].set(vary=1)
        spec.set_shared('qoff')
        w.fitIterationLineEdit.setText("20")
        w.jointFitEnabled = True
        return names

    saved = xmodfit.QMessageBox, xmodfit.QFileDialog
    xmodfit.QMessageBox, xmodfit.QFileDialog = _MB, _FD
    try:
        tmp = os.path.join(os.environ.get("TEMP", ROOT), "jf_g2")
        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(tmp)
        q = np.linspace(0.02, 0.30, 40)
        pa, pb = os.path.join(tmp, "g2_a.txt"), os.path.join(tmp, "g2_b.txt")
        pc, pd = os.path.join(tmp, "g2_c.txt"), os.path.join(tmp, "g2_d.txt")
        for p, amp in ((pa, 1.0), (pb, 2.0), (pc, 1.5), (pd, 2.5)):
            np.savetxt(p, np.c_[q, amp * np.exp(-((q - 0.1) ** 2) / 0.002) + 0.01,
                                np.full_like(q, 0.02), np.linspace(0.01, 0.05, q.size)],
                       header="q R dR dR2")
        libdir = os.path.join(tmp, 'g2.jfits')
        w = window()
        names = joint_of(w, [pa, pb], err_col=3)
        cols = [str(c) for c in w.dlg_data[names[1]]['data'].columns]
        dr2 = np.asarray(w.dlg_data[names[1]]['data'][cols[3]], float)
        w.openFitLibrary(path=libdir)
        w.run_joint_fit()
        lib = w.fitLibrary
        eid = lib.list(kind='autosaved')[-1].id
        check('G2 stored on the dR2 column', lib.get(eid).datasets[1].columns['yerr'] == cols[3])

        # ---- C1: a fresh window, nothing loaded
        w4 = window()
        w4.openFitLibrary(path=libdir)
        reset()
        w4.reopenLibraryFit(eid)
        jf = w4.jointFit
        keys = [w4.dataListWidget.item(i).text() for i in range(w4.dataListWidget.count())]
        check('G2 C1 fresh window: both files loaded, no prompt',
              len(keys) == 2 and not FILE_PROMPTS, (keys, FILE_PROMPTS))
        check('G2 C1 fresh window: the reopened fit runs on the stored error column',
              jf is not None and np.array_equal(np.asarray(jf.objectives[1]['yerr']), dr2))
        check('G2 C1 fresh window: the result is restored (reproduction passes)',
              jf is not None and jf.result is not None
              and getattr(jf.result, '_from_library', None) == eid,
              shown[-1][1] if shown else None)
        kb = next((k for k in keys if k.endswith('g2_b.txt')), None)
        check('G2 C1 the Data list agrees: plotted columns and data are the stored ones',
              kb is not None and w4._joint_columns_of(kb) == lib.get(eid).datasets[1].columns
              and np.array_equal(next(iter(w4.data[kb].values()))['yerr'], dr2),
              None if kb is None else w4._joint_columns_of(kb))

        # ---- M5: Store of the unrefitted reopened fit
        w4lib = w4.fitLibrary
        n_before = len(w4lib.list())
        reset()
        w4.storeJointFit(name='dup', notes='')
        check('G2 M5 Store of an unrefitted reopened fit: "already stored as", no duplicate',
              len(w4lib.list()) == n_before and calls['information']
              and 'already stored as' in str(calls['information'][-1][2])
              and eid in str(calls['information'][-1][2]), calls['information'])

        # ---- I2: MCMC on the reopened fit is autosaved, parent = the entry
        w4.emceeConfIntervalWidget = _Any()
        w4.perform_post_sampling_tasks = lambda: None     # the MCMC window's parts:
        w4.fitErrorCallback = lambda *a, **k: None         # not under test here
        n_auto = len(w4lib.list(kind='autosaved'))
        try:
            w4.run_joint_emcee(emcee_walkers=8, emcee_steps=3, emcee_cores=1)
            raised = None
        except Exception as ex:                 # noqa: BLE001 -- reported by the check
            raised = repr(ex)
        auto = w4lib.list(kind='autosaved')
        check('G2 I2 MCMC on the reopened fit is autosaved with the entry as parent',
              raised is None and len(auto) == n_auto + 1
              and w4lib.get(auto[-1].id).parent == eid,
              (raised, len(auto), n_auto, [w4lib.get(s.id).parent for s in auto]))

        # ---- C1 cont.: a refit of the reopened fit is comparable with its parent
        w4.run_joint_fit()
        new = w4lib.list(kind='autosaved')[-1].id
        msg = jfst._first_difference(w4lib.get(eid).key, w4lib.get(new).key)
        check('G2 C1 the refit is comparable with its parent', msg is None
              and eid in w4lib.compatible_with(new) and w4lib.get(new).parent == eid, msg)

        # ---- I4: the panel rebuilt with other datasets: no parent
        sp4 = w4.jointFitPanel.spec
        for n in list(sp4.dataset_names):
            sp4.remove_dataset(n)
        joint_of(w4, [pc, pd])
        check('G2 I4 the panel now holds other datasets',
              len(sp4.dataset_names) == 2
              and all(n.endswith(('g2_c.txt', 'g2_d.txt')) for n in sp4.dataset_names),
              sp4.dataset_names)
        w4.run_joint_fit()
        last = w4lib.list(kind='autosaved')[-1].id
        check('G2 I4 an unrelated fit after a reopen has no parent',
              w4lib.get(last).parent is None and w4._library_parent is None
              and getattr(w4.jointFit, 'library_parent', 1) is None
              and getattr(w4.jointFitPanel.spec, 'library_parent', None) is None,
              (w4lib.get(last).parent, w4._library_parent))

        # ---- C1 for loadJointFit: #Columns= applied to the files it loads
        pj = os.path.join(tmp, 'g2.jpar')
        w4lib.export(eid, pj, with_results=False)      # a .jpar naming the dR2 column
        w5 = window()
        reset()
        w5.loadJointFit(fname=pj)
        k5 = [w5.dataListWidget.item(i).text() for i in range(w5.dataListWidget.count())]
        kb5 = next((k for k in k5 if k.endswith('g2_b.txt')), None)
        jf5 = getattr(w5, 'jointFit', None)
        check('G2 C1 loadJointFit in a fresh window: the dataset is read on #Columns=',
              kb5 is not None and w5._joint_columns_of(kb5)['yerr'] == cols[3]
              and np.array_equal(next(iter(w5.data[kb5].values()))['yerr'], dr2)
              and jf5 is not None
              and np.array_equal(np.asarray(jf5.objectives[1]['yerr']), dr2),
              None if kb5 is None else w5._joint_columns_of(kb5))
        # the file already loaded on the default columns: skipped with the reason
        w6 = window()
        w6.addData(fnames=[pa, pb])
        reset()
        w6.loadJointFit(fname=pj)
        txt = '\n'.join(str(a[2]) for a in calls['information'])
        check('G2 C1 loadJointFit: a loaded dataset on other columns is not bound, said why',
              len(w6.jointFitPanel.spec.datasets) == 1 and 'other columns' in txt
              and 'g2_b.txt' in txt, (w6.jointFitPanel.spec.dataset_names, txt))
        # a reopen with the file loaded on the default columns: a second copy on the
        # stored columns joins the Data list and is the one bound
        w7 = window()
        w7.addData(fnames=[pa, pb])
        w7.openFitLibrary(path=libdir)
        reset()
        _dd = xmodfit.Data_Dialog

        class _DD(_dd):             # one file: the Data dialog, accepted as it opens
            def exec_(self):
                self.accept()
                return 1
        xmodfit.Data_Dialog = _DD
        try:
            w7.reopenLibraryFit(eid)
        finally:
            xmodfit.Data_Dialog = _dd
        jf7 = w7.jointFit
        sn = w7.jointFitPanel.spec.dataset_names
        check('G2 C1 reopen with the file on other columns: a copy on the stored columns '
              'is loaded and bound, the result restored',
              jf7 is not None and jf7.result is not None and w7.dataListWidget.count() == 3
              and len(sn) == 2 and w7._joint_columns_of(sn[1])['yerr'] == cols[3],
              (sn, shown[-1][1] if shown else None))
    finally:
        xmodfit.QMessageBox, xmodfit.QFileDialog = saved


if __name__ == "__main__":
    sys.exit(main())
