"""
validate_model_selection.py -- the app starts with the REAL xraydb, and a user can pick
the models a new install most often breaks on.

Spec 32 §5 / audit P5.2 and P5.4. Runs in an environment built from SETUP.md (it is the
fresh-env smoke test) and, registered with interp 'cmcars' in tests/run_all.py, in the
developer suite, where it catches the next upstream model that fails at selection the
way XFNTR_Plus did (audit P2.6). It does NOT stub xraydb: the cmc-py39 fake would hide
exactly the failures this is for, so a missing xraydb is a FAIL here, not a skip.

Run (from repo root):
    QT_QPA_PLATFORM=offscreen python validate_model_selection.py
"""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

from tests.harness import check, finish  # noqa: E402

PICKS = (("XRR", "XLayers"), ("XRR", "XLayersPDB"),
         ("XFNTR", "XFNTR_Plus"), ("GIXOS", "GIXOS"))

try:
    from xraydb import XrayDB
    XrayDB()
    have_xraydb, why = True, ""
except Exception as exc:  # noqa: BLE001
    have_xraydb, why = False, "%s: %s" % (type(exc).__name__, exc)
check("real xraydb imports and opens its database", have_xraydb, why)

if have_xraydb:
    from PyQt5.QtWidgets import QApplication
    app = QApplication.instance() or QApplication(sys.argv)
    import xmodfit

    # A modal box segfaults under offscreen Qt: record every one instead.
    shown = []
    for kind in ("warning", "critical", "information", "question"):
        setattr(xmodfit.QMessageBox, kind,
                staticmethod(lambda *a, _k=kind, **kw: shown.append((_k,) + tuple(a[1:3]))))

    w = xmodfit.XModFit()
    check("XModFit main window builds", w is not None)
    cats = [w.categoryListWidget.item(i).text() for i in range(w.categoryListWidget.count())]
    for cat, name in PICKS:
        if cat not in cats:
            check("%s/%s: category listed" % (cat, name), False, cats)
            continue
        w.categoryListWidget.setCurrentRow(cats.index(cat))
        funcs = [w.funcListWidget.item(i).text() for i in range(w.funcListWidget.count())]
        if name not in funcs:
            check("%s/%s: function listed" % (cat, name), False, funcs)
            continue
        before = len(shown)
        w.funcListWidget.setCurrentRow(funcs.index(name))
        app.processEvents()
        got = type(getattr(getattr(w, "fit", None), "func", None)).__name__
        check("%s/%s: selecting it builds that model" % (cat, name), got == name, got)
        check("%s/%s: no dialog on selection" % (cat, name), len(shown) == before,
              [str(m[-1]).strip().splitlines()[-1:] for m in shown[before:]])

if __name__ == "__main__":
    sys.exit(finish())
