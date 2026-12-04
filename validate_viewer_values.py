"""
validate_viewer_values.py -- the fit values the 3-D structure viewer sends to its page.

Spec 32 §3 / fix-list A1.15: since the 2026-09-08 XPR revision, XLayersPDB_XPR's
``protins`` places the protein's MASS CENTROID, while the viewer page (like every
numba XLayersPDB*) places the protein by its TOP. For an XPR fit the viewer must
therefore send ``protins_top()``, not ``protins``.

  V1  a top-referenced model is sent unchanged
  V2  a centroid-referenced model is sent protins_top(); scene config carries it
  V3  protins_top == protins (XPR with use_protein off) is sent unchanged, no error
  V4  the standalone .par loader reads '#Function:NAME' and '#Function: NAME' (CRLF),
      and assumes top-referenced without a header

Qt-free: imports the viewer module's helpers only.

Run (from repo root):
    QT_QPA_PLATFORM=offscreen python validate_viewer_values.py
"""
import os
import sys
import tempfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "Functions"))
sys.path.insert(0, os.path.join(ROOT, "Tools", "StructureViewer"))

from tests.harness import check, check_close, finish  # noqa: E402
import pdb_geometry as pg  # noqa: E402
import NGLViewerDialog as V  # noqa: E402

UBQ = os.path.join(ROOT, "Data", "1ubq.pdb")
TMP = tempfile.mkdtemp(prefix="xmf_viewer_")


class _Stub:
    pass


def _stub(**extra):
    s = _Stub()
    s.fname, s.fslice = UBQ, 0.5
    s.theta, s.phi, s.protins = 37.0, 112.0, 1.0
    s.__mkeys__ = ["Model"]
    s.__d__ = {"Model": [0.0, 20.0, 0.0]}
    s.__rho__ = {"Model": [0.0, 0.3, 0.334]}
    s.__mpar__ = {"Model": {"Layers": ["top", "film", "bottom"]}}
    s.update_parameters = lambda: None
    for k, v in extra.items():
        setattr(s, k, v)
    return s


# --- V1: top-referenced model -----------------------------------------------------
fv = V.fit_values(_stub())
check("V1 plain XLayersPDB: protins sent unchanged, convention 'top'",
      fv["protins"] == fv["protins_fit"] == 1.0 and fv["convention"] == "top", repr(fv))

# --- V2: centroid-referenced model ------------------------------------------------
s2 = _stub(protins_top=lambda protins=None, theta=None, phi=None:
           7.25 + (protins if protins is not None else 1.0))
fv = V.fit_values(s2)
check("V2a XPR-like: protins sent = protins_top (8.25), fit value kept (1.0)",
      fv["protins"] == 8.25 and fv["protins_fit"] == 1.0 and fv["convention"] == "centroid",
      repr(fv))
cfg = V.scene_cfg_from_func(s2)
check("V2b scene config carries the top-referenced value", cfg["fit"]["protins"] == 8.25,
      repr(cfg["fit"]["protins"]))

# --- V3: protins_top returning protins unchanged ----------------------------------
s3 = _stub(protins_top=lambda protins=None, theta=None, phi=None:
           (protins if protins is not None else 1.0))
try:
    fv = V.fit_values(s3)
    ok = fv["protins"] == fv["protins_fit"] == 1.0
except Exception as exc:  # noqa: BLE001
    ok, fv = False, repr(exc)
check("V3 protins_top == protins (use_protein off): sent unchanged, no error", ok, repr(fv))

# --- V4: the standalone .par loader -----------------------------------------------
BODY = ["theta\t37\t0\t-inf\tinf\tNone",
        "phi\t112\t0\t-inf\tinf\tNone",
        "protins\t1.0\t0\t-inf\tinf\tNone",
        "fslice\t0.5",
        "__Model_Layers_000\ttop", "__Model_Layers_001\tfilm", "__Model_Layers_002\tbottom",
        "__Model_d_000\t0.0", "__Model_d_001\t20.0", "__Model_d_002\t0.0",
        "__Model_rho_000\t0.0", "__Model_rho_001\t0.3", "__Model_rho_002\t0.334"]
want = 1.0 + pg.com_extent(UBQ, 37.0, 112.0)[0]
for tag, header, eol in (("nospace", "#Function:XLayersPDB_XPR", "\n"),
                         ("space_crlf", "#Function: XLayersPDB_XPR", "\r\n"),
                         ("noheader", None, "\n")):
    path = os.path.join(TMP, "fit_%s.par" % tag)
    lines = ([header] if header else []) + ["#Category:XRR"] + BODY
    with open(path, "w", newline="") as fh:
        fh.write(eol.join(lines) + eol)
    fv = V.fit_values(V.stub_func_from_par(path, UBQ))
    if header:
        check_close("V4 %s: .par XPR stub sends 1.0 + maxh" % tag, fv["protins"], want, 1e-12)
        check("V4 %s: convention 'centroid'" % tag, fv["convention"] == "centroid", repr(fv))
    else:
        check("V4 %s: no header -> sent unchanged, convention 'top', marked assumed" % tag,
              fv["protins"] == 1.0 and fv["convention"] == "top" and fv.get("assumed"),
              repr(fv))

if __name__ == "__main__":
    sys.exit(finish())
