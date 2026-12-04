"""
Spec 32 §3 / plan 33 Task 3 Step 6: where does the viewer put an XPR protein's top,
against where XPR itself puts it? (Audit claim 07 #5.)

The viewer page places the CENTRE OF ITS TOP GRID CELL at the protins it is sent,
exactly as XLayersPDB places protpos[0]; since spec 32 it is sent protins_top for an
XPR model. So the question is answered by comparing, at the same pose and layer stack:

  * XPR:        the top of the protein's contribution to its own EDP
                (EDP at cov - EDP at cov=0, interfaces nearly unsmeared);
  * XLayersPDB: the top of its protein step profile ('Model_step_protEDP') when its
                protins is set to XPR's protins_top -- what the page draws.

Heights are measured upward from the bottom of the box stack, z_bottom = sum(d[:-1])
(both models put z = 0 at the top and increase downward). Run under cmcars (Julia):

    QT_QPA_PLATFORM=offscreen <cmcars>/python.exe handoff/32-measure-viewer-top.py

Read-only: writes nothing.
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
for p in (ROOT, os.path.join(ROOT, "Functions"), os.path.join(ROOT, "Functions", "XRR")):
    sys.path.insert(0, p)

# the app's module names: a numba cache entry written under a top-level name breaks
# the app's later load of the same cache=True function
from Functions.XRR.XLayersPDB_XPR import XLayersPDB_XPR  # noqa: E402
from Functions.XRR.XLayersPDB import XLayersPDB  # noqa: E402

PDB = os.path.join(ROOT, "Data", "1ubq.pdb")
D = [0.0, 30.0, 30.0, 1.0]
RHO = [0.0, 0.30, 0.40, 0.334]
FS, PROTINS, COV, SIG = 0.5, 30.0, 0.3, 0.01
X = np.linspace(0.02, 0.5, 50)
ZB = sum(D[:-1])


def xpr(theta, phi, cov):
    f = XLayersPDB_XPR(x=X, fname=PDB, mpar={"Model": {"Layers": ["top", "a", "b", "bottom"],
                                                   "d": list(D), "rho": list(RHO)}},
                       fslice=FS, sig=SIG, theta=theta, phi=phi, protins=PROTINS, cov=cov)
    f.y()
    return f


def xl(theta, phi, protins):
    f = XLayersPDB(x=X, fname=PDB, mpar={"Model": {"Layers": ["top", "a", "b", "bottom"],
                                               "d": list(D), "rho": list(RHO),
                                               "mu": [0.0] * 4, "sig": [0.0, SIG, SIG, SIG]}},
                   fslice=FS, dz=0.1, theta=theta, phi=phi, protins=protins, cov=COV)
    f.y()
    return f


for theta, phi in ((0.0, 0.0), (37.0, 112.0)):
    a = xpr(theta, phi, COV)
    b = xpr(theta, phi, 0.0)
    za, ea = np.asarray(a.output_params["Model_EDP"]["x"]), np.asarray(a.output_params["Model_EDP"]["y"])
    eb = np.asarray(b.output_params["Model_EDP"]["y"])
    dep = np.abs(ea - eb) > 1e-6 * np.max(np.abs(ea))
    z_top_xpr = float(za[dep].min())
    top_sent = float(a.protins_top())
    sc_top = float(a.output_params["scaler_parameters"]["protins_top"])

    c = xl(theta, phi, top_sent)
    pz = np.asarray(c.output_params["Model_step_protEDP"]["x"])
    pr = np.asarray(c.output_params["Model_step_protEDP"]["y"])
    z_top_xl = float(pz[pr > 0].min())

    h_xpr, h_xl = ZB - z_top_xpr, ZB - z_top_xl
    print("pose (%5.1f,%6.1f): protins_top=%.4f (julia %.4f)  XPR top h=%.3f  "
          "page/XLayersPDB top h=%.3f  offset(page-XPR)=%+.3f A  (fslice=%.2f, XPR z-step %.3f)"
          % (theta, phi, top_sent, sc_top, h_xpr, h_xl, h_xl - h_xpr, FS,
             float(np.median(np.diff(za)))))
