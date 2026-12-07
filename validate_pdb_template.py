"""
validate_pdb_template.py -- how a PDB template is read for the XLayersPDB family.

Spec 32 (handoff/32-spec-wrong-results-and-setup.md):

  W1-W7  A1.13: crystallographic waters are dropped from a PROTEIN structure, in
         Functions/pdb_cache.pdbread and in the text the 3-D viewer sends, while
         ions, ligands and all-HETATM clusters (Data/Nd9.pdb, Data/Pr4.pdb) are kept.
  R1-R6  A1.19: every ATOM/HETATM record is read as an atom -- Bio.PDB's residue model
         used to discard atoms repeating a name inside one residue and every atom of
         a hetero residue re-entered after another residue -- while altlocs still
         count once and every template that read correctly reads the same; R6-R8
         check XLayersPDB_dev_smooth's own template read (parser, waters, re-read on edit).
  T0-T2  A1.14: the disabled centring step changes nothing.

Fixtures are written to a temp directory from Data/1ubq.pdb; nothing is written into
the repo.

Run (from repo root):
    QT_QPA_PLATFORM=offscreen python validate_pdb_template.py
"""
import os
import sys
import tempfile
import types
import warnings

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "Functions"))
sys.path.insert(0, os.path.join(ROOT, "Functions", "XRR"))
sys.path.insert(0, os.path.join(ROOT, "Tools", "StructureViewer"))

try:
    from xraydb import XrayDB as _RealXrayDB  # noqa: F401
except Exception:
    _xr = types.ModuleType("xraydb")

    class _XrayDB:
        def __init__(self, *a, **k):
            pass

        def __getattr__(self, name):
            return lambda *a, **k: 0
    _xr.XrayDB = _XrayDB
    sys.modules["xraydb"] = _xr

import numpy as np  # noqa: E402

from tests.harness import check, finish  # noqa: E402
import pdb_cache as pc  # noqa: E402

UBQ = os.path.join(ROOT, "Data", "1ubq.pdb")
TMP = tempfile.mkdtemp(prefix="xmf_pdbtpl_")


def _rec(kind, serial, name, resname, chain, resseq, x, y, z, elem, altloc=" ", occ=1.0):
    """One ATOM/HETATM record; resname occupies columns 18-21 (4-char names fit)."""
    return ("%-6s%5d %-4s%1s%-4s%1s%4d    %8.3f%8.3f%8.3f%6.2f%6.2f          %2s\n"
            % (kind, serial, name, altloc, resname, chain, resseq, x, y, z, occ, 0.0, elem))


def _anisou(serial, name, resname, chain, resseq, elem):
    body = "ANISOU%5d %-4s %-4s%1s%4d  " % (serial, name, resname, chain, resseq)
    body += "".join("%7d" % v for v in (100, 110, 120, 1, 2, 3))
    return body.ljust(76) + "%2s\n" % elem


def _with_extra(extra_lines, tag):
    """1ubq's text with ``extra_lines`` inserted before END, written to TMP."""
    with open(UBQ) as fh:
        lines = fh.readlines()
    end = next(i for i, ln in enumerate(lines) if ln.startswith("END"))
    out = lines[:end] + list(extra_lines) + lines[end:]
    path = os.path.join(TMP, "1ubq_%s.pdb" % tag)
    with open(path, "w") as fh:
        fh.writelines(out)
    return path


def _n_atoms(text):
    return sum(1 for ln in text.splitlines() if ln.startswith(("ATOM", "HETATM")))


def _read_recording(fname):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        arrays = pc.pdbread(fname)
    ours = [str(x.message) for x in w if "water atom" in str(x.message)]
    return arrays, ours


ref = pc.pdbread(UBQ)
ztop = float(np.max(ref[2]))

# three crystallographic waters 10 A above the protein's highest atom
hoh = [_rec("HETATM", 603 + k, "O", "HOH", "A", 201 + k, 1.0 * k, 0.0, ztop + 10.0, "O")
       for k in range(3)]
f_hoh = _with_extra(hoh, "hoh")

# --- W1 / W2: waters dropped, arrays identical, one warning ---------------------
got, msgs = _read_recording(f_hoh)
check("W1 1ubq+3 HOH reads as 1ubq (all six arrays equal)",
      all(np.array_equal(a, b) for a, b in zip(got, ref)),
      "n=%d vs %d" % (len(got[0]), len(ref[0])))
check("W2 exactly one water warning, naming 3 atoms",
      len(msgs) == 1 and "dropped 3" in msgs[0], repr(msgs))

# --- W3: all-HETATM clusters untouched, no warning ------------------------------
# The water rule keeps all 131 / 69 records (W3a), and pdbread reads every one of them
# (W3b; before fix-list A1.19 Bio.PDB's residue model collapsed them to 5 / 2 atoms).
for name, n_rec in (("Nd9.pdb", 131), ("Pr4.pdb", 69)):
    path = os.path.join(ROOT, "Data", name)
    with open(path) as fh:
        kept, n = pc.filter_waters(fh.read())
    check("W3a %s: water rule keeps all %d records" % (name, n_rec),
          n == 0 and _n_atoms(kept) == n_rec, "dropped=%d kept=%d" % (n, _n_atoms(kept)))
    arrays, msgs = _read_recording(path)
    check("W3b %s: pdbread reads all %d atoms, no water warning" % (name, n_rec),
          len(arrays[0]) == n_rec and not msgs,
          "n=%d msgs=%r" % (len(arrays[0]), msgs))


# --- R1-R6: every record is an atom (fix-list A1.19) -----------------------------
def _record_xyz(text):
    return np.array(sorted((float(ln[30:38]), float(ln[38:46]), float(ln[46:54]))
                           for ln in text.splitlines()
                           if ln.startswith(("ATOM  ", "HETATM"))))


def _read_xyz(arrays):
    return np.array(sorted(zip(*(np.round(a, 3) for a in arrays[:3]))))


# Nd9: 80 C, 42 O, 9 Nd -> 80*6 + 42*8 + 9*60; Pr4: 43 C, 22 O, 4 Pr -> 43*6 + 22*8 + 4*59
for name, n_el in (("Nd9.pdb", 1356), ("Pr4.pdb", 670)):
    path = os.path.join(ROOT, "Data", name)
    arrays = pc.pdbread(path)
    with open(path) as fh:
        want = _record_xyz(fh.read())
    got = _read_xyz(arrays)
    check("R1 %s: the atoms read are exactly the file's records, %d electrons" % (name, n_el),
          got.shape == want.shape and np.allclose(got, want, atol=1e-3)
          and float(np.sum(arrays[3])) == n_el,
          "n=%d electrons=%g" % (len(arrays[0]), float(np.sum(arrays[3]))))

# R2: a ligand repeating atom names in one residue, blank element columns (the element
# is still guessed from the original name) and two CAL atoms (the calcium override).
lig = [_rec("HETATM", 603 + k, " C1", "LIG", "A", 301, 2.0 * k, 0.0, ztop + 12.0, "")
       for k in range(3)]
lig += [_rec("HETATM", 606 + k, "CAL", "LIG", "A", 301, 2.0 * k, 3.0, ztop + 12.0, "")
        for k in range(2)]
arrays = pc.pdbread(_with_extra(lig, "dupnames"))
check("R2 repeated names in one residue: 602 + 5 atoms, electrons 6,6,6,20,20",
      len(arrays[0]) == 607 and list(arrays[3][-5:]) == [6, 6, 6, 20, 20],
      "n=%d last=%s" % (len(arrays[0]), list(arrays[3][-5:])))

# R3: a hetero residue re-entered after another residue keeps its later atoms.
reent = [_rec("HETATM", 603, " O1", "LIG", "A", 302, 0.0, 0.0, ztop + 14.0, "O"),
         _rec("HETATM", 604, " O1", "LIG", "A", 303, 2.0, 0.0, ztop + 14.0, "O"),
         _rec("HETATM", 605, " O2", "LIG", "A", 302, 4.0, 0.0, ztop + 14.0, "O"),
         _rec("HETATM", 606, " O1", "LIG", "A", 302, 6.0, 0.0, ztop + 14.0, "O")]
arrays = pc.pdbread(_with_extra(reent, "reentry"))
check("R3 a re-entered hetero residue: 602 + 4 atoms",
      len(arrays[0]) == 606, "n=%d" % len(arrays[0]))

# R4: alternate locations still count once, at the higher-occupancy position.
alt = [_rec("HETATM", 603, " N1", "LIG", "A", 304, 0.0, 0.0, ztop + 16.0, "N", "A", 0.4),
       _rec("HETATM", 604, " N1", "LIG", "A", 304, 1.0, 0.0, ztop + 16.0, "N", "B", 0.6)]
arrays = pc.pdbread(_with_extra(alt, "altloc"))
check("R4 an A/B altloc pair is one atom, at the 0.6-occupancy position",
      len(arrays[0]) == 603 and arrays[0][-1] == np.float32(1.0),
      "n=%d x=%s" % (len(arrays[0]), arrays[0][-1]))

# R5: every other template in Data/ reads exactly as a plain Bio.PDB parse of its text.
import glob  # noqa: E402
import io  # noqa: E402
import Bio.PDB  # noqa: E402

bad = []
others = [f for f in sorted(glob.glob(os.path.join(ROOT, "Data", "*.pdb")))
          if os.path.basename(f) not in ("Nd9.pdb", "Pr4.pdb")]
for f in others:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        arrays = pc.pdbread(f)
        plain = Bio.PDB.PDBParser(QUIET=True).get_structure("s", io.StringIO(pc.pdb_text(f)[0]))
    xyz = np.array([a.coord for a in plain.get_atoms()])
    if not (xyz.shape[0] == len(arrays[0]) and np.array_equal(xyz[:, 0], arrays[0])
            and np.array_equal(xyz[:, 1], arrays[1]) and np.array_equal(xyz[:, 2], arrays[2])):
        bad.append(os.path.basename(f))
check("R5 the %d other Data/*.pdb templates read as before" % len(others),
      len(others) > 0 and not bad, repr(bad))

# R6: XLayersPDB_dev_smooth reads its template through the same parser.
from Functions.XRR import XLayersPDB_dev_smooth as _DS  # noqa: E402

nd9 = os.path.join(ROOT, "Data", "Nd9.pdb")
tpl = _DS._read_template(_DS._stamp(nd9))
check("R6 XLayersPDB_dev_smooth reads Nd9 as 131 atoms, 1356 electrons",
      len(tpl[0]) == 131 and float(np.sum(tpl[3])) == 1356,
      "n=%d electrons=%g" % (len(tpl[0]), float(np.sum(tpl[3]))))

# R7: ... and drops a protein's crystallographic waters the way pdbread does (A1.13).
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    tpl = _DS._read_template(_DS._stamp(f_hoh))
msgs = [str(x.message) for x in w if "water atom" in str(x.message)]
ctr = [a - np.mean(a) for a in ref[:3]]
check("R7a XLayersPDB_dev_smooth reads 1ubq+3 HOH as 1ubq's 602 atoms (centred)",
      len(tpl[0]) == 602 and np.array_equal(tpl[3], ref[3])
      and all(np.allclose(p, q, atol=1e-4) for p, q in zip(tpl[:3], ctr)),
      "n=%d" % len(tpl[0]))
check("R7b ... with one warning, naming 3 atoms",
      len(msgs) == 1 and "dropped 3" in msgs[0], repr(msgs))

# R8: dev_smooth's template still follows a PDB edited in place (its key is the file
# stamp; the water rule must not route it through pdb_text's filename-keyed cache).
f_edit = os.path.join(TMP, "1ubq_edit.pdb")
with open(f_hoh) as fh:
    hoh_text = fh.read()
with open(f_edit, "w") as fh:
    fh.write(hoh_text)
n_first = len(_DS._read_template(_DS._stamp(f_edit))[0])
end = hoh_text.index("END")
extra = _rec("HETATM", 700, "ZN", "ZN", "A", 401, 0.0, 0.0, ztop + 8.0, "ZN")
with open(f_edit, "w") as fh:
    fh.write(hoh_text[:end] + extra + extra.replace(" 700 ", " 701 ").replace(" 401 ", " 402 ")
             + hoh_text[end:])
n_second = len(_DS._read_template(_DS._stamp(f_edit))[0])
check("R8 dev_smooth re-reads a PDB edited in place: 602 then 604 atoms",
      n_first == 602 and n_second == 604, "first=%d second=%d" % (n_first, n_second))

# --- W4: a bound HETATM calcium is kept -----------------------------------------
f_ca = _with_extra([_rec("HETATM", 603, "CA", "CA", "A", 101, 0.0, 0.0, 0.0, "CA")], "ca")
arrays, msgs = _read_recording(f_ca)
check("W4 HETATM CA kept: 603 atoms, last has 20 electrons",
      len(arrays[0]) == 603 and arrays[3][-1] == 20 and not msgs,
      "n=%d last_e=%s msgs=%r" % (len(arrays[0]), arrays[3][-1], msgs))

# --- W5: MD waters written as ATOM records --------------------------------------
tip3 = [_rec("ATOM", 603 + k, "OH2", "TIP3", "W", 1 + k, 5.0 * k, 0.0, ztop + 5.0, "O")
        for k in range(2)]
f_tip3 = _with_extra(tip3, "tip3")
arrays, msgs = _read_recording(f_tip3)
check("W5a ATOM-record TIP3 waters dropped from a protein file: 602 atoms",
      len(arrays[0]) == 602 and len(msgs) == 1, "n=%d msgs=%r" % (len(arrays[0]), msgs))
kept, n = pc.filter_waters("".join(tip3) + "END\n")
check("W5b a file of only TIP3 ATOM records is not a protein file: nothing dropped",
      n == 0 and _n_atoms(kept) == 2, "n=%d" % n)

# --- W6: a water's ANISOU line goes with it -------------------------------------
f_anis = _with_extra([hoh[0], _anisou(603, "O", "HOH", "A", 201, "O")], "anisou")
with open(f_anis) as fh:
    kept, n = pc.filter_waters(fh.read())
arrays, _ = _read_recording(f_anis)
check("W6 HOH and its ANISOU both dropped; 602 atoms",
      "HOH" not in kept and n == 1 and len(arrays[0]) == 602,
      "n_dropped=%d n=%d" % (n, len(arrays[0])))

# --- W7: the viewer sends the same atoms the model reads ------------------------
import NGLViewerDialog as V  # noqa: E402


class _Stub:
    pass


s = _Stub()
s.fname, s.fslice = f_hoh, 0.5
s.theta = s.phi = s.protins = 0.0
s.__mkeys__ = ["Model"]
s.__d__ = {"Model": [0.0, 20.0, 0.0]}
s.__rho__ = {"Model": [0.0, 0.3, 0.334]}
s.__mpar__ = {"Model": {"Layers": ["top", "film", "bottom"]}}
s.update_parameters = lambda: None
cfg = V.scene_cfg_from_func(s)
n_view = _n_atoms(cfg["pdb"])
check("W7 viewer text has no HOH and the model's atom count",
      "HOH" not in cfg["pdb"] and n_view == len(pc.pdbread(f_hoh)[0]),
      "viewer=%d model=%d" % (n_view, len(pc.pdbread(f_hoh)[0])))

# --- T1 / T2: the disabled centring step (fix-list A1.14) changes nothing --------
# XLayersPDB and XLayersPDB_box measure protins from the top of the ROTATED protein,
# so the rotation origin -- what centring would change -- cancels. Pinned by moving
# the whole template rigidly; T0 shows the comparison does see a non-rigid change.
# Imported under the app's module names (xmodfit imports Functions.<cat>.<name>): their
# numba functions are cache=True, and an on-disk cache entry written under a top-level
# name ("XLayersPDB") breaks the app's later load with ModuleNotFoundError.
from Functions.XRR import XLayersPDB as _M  # noqa: E402
from Functions.XRR import XLayersPDB_box as _B  # noqa: E402

_prof = _M.XLayersPDB.ED_profrot.__wrapped__
_box = _B.XLayersPDB_box.ED_profrot.__wrapped__
_vol = _M.XLayersPDB.protvolcalc.__wrapped__
x, y, z, el, rad, _mass = ref
SHIFT = (37.0, -21.0, 55.0)
FS, PROTINS, D = 0.5, 5.0, (20.0, 10.0, 0.0)
pv = _vol(None, tuple(x), tuple(y), tuple(z), tuple(rad), FS)


def _arrs(xx, yy, zz, th, ph, which):
    args = (None, tuple(xx), tuple(yy), tuple(zz), tuple(rad), tuple(el), th, ph)
    if which == "xl":
        pos, rho, area = _prof(*args, FS, pv)
        return pos - pos[0], rho, area
    return _box(*args, PROTINS, D, FS, pv)


def _maxdiff(a, b):
    if any(len(p) != len(q) for p, q in zip(a, b)):
        return float("inf")
    return max(float(np.max(np.abs(np.asarray(p) - np.asarray(q)))) for p, q in zip(a, b))


xs, ys, zs = x + SHIFT[0], y + SHIFT[1], z + SHIFT[2]
zbent = z.copy()
zbent[0] += 3.0                       # one atom moved: not a rigid motion
check("T0 control: moving one atom 3 A changes the XLayersPDB profile (> 1e-6)",
      _maxdiff(_arrs(x, y, z, 37, 112, "xl"), _arrs(x, y, zbent, 37, 112, "xl")) > 1e-6)
for th, ph in ((0, 0), (37, 112), (140, -60)):
    dx = _maxdiff(_arrs(x, y, z, th, ph, "xl"), _arrs(xs, ys, zs, th, ph, "xl"))
    check("T1 XLayersPDB profile unchanged by a rigid shift, pose (%g, %g)" % (th, ph),
          dx <= 1e-10, "max|d|=%.3g" % dx)
    db = _maxdiff(_arrs(x, y, z, th, ph, "box"), _arrs(xs, ys, zs, th, ph, "box"))
    check("T2 XLayersPDB_box profile unchanged by a rigid shift, pose (%g, %g)" % (th, ph),
          db <= 1e-10, "max|d|=%.3g" % db)

if __name__ == "__main__":
    sys.exit(finish())
