"""
validate_joint_library_real.py -- WS3 joint-fit library on real data files (Task 14).

The synthetic harness (validate_joint_library.py) covers the library's logic; this one
checks it on the files the user fits, and measures what an entry costs on disk (the
number behind the "full snapshot vs numbers only" question of spec 24 section 2).

1. IO3 on real files: the Qt-free reader (joint_data_io.read_data_file) returns what
   the Data dialog returns, for the TIM3 files in Data/ and for the 17 corrected
   bilayer files (the *_footprint_corrected.rrf of the bilayer bundle, outside the repo).
2. TIM3, XLayersPDB, 2 datasets (i2 + d6, one shared pose): a short leastsq joint fit
   (the point is store / reopen / reproduce, not convergence), stored without and with a
   covariance (an in-memory stitching term, so it is embedded in the entry).
   L2: the entry files exist, reopen from disk identical (record and snapshot).
   L1: live() reproduces z_fit to 1e-10 relative and restores the result.
3. The 17 bilayer files in one XLayers joint fit (a few iterations), stored, for the
   size scaling with the dataset count; L1 on it too.

Every entry's .snapshot.npz, .jpar and .result.json sizes are printed in a table.

Data locations: Data/{i2,d6}_tim3_1000_test.txt (tracked), Data/n1_tim3_1500_raw_test.txt
(optional), the PDB Data/hTIM3From7M3YTrial5.pdb (else the tracked Data/1ubq.pdb), and
the bilayer bundle in BILAYER_BUNDLE (default: the user's "transmission column" folder).
Exits 77 (SKIP) when the TIM3 files are absent; a missing or partial bilayer bundle (not
the 17 files, e.g. 16 footprint-corrected files and no air file) skips only its parts,
with a note.

    QT_QPA_PLATFORM=offscreen python validate_joint_library_real.py
"""
import os, sys, types, glob, json, tempfile, time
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
sys.path.insert(0, os.path.join(ROOT, 'Functions'))

import numpy as np
from PyQt5.QtWidgets import QApplication

from tests.harness import check, finish, skip

DATA = os.path.join(ROOT, 'Data')
TIM3 = [os.path.join(DATA, 'i2_tim3_1000_test.txt'),
        os.path.join(DATA, 'd6_tim3_1000_test.txt')]
TIM3_OPT = [os.path.join(DATA, 'n1_tim3_1500_raw_test.txt')]
PDBS = [os.path.join(DATA, 'hTIM3From7M3YTrial5.pdb'), os.path.join(DATA, '1ubq.pdb')]
BUNDLE = os.environ.get('BILAYER_BUNDLE', os.path.join(
    os.path.expanduser('~'), 'Documents', 'Bilayers', 'GSE Beam Time 2025-3', 'kerr',
    'Post analysis', 'Extracted Data', 'transmission column'))
XMIN, XMAX = 0.026, 0.550                  # the TIM3 fit window (validate_xlayerspdb_joint)
TMP = tempfile.mkdtemp(prefix='ws3real_')
SIZES = []                                 # (label, n datasets, n points, npz, jpar, json)


def bundle_files():
    """The 17 datasets of the corrected bundle (xrr_corrected_bundle.md): 16 are
    footprint corrected; the El_Cat_Si_1 air reference has only its scale-factor
    corrected file (it was excluded from the beam fit)."""
    fs = sorted(glob.glob(os.path.join(BUNDLE, '*_footprint_corrected.rrf')))
    air = os.path.join(BUNDLE, 'El_Cat_Si_1_Air_wtrans_corrected.rrf')
    return fs + [air] if fs and os.path.isfile(air) else fs


def rel_err(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


def quiet_rows(jf):
    """The data rows of _assemble_residual at master_params (validate_joint_library)."""
    with jf.quiet():
        p = jf.master_params
        jf.push_params(p)
        r = jf._assemble_residual(p, jf._fit_scale, jf.evaluate())
    return np.asarray(r[:jf.row_ranges()[-1][1]])


# -------------------------------------------------------------------- IO3 --
def io3(paths, tag):
    import joint_data_io as jdio
    from Data_Dialog import Data_Dialog
    for path in paths:
        name = '%s %s' % (tag, os.path.basename(path))
        curves, frame, meta = jdio.read_data_file(path)
        dlg = Data_Dialog(fname=path)
        dlg.accept()
        ext, ext_meta = dlg.externalData, dlg.externalMeta
        k, c = next(iter(ext)), next(iter(curves))
        check('IO3 x ' + name, np.array_equal(curves[c]['x'], ext[k]['x']))
        check('IO3 y ' + name, np.array_equal(curves[c]['y'], ext[k]['y']))
        check('IO3 yerr ' + name, np.array_equal(curves[c]['yerr'], ext[k]['yerr']))
        check('IO3 key ' + name, c == k, '%r %r' % (c, k))
        check('IO3 meta ' + name, meta == ext_meta)
        check('IO3 frame cols ' + name,
              list(frame.columns) == list(dlg.data['data'].columns))


# ---------------------------------------------------------------- fixtures --
def read(path):
    import joint_data_io as jdio
    curves, _, _ = jdio.read_data_file(path)
    return next(iter(curves.values()))


TIM3_MPAR = {'Model': {'Layers': ['top', 'tail', 'head', 'bottom'],
                       'd': [0.0, 11.3182806, 8.75928561, 1.0],
                       'rho': [0.0, 0.23396671, 0.46419943, 0.334],
                       'mu': [0.0, 0.0, 0.0, 0.0], 'sig': [3.4, 3.4, 3.4, 3.4]}}
TIM3_SHARED = ['theta', 'phi', 'protins']
TIM3_LOCAL = ['cov', '__Model_d_001', '__Model_rho_002']


def tim3_jf(pdb, cov=False):
    """2-dataset XLayersPDB joint fit on the TIM3 files, objectives named the GUI way
    ('<i><>abs path'), the pose shared; ``cov`` attaches an in-memory stitching term."""
    from importlib import import_module
    import covariance_core as cc
    from Joint_Fit_Routines import JointFit
    XLayersPDB = import_module('Functions.XRR.XLayersPDB').XLayersPDB
    jf = JointFit()
    for i, p in enumerate(TIM3):
        d = read(p)
        f = XLayersPDB(x=d['x'], E=10.0, fname=pdb, mpar=TIM3_MPAR, dz=0.5, fslice=0.5,
                       rrf=True, fix_sig=True, qoff=9.83e-05, yscale=1.0, bkg=0.0,
                       theta=40.88, phi=74.08, protins=6.094141, cov=0.1582754)
        for k in f.params:
            f.params[k].set(vary=k in TIM3_SHARED + TIM3_LOCAL)
        c = None
        if cov:
            x = d['x']
            w = (x > 0.2).astype(float)[:, None]
            c = cc.DatasetCovariance(
                np.asarray(x, float), np.asarray(d['yerr'], float),
                [cc.CovTerm('stitch', 'multiplicative', np.array([[4e-4]]),
                            weights=w, scope='dataset')], np.asarray(d['y'], float))
        jf.add_dataset('%d<>%s' % (i, os.path.abspath(p)), func=f, x=d['x'], y=d['y'],
                       yerr=d['yerr'], cov=c)
    jf.build_master_params(shared=TIM3_SHARED)
    return jf


def bilayer_jf(paths):
    """The 17 corrected bilayer files in one XLayers joint fit: an oxide box on Si
    under water, absolute R (rrf=False), the oxide density shared, thickness and scale
    per dataset. Not a physical model of these samples: it only has to evaluate."""
    from importlib import import_module
    from Joint_Fit_Routines import JointFit
    XLayers = import_module('Functions.XRR.XLayers').XLayers
    mpar = {'Model': {'Layers': ['top', 'oxide', 'bottom'], 'd': [0.0, 12.0, 1.0],
                      'rho': [0.334, 0.62, 0.71], 'mu': [0.0, 0.0, 0.0],
                      'sig': [3.0, 3.0, 3.0]}}
    jf = JointFit()
    for i, p in enumerate(paths):
        d = read(p)
        f = XLayers(x=d['x'], E=15.126, mpar=mpar, dz=0.5, rrf=False, fix_sig=True)
        for k in f.params:
            f.params[k].set(vary=k in ('__Model_d_001', '__Model_rho_001', 'yscale'))
        jf.add_dataset('%d<>%s' % (i, os.path.abspath(p)), func=f, x=d['x'], y=d['y'],
                       yerr=d['yerr'])
    jf.build_master_params(shared=['__Model_rho_001'])
    return jf


def sizes(lib, eid):
    return [os.path.getsize(os.path.join(lib.path, eid + ext))
            for ext in ('.snapshot.npz', '.jpar', '.result.json')]


def store_reopen(jf, label, xmin, xmax, scale='Log', maxiter=20, **kw):
    """Fit briefly, store, reopen (L2), live (L1), and record the entry sizes."""
    import joint_fit_library as jlib
    import joint_fit_stats as jfst
    t0 = time.time()
    jf.perform_fit(xmin, xmax, fit_scale=scale, fit_method='leastsq', maxiter=maxiter, **kw)
    print('  %s: fit %.1f s, nfev %d, chisqr %.6g'
          % (label, time.time() - t0, jf.result.nfev, jf.result.chisqr))
    snap = jf.last_snapshot
    check('%s snapshot taken' % label, snap is not None)
    if snap is None:
        return
    libdir = os.path.join(TMP, label + '.jfits')
    lib = jlib.FitLibrary(libdir)
    eid = lib.add(jf, label)
    files = [os.path.join(libdir, eid + e) for e in ('.snapshot.npz', '.jpar', '.result.json')]
    # ---- L2: store / reopen from disk
    check('L2 %s entry files + index' % label, all(os.path.isfile(f) for f in files)
          and os.path.isfile(os.path.join(libdir, 'index.json')))
    check('L2 %s no .tmp left' % label,
          not [f for f in os.listdir(libdir) if f.endswith('.tmp')])
    rec = lib.get(eid)
    check('L2 %s portable, reopenable' % label,
          rec.portable is True and rec.reopenable == (True, ''),
          repr((rec.portable, rec.reopenable)))
    check('L2 %s dataset paths relative' % label,
          all(d.path and not os.path.isabs(d.path) for d in rec.datasets),
          repr([d.path for d in rec.datasets]))
    with open(files[1], encoding='utf-8') as fh:
        jtext = fh.read()
    check('L2 %s .jpar holds no absolute data path' % label,
          all(o['name'].split('<>', 1)[1] not in jtext for o in jf.objectives))
    with open(files[2], encoding='utf-8') as fh:
        rtext = fh.read()
    check('L2 %s no numpy reprs in result.json' % label, 'np.' not in rtext)
    lib2 = jlib.FitLibrary(libdir)
    check('L2 %s record identical after reopen' % label,
          lib2.get(eid).to_json() == rec.to_json())
    ok, where = jlib.snapshots_equal(lib2.snapshot(eid), snap)
    check('L2 %s snapshot identical after reopen' % label, ok, where)
    check('L2 %s not stale' % label, lib2.list()[0].stale == [], repr(lib2.list()[0].stale))
    # ---- L1: live reproduces
    t0 = time.time()
    jf2, rep = lib2.live(eid)
    print('  %s: live %.1f s' % (label, time.time() - t0))
    check('L1 %s live returns a fit' % label, jf2 is not None, repr(rep))
    if jf2 is None:
        return
    check('L1 %s result restored' % label,
          jf2.result is not None and getattr(jf2.result, '_from_library', None) == eid,
          repr(rep.notes))
    e = rel_err(quiet_rows(jf2), snap.z_fit)
    check('L1 %s residual reproduces to 1e-10' % label, e <= 1e-10, '%.3g' % e)
    check('L1 %s fitted values' % label,
          all(jf2.master_params[k].value == jf.result.params[k].value
              for k in jf.result.params))
    s2 = jfst.snapshot(jf2) if jf2.result is not None else None
    check('L1 %s WS2 snapshot of the reopened fit' % label, s2 is not None
          and rel_err(s2.z_fit, snap.z_fit) <= 1e-10 and s2.chisqr == snap.chisqr,
          'no result' if s2 is None else '%r %r' % (s2.chisqr, snap.chisqr))
    check('L1 %s library unchanged by live' % label,
          lib2.get(eid).to_json() == rec.to_json())
    n = sum(len(d.x) for d in snap.datasets)
    SIZES.append((label, len(jf.objectives), n) + tuple(sizes(lib2, eid)))


def main():
    app = QApplication.instance() or QApplication(sys.argv)  # noqa: F841
    if not all(os.path.isfile(p) for p in TIM3):
        skip('real data not found: %s' % ', '.join(p for p in TIM3 if not os.path.isfile(p)))
    pdb = next(p for p in PDBS if os.path.isfile(p))
    bfiles = bundle_files()
    print('TIM3 files: %s; PDB %s' % (', '.join(os.path.basename(p) for p in TIM3),
                                      os.path.basename(pdb)))
    print('bilayer bundle: %d files in %s' % (len(bfiles), BUNDLE))

    print('\n[1] IO3 on real files')
    io3(TIM3 + [p for p in TIM3_OPT if os.path.isfile(p)], 'TIM3')
    if len(bfiles) == 17:
        io3(bfiles, 'bilayer')
    elif bfiles:                # a partial bundle is not the dataset set measured here
        print('  bilayer bundle incomplete (%d of the 17 corrected files; the air reference '
              'is El_Cat_Si_1_Air_wtrans_corrected.rrf): its IO3 and joint fit are '
              'skipped' % len(bfiles))
        bfiles = []
    else:
        print('  bilayer bundle not found: its IO3 and joint fit are skipped')

    print('\n[2] TIM3 XLayersPDB, 2 datasets')
    store_reopen(tim3_jf(pdb), 'tim3_nocov', XMIN, XMAX)
    store_reopen(tim3_jf(pdb, cov=True), 'tim3_cov', XMIN, XMAX, covariance_mode='model')

    if bfiles:
        print('\n[3] bilayer bundle, XLayers, %d datasets' % len(bfiles))
        # above the critical edge and below every file's last point (some files start
        # at q <= 0 after the footprint q offset)
        store_reopen(bilayer_jf(bfiles), 'bilayer17', 0.03, 0.50, maxiter=40)

    print('\nentry sizes on disk (bytes)')
    print('  %-12s %4s %6s %12s %8s %12s %8s' % ('entry', 'nds', 'npts', '.snapshot.npz',
                                                  '.jpar', '.result.json', 'total'))
    for lab, nds, npts, a, b, c in SIZES:
        print('  %-12s %4d %6d %12d %8d %12d %8d' % (lab, nds, npts, a, b, c, a + b + c))
    print('  (sizes also in %s)' % os.path.join(TMP, 'sizes.json'))
    with open(os.path.join(TMP, 'sizes.json'), 'w') as fh:
        json.dump(SIZES, fh)
    return finish()


if __name__ == '__main__':
    sys.exit(main())
