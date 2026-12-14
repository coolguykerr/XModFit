"""
validate_joint_library.py -- WS3 joint-fit library harness.

Section IO-a (Task 1): joint_data_io, the Qt-free data-file reader.
Section IO-b (Task 2): joint_fit_io GUI-independent .jpar writing and reading
(jpar_text, spec_from_jpar, build_model, the new grammar lines, old-file and
old-parser compatibility, CRLF).
Section IO-c (Task 3): joint_fit_spec.spec_from_jointfit for script-built fits
(embedded / file-backed / sources / legacy covariance, index windows for unsorted x),
and remove_dataset pruning priors and shared expressions.
Section K (Task 4): the comparability key matches datasets by content, not name.
Section S (Task 5): joint_fit_library snapshot serialisation (json + npz), exact.
Section L-a (Task 6): the FitLibrary storage core (records, entry files, index,
in-memory libraries, save_as, export, other-drive paths, the autosave cap).
Section E (Task 6): embedded (no-file) datasets through the library.
Section L-b (Task 7): reopening a stored fit live (the stand-in result, MCMC
readiness), moved and copied files, relocate, a PDB-like template file.
Section C (Task 10): comparisons from stored snapshots (no model evaluation), the
library table, the parameter diff, compatible_with / containing.
Section D (Task 10): one dataset across many joint fits (dataset_history).
Section V (Task 11): starting values from another fit (joint_fit_values: values
only or with settings, onto a JointFit, a JointFitSpec or one model; export_par).

Later tasks add test functions and list them in main().

    QT_QPA_PLATFORM=offscreen python validate_joint_library.py
"""
import os, sys
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'Functions'))

import warnings
for _cat in (DeprecationWarning, FutureWarning, PendingDeprecationWarning):
    warnings.filterwarnings(
        'error', category=_cat,
        module=r'(joint_data_io|joint_fit_io|joint_fit_spec|joint_fit_library|joint_fit_values|joint_fit_compare)$')

import tempfile
import numpy as np
from PyQt5.QtWidgets import QApplication

from tests.harness import check, finish
from validate_joint_stats import Line, X, A_TRUE, B_TRUE, E, make_jf, private_cov, shared_cov

import covariance_core as cc
import joint_data_io as jdio
import joint_fit_io as jio
import joint_fit_stats as jfst
from joint_fit_spec import JointFitSpec

# ----------------------------------------------------------------- fixtures --
CLASSES = {'Line': Line}
TMP = tempfile.mkdtemp(prefix='ws3_')


def write_data(path, x, y, yerr=None, header='', delim='\t'):
    """Write a data file the way Data_Dialog.readData reads it: optional '#' header
    lines, then one row per point (x, y[, yerr])."""
    cols = [np.asarray(x, float), np.asarray(y, float)]
    if yerr is not None:
        cols.append(np.asarray(yerr, float))
    with open(path, 'w') as fh:
        fh.write(header)
        for row in zip(*cols):
            fh.write(delim.join(repr(float(v)) for v in row) + '\n')
    return path


def write_cov(path, cov):
    """A v1 JSON sidecar of the in-memory DatasetCovariance ``cov`` (full precision)."""
    import json
    terms = [{'name': t.name, 'kind': t.kind, 'scope': t.scope,
              'cov': np.asarray(t.cov).tolist(),
              'weights': None if t.weights is None else np.asarray(t.weights).tolist(),
              'labels': t.labels} for t in cov.terms]
    doc = {'format': 'xmodfit-covariance', 'version': 1, 'x': np.asarray(cov.x).tolist(),
           'y': np.asarray(cov.y).tolist(), 'sigma_meas': np.asarray(cov.sigma_meas).tolist(),
           'terms': terms}
    with open(path, 'w') as fh:
        json.dump(doc, fh)
    return path


def files_jf(nds, cov=None, share='a', seed=0, folder=TMP, make_model=None):
    """Like make_jf, but file-backed: dataset i is written to folder/D<i>.txt (and its
    covariance, when ``cov`` is given, to folder/D<i>.cov.json) and the objective is
    named '<i><>' + abs path, the GUI naming. ``make_model(i)``, when given, returns
    the model instance of dataset i (else a ``Line``). Returns ``(jf, paths)``."""
    from Joint_Fit_Routines import JointFit
    rng = np.random.default_rng(seed)
    jf = JointFit()
    paths = []
    for i in range(nds):
        y = A_TRUE * X + B_TRUE + E * rng.standard_normal(len(X))
        p = os.path.abspath(os.path.join(folder, 'D%d.txt' % i))
        write_data(p, X, y, E * np.ones_like(X))
        curves, _, _ = jdio.read_data_file(p)
        d = next(iter(curves.values()))
        c = None
        if cov is not None:
            try:
                c0 = cov(d['y'], i)
            except TypeError:
                c0 = cov(d['y'])
            cp = write_cov(os.path.join(folder, 'D%d.cov.json' % i), c0)
            c = cc.load_covariance(cp)
        if make_model is None:
            jf.add_dataset('%d<>%s' % (i, p), funcClass=Line, x=d['x'], y=d['y'],
                           yerr=d['yerr'], cov=c)
        else:
            jf.add_dataset('%d<>%s' % (i, p), func=make_model(i), x=d['x'], y=d['y'],
                           yerr=d['yerr'], cov=c)
        paths.append(p)
    groups = [jf.share_all(share)] if share else None
    jf.build_master_params(groups=groups)
    for k in jf.master_params:
        jf.master_params[k].vary = True
    return jf, paths


def fit(jf, scale='Linear', **kw):
    return jf.perform_fit(X[0], X[-1], fit_scale=scale, fit_method='leastsq', **kw)


def abspath_of(name):
    """The path part of a GUI dataset key '<n><>path' (the name itself otherwise)."""
    return name.split('<>', 1)[1] if '<>' in name else name


def master_state(jf):
    return {k: (p.value, p.vary, p.min, p.max, p.expr) for k, p in jf.master_params.items()}


def groups_of(spec):
    """Sorted tuple of (bare, name, sorted endpoints as (abspath or name, local_key))."""
    return tuple(sorted((bool(g.bare), g.name or '',
                         tuple(sorted((abspath_of(n), k) for (n, k) in g.endpoints)))
                        for g in spec.groups))


def groups_of_jf(jf):
    """The same shape as groups_of, read off the engine's param_map. The engine keeps
    no explicit group name, so name is '' and bare means the master key is the local
    key; compare against a spec whose groups carry no explicit name."""
    out = []
    for mk, eps in jf.param_map.items():
        if len(eps) > 1:
            out.append((all(mk == lk for (_, lk) in eps), '',
                        tuple(sorted((abspath_of(jf.objectives[i]['name']), lk)
                                     for (i, lk) in eps))))
    return tuple(sorted(out))


def spec_for(jf, paths):
    """The JointFitSpec the GUI would hold for a files_jf fit: one entry per objective
    (same model instance, its covariance sidecar), and `a` shared across all (bare)."""
    spec = JointFitSpec(default_model_class=Line)
    for o in jf.objectives:
        c = o.get('cov')
        spec.add_dataset(o['name'], model=o['func'],
                         cov_path=(c.source if c is not None else None))
    if any(len(eps) > 1 for eps in jf.param_map.values()):
        for mk, eps in jf.param_map.items():
            if len(eps) > 1:
                spec.set_shared(eps[0][1])
    return spec


def quiet_rows(jf):
    """The data rows of _assemble_residual at master_params, inside jf.quiet()."""
    with jf.quiet():
        p = jf.master_params
        jf.push_params(p)
        r = jf._assemble_residual(p, jf._fit_scale, jf.evaluate())
    return np.asarray(r[:jf.row_ranges()[-1][1]])


def fd_output(fn):
    """``(fn(), text)``: everything written to the process's stdout/stderr file
    descriptors while ``fn`` runs (catches writers that hold their own reference to
    the original sys.stdout, as lmfit's asteval does)."""
    import tempfile as _tf
    sys.stdout.flush(); sys.stderr.flush()
    saved = os.dup(1), os.dup(2)
    with _tf.TemporaryFile(mode='w+b') as tmp:
        os.dup2(tmp.fileno(), 1); os.dup2(tmp.fileno(), 2)
        try:
            out = fn()
        finally:
            sys.stdout.flush(); sys.stderr.flush()
            os.dup2(saved[0], 1); os.dup2(saved[1], 2)
            os.close(saved[0]); os.close(saved[1])
        tmp.seek(0)
        text = tmp.read().decode('utf-8', 'replace')
    return out, text


def rel_err(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


def generated_files():
    """tab 3-col; comma 3-col; space 2-col; meta + col_names (4 cols); meta, no col_names."""
    x = np.linspace(0.1, 2.0, 12)
    y = 3.0 * x + 0.5
    e = 0.05 * np.ones_like(x)
    out = []
    p = os.path.join(TMP, 'tab3.txt');    write_data(p, x, y, e, delim='\t');   out.append(p)
    p = os.path.join(TMP, 'comma3.txt');  write_data(p, x, y, e, delim=',');    out.append(p)
    p = os.path.join(TMP, 'space2.txt');  write_data(p, x, y, None, delim=' '); out.append(p)
    p = os.path.join(TMP, 'meta4.txt')
    hdr = "#energy=12.5\n#note=hello world\n#col_names=['q','R','dR','extra']\n"
    with open(p, 'w') as fh:
        fh.write(hdr)
        for row in zip(x, y, e, x * 2):
            fh.write('\t'.join(repr(float(v)) for v in row) + '\n')
    out.append(p)
    p = os.path.join(TMP, 'metanocol.txt')
    write_data(p, x, y, e, header="#energy=8.0\n#tag=abc\n", delim='\t'); out.append(p)
    return out


# -------------------------------------------------------------------- IO-a --
def test_io3_reader_matches_dialog():          # T-IO3 (spec 10)
    from Data_Dialog import Data_Dialog
    for path in generated_files():
        curves, frame, meta = jdio.read_data_file(path)
        tag = os.path.basename(path)
        try:
            dlg = Data_Dialog(fname=path)
            dlg.accept()
            ext, ext_meta = dlg.externalData, dlg.externalMeta
            ext_cols = list(dlg.data['data'].columns)
        except ValueError:
            # The dialog's own loadtxt re-read raises on a comma-delimited file with
            # no col_names; the reader must still return the file's values.
            check('IO3 dialog fails only on comma file', tag == 'comma3.txt')
            ref = np.genfromtxt(path, delimiter=',')
            c = next(iter(curves))
            check('IO3 comma x', np.array_equal(curves[c]['x'], ref[:, 0]))
            check('IO3 comma y', np.array_equal(curves[c]['y'], ref[:, 1]))
            check('IO3 comma yerr', np.array_equal(curves[c]['yerr'], ref[:, 2]))
            continue
        k = next(iter(ext)); c = next(iter(curves))
        check('IO3 x ' + tag, np.array_equal(curves[c]['x'], ext[k]['x']))
        check('IO3 y ' + tag, np.array_equal(curves[c]['y'], ext[k]['y']))
        check('IO3 yerr ' + tag, np.array_equal(curves[c]['yerr'], ext[k]['yerr']))
        check('IO3 key ' + tag, c == k)
        check('IO3 meta ' + tag, meta == ext_meta)
        check('IO3 frame cols ' + tag, list(frame.columns) == ext_cols)


def test_io3b_columns_and_mask():
    p = generated_files()[3]                       # 4-col meta file, col_names q,R,dR,extra
    curves, frame, meta = jdio.read_data_file(p)
    check('IO3b names from meta', list(frame.columns) == ['q', 'R', 'dR', 'extra'])
    check('IO3b meta eval', meta['energy'] == 12.5 and meta['note'] == 'hello world')
    curves, frame, meta = jdio.read_data_file(p, columns={'x': 'q', 'y': 'dR', 'yerr': 'extra'})
    check('IO3b picked key', list(curves) == ['dR'])
    check('IO3b picked x', np.array_equal(curves['dR']['x'], frame['q'].values))
    check('IO3b picked y', np.array_equal(curves['dR']['y'], frame['dR'].values))
    check('IO3b picked yerr', np.array_equal(curves['dR']['yerr'], frame['extra'].values))
    curves, _, _ = jdio.read_data_file(p, columns={'x': 'q', 'y': 'R', 'yerr': None})
    check('IO3b yerr None -> ones', np.array_equal(curves['R']['yerr'], np.ones(len(frame))))
    p5 = generated_files()[4]
    _, fr5, _ = jdio.read_data_file(p5)
    check('IO3b Col_ names', list(fr5.columns) == ['Col_0', 'Col_1', 'Col_2'])
    curves, fr5, _ = jdio.read_data_file(p5, columns={'x': 'Col_0', 'y': 'Col_2', 'yerr': 'Col_1'})
    check('IO3b Col_ pick', np.array_equal(curves['Col_2']['y'], fr5['Col_2'].values))

    m = jdio.column_mask(frame, {'extra': (0.2, None)})
    check('IO3b mask lo', np.array_equal(m, frame['extra'].values >= 0.2))
    m = jdio.column_mask(frame, {'extra': (0.2, 1.0)})
    check('IO3b mask lo/hi inclusive',
          np.array_equal(m, (frame['extra'].values >= 0.2) & (frame['extra'].values <= 1.0)))
    first = float(frame['extra'].values[2])
    m = jdio.column_mask(frame, {'extra': (first, first)})
    check('IO3b mask inclusive bounds', bool(m[2]) and m.sum() == 1)
    m = jdio.column_mask(frame, {'extra': (0.2, None), 'R': (None, 5.0)})
    check('IO3b mask composes', np.array_equal(
        m, (frame['extra'].values >= 0.2) & (frame['R'].values <= 5.0)))
    check('IO3b x ignored', jdio.column_mask(frame, {'x': (0, 1)}) is None)
    check('IO3b none', jdio.column_mask(frame, None) is None)
    check('IO3b empty', jdio.column_mask(frame, {}) is None)
    check('IO3b unlimited', jdio.column_mask(frame, {'R': (None, None)}) is None)
    check('IO3b None entry', jdio.column_mask(frame, {'R': None}) is None)
    check('IO3b unknown col skipped', jdio.column_mask(frame, {'nope': (0, 1)}) is None)

    try:
        jdio.read_data_file(os.path.join(TMP, 'does_not_exist.txt'))
        check('IO3b missing raises', False)
    except FileNotFoundError as ex:
        check('IO3b missing raises', True)
        check('IO3b missing names path', 'does_not_exist.txt' in str(ex))


def test_io3c_hash():
    import joint_fit_stats as jfs
    rng = np.random.default_rng(1)
    x, y, e = rng.random(20), rng.random(20), rng.random(20)
    check('IO3c hash == joint_fit_stats._hash', jdio.file_hash(x, y, e) == jfs._hash(x, y, e))
    y2 = y.copy(); y2[-1] += 1e-9
    check('IO3c hash all rows', jdio.file_hash(x, y2, e) != jdio.file_hash(x, y, e))


# -------------------------------------------------------------------- IO-b --
def parse_jpar_v0(text):
    """A FROZEN copy of joint_fit_io.parse_jpar as of WS2 (commit 0dad9a4), before WS3.

    Kept here on purpose, as a format fixture: it pins what an older XModFit does with
    a .jpar written by this one (test_io2b). Do not update it with the live parser."""
    lines = text.splitlines()
    if not lines or not lines[0].startswith('#XModFit Joint Fit'):
        raise ValueError('not a .jpar file (missing magic header)')
    settings = {}
    blocks = []
    shares = []
    cur = None
    section = None
    in_shares = False
    cur_group = None

    def _finish_group():
        nonlocal cur_group
        if cur_group is not None:
            shares.append(cur_group)
            cur_group = None

    for raw in lines[1:]:
        line = raw.rstrip('\n')
        if line == '':
            continue
        if line.startswith('#Fit Range='):
            settings['fit_range'] = line.split('=', 1)[1]; continue
        if line.startswith('#Column Limits='):
            settings['column_limits'] = line.split('=', 1)[1]; continue
        if line.startswith('#Fit Method='):
            settings['fit_method'] = line.split('=', 1)[1]; continue
        if line.startswith('#Fit Scale='):
            settings['fit_scale'] = line.split('=', 1)[1]; continue
        if line.startswith('#Fit Iterations='):
            settings['fit_iterations'] = line.split('=', 1)[1]; continue
        if line.startswith('#CovMode:'):
            settings['cov_mode'] = line.split(':', 1)[1].strip(); continue
        if line.startswith('#RescaleErrors:'):
            settings['rescale_errors'] = line.split(':', 1)[1].strip() or None; continue
        if line.startswith('#Dataset:'):
            cur = {'path': line.split(':', 1)[1].strip(), 'category': '', 'func': '',
                   'xrange': '', 'fitrange': '', 'collimits': '',
                   'cov': None, 'raw': None,
                   'fixed': [], 'sfit': [], 'mfit': []}
            blocks.append(cur); section = None; in_shares = False
            continue
        if line.startswith('#Category:'):
            if cur is not None: cur['category'] = line.split(':', 1)[1].strip()
            continue
        if line.startswith('#Function:'):
            if cur is not None: cur['func'] = line.split(':', 1)[1].strip()
            continue
        if line.startswith('#Xrange='):
            if cur is not None: cur['xrange'] = line.split('=', 1)[1]
            continue
        if line.startswith('#FitRange='):
            if cur is not None: cur['fitrange'] = line.split('=', 1)[1]
            continue
        if line.startswith('#ColumnLimits='):
            if cur is not None: cur['collimits'] = line.split('=', 1)[1]
            continue
        if line.startswith('#Cov:'):
            if cur is not None: cur['cov'] = line.split(':', 1)[1].strip()
            continue
        if line.startswith('#Raw:'):
            if cur is not None: cur['raw'] = line.split(':', 1)[1].strip()
            continue
        if line.startswith('#Fixed Parameters:'):
            section = 'fixed'; continue
        if line.startswith('#Single fitting parameters:'):
            section = 'sfit'; continue
        if line.startswith('#Multiple fitting parameters:'):
            section = 'mfit'; continue
        if line.startswith('#Shared:'):
            in_shares = True; section = None; continue
        if in_shares and line.startswith('#group'):
            _finish_group()
            bare = 'bare=1' in line
            name = None
            for tok in line.split('\t'):
                if tok.startswith('name='):
                    nm = tok.split('=', 1)[1]
                    name = None if nm in ('-', '', 'None') else nm
            cur_group = {'bare': bare, 'name': name, 'endpoints': []}
            continue
        if line.startswith('#'):
            continue
        if in_shares:
            if cur_group is not None and '\t' in line:
                path, lkey = line.split('\t', 1)
                cur_group['endpoints'].append((path, lkey))
        elif cur is not None and section is not None:
            cur[section].append(line)
    _finish_group()
    return {'settings': settings, 'blocks': blocks, 'shares': shares}


def _io1_spec(nds=3, cov=private_cov, folder=TMP):
    jf, paths = files_jf(nds, cov=cov, folder=folder)
    fit(jf)
    spec = spec_for(jf, paths)
    spec.datasets[0].fit_xmin, spec.datasets[0].fit_xmax = 0.123456789, 1.9876543210123
    spec.datasets[1].fit_xmin = 0.2 + 1e-13
    spec.datasets[-1].limits = {'Col_2': (0.01, None)}
    return jf, paths, spec


def test_io1_roundtrip():                       # T-IO1
    jf, paths, spec = _io1_spec()
    spec.priors = {'D1_b': (0.5, 0.1)}
    spec.shared_exprs = {}
    spec.rescale_errors = 'per_dataset'
    spec.datasets[1].embedded_mask = True
    st = jio.JointSettings(fit_range='0.1:2.0', fit_scale='Linear', fit_method='leastsq',
                           cov_mode='data', rescale_errors='per_dataset')
    txt = jio.jpar_text(spec, st, base_dir=TMP)
    spec2, st2, data2, rep = jio.spec_from_jpar(txt, TMP, classes=CLASSES)
    check('IO1 datasets', [abspath_of(e.name) for e in spec2.datasets] == paths)
    check('IO1 values bit-identical', all(
        e2.model.params[k].value == e.model.params[k].value
        for e, e2 in zip(spec.datasets, spec2.datasets) for k in e.model.params))
    check('IO1 vary/min/max', all(
        (e2.model.params[k].vary, e2.model.params[k].min, e2.model.params[k].max)
        == (e.model.params[k].vary, e.model.params[k].min, e.model.params[k].max)
        for e, e2 in zip(spec.datasets, spec2.datasets) for k in e.model.params))
    check('IO1 windows exact', [(e.fit_xmin, e.fit_xmax) for e in spec2.datasets]
          == [(e.fit_xmin, e.fit_xmax) for e in spec.datasets])
    check('IO1 groups', groups_of(spec2) == groups_of(spec) and len(spec.groups) == 1)
    check('IO1 priors', spec2.priors == spec.priors)
    check('IO1 settings', st2 == st, '%r != %r' % (st2, st))
    check('IO1 rescale', spec2.rescale_errors == 'per_dataset'
          and spec2.rescale_inflate_only is False)
    check('IO1 cov mode', spec2.covariance_mode == 'data' and spec2.covariance_notes == [])
    check('IO1 relative paths', '#Dataset: D0.txt' in txt and '#Cov: D0.cov.json' in txt)
    check('IO1 no absolute path written (embedded lines too)', TMP not in txt
          and '<>' not in txt and '#EmbeddedMask: D1.txt' in txt)
    check('IO1 embedded mask absent standalone -> note, flag kept',
          spec2.datasets[1].embedded_mask and spec2.datasets[1].mask is None
          and any('mask' in n and 'D1.txt' in n for n in rep.notes))
    check('IO1 cov paths resolved', [e.cov_path for e in spec2.datasets]
          == [e.cov_path for e in spec.datasets])
    check('IO1 limits', spec2.datasets[-1].limits == {'Col_2': (0.01, None)}
          and spec2.datasets[0].limits is None)
    _, fr, _ = jdio.read_data_file(paths[-1])
    check('IO1 mask from the frame', spec2.datasets[-1].mask is not None and np.array_equal(
        spec2.datasets[-1].mask, fr['Col_2'].values >= 0.01)
        and spec2.datasets[0].mask is None)
    check('IO1 report', rep.loaded_from_disk == paths and rep.not_found == []
          and rep.skipped == [])
    check('IO1 data keyed <n><>abspath', sorted(data2) == sorted(e.name for e in spec2.datasets)
          and [e.name for e in spec2.datasets] == ['%d<>%s' % (i, p) for i, p in enumerate(paths)])
    k0 = spec2.datasets[0].name
    check('IO1 data arrays', np.array_equal(next(iter(data2[k0].values()))['y'],
                                            jf.objectives[0]['y']))
    # a second save of the reload is the same text
    check('IO1 save(load(save)) == save', jio.jpar_text(spec2, st2, base_dir=TMP) == txt)


def test_io1b_compile():
    """compile() applies priors, master-level expressions and the entries' own masks."""
    jf, paths, spec = _io1_spec(cov=None)
    st = jio.JointSettings(fit_range='0.1:2.0', fit_scale='Linear', fit_method='leastsq')
    spec.priors = {'d1_b': (0.5, 0.1)}
    spec.shared_exprs = {'d2_b': 'd1_b + 0.25'}
    txt = jio.jpar_text(spec, st, base_dir=TMP)
    check('IO1b #Priors section', '#Priors:\nd1_b\t0.5\t0.1\n' in txt)
    check('IO1b #SharedExpr section', '#SharedExpr:\nd2_b\td1_b + 0.25\n' in txt)
    spec2, st2, data2, rep = jio.spec_from_jpar(txt, TMP, classes=CLASSES)
    check('IO1b parsed priors/exprs', spec2.priors == spec.priors
          and spec2.shared_exprs == spec.shared_exprs)
    check('IO1b no cov -> no #CovMode, cov_mode None', '#CovMode' not in txt
          and st2.cov_mode is None and spec2.covariance_mode == 'model')
    jf2 = spec2.compile(data2)
    check('IO1b priors on the JointFit', jf2._priors == {'d1_b': (0.5, 0.1)})
    check('IO1b shared expr on the JointFit', jf2.master_params['d2_b'].expr == 'd1_b + 0.25')
    m = spec2.datasets[-1].mask
    check('IO1b entry mask reaches the objective',
          np.array_equal(jf2.objectives[-1]['mask'], m)
          and jf2.objectives[0]['mask'] is None)
    jf3 = spec2.compile(data2, masks={})
    check('IO1b passed masks win over entry masks', jf3.objectives[-1]['mask'] is None)
    spec2.shared_exprs = {'d2_b': 'zz + 1', 'd1_b': 'd0_b +'}
    jf5, out = fd_output(lambda: spec2.compile(data2))
    check('IO1b bad expressions: compile succeeds, both dropped',
          jf5.master_params['d2_b'].expr is None and jf5.master_params['d1_b'].expr is None)
    check('IO1b bad expressions: warnings name key and error',
          any("'d2_b'" in w and 'zz' in w for w in jf5.warnings)
          and any("'d1_b'" in w and 'syntax' in w for w in jf5.warnings))
    check('IO1b bad expressions: no console noise', out == '', repr(out[:200]))
    spec2.shared_exprs = {'d2_b': 'sqrt(d1_b**2) + pi'}
    jf6, out = fd_output(lambda: spec2.compile(data2))
    check('IO1b asteval builtins allowed', jf6.master_params['d2_b'].expr
          == 'sqrt(d1_b**2) + pi' and out == '')
    spec2.shared_exprs = {}
    spec2.priors = {'nope': (0.0, 1.0)}
    jf4 = spec2.compile(data2)
    check('IO1b unknown prior key -> warning, not a crash',
          jf4._priors == {} and any('nope' in w for w in jf4.warnings))


def test_io1c_columns_embedded():
    """#Columns=, #Embedded:, #EmbeddedCov:, #EmbeddedMask: round-trip."""
    p = os.path.join(TMP, 'cols4.txt')
    rng = np.random.default_rng(3)
    y = A_TRUE * X + B_TRUE + E * rng.standard_normal(len(X))
    with open(p, 'w') as fh:
        fh.write("#col_names=['q','R','dR','other']\n")
        for row in zip(X, 9 * X, E * np.ones_like(X), y):
            fh.write('\t'.join(repr(float(v)) for v in row) + '\n')
    spec = JointFitSpec(default_model_class=Line)
    e0 = spec.add_dataset('0<>' + p, model=Line(x=X, a=2.0))
    e0.columns = {'x': 'q', 'y': 'other', 'yerr': None}
    e0.embedded_mask = True
    e1 = spec.add_dataset('S1', model=Line(x=X, a=3.0))
    e1.embedded = True; e1.embedded_cov = True; e1.embedded_mask = True
    spec.set_shared('a')
    txt = jio.jpar_text(spec, jio.JointSettings(), base_dir=TMP)
    check('IO1c #Columns= line', '#Columns=x:q;y:other;yerr:None' in txt)
    check('IO1c #Embedded lines', '#Embedded: S1' in txt and '#EmbeddedCov: S1' in txt
          and '#EmbeddedMask: S1' in txt and '#EmbeddedMask: cols4.txt' in txt)
    parsed = jio.parse_jpar(txt)
    b0, b1 = parsed['blocks']
    check('IO1c parsed columns', b0['columns'] == {'x': 'q', 'y': 'other', 'yerr': None}
          and b1['columns'] is None)
    check('IO1c parsed flags', (b0['embedded'], b0['embedded_cov'], b0['embedded_mask'])
          == (False, False, True) and b0['embedded_name'] == b0['path'] == 'cols4.txt'
          and b1['embedded_name'] == b1['path'] == 'S1' and (b1['embedded'], b1['embedded_cov'],
                                        b1['embedded_mask']) == (True, True, True))
    mask = X < 1.5
    ecov = private_cov(y, 1)
    emb = {'S1': {'x': X, 'y': y, 'yerr': E * np.ones_like(X), 'cov': ecov, 'mask': mask},
           'cols4.txt': {'mask': ~mask}}
    spec2, _, data2, rep = jio.spec_from_jpar(txt, TMP, classes=CLASSES, embedded=emb)
    f0, f1 = spec2.datasets
    d0 = data2[f0.name]
    check('IO1c columns used', list(d0) == ['other'] and np.array_equal(d0['other']['y'], y)
          and np.array_equal(d0['other']['yerr'], np.ones_like(X)) and f0.columns == e0.columns)
    check('IO1c file-backed embedded mask found by its label',
          f0.embedded_mask and np.array_equal(f0.mask, ~mask))
    check('IO1c embedded entry', f1.name == 'S1' and f1.embedded and f1.embedded_cov
          and f1.embedded_mask and f1.cov is ecov and np.array_equal(f1.mask, mask)
          and np.array_equal(next(iter(data2['S1'].values()))['y'], y))
    check('IO1c embedded groups', groups_of(spec2) == groups_of(spec))
    check('IO1c embedded not from disk', rep.loaded_from_disk == [p])
    spec3, _, data3, rep3 = jio.spec_from_jpar(txt, TMP, classes=CLASSES)
    check('IO1c standalone embedded -> skipped with reason',
          [e.name for e in spec3.datasets] == [f0.name] and len(rep3.skipped) == 1
          and rep3.skipped[0][0] == 'S1' and 'embedded' in rep3.skipped[0][1])
    bad = txt.replace('yerr:None', 'yerr:nosuchcol')
    assert bad != txt
    spec4, _, _, rep4 = jio.spec_from_jpar(bad, TMP, classes=CLASSES, embedded=emb)
    check('IO1c a bad #Columns= skips that dataset, naming the column',
          [e.name for e in spec4.datasets] == ['S1'] and len(rep4.skipped) == 1
          and 'nosuchcol' in rep4.skipped[0][1])


def test_io1d_same_basename():                  # Review Focus 3
    s1, s2 = os.path.join(TMP, 'sub1'), os.path.join(TMP, 'sub2')
    os.makedirs(s1, exist_ok=True); os.makedirs(s2, exist_ok=True)
    p1, p2 = os.path.join(s1, 'D.txt'), os.path.join(s2, 'D.txt')
    write_data(p1, X, 1 * X, E * np.ones_like(X))
    write_data(p2, X, 2 * X, E * np.ones_like(X))
    host = {'0<>' + p1: jdio.read_data_file(p1)[0], '5<>' + p2: jdio.read_data_file(p2)[0]}
    s3 = os.path.join(TMP, 'sub3'); os.makedirs(s3, exist_ok=True)
    p3 = os.path.join(s3, 'D.txt'); write_data(p3, X, 3 * X, E * np.ones_like(X))
    spec = JointFitSpec(default_model_class=Line)
    spec.add_dataset('9<>' + p2, model=Line(x=X))
    spec.add_dataset('8<>' + p3, model=Line(x=X))
    spec.set_shared('a')
    txt = jio.jpar_text(spec, jio.JointSettings())          # no base_dir -> absolute
    check('IO1d absolute without base_dir', ('#Dataset: %s' % p2) in txt)
    spec2, _, data2, rep = jio.spec_from_jpar(txt, TMP, data=host, classes=CLASSES)
    check('IO1d binds sub2, not sub1', spec2.datasets[0].name == '5<>' + p2)
    check('IO1d the host data is used, not re-read',
          data2['5<>' + p2] is host['5<>' + p2] and p2 not in rep.loaded_from_disk)
    check('IO1d a non-unique basename is read from disk, numbered past the host',
          spec2.datasets[1].name == '6<>' + os.path.abspath(p3)
          and rep.loaded_from_disk == [os.path.abspath(p3)]
          and np.array_equal(next(iter(data2[spec2.datasets[1].name].values()))['y'], 3 * X))
    host1 = {'0<>' + p1: host['0<>' + p1]}             # only sub1/D.txt loaded
    spec3, _, data3, rep3 = jio.spec_from_jpar(txt, TMP, data=host1, classes=CLASSES)
    check('IO1d existing sub3/D.txt is read from disk, not bound to loaded sub1/D.txt',
          [e.name for e in spec3.datasets] == ['1<>' + p2, '2<>' + p3]
          and rep3.loaded_from_disk == [p2, p3]
          and np.array_equal(next(iter(data3['2<>' + p3].values()))['y'], 3 * X))
    gone = os.path.join(TMP, 'sub4', 'D.txt')                # missing: basename fallback
    spec4 = JointFitSpec(default_model_class=Line)
    spec4.add_dataset('0<>' + gone, model=Line(x=X))
    spec5, _, _, rep5 = jio.spec_from_jpar(jio.jpar_text(spec4, jio.JointSettings()), TMP,
                                           data=host1, classes=CLASSES)
    check('IO1d a missing file still binds a unique loaded basename',
          [e.name for e in spec5.datasets] == ['0<>' + p1] and rep5.not_found == [])
    check('IO1d groups bound to the right keys', groups_of(spec2) == groups_of(spec)
          and sorted(n for (n, _) in spec2.groups[0].endpoints)
          == sorted(['5<>' + p2, '6<>' + os.path.abspath(p3)]))


def test_io1e_build_model():
    blk = {'category': '', 'func': 'Gaussian', 'xrange': 'np.linspace(0.0,1.0,11)',
           'fixed': [], 'sfit': ['pos\t0.3\t1\t0.0\t1.0\tNone\tNone'], 'mfit': []}
    m = jio.build_model(blk)
    check('IO1e Functions model, category looked up',
          type(m).__name__ == 'Gaussian' and m.params['pos'].value == 0.3
          and np.array_equal(m.x, np.linspace(0.0, 1.0, 11)))
    check('IO1e category_of_func', jio.category_of_func('Gaussian') == 'PeakFunctions'
          and jio.category_of_func('NoSuchModel') is None)
    check('IO1e parse_fitrange', jio.parse_fitrange('0.1:') == (0.1, None)
          and jio.parse_fitrange('') == (None, None) and jio.parse_fitrange('a:b') == (None, None)
          and jio.parse_fitrange(':%r' % 0.123456789) == (None, 0.123456789))
    try:
        jio.build_model(dict(blk, func='NoSuchModel'))
        check('IO1e unknown class raises ModelBuildError', False)
    except jio.ModelBuildError as ex:
        check('IO1e unknown class raises ModelBuildError', ex.func == 'NoSuchModel'
              and 'NoSuchModel' in str(ex) and bool(ex.reason))

    class FileLine(Line):
        def __init__(self, x=0, fname=None, **kw):
            self.fname = fname
            Line.__init__(self, x=x, **kw)
    sub = os.path.join(TMP, 'pdbdir'); os.makedirs(sub, exist_ok=True)
    blk2 = {'category': '', 'func': 'FileLine', 'xrange': '',
            'fixed': ['fname\tpdbdir/model.pdb'], 'sfit': [], 'mfit': []}
    m2 = jio.build_model(blk2, classes={'FileLine': FileLine}, base_dir=TMP)
    check('IO1e relative fname resolves against base_dir',
          os.path.normcase(m2.fname) == os.path.normcase(os.path.join(sub, 'model.pdb')))

    class Broken(Line):
        def __init__(self, *a, **kw):
            raise RuntimeError('cannot construct')
    try:
        jio.build_model(dict(blk2, func='Broken', fixed=[]), classes={'Broken': Broken})
        check('IO1e failing constructor raises ModelBuildError', False)
    except jio.ModelBuildError as ex:
        check('IO1e failing constructor raises ModelBuildError', 'Broken' in str(ex))
    blk3 = dict(blk, sfit=['pos\t0.3\t1\t0.0\t1.0\tNone\tNone',
                           'oldpar\t1.5\t1\t0.0\t2.0\tNone\tNone'])
    notes = []
    m3 = jio.build_model(blk3, notes=notes)
    check('IO1e unknown parameter: model kept, note names it',
          type(m3).__name__ == 'Gaussian' and m3.params['pos'].value == 0.3
          and len(notes) == 1 and 'oldpar' in notes[0])
    check('IO1e notes=None: still no raise', jio.build_model(blk3) is not None)
    # models built from blocks with DIFFERENT layer stacks keep their own __mpar__:
    # XLayers' default mpar is one dict shared by every XLayers() instance, so applying
    # a block in place made every model take the last block's stack (bilayer joint fit,
    # 2026-12-10: the air/buffer runs were evaluated with the quartz-bilayer stack)
    from importlib import import_module
    XL = import_module('Functions.XRR.XLayers').XLayers

    def xl_block(layers, rho0):
        n = len(layers)
        mp = {'Model': {'Layers': layers, 'd': [0.0] + [10.0] * (n - 2) + [1.0],
                        'rho': [rho0] + [0.5] * (n - 2) + [0.7], 'mu': [0.0] * n,
                        'sig': [0.0] + [3.0] * (n - 1)}}
        src = XL(x=np.linspace(0.05, 0.3, 6), E=15.0, mpar=mp, rrf=False)
        src.init_params()
        fx, sf, mf = jio.dump_model(src)
        return {'category': 'XRR', 'func': 'XLayers', 'xrange': 'np.linspace(0.05,0.3,6)',
                'fixed': fx, 'sfit': sf, 'mfit': mf}, src
    (b3, s3), (b7, s7) = (xl_block(['top', 'ox', 'Si'], 0.0),
                          xl_block(['top', 'a', 'b', 'c', 'd', 'e', 'Si'], 0.334))
    ma, mb = jio.build_model(b3), jio.build_model(b7)
    stacks = [m.__mpar__['Model']['Layers'] for m in (ma, mb)]
    check('IO1e heterogeneous XLayers blocks keep their own layer stacks',
          stacks == [['top', 'ox', 'Si'], ['top', 'a', 'b', 'c', 'd', 'e', 'Si']]
          and ma.__mpar__['Model']['rho'][0] == 0.0, repr(stacks))
    try:
        same = all(np.array_equal(np.asarray(m.y()), np.asarray(s.y()))
                   for m, s in ((ma, s3), (mb, s7)))
        err = ''
    except Exception as ex:
        same, err = False, '%s: %s' % (type(ex).__name__, ex)
    check('IO1e heterogeneous XLayers models evaluate as their sources', same, err)
    check('IO1e a fresh XLayers() default stack is untouched by the loads',
          XL().__mpar__['Model']['Layers'] == ['top', 'bottom'])
    # spec_from_jpar: a block whose class is gone is skipped, the rest still load
    jf, paths, spec = _io1_spec(cov=None)
    txt = jio.jpar_text(spec, jio.JointSettings(), base_dir=TMP)
    txt = txt.replace('#Function: Line', '#Function: Gone', 1)
    spec2, _, _, rep = jio.spec_from_jpar(txt, TMP, classes=CLASSES)
    check('IO1e missing class: skipped with its name, others load',
          [abspath_of(e.name) for e in spec2.datasets] == paths[1:]
          and len(rep.skipped) == 1 and 'Gone' in rep.skipped[0][1])
    txt2 = jio.jpar_text(spec, jio.JointSettings(), base_dir=TMP)
    txt2 = txt2.replace('#Single fitting parameters:\n#param\tvalue\tfit\tmin\tmax\texpr'
                        '\tbrute_step\n', '#Single fitting parameters:\n#param\tvalue\tfit'
                        '\tmin\tmax\texpr\tbrute_step\nzz\t1.0\t0\t-inf\tinf\tNone\tNone\n', 1)
    spec3, _, _, rep3 = jio.spec_from_jpar(txt2, TMP, classes=CLASSES)
    check('IO1e spec_from_jpar: unknown parameter loads, note in the report',
          [abspath_of(e.name) for e in spec3.datasets] == paths and rep3.skipped == []
          and len(rep3.notes) == 1 and 'zz' in rep3.notes[0] and 'D0.txt' in rep3.notes[0])


def _old_gui_text(paths, covs):
    """What the pre-WS3 GUI wrote: '%g' windows, absolute paths, no #Columns=, and (for
    a file saved before covariance modes existed) a #Cov: with no #CovMode:."""
    blocks = []
    for i, p in enumerate(paths):
        fixed, sfit, mfit = jio.dump_model(Line(x=X, a=3.0, b=(0.4, 0.45)[i]))
        blocks.append({'path': p, 'category': 'Misc', 'func': 'Line',
                       'xrange': 'np.linspace(0.1,2.0,40)',
                       'fitrange': '%g:%g' % (0.123456789, 1.987654321) if i == 0 else '',
                       'cov': covs[i], 'fixed': fixed, 'sfit': sfit, 'mfit': mfit})
    shares = [{'bare': True, 'name': None, 'endpoints': [(p, 'a') for p in paths]}]
    txt = jio.format_jpar({'fit_range': '0.1:2.0', 'fit_method': 'leastsq',
                           'fit_scale': 'Linear', 'fit_iterations': '1000'}, blocks, shares)
    return '\n'.join(l for l in txt.split('\n') if not l.startswith('#CovMode'))


def test_io2_old_files_load():                  # T-IO2
    folder = tempfile.mkdtemp(prefix='ws3_old_')
    jf, paths = files_jf(2, cov=private_cov, folder=folder)
    covs = [o['cov'].source for o in jf.objectives]
    txt = _old_gui_text([os.path.dirname(p).replace(os.sep, '/') + '/./' + os.path.basename(p)
                         for p in paths], covs)
    check('IO2 fixture paths are not normalised', paths[0] not in txt)
    check('IO2 fixture is pre-mode', '#CovMode' not in txt and '#Cov: ' in txt)
    elsewhere = tempfile.mkdtemp(prefix='ws3_elsewhere_')   # base_dir must not matter
    spec, st, data, rep = jio.spec_from_jpar(txt, elsewhere, classes=CLASSES)
    check('IO2 loads every dataset', [abspath_of(e.name) for e in spec.datasets] == paths
          and rep.not_found == [] and rep.skipped == [])
    check('IO2 %g window', (spec.datasets[0].fit_xmin, spec.datasets[0].fit_xmax)
          == (0.123457, 1.98765) and spec.datasets[1].fit_xmin is None)
    check('IO2 cov mode data + PRE_MODE_NOTE', spec.covariance_mode == 'data'
          and spec.covariance_notes == [jio.PRE_MODE_NOTE] and st.cov_mode == 'data')
    check('IO2 settings', (st.fit_range, st.fit_method, st.fit_scale, st.fit_iterations,
                           st.rescale_errors) == ('0.1:2.0', 'leastsq', 'Linear', '1000', None))
    check('IO2 no columns / flags', all(e.columns is None and not e.embedded
                                        and not e.embedded_cov and not e.embedded_mask
                                        for e in spec.datasets))
    check('IO2 values', [e.model.params['b'].value for e in spec.datasets] == [0.4, 0.45])
    check('IO2 groups', groups_of(spec) == ((True, '', tuple((p, 'a') for p in paths)),))
    check('IO2 loaded_from_disk normalised', rep.loaded_from_disk == paths)
    check('IO2 priors/exprs empty', spec.priors == {} and spec.shared_exprs == {})
    check('IO2 cov paths', [e.cov_path for e in spec.datasets] == covs)
    jf2 = spec.compile(data)
    check('IO2 compiles, with the note', jio.PRE_MODE_NOTE in jf2.warnings
          and all(o.get('cov') is not None for o in jf2.objectives))


def test_io2d_moved_files():
    folder = tempfile.mkdtemp(prefix='ws3_mv_')
    jf, paths = files_jf(3, folder=folder)
    fit(jf)
    spec = spec_for(jf, paths)
    txt = jio.jpar_text(spec, jio.JointSettings(), base_dir=folder)
    moved = os.path.join(folder, 'moved'); os.makedirs(moved)
    os.replace(paths[1], os.path.join(moved, 'D1.txt'))
    os.remove(paths[2])
    asked = []

    def resolve(p):
        asked.append(p)
        q = os.path.join(moved, os.path.basename(p))
        return (moved.replace(os.sep, '/') + '/./' + os.path.basename(p)) \
            if os.path.exists(q) else None
    spec2, _, data2, rep = jio.spec_from_jpar(txt, folder, resolve=resolve, classes=CLASSES)
    check('IO2d resolve asked for both missing files', asked == paths[1:])
    check('IO2d the moved file loads from its new place',
          [abspath_of(e.name) for e in spec2.datasets]
          == [paths[0], os.path.abspath(os.path.join(moved, 'D1.txt'))])
    check('IO2d not found listed', rep.not_found == [paths[2]])
    check('IO2d resolve() result normalised in loaded_from_disk',
          rep.loaded_from_disk == [paths[0], os.path.join(moved, 'D1.txt')])
    check('IO2d a note names the move', any('D1.txt' in n for n in rep.notes))
    check('IO2d share group keeps the two left', len(spec2.groups) == 1
          and len(spec2.groups[0].endpoints) == 2)
    spec3, _, _, rep3 = jio.spec_from_jpar(txt, folder, classes=CLASSES)
    check('IO2d without resolve: not found', rep3.not_found == paths[1:])


def test_io2b_new_file_old_parser():
    jf, paths, spec = _io1_spec()
    spec.priors = {'D1_b': (0.5, 0.1)}
    spec.shared_exprs = {'d2_b': 'd1_b * 2'}
    spec.datasets[0].columns = {'x': 'Col_0', 'y': 'Col_1', 'yerr': 'Col_2'}
    spec.datasets[1].embedded_cov = True
    spec.datasets[1].embedded_mask = True
    spec.window_override = {spec.datasets[2].name: (3, 31)}
    st = jio.JointSettings(fit_range='0.1:2.0', cov_mode='data', rescale_errors='per_dataset')
    txt = jio.jpar_text(spec, st, base_dir=TMP)
    check('IO2b #WindowIndex written for that dataset only',
          txt.count('#WindowIndex=') == 1 and '#WindowIndex=3:31\n' in txt)
    old, new = parse_jpar_v0(txt), jio.parse_jpar(txt)
    known = ('path', 'category', 'func', 'xrange', 'fitrange', 'collimits', 'cov', 'raw',
             'fixed', 'sfit', 'mfit')
    check('IO2b old parser: same blocks',
          [{k: b[k] for k in known} for b in new['blocks']] == old['blocks'])
    check('IO2b old parser: same shares (priors/exprs not read as endpoints)',
          old['shares'] == new['shares'] and len(old['shares']) == 1
          and len(old['shares'][0]['endpoints']) == 3)
    check('IO2b old parser: same settings', old['settings'] == new['settings'])
    check('IO2b new parser reads the new lines', new['priors'] == {'D1_b': (0.5, 0.1)}
          and new['shared_exprs'] == {'d2_b': 'd1_b * 2'}
          and new['blocks'][0]['columns'] == spec.datasets[0].columns
          and new['blocks'][1]['embedded_cov'] and new['blocks'][1]['embedded_mask']
          and [b['window_index'] for b in new['blocks']] == [None, None, (3, 31)])


def test_io2c_crlf():                           # Review Focus 4
    jf, paths, spec = _io1_spec()
    spec.priors = {'d1_b': (0.5, 0.1)}
    spec.shared_exprs = {'d2_b': 'd1_b * 2'}
    spec.datasets[0].columns = {'x': 'Col_0', 'y': 'Col_1', 'yerr': 'Col_2'}
    st = jio.JointSettings(fit_range='0.1:2.0', cov_mode='data', rescale_errors='per_dataset')
    txt = jio.jpar_text(spec, st, base_dir=TMP)
    crlf = txt.replace('\n', '\r\n') + '\r\n'
    check('IO2c CRLF + trailing blank parses identically',
          jio.parse_jpar(crlf) == jio.parse_jpar(txt))
    a = jio.spec_from_jpar(txt, TMP, classes=CLASSES)
    b = jio.spec_from_jpar(crlf, TMP, classes=CLASSES)
    check('IO2c CRLF spec identical',
          [(e.name, e.fit_xmin, e.fit_xmax, e.cov_path, e.columns, e.limits)
           for e in a[0].datasets]
          == [(e.name, e.fit_xmin, e.fit_xmax, e.cov_path, e.columns, e.limits)
              for e in b[0].datasets]
          and groups_of(a[0]) == groups_of(b[0]) and a[1] == b[1]
          and a[0].priors == b[0].priors and a[0].shared_exprs == b[0].shared_exprs)
    p = os.path.join(TMP, 'crlf.jpar')
    with open(p, 'wb') as fh:
        fh.write(crlf.encode('ascii'))
    with open(p, 'rb') as fh:
        raw = fh.read().decode('ascii')
    check('IO2c CRLF read in binary mode', jio.parse_jpar(raw) == jio.parse_jpar(txt))


def test_io2e_reader_column_errors():
    p = generated_files()[3]
    try:
        jdio.read_data_file(p, columns={'x': 'q', 'y': 'nosuch', 'yerr': None})
        check('IO2e missing column raises', False)
    except (KeyError, ValueError) as ex:
        msg = str(ex)
        check('IO2e missing column raises, naming column and file',
              'nosuch' in msg and os.path.basename(p) in msg)


# -------------------------------------------------------------------- IO-c --
def data_from(emb, spec=None):
    """The ``data`` dict compile needs: embedded datasets from ``emb`` (keyed by entry
    name), and, when ``spec`` is given, file-backed entries read from their files."""
    out = {}
    for k, v in emb.items():
        if 'x' in v:
            out[k] = {'embedded': {'x': v['x'], 'y': v['y'], 'yerr': v['yerr']}}
    for e in (spec.datasets if spec is not None else ()):
        if not e.embedded:
            curves, _, _ = jdio.read_data_file(abspath_of(e.name), columns=e.columns)
            out[e.name] = curves
    return out


def cov_same(a, b):
    """Two DatasetCovariance objects carry the same arrays and terms (exact)."""
    if a is None or b is None:
        return a is b

    def eq(u, v):
        if u is None or v is None:
            return u is None and v is None
        return np.array_equal(np.asarray(u, float), np.asarray(v, float))
    if not (eq(a.x, b.x) and eq(a.sigma_meas, b.sigma_meas) and eq(a.y, b.y)
            and eq(a.replaces_y, b.replaces_y) and len(a.terms) == len(b.terms)):
        return False
    return all(s.name == t.name and s.kind == t.kind and s.scope == t.scope
               and eq(s.cov, t.cov) and eq(s.weights, t.weights) and s.labels == t.labels
               for s, t in zip(a.terms, b.terms))


def expected_state(jf):
    """master_state with the fitted values (``jf.result.params``) when jf was fitted:
    the state a reopened fit must start from."""
    st = master_state(jf)
    rp = getattr(jf.result, 'params', None)
    if rp is None:
        return st
    return {k: (rp[k].value,) + v[1:] for k, v in st.items()}


def local_state(jf):
    """Every objective model's local Parameters and scalar attributes."""
    return [({k: (p.value, p.vary, p.min, p.max, p.expr) for k, p in o['func'].params.items()},
             {k: o['func'].__dict__.get(k) for k in o['func'].params})
            for o in jf.objectives]


def same_fit(jf2, jf, tag):
    check(tag + ' param_map', jf2.param_map == jf.param_map,
          '%r != %r' % (jf2.param_map, jf.param_map))
    check(tag + ' masters (value, vary, min, max, expr)',
          master_state(jf2) == expected_state(jf),
          '%r != %r' % (master_state(jf2), expected_state(jf)))
    check(tag + ' no model shared with the source fit', not any(
        o2['func'] is o['func'] for o2 in jf2.objectives for o in jf.objectives))
    check(tag + ' priors', jf2._priors == jf._priors)
    check(tag + ' masks', all(
        (o2['mask'] is None and o['mask'] is None)
        or (o2['mask'] is not None and o['mask'] is not None
            and np.array_equal(o2['mask'], o['mask']))
        for o2, o in zip(jf2.objectives, jf.objectives)))
    check(tag + ' covariances', all(cov_same(o2['cov'], o['cov'])
                                    for o2, o in zip(jf2.objectives, jf.objectives)))
    check(tag + ' data', all(np.array_equal(o2[k], o[k]) for o2, o in zip(jf2.objectives,
                                                                          jf.objectives)
                             for k in ('x', 'y', 'yerr'))
          and [o['legacy_y'] for o in jf2.objectives] == [o['legacy_y'] for o in jf.objectives])


def test_io4_reconstruct():                     # T-IO4
    import joint_fit_spec as jfs
    jf = make_jf(3, cov=private_cov, share='a')            # in-memory, no files
    jf.objectives[2]['cov'] = None
    jf.build_master_params(groups=[jf.share_all('a'),
                                   jf.share_endpoints([(0, 'b'), (1, 'b')])])
    check('IO4 setup: bare group a, subset group g1_b, per-dataset d2_b',
          set(jf.param_map) == {'a', 'g1_b', 'd2_b'})
    jf.master_params['a'].vary = True                      # g1_b stays fixed
    jf.master_params['g1_b'].set(min=-5.0, max=5.0)        # carried by the master only
    jf.set_shared_expr('d2_b', 'a - 2.5')
    jf.set_priors({'a': (3.0, 0.1)})
    jf.objectives[1]['mask'] = X > 0.3                     # mask-only limit
    fit(jf)
    before = (dict(jf.param_map), master_state(jf))
    locals0 = local_state(jf)
    ev0 = [np.array(v) for v in jf.evaluate()]
    check('IO4 setup: the fitted locals differ from the start values',
          locals0[0][0]['a'][0] != master_state(jf)['a'][0])
    spec, st, emb, notes = jfs.spec_from_jointfit(jf)
    check('IO4 the source fit is untouched', (jf.param_map, master_state(jf)) == before)
    check('IO4 the source models are untouched (locals, scalars)', local_state(jf) == locals0)
    check('IO4 the source models evaluate as before', all(
        np.array_equal(a, b) for a, b in zip(jf.evaluate(), ev0)))
    check('IO4 spec models are copies', all(
        e.model is not o['func'] and e.model.params is not o['func'].params
        and e.model.output_params is not o['func'].output_params
        and e.model.output_params['scaler_parameters']
        is not o['func'].output_params['scaler_parameters']
        and e.model.x is o['x']                       # arrays are shared, not copied
        for e, o in zip(spec.datasets, jf.objectives)))
    rp = jf.result.params
    check('IO4 spec model values are the fitted ones (result.params)', all(
        spec.datasets[i].model.params[lk].value == rp[mk].value
        and spec.datasets[i].model.__dict__[lk] == rp[mk].value
        for mk, eps in jf.param_map.items() for (i, lk) in eps))
    check('IO4 spec model vary/min/max from the masters', all(
        (spec.datasets[i].model.params[lk].vary, spec.datasets[i].model.params[lk].min,
         spec.datasets[i].model.params[lk].max)
        == (bool(jf.master_params[mk].vary) and not jf.master_params[mk].expr,
            jf.master_params[mk].min, jf.master_params[mk].max)
        for mk, eps in jf.param_map.items() for (i, lk) in eps))
    check('IO4 nothing lost -> no notes', notes == [], repr(notes))
    check('IO4 entries named as the objectives, all embedded',
          [e.name for e in spec.datasets] == ['D0', 'D1', 'D2']
          and all(e.embedded and e.cov_path is None for e in spec.datasets))
    check('IO4 embedded cov / mask flags',
          [(e.embedded_cov, e.embedded_mask) for e in spec.datasets]
          == [(True, False), (True, True), (False, False)])
    check('IO4 embedded dict', sorted(emb) == ['D0', 'D1', 'D2'] and all(
        np.array_equal(emb[o['name']][k], o[k]) for o in jf.objectives
        for k in ('x', 'y', 'yerr'))
        and emb['D0']['cov'] is jf.objectives[0]['cov'] and emb['D2'].get('cov') is None
        and np.array_equal(emb['D1']['mask'], X > 0.3) and emb['D0'].get('mask') is None)
    check('IO4 groups named by their master keys', groups_of(spec) == tuple(sorted([
        (True, 'a', (('D0', 'a'), ('D1', 'a'), ('D2', 'a'))),
        (False, 'g1_b', (('D0', 'b'), ('D1', 'b')))])), repr(groups_of(spec)))
    check('IO4 priors / shared exprs', spec.priors == {'a': (3.0, 0.1)}
          and spec.shared_exprs == {'d2_b': 'a - 2.5'})
    check('IO4 windows', [(e.fit_xmin, e.fit_xmax) for e in spec.datasets]
          == [(float(X[0]), float(X[-1]))] * 3 and spec.window_override == {}
          and all(type(v) is float for e in spec.datasets for v in (e.fit_xmin, e.fit_xmax)))
    check('IO4 settings from _fit_args', st == jio.JointSettings(
        fit_range='%r:%r' % (float(X[0]), float(X[-1])), fit_scale='Linear',
        fit_method='leastsq', fit_iterations='1000', cov_mode='model'), repr(st))
    jf2 = spec.compile(data_from(emb), masks=None)
    same_fit(jf2, jf, 'IO4')
    locals1 = local_state(jf)
    fit(jf2, ranges=spec.fit_ranges())
    check('IO4 refitting jf2 leaves jf\'s models unchanged', local_state(jf) == locals1)
    # through the .jpar text (what a library entry stores), from a fresh reconstruction:
    # compile hands the SPEC's model instances to jf2 (as for the GUI's specs), so the
    # jf2 refit above moved `spec`'s models, though not jf's
    spec, st, emb, notes = jfs.spec_from_jointfit(jf)
    txt = jio.jpar_text(spec, st)
    spec3, st3, data3, rep = jio.spec_from_jpar(txt, TMP, classes=CLASSES, embedded=emb)
    check('IO4 jpar route: all datasets, nothing skipped', len(spec3.datasets) == 3
          and rep.skipped == [] and rep.notes == [], repr(rep))
    jf3 = spec3.compile(data3)
    same_fit(jf3, jf, 'IO4 jpar')
    check('IO4 jpar settings', st3 == st, '%r != %r' % (st3, st))
    fit(jf3, ranges=spec3.fit_ranges())
    check('IO4 refit reproduces chisqr', abs(jf3.result.chisqr - jf.result.chisqr)
          <= 1e-8 * jf.result.chisqr, '%r vs %r' % (jf3.result.chisqr, jf.result.chisqr))
    # rescale settings come through too
    jf.rescale_errors, jf.rescale_inflate_only = 'per_dataset', True
    spec4, st4, _, _ = jfs.spec_from_jointfit(jf)
    check('IO4 rescale', st4.rescale_errors == 'per_dataset inflate_only'
          and spec4.rescale_errors == 'per_dataset' and spec4.rescale_inflate_only is True)
    jf.rescale_errors, jf.rescale_inflate_only = None, False
    # passed settings win
    mine = jio.JointSettings(fit_range='0.5:1.5')
    check('IO4 passed settings returned', jfs.spec_from_jointfit(jf, settings=mine)[1] is mine)


def _legacy_npz(path, x, y_corr, sigma):
    np.savez(path, x=np.asarray(x, float), y_corr=np.asarray(y_corr, float),
             sigma_meas=np.asarray(sigma, float), k_index=np.zeros(len(x), int),
             SF_LIST=np.array([1.0]), Sigma_logc=np.array([[1e-4]]))
    return path


def test_io4b_file_backed():
    import joint_fit_spec as jfs
    from Joint_Fit_Routines import JointFit
    folder = tempfile.mkdtemp(prefix='io4b_', dir=TMP)
    jf, paths = files_jf(2, cov=private_cov, folder=folder)
    fit(jf)
    spec, st, emb, notes = jfs.spec_from_jointfit(jf)
    check('IO4b names kept, nothing embedded', [e.name for e in spec.datasets]
          == [o['name'] for o in jf.objectives] and emb == {} and notes == []
          and not any(e.embedded or e.embedded_cov or e.embedded_mask for e in spec.datasets),
          repr((emb, notes)))
    check('IO4b cov_path from the sidecar', [e.cov_path for e in spec.datasets]
          == [os.path.join(folder, 'D%d.cov.json' % i) for i in range(2)]
          and all(e.raw_path is None for e in spec.datasets))
    same_fit(spec.compile(data_from(emb, spec)), jf, 'IO4b')

    # sources: objectives named S0/S1 whose data is in files; S0 masked by a column limit
    p0, p1 = os.path.join(folder, 'S0.txt'), os.path.join(folder, 'S1.txt')
    rng = np.random.default_rng(5)
    jf = JointFit()
    for i, p in enumerate((p0, p1)):
        y = A_TRUE * X + B_TRUE + E * rng.standard_normal(len(X))
        with open(p, 'w') as fh:
            for row in zip(X, y, E * np.ones_like(X), X * 10):
                fh.write('\t'.join(repr(float(v)) for v in row) + '\n')
        curves, frame, _ = jdio.read_data_file(p)
        d = next(iter(curves.values()))
        jf.add_dataset('S%d' % i, funcClass=Line, x=d['x'], y=d['y'], yerr=d['yerr'],
                       mask=(frame['Col_3'].values >= 5.0) if i == 0 else None)
    jf.build_master_params(groups=[jf.share_all('a')])
    fit(jf)
    spec, st, emb, notes = jfs.spec_from_jointfit(
        jf, sources={'S0': (p0, 'Col_3:5.0:'), 'S1': p1})
    n0, n1 = '0<>' + os.path.normpath(p0), '1<>' + os.path.normpath(p1)
    check('IO4b sources: entries renamed to <n><>path', [e.name for e in spec.datasets]
          == [n0, n1] and emb == {} and notes == [], repr(([e.name for e in spec.datasets],
                                                           emb, notes)))
    e0 = spec.datasets[0]
    check('IO4b sources: limit text kept as limits, mask rebuilt',
          e0.limits == {'Col_3': (5.0, None)} and not e0.embedded_mask
          and np.array_equal(e0.mask, jf.objectives[0]['mask']))
    check('IO4b sources: groups use the new names',
          groups_of(spec) == ((True, 'a', ((os.path.normpath(p0), 'a'),
                                           (os.path.normpath(p1), 'a'))),))
    same_fit(spec.compile(data_from(emb, spec)), jf, 'IO4b sources')
    txt = jio.jpar_text(spec, st, base_dir=folder)
    check('IO4b sources: jpar names the files', '#Dataset: S0.txt' in txt
          and '#Dataset: S1.txt' in txt and 'Col_3:5.0:' in txt)
    spec2, _, data2, rep = jio.spec_from_jpar(txt, folder, classes=CLASSES)
    same_fit(spec2.compile(data2), jf, 'IO4b sources jpar')
    # a stale limit text and a file that no longer holds the data -> embedded + notes
    spec, st, emb, notes = jfs.spec_from_jointfit(
        jf, sources={'S0': (p0, 'Col_3:9.0:'), 'S1': p0})
    check('IO4b stale limit -> embedded mask + note', spec.datasets[0].embedded_mask
          and spec.datasets[0].limits is None
          and np.array_equal(emb[spec.datasets[0].name.split('<>', 1)[1]]['mask'],
                             jf.objectives[0]['mask'])
          and any('S0' in n and 'Col_3:9.0:' in n for n in notes), repr(notes))
    check('IO4b data not in the named file -> embedded + note',
          spec.datasets[1].name == 'S1' and spec.datasets[1].embedded
          and any('S1' in n and 'S0.txt' in n for n in notes), repr(notes))
    same_fit(spec.compile(data_from(emb, spec)), jf, 'IO4b stale')

    # a legacy covariance (replaces_y): reopened from its file pair, not from y_corr
    pd = os.path.join(folder, 'L0.txt')
    rng = np.random.default_rng(9)
    y = A_TRUE * X + B_TRUE + E * rng.standard_normal(len(X))
    write_data(pd, X, y, E * np.ones_like(X))
    pc = _legacy_npz(os.path.join(folder, 'L0_corrected_cov.npz'), X, 1.01 * y,
                     0.9 * E * np.ones_like(X))
    curves, _, _ = jdio.read_data_file(pd)
    d = next(iter(curves.values()))
    jf = JointFit()
    jf.add_dataset('0<>' + pd, funcClass=Line, x=d['x'], y=d['y'], yerr=d['yerr'],
                   cov=cc.load_covariance(pc))
    jf.add_dataset('1<>' + paths[1], funcClass=Line, x=d['x'], y=d['y'], yerr=d['yerr'])
    jf.build_master_params(groups=[jf.share_all('a')])
    check('IO4b legacy setup', jf.objectives[0]['legacy_y']
          and not np.array_equal(jf.objectives[0]['y'], d['y']))
    spec, st, emb, notes = jfs.spec_from_jointfit(jf)
    e0 = spec.datasets[0]
    check('IO4b legacy: the file pair, nothing embedded', e0.name == '0<>' + pd
          and not e0.embedded and not e0.embedded_cov and e0.cov_path == pc
          and '0<>' + pd not in emb and pd not in emb, repr((emb.keys(), notes)))
    same_fit(spec.compile(data_from(emb, spec)), jf, 'IO4b legacy')
    os.remove(pc)                           # the sidecar is gone: embed y_corr and the cov
    spec, st, emb, notes = jfs.spec_from_jointfit(jf)
    e0 = spec.datasets[0]
    check('IO4b legacy, sidecar gone: embedded + note', e0.embedded and e0.embedded_cov
          and e0.cov_path is None and any('L0_corrected_cov.npz' in n for n in notes),
          repr(notes))
    same_fit(spec.compile(data_from(emb, spec)), jf, 'IO4b legacy embedded')


def test_io4c_unsorted_x():                     # Review Focus 1
    import joint_fit_spec as jfs
    from Joint_Fit_Routines import JointFit
    rng = np.random.default_rng(11)
    xr = X[::-1].copy()                          # reversed x
    xd = X.copy(); xd[10] = xd[9]                # duplicate x at the window edge
    jf = JointFit()
    for nm, x in (('R0', xr), ('S1', X), ('U2', xd)):
        y = A_TRUE * x + B_TRUE + E * rng.standard_normal(len(x))
        jf.add_dataset(nm, funcClass=Line, x=x, y=y, yerr=E * np.ones_like(x))
    jf.build_master_params(groups=[jf.share_all('a')])
    for k in jf.master_params:
        jf.master_params[k].vary = True
    jf._window_override = {'R0': (5, 30), 'U2': (10, 35)}   # index windows (as LOO)
    jf.perform_fit(0.3, 1.8, fit_scale='Linear', fit_method='leastsq')
    jf._window_override = None
    want = [(o['imin'], o['imax']) for o in jf.objectives]
    check('IO4c setup', want[0] == (5, 30) and want[2] == (10, 35), repr(want))
    spec, st, emb, notes = jfs.spec_from_jointfit(jf)
    check('IO4c override recorded for the unsorted / duplicate x only',
          spec.window_override == {'R0': (5, 30), 'U2': (10, 35)}, repr(spec.window_override))
    check('IO4c a note says so', len(notes) == 2 and all(
        ('R0' in n or 'U2' in n) and 'index' in n for n in notes), repr(notes))
    jf2 = spec.compile(data_from(emb))
    check('IO4c compile sets _window_override', jf2._window_override
          == {'R0': (5, 30), 'U2': (10, 35)})
    jf2._set_ranges(0.3, 1.8, ranges=spec.fit_ranges())
    check('IO4c compile reproduces imin/imax',
          [(o['imin'], o['imax']) for o in jf2.objectives] == want,
          repr([(o['imin'], o['imax']) for o in jf2.objectives]))
    check('IO4c compile warns that the window is fixed by index', all(
        any(nm in w and 'index' in w for w in jf2.warnings) for nm in ('R0', 'U2'))
        and not any('S1' in w for w in jf2.warnings), repr(jf2.warnings))
    # a .jpar alone keeps the index windows (#WindowIndex=)
    txt = jio.jpar_text(spec, st)
    check('IO4c #WindowIndex lines', txt.count('#WindowIndex=') == 2
          and '#WindowIndex=5:30\n' in txt and '#WindowIndex=10:35\n' in txt)
    spec3, _, data3, rep = jio.spec_from_jpar(txt, TMP, classes=CLASSES, embedded=emb)
    check('IO4c jpar: window_override restored',
          spec3.window_override == {'R0': (5, 30), 'U2': (10, 35)}, repr(spec3.window_override))
    jf3 = spec3.compile(data3)
    jf3._set_ranges(0.3, 1.8, ranges=spec3.fit_ranges())
    check('IO4c jpar: imin/imax reproduced',
          [(o['imin'], o['imax']) for o in jf3.objectives] == want)


def test_io4e_same_file_twice():                # fix round 1, item 2
    import joint_fit_spec as jfs
    from Joint_Fit_Routines import JointFit
    folder = tempfile.mkdtemp(prefix='io4e_', dir=TMP)
    p = os.path.join(folder, 'F.txt')
    rng = np.random.default_rng(13)
    write_data(p, X, A_TRUE * X + B_TRUE + E * rng.standard_normal(len(X)), E * np.ones_like(X))
    curves, _, _ = jdio.read_data_file(p)
    d = next(iter(curves.values()))
    jf = JointFit()
    for i, m in enumerate((X > 0.3, X < 1.7)):
        jf.add_dataset('%d<>%s' % (i, p), funcClass=Line, x=d['x'], y=d['y'], yerr=d['yerr'],
                       mask=m)
    jf.build_master_params(groups=[jf.share_all('a')])
    for k in jf.master_params:
        jf.master_params[k].vary = True
    fit(jf)
    spec, st, emb, notes = jfs.spec_from_jointfit(jf)
    e0, e1 = spec.datasets
    check('IO4e first keeps the file, second embedded under a unique name',
          e0.name == '0<>' + p and not e0.embedded and e1.embedded
          and e1.name not in (e0.name, p) and '<>' not in e1.name, repr(e1.name))
    check('IO4e a note names both', any('1<>' in n and 'F.txt' in n for n in notes), repr(notes))
    check('IO4e embedded entries do not overwrite each other',
          sorted(emb) == sorted([p, e1.name])
          and np.array_equal(emb[p]['mask'], X > 0.3)
          and np.array_equal(emb[e1.name]['mask'], X < 1.7)
          and np.array_equal(emb[e1.name]['y'], d['y']))
    same_fit(spec.compile(data_from(emb, spec)), jf, 'IO4e')
    txt = jio.jpar_text(spec, st, base_dir=folder)
    emb2 = {jio._portable(k, folder) if os.path.isabs(k) else k: v for k, v in emb.items()}
    spec2, _, data2, rep = jio.spec_from_jpar(txt, folder, classes=CLASSES, embedded=emb2)
    check('IO4e jpar: both datasets, one group of two', len(spec2.datasets) == 2
          and rep.skipped == [] and len(spec2.groups) == 1
          and len(spec2.groups[0].endpoints) == 2, repr((rep, spec2.groups)))
    same_fit(spec2.compile(data2), jf, 'IO4e jpar')
    # the rename fallback is re-checked against every objective name (item 4)
    jf = JointFit()
    jf.add_dataset('A', funcClass=Line, x=d['x'], y=d['y'], yerr=d['yerr'])
    for i in (0, 3):                 # p's GUI keys, incl. the first fallback (3<>p)
        jf.add_dataset('%d<>%s' % (i, p), funcClass=Line, x=d['x'], y=d['y'] + 1 + i,
                       yerr=d['yerr'])
    jf.build_master_params(groups=[jf.share_all('a')])
    spec, st, emb, notes = jfs.spec_from_jointfit(jf, sources={'A': p})
    names = [e.name for e in spec.datasets]
    check('IO4e rename fallback avoids every taken name',
          len(set(names)) == 3 and names[0] == '4<>' + p and not spec.datasets[0].embedded
          and spec.datasets[1].embedded and spec.datasets[2].embedded, repr(names))
    same_fit(spec.compile(data_from(emb, spec)), jf, 'IO4e fallback')


def test_io4d_remove_prunes_priors():           # carried ruling (Task 2 concern 4)
    jf, paths = files_jf(3, share='a')
    spec = spec_for(jf, paths)
    n0, n1, n2 = spec.dataset_names
    spec.set_shared_endpoints([(n0, 'b'), (n1, 'b')], master_name='gb')
    spec.priors = {'a': (3.0, 0.1), 'd1_b': (0.5, 0.1), 'd2_b': (0.6, 0.1),
                   'gb': (0.5, 0.2), '__d2_Model_d_000': (1.0, 1.0)}
    spec.shared_exprs = {'d2_b': 'd1_b + 1', 'd0_b': 'a - 2.5', 'd3_b': 'd2_b*2'}
    spec.remove_dataset(n1)
    check('IO4d priors: removed dataset and its group dropped, later ones renumbered',
          spec.priors == {'a': (3.0, 0.1), 'd1_b': (0.6, 0.1),
                          '__d1_Model_d_000': (1.0, 1.0)}, repr(spec.priors))
    check('IO4d exprs: those naming the removed dataset dropped, the rest renumbered',
          spec.shared_exprs == {'d0_b': 'a - 2.5', 'd2_b': 'd1_b*2'}, repr(spec.shared_exprs))
    check('IO4d a note names what was dropped', any(
        os.path.basename(n1) in n and 'd1_b' in n and 'gb' in n for n in spec.notes),
        repr(spec.notes))
    spec.shared_exprs = {'d0_b': 'a - 2.5'}
    jf2 = spec.compile({o['name']: {'c': {'x': o['x'], 'y': o['y'], 'yerr': o['yerr']}}
                        for o in jf.objectives})
    check('IO4d compile: the renumbered prior targets the same dataset',
          jf2._priors == {'a': (3.0, 0.1), 'd1_b': (0.6, 0.1)}
          and jf2.objectives[1]['name'] == n2)
    check('IO4d compile copies the notes into warnings',
          all(n in jf2.warnings for n in spec.notes) and spec.notes)
    spec.notes = []
    gone = spec.prune_missing([n0])
    check('IO4d prune_missing prunes too', gone == [n2] and spec.priors == {'a': (3.0, 0.1)}
          and spec.shared_exprs == {'d0_b': 'a - 2.5'} and spec.notes, repr(spec.priors))


# ---------------------------------------------------------------------- K --
def _key_diff(sa, sb):
    return jfst._first_difference(jfst.comparability_key(sa), jfst.comparability_key(sb))


def test_k1_names_ignored():                    # T-K1 (WS3 spec 4.1)
    a = make_jf(4)
    fit(a)
    sa = a.last_snapshot
    b = make_jf(4)
    for i, o in enumerate(b.objectives):
        o['name'] = '9<>elsewhere/D%d' % i
    fit(b)
    sb = b.last_snapshot
    check('K1 names differ', [d.name for d in sa.datasets] != [d.name for d in sb.datasets])
    check('K1 comparable across names', _key_diff(sa, sb) is None, repr(_key_diff(sa, sb)))
    try:
        jfst.check_comparable(sa, sb)
        ok = True
    except jfst.NotComparable:
        ok = False
    check('K1 check_comparable accepts', ok)


def test_k1b_refusals_kept():
    import dataclasses as dc
    a = make_jf(3)
    fit(a)
    sa = a.last_snapshot
    d = list(sa.datasets)

    def rep(**kw):
        return dc.replace(sa, **kw)

    m = _key_diff(sa, rep(datasets=(d[1], d[0], d[2])))
    check('K1b reorder -> dataset order, short names',
          m is not None and m.startswith('dataset order D0,D1,D2 vs D1,D0,D2'), repr(m))
    y2 = d[1].y.copy()
    y2[2] += 1e-3
    m = _key_diff(sa, rep(datasets=(d[0], dc.replace(d[1], y=y2), d[2])))
    check('K1b changed y -> data differs at position 2',
          m == 'dataset 2 (D1) data (x, y, yerr) differs', repr(m))
    m = _key_diff(sa, rep(datasets=(d[0], d[1], dc.replace(d[2], window=(0.2, 1.0)))))
    check('K1b changed window', m is not None and m.startswith('dataset 3 (D2) window'), repr(m))
    m = _key_diff(sa, rep(datasets=(d[0], d[1])))
    check('K1b count first', m == 'dataset count 3 vs 2', repr(m))
    m = _key_diff(sa, rep(datasets=(d[0], dc.replace(d[1], index_hash='zz'), d[2])))
    check('K1b mask', m == 'dataset 2 (D1) active index (mask) differs', repr(m))
    # a path-named dataset is shown by its file name in a refusal
    b = make_jf(2)
    b.objectives[0]['name'] = '0<>C:/some/dir/f0.txt'
    b.objectives[1]['name'] = '1<>C:/some/dir/f1.txt'
    fit(b)
    sb = b.last_snapshot
    y3 = sb.datasets[0].y.copy()
    y3[0] += 1e-3
    m = _key_diff(sb, dc.replace(sb, datasets=(dc.replace(sb.datasets[0], y=y3), sb.datasets[1])))
    check('K1b short name in message', m == 'dataset 1 (0<>f0.txt) data (x, y, yerr) differs',
          repr(m))
    check('K1b report text ascii', all(ord(c) < 128 for c in m))


# ---------------------------------------------------------------------- S --
def _s_linear_nocov():
    jf = make_jf(3)
    fit(jf)
    return jf


def _s_linear_cov_data():
    jf = make_jf(3, cov=private_cov)
    jf.covariance_mode = 'data'
    fit(jf)
    return jf


def _s_log_cov_model_dense():
    def cov(y, k):
        c = private_cov(y, k)
        if k == 1:
            c.terms.append(cc.CovTerm('d', 'dense', 1e-4 * np.eye(40)))
        return c
    jf = make_jf(3, cov=cov)
    jf.covariance_mode = 'model'
    fit(jf, scale='Log')
    return jf


def _s_rescaled():
    jf = make_jf(3, cov=shared_cov, scale_err=[1.0, 2.0, 3.0])
    jf.covariance_mode = 'model'
    jf.rescale_errors = 'per_dataset'
    fit(jf)
    return jf


def _s_emcee_label():
    """Serial emcee (emcee_cores=1): no Pool is reached."""
    jf = make_jf(2, cov=shared_cov)
    jf.covariance_mode = 'model'
    fit(jf)
    jf.perform_fit(X[0], X[-1], fit_scale='Linear', fit_method='emcee', emcee_walkers=8,
                   emcee_steps=20)
    return jf


def _s_aborted_label():
    """Stopped by the user after 3 iterations, as validate_joint_diag W2/W4 do."""
    jf = make_jf(2, cov=shared_cov)
    jf.covariance_mode = 'model'
    orig = jf.callback

    def cb(params, it, resid, fs):
        if it >= 3:
            jf.fit_abort = True
        return orig(params, it, resid, fs)
    jf.callback = cb
    fit(jf)
    return jf


S_CASES = {'linear_nocov': _s_linear_nocov, 'linear_cov_data': _s_linear_cov_data,
           'log_cov_model_dense': _s_log_cov_model_dense, 'rescaled': _s_rescaled,
           'emcee_label': _s_emcee_label, 'aborted_label': _s_aborted_label}
_S_SNAPS = {}


def _s_snaps():
    """Each case built and fitted once: name -> (original, reloaded, json, arrays,
    json text, npz path)."""
    import json
    import joint_fit_library as jlib
    if not _S_SNAPS:
        for nm, build in S_CASES.items():
            snap = build().last_snapshot
            j, arr = jlib.snapshot_to_files(snap)
            p = os.path.join(TMP, 'S_' + nm + '.npz')
            jlib.write_npz(p, arr)
            text = json.dumps(j)
            back = jlib.snapshot_from_files(json.loads(text), jlib.read_npz(p))
            _S_SNAPS[nm] = (snap, back, j, arr, text, p)
    return _S_SNAPS


def test_s0_cases_meaningful():
    snaps = _s_snaps()
    s = {nm: v[0] for nm, v in snaps.items()}
    check('S0 every case has a snapshot', all(v is not None for v in s.values()))
    check('S0 linear_nocov: no cov', not s['linear_nocov'].cov_in_use
          and all(d.cov is None and d.intensity is None for d in s['linear_nocov'].datasets))
    check('S0 linear_cov_data: data-mode cov', s['linear_cov_data'].cov_in_use
          and s['linear_cov_data'].cov_mode == 'data')
    d = s['log_cov_model_dense']
    kinds = [t.kind for t in d.datasets[1].cov.terms]
    check('S0 log_cov_model_dense: Log, model mode, dense term on D1',
          d.fit_scale == 'Log' and d.cov_mode == 'model' and 'dense' in kinds, repr(kinds))
    check('S0 rescaled: rescale dict with tuples', isinstance(s['rescaled'].rescale, dict)
          and isinstance(s['rescaled'].rescale['s'], tuple))
    check('S0 emcee_label: MCMC label', s['emcee_label'].label is not None
          and s['emcee_label'].label.startswith(jfst.LABEL_MCMC), repr(s['emcee_label'].label))
    check('S0 aborted_label: aborted label', s['aborted_label'].label == jfst.LABEL_ABORTED,
          repr(s['aborted_label'].label))


def test_s1_roundtrip():                        # T-S1
    import dataclasses as dc
    import joint_fit_library as jlib
    for nm, (snap, back, j, arr, text, p) in _s_snaps().items():
        ok, where = jlib.snapshots_equal(snap, back)
        check('S1 ' + nm, ok, where)
        check('S1 no numpy reprs ' + nm, 'np.' not in text)
        check('S1 format 1 ' + nm, j.get('format') == 1, repr(j.get('format')))
        check('S1 arrays are numeric/bool ' + nm,
              all(isinstance(a, np.ndarray) and a.dtype.kind in 'biuf' for a in arr.values()))
        with np.load(p, allow_pickle=False) as z:
            names = sorted(z.files)
        check('S1 npz loads without pickle ' + nm, names == sorted(arr))
        check('S1 no .tmp left ' + nm, not os.path.exists(p + '.tmp'))
        # None stays in JSON, never as an empty array
        nones = [f.name for f in dc.fields(snap) if getattr(snap, f.name) is None]
        check('S1 None fields not in arrays ' + nm, not any(k in arr for k in nones),
              repr(nones))
        for f in dc.fields(snap):
            v, w = getattr(snap, f.name), getattr(back, f.name)
            if isinstance(v, tuple):
                check('S1 tuple kept %s.%s' % (nm, f.name), isinstance(w, tuple))
    # the array naming later tasks rely on
    _, _, j, arr, _, _ = _s_snaps()['log_cov_model_dense']
    want = {'z', 'z_fit', 'logdiag', 'prior', 'covar', 'ds0/x', 'ds0/active_index', 'ds0/used',
            'ds1/cov/x', 'ds1/cov/sigma_meas', 'ds1/cov/y', 'ds1/cov/t0/cov',
            'ds1/cov/t0/weights', 'ds1/cov/t1/cov', 'ds0/fit_intensity', 'ds0/intensity'}
    check('S1 array names', want <= set(arr), repr(sorted(want - set(arr))))
    check('S1 dense term has no weights array', 'ds1/cov/t1/weights' not in arr)
    check('S1 dtypes kept: used bool, active_index int',
          arr['ds0/used'].dtype == bool and arr['ds0/active_index'].dtype.kind in 'iu')
    # snapshots_equal names the first differing field
    snap = _s_snaps()['linear_cov_data'][0]
    d1 = snap.datasets[1]
    r2 = d1.r.copy()
    r2[0] = np.nextafter(r2[0], np.inf)
    alt = dc.replace(snap, datasets=(snap.datasets[0], dc.replace(d1, r=r2), snap.datasets[2]))
    ok, where = jlib.snapshots_equal(snap, alt)
    check('S1 one-ulp change found', not ok and 'datasets' in where and '.r' in where, where)
    ok, where = jlib.snapshots_equal(snap, dc.replace(snap, warnings=list(snap.warnings)))
    check('S1 tuple vs list differs', not ok and 'warnings' in where, where)
    ok, where = jlib.snapshots_equal(snap, dc.replace(snap, label='x'))
    check('S1 label differs', not ok and 'label' in where, where)
    ok, where = jlib.snapshots_equal(snap, snap)
    check('S1 equal to itself', ok, where)
    # 0-length array fields survive with their shape
    nocov = _s_snaps()['linear_nocov']
    check('S1 empty prior kept as 0-length', nocov[1].prior.shape == (0,)
          and nocov[1].prior.shape == nocov[0].prior.shape)


def test_s2_renderers_identical():              # T-S2
    import joint_fit_library as jlib
    snaps = _s_snaps()

    def diag(sn):
        # the snapshot-only sections: no live jf, no model evaluation
        return jfst.format_diagnostics(jfst.diagnostics(None, sn, fisher=False,
                                                        optimum=False, mode='cheap'))
    for nm, (s, s2, _, _, _, _) in snaps.items():
        t1 = jfst.format_comparison(jfst.compare_fits(s, s))
        t2 = jfst.format_comparison(jfst.compare_fits(s2, s2))
        t3 = jfst.format_comparison(jfst.compare_fits(s, s2))
        check('S2 format_comparison ' + nm, t1 == t2 == t3, ascii(t2))
        ok, where = jlib.snapshots_equal(jfst.per_dataset_objective(s),
                                         jfst.per_dataset_objective(s2))
        check('S2 per_dataset_objective ' + nm, ok, where)
        ok, where = jlib.snapshots_equal(jfst.information_criteria(s),
                                         jfst.information_criteria(s2))
        check('S2 information_criteria ' + nm, ok, where)
        d1, d2 = diag(s), diag(s2)
        check('S2 format_diagnostics ' + nm, d1 == d2 and 'unavailable' not in d1, ascii(d1))
    # a cross-case comparison: the same text (or the same refusal) on reloaded snapshots
    a, b = snaps['emcee_label'], snaps['aborted_label']     # same data: comparable

    def cmp(x, y):
        try:
            return jfst.format_comparison(jfst.compare_fits(x, y))
        except jfst.NotComparable as e:
            return 'NotComparable: %s' % e
    t1, t2 = cmp(a[0], b[0]), cmp(a[1], b[1])
    check('S2 cross-case comparison identical (not a refusal)',
          t1 == t2 and not t1.startswith('NotComparable'), ascii(t2))


# -------------------------------------------------------------------- L-a --
def _lfolder(name):
    """A fresh folder under TMP for one test (its data files and its library)."""
    p = os.path.join(TMP, name)
    os.makedirs(p, exist_ok=True)
    return p


def _entry_files(libdir, i):
    return [os.path.join(libdir, i + ext) for ext in ('.snapshot.npz', '.jpar', '.result.json')]


def _no_tmp(folder):
    return not [f for f in os.listdir(folder) if f.endswith('.tmp')]


def test_l2_store_reopen_library():            # T-L2
    import json
    import datetime as _dt
    import joint_fit_library as jlib
    base = _lfolder('L2')
    data = _lfolder(os.path.join('L2', 'data'))
    libdir = os.path.join(base, 'a.jfits')
    lib = jlib.FitLibrary(libdir)
    check('L2 library folder created', os.path.isdir(libdir))
    jf, paths = files_jf(4, folder=data)
    check('L2 no diagnostics before a fit', jf.last_diagnostics is None)
    try:
        lib.add(jf, 'unfitted')
        check('L2 refuses a fit with no snapshot', False)
    except ValueError as e:
        check('L2 refuses a fit with no snapshot', str(e).startswith('no snapshot'), str(e))
    rep, _ = fit(jf)
    check('L2 _report keeps last_diagnostics', isinstance(jf.last_diagnostics, dict)
          and jfst.format_diagnostics(jf.last_diagnostics) in rep)
    snap = jf.last_snapshot
    i = lib.add(jf, 'first', notes='n')
    files = _entry_files(libdir, i)
    check('L2 three entry files + index', all(os.path.isfile(f) for f in files)
          and os.path.isfile(os.path.join(libdir, 'index.json')))
    check('L2 no .tmp left', _no_tmp(libdir))
    with open(files[2]) as fh:
        rtext = fh.read()
    doc = json.loads(rtext)
    check('L2 result.json format 1', doc.get('format') == 1
          and doc['record'].get('format') == 1, repr(sorted(doc)))
    check('L2 no numpy reprs in result.json', 'np.' not in rtext)
    with open(os.path.join(libdir, 'index.json')) as fh:
        idx = json.load(fh)
    check('L2 index.json format 1', idx.get('format') == 1)
    with np.load(files[0], allow_pickle=False) as z:
        check('L2 npz holds the snapshot arrays', 'z_fit' in z.files and 'ds0/r' in z.files)
    r = lib.get(i)
    check('L2 record basics', (r.id, r.name, r.kind, r.notes, r.parent, r.format)
          == (i, 'first', 'saved', 'n', None, 1), repr((r.id, r.name, r.kind)))
    check('L2 created is ISO with offset',
          _dt.datetime.fromisoformat(r.created).utcoffset() is not None, r.created)
    check('L2 four dataset refs', len(r.datasets) == 4
          and all(isinstance(d, jlib.DatasetRef) for d in r.datasets))
    d0 = r.datasets[0]
    check('L2 path relative to the library', d0.path == '../data/D0.txt', repr(d0.path))
    check('L2 path resolves to the data file',
          os.path.normcase(os.path.normpath(os.path.join(libdir, d0.path)))
          == os.path.normcase(paths[0]))
    c0, _, _ = jdio.read_data_file(paths[0])
    cc0 = next(iter(c0.values()))
    check('L2 file_hash over the file', d0.file_hash == jdio.file_hash(cc0['x'], cc0['y'],
                                                                       cc0['yerr']))
    check('L2 ref fields', (d0.embedded, d0.model_class, d0.model_files, d0.columns)
          == (False, 'Line', {}, None), repr(d0))
    check('L2 display = short name', d0.display == '0<>D0.txt', repr(d0.display))
    rp = jf.result.params
    check('L2 params are the fitted values',
          all(r.params[k]['value'] == rp[k].value and r.params[k]['stderr'] == rp[k].stderr
              and r.params[k]['vary'] == rp[k].vary for k in rp), repr(r.params))
    check('L2 param_state', r.param_state['a'] == 'shared(4)'
          and r.param_state['d0_b'] == 'free', repr(r.param_state))
    check('L2 local_map', r.local_map[2] == {'a': 'a', 'b': 'd2_b'}, repr(r.local_map))
    for nm, want in (('terms', jfst.per_dataset_objective(snap)),
                     ('ic', jfst.information_criteria(snap)),
                     ('key', jfst.comparability_key(snap)),
                     ('diagnostics', jf.last_diagnostics), ('covar', snap.covar)):
        ok, where = jlib.snapshots_equal(getattr(r, nm), want)
        check('L2 record.%s' % nm, ok, where)
    check('L2 var_names', tuple(r.var_names) == snap.var_names)
    check('L2 result', r.result['chisqr'] == snap.chisqr and r.result['nfev'] == jf.result.nfev
          and r.result['method'] == 'leastsq' and r.result['scale'] == 'Linear'
          and r.result['success'] is True and r.result['ndata'] == snap.ndata, repr(r.result))
    check('L2 settings as run', r.settings.fit_method == 'leastsq'
          and r.settings.fit_scale == 'Linear', repr(r.settings))
    check('L2 portable, reopenable', r.portable is True and r.reopenable == (True, ''),
          repr((r.portable, r.reopenable)))
    check('L2 to_json/from_json', jlib.FitRecord.from_json(
        json.loads(json.dumps(r.to_json()))).to_json() == r.to_json())
    # the entry's .jpar is an ordinary .jpar: it reloads the four files from disk
    with open(files[1]) as fh:
        text = fh.read()
    check('L2 jpar has no absolute path', all(p not in text for p in paths)
          and '#Dataset: ../data/D0.txt' in text)
    _, _, _, lrep = jio.spec_from_jpar(text, libdir, classes=CLASSES)
    check('L2 jpar reloads from disk', len(lrep.loaded_from_disk) == 4
          and not lrep.skipped and not lrep.not_found, repr(lrep))
    s = lib.list()
    check('L2 summary', len(s) == 1 and s[0].id == i and s[0].kind == 'saved'
          and s[0].n_shared == 1 and s[0].n_free == 5 and s[0].chisqr == snap.chisqr
          and s[0].displays == ['0<>D0.txt', '1<>D1.txt', '2<>D2.txt', '3<>D3.txt']
          and s[0].refs[0] == ('../data/D0.txt', d0.file_hash) and s[0].portable
          and s[0].reopenable and s[0].stale == [], repr(s))
    # reopen from disk
    lib2 = jlib.FitLibrary(libdir)
    check('L2 record identical', lib2.get(i).to_json() == lib.get(i).to_json())
    ok, where = jlib.snapshots_equal(lib2.snapshot(i), jf.last_snapshot)
    check('L2 snapshot identical', ok, where)
    check('L2 summaries identical', lib2.list() == lib.list())
    os.remove(os.path.join(libdir, 'index.json'))
    lib3 = jlib.FitLibrary(libdir)
    check('L2 index rebuilt', lib3.list() == lib.list() and not lib3.problems)
    check('L2 index.json written again', os.path.isfile(os.path.join(libdir, 'index.json')))
    # an in-memory library holds the files until save_as
    mem = jlib.FitLibrary(None)
    j = mem.add(jf, 'mem')
    check('L2 in memory: absolute paths until saved',
          os.path.isabs(mem.get(j).datasets[0].path))
    dest = os.path.join(base, 'mem.jfits')
    mem.save_as(dest)
    check('L2 save_as writes the entry', all(os.path.isfile(f) for f in _entry_files(dest, j)))
    check('L2 save_as makes paths relative', mem.get(j).datasets[0].path == '../data/D0.txt',
          repr(mem.get(j).datasets[0].path))
    back = jlib.FitLibrary(dest)
    check('L2 saved library reopens identical', back.get(j).to_json() == mem.get(j).to_json()
          and back.list() == mem.list())
    ok, where = jlib.snapshots_equal(back.snapshot(j), jf.last_snapshot)
    check('L2 saved snapshot identical', ok, where)
    with open(_entry_files(dest, j)[1]) as fh:
        mtext = fh.read()
    _, _, _, mrep = jio.spec_from_jpar(mtext, dest, classes=CLASSES)
    check('L2 saved .jpar rebased', '#Dataset: ../data/D0.txt' in mtext
          and len(mrep.loaded_from_disk) == 4 and not mrep.skipped, repr(mrep))
    # a failed snapshot leaves no stale diagnostics behind
    orig = jfst.snapshot

    def boom(jf_):
        raise RuntimeError('boom')
    jfst.snapshot = boom
    try:
        fit(jf)
    finally:
        jfst.snapshot = orig
    check('L2 last_diagnostics reset with last_snapshot',
          jf.last_snapshot is None and jf.last_diagnostics is None)


def test_l2b_half_written():
    import joint_fit_library as jlib
    libdir = os.path.join(_lfolder('L2b'), 'b.jfits')
    lib = jlib.FitLibrary(libdir)
    jf = make_jf(2); fit(jf)
    i1 = lib.add(jf, 'one'); i2 = lib.add(jf, 'two')
    os.remove(os.path.join(libdir, i1 + '.result.json'))
    lib2 = jlib.FitLibrary(libdir)
    check('L2b half-written entry not listed', [s.id for s in lib2.list()] == [i2],
          repr([s.id for s in lib2.list()]))
    check('L2b problems name it', any(i1 in p for p in lib2.problems), repr(lib2.problems))
    check('L2b the other entry still reads', lib2.get(i2).name == 'two')
    try:
        lib2.get(i1)
        check('L2b get of the broken entry raises KeyError', False)
    except KeyError:
        check('L2b get of the broken entry raises KeyError', True)


def test_l2c_update_remove_promote_export():
    import json
    import joint_fit_library as jlib
    base = _lfolder('L2c')
    data = _lfolder(os.path.join('L2c', 'data'))
    libdir = os.path.join(base, 'c.jfits')
    lib = jlib.FitLibrary(libdir)
    jf, paths = files_jf(4, folder=data); fit(jf)
    i = lib.add(jf, 'first')
    lib.update(i, name='renamed', notes='nn')
    re = jlib.FitLibrary(libdir)
    check('L2c rename/notes persist', (re.get(i).name, re.get(i).notes) == ('renamed', 'nn')
          and re.list()[0].name == 'renamed')
    a = lib.autosave(jf)
    check('L2c autosave kind and name', lib.get(a).kind == 'autosaved'
          and lib.get(a).name.startswith('autosave '), lib.get(a).name)
    lib.promote(a, name='kept')
    # T13 fix 1: a parent that is not an entry of this library is dropped, with a note
    o1 = lib.add(jf, 'orphan', parent='nosuchentry')
    jf.library_parent = 'otherlibraryid'
    o2 = lib.autosave(jf)
    jf.library_parent = None
    check('L2c foreign parent dropped (add and autosave), noted in problems',
          lib.get(o1).parent is None and lib.get(o2).parent is None
          and sum('is not an entry of this library' in p for p in lib.problems) == 2
          and any('nosuchentry' in p for p in lib.problems), lib.problems)
    k3 = lib.add(jf, 'child', parent=i)
    check('L2c a parent of this library is kept', lib.get(k3).parent == i)
    lib.remove(o1); lib.remove(o2); lib.remove(k3)
    re = jlib.FitLibrary(libdir)
    check('L2c promote flips kind and names it',
          (re.get(a).kind, re.get(a).name) == ('saved', 'kept'))
    # export: a standalone .jpar loadable from another folder
    other = _lfolder(os.path.join('L2c', 'elsewhere', 'deep'))
    p = os.path.join(other, 'x.jpar')
    lib.export(i, p)
    check('L2c export writes .jpar (+ results)', os.path.isfile(p)
          and os.path.isfile(os.path.join(other, 'x.result.json'))
          and os.path.isfile(os.path.join(other, 'x.snapshot.npz')))
    with open(p) as fh:
        text = fh.read()
    check('L2c export paths relative to the export folder',
          '#Dataset: ../../data/D0.txt' in text and all(q not in text for q in paths))
    spec, st, dout, rep = jio.spec_from_jpar(text, other, classes=CLASSES)
    check('L2c export reloads from disk', len(rep.loaded_from_disk) == 4
          and not rep.skipped and not rep.not_found, repr(rep))
    jf2 = spec.compile(dout)
    jf2.perform_fit(X[0], X[-1], fit_scale='Linear', fit_method='leastsq')
    check('L2c exported fit refits to the same chisqr',
          abs(jf2.result.chisqr - jf.result.chisqr) <= 1e-9 * jf.result.chisqr)
    with open(os.path.join(other, 'x.result.json')) as fh:
        erec = jlib.FitRecord.from_json(json.load(fh)['record'])
    check('L2c exported record paths rebased', erec.datasets[0].path == '../../data/D0.txt',
          repr(erec.datasets[0].path))
    p2 = os.path.join(other, 'y.jpar')
    lib.export(i, p2, with_results=False)
    check('L2c export without results', os.path.isfile(p2)
          and not os.path.exists(os.path.join(other, 'y.result.json'))
          and not os.path.exists(os.path.join(other, 'y.snapshot.npz')))
    check('L2c export leaves the entry as it was', lib.get(i).datasets[0].path
          == '../data/D0.txt')
    # remove deletes the three files
    lib.remove(i)
    check('L2c remove deletes the three files',
          not any(os.path.exists(f) for f in _entry_files(libdir, i)))
    check('L2c remove unlists it', [s.id for s in lib.list()] == [a]
          and [s.id for s in jlib.FitLibrary(libdir).list()] == [a])
    check('L2c no .tmp left', _no_tmp(libdir))


def test_l2d_other_drive():                    # Review Focus 2
    import joint_fit_library as jlib
    base = _lfolder('L2d')
    data = _lfolder(os.path.join('L2d', 'data'))
    libdir = os.path.join(base, 'd.jfits')
    lib = jlib.FitLibrary(libdir)
    jf, paths = files_jf(2, folder=data); fit(jf)
    real = os.path.relpath

    def other_drive(*a, **k):
        raise ValueError('path is on mount C:, start on mount D:')
    os.path.relpath = other_drive
    try:
        i = lib.add(jf, 'far')
        err = ''
    except Exception as e:                      # noqa: BLE001
        i, err = None, '%s: %s' % (type(e).__name__, e)
    finally:
        os.path.relpath = real
    check('L2d no exception', i is not None, err)
    if i is None:
        return
    r = lib.get(i)
    check('L2d paths stored absolute', all(os.path.isabs(d.path) for d in r.datasets)
          and os.path.normcase(r.datasets[0].path) == os.path.normcase(paths[0]),
          repr([d.path for d in r.datasets]))
    check('L2d record not portable', r.portable is False)
    check('L2d summary not portable', lib.list()[0].portable is False
          and jlib.FitLibrary(libdir).list()[0].portable is False)
    with open(os.path.join(libdir, i + '.jpar')) as fh:
        text = fh.read()
    _, _, _, rep = jio.spec_from_jpar(text, libdir, classes=CLASSES)
    check('L2d jpar still reloads (absolute paths)', len(rep.loaded_from_disk) == 2
          and not rep.skipped, repr(rep))
    j = lib.add(jf, 'near')
    check('L2d same fit on the same drive is portable', lib.get(j).portable is True)


def test_a1_autosave():                         # T-A1 (Task 9)
    import joint_fit_library as jlib
    lib = jlib.FitLibrary(None, autosave_cap=3)
    jf = make_jf(3); jf.library = lib; txt, _m = fit(jf)
    auto = lib.list(kind='autosaved')
    check('A1 stored', len(auto) == 1, repr(auto))
    check('A1 id recorded', len(auto) == 1 and jf.library_autosave_id == auto[0].id)
    check('A1 record carries diagnostics', len(auto) == 1
          and lib.get(auto[0].id).diagnostics is not None
          and jf.last_diagnostics is not None)
    # bit-identity: a library changes nothing about the fit (it runs after it)
    ja = make_jf(3); fit(ja)
    jb = make_jf(3); fit(jb)
    jc = make_jf(3); jc.library = jlib.FitLibrary(None); fit(jc)

    def sig(j):
        return ({k: p.value for k, p in j.result.params.items()}, j.result.chisqr,
                j.result.nfev)
    check('A1 no library: reproducible', sig(ja) == sig(jb))
    check('A1 library attached: identical to none', sig(jc) == sig(ja))
    check('A1 no library: nothing set', ja.library_autosave_id is None
          and not any('library autosave' in str(w) for w in ja.warnings))

    class Boom:
        def autosave(self, *a, **k):
            raise RuntimeError('x')
    jf2 = make_jf(3); jf2.library = Boom(); txt2, _m = fit(jf2)
    check('A1 failure is a warning',
          any('library autosave failed: x' in str(w) for w in jf2.warnings), repr(jf2.warnings))
    check('A1 failure is in the returned report', 'library autosave failed: x' in txt2)
    check('A1 failure leaves the fit alone', sig(jf2) == sig(ja))
    check('A1 failure: no id', jf2.library_autosave_id is None)
    # attached, but no snapshot
    jf4 = make_jf(3); jf4.library = jlib.FitLibrary(None)
    jf4._take_snapshot = lambda: None
    txt4, _m = fit(jf4)
    check('A1 no snapshot: skipped, reported',
          any('library autosave skipped: no snapshot' in str(w) for w in jf4.warnings)
          and 'library autosave skipped: no snapshot' in txt4
          and len(jf4.library.list()) == 0, repr(jf4.warnings))
    # lineage: live(id) and spec(id)->compile both record the parent
    base = _lfolder('A1')
    lib2 = jlib.FitLibrary(os.path.join(base, 'l.jfits'), autosave_cap=2)
    jfs, paths = files_jf(3, folder=_lfolder(os.path.join('A1', 'data')))
    fit(jfs)
    j0 = lib2.add(jfs, 'root')
    jl, rep = lib2.live(j0, classes=CLASSES)
    check('A1 live reopened', jl is not None, repr(rep))
    jl.library = lib2; fit(jl)
    check('A1 live: autosave parent', lib2.get(jl.library_autosave_id).parent == j0
          and lib2.get(jl.library_autosave_id).kind == 'autosaved')
    sp, st, dat, _r = lib2.spec(j0, classes=CLASSES)
    check('A1 spec carries the parent', sp.library_parent == j0)
    js = sp.compile(dat)
    check('A1 compile copies the parent', js.library_parent == j0)
    js.library = lib2; fit(js)
    check('A1 spec route: autosave parent', lib2.get(js.library_autosave_id).parent == j0)
    nid = lib2.add(js, 'child')
    check('A1 add records the parent', lib2.get(nid).parent == j0)
    # promote survives further autosaves past the cap
    pid = js.library_autosave_id
    lib2.promote(pid, 'keeper')
    for _ in range(4):
        jl.library_parent = None; fit(jl)
    ids = [x.id for x in lib2.list()]
    check('A1 promoted survives the cap', pid in ids
          and lib2.get(pid).kind == 'saved'
          and len(lib2.list(kind='autosaved')) == 2, repr(ids))


def test_a1b_cap():
    import joint_fit_library as jlib
    libdir = os.path.join(_lfolder('A1b'), 'cap.jfits')
    lib = jlib.FitLibrary(libdir, autosave_cap=3)
    jf = make_jf(2); fit(jf)
    auto = [lib.autosave(jf) for _ in range(5)]
    kept = lib.add(jf, 'kept')
    s = lib.list()
    check('A1b 3 newest autosaved remain', [x.id for x in s if x.kind == 'autosaved']
          == auto[2:], repr([(x.id, x.kind) for x in s]))
    check('A1b the saved entry remains', [x.id for x in s if x.kind == 'saved'] == [kept])
    check('A1b list(kind=) filters', [x.id for x in lib.list(kind='autosaved')] == auto[2:]
          and [x.id for x in lib.list(kind='saved')] == [kept])
    check('A1b dropped entries deleted from disk',
          not any(os.path.exists(f) for a in auto[:2] for f in _entry_files(libdir, a)))
    lib.autosave(jf)
    check('A1b a saved entry is never dropped', kept in [x.id for x in lib.list()]
          and len(lib.list(kind='autosaved')) == 3)
    check('A1b reopened library agrees', jlib.FitLibrary(libdir).list() == lib.list())
    mem = jlib.FitLibrary(None, autosave_cap=2)
    ids = [mem.autosave(jf) for _ in range(4)]
    check('A1b in memory too', [x.id for x in mem.list()] == ids[2:])
    check('A1b default cap is 50', jlib.FitLibrary(None).autosave_cap == 50)


def test_l2e_failures_degrade():               # Task 6 fix round 1
    import joint_fit_library as jlib
    import joint_fit_spec as jfspec
    base = _lfolder('L2e')
    # 1. save_as that fails part-way keeps the in-memory library whole
    jf = make_jf(2); fit(jf)
    mem = jlib.FitLibrary(None)
    ids = [mem.add(jf, 'one'), mem.add(jf, 'two')]
    real_npz, calls = jlib.write_npz, []

    def flaky(path, arrays):
        calls.append(path)
        if len(calls) == 2:
            raise OSError(28, 'No space left on device')
        return real_npz(path, arrays)
    jlib.write_npz = flaky
    try:
        mem.save_as(os.path.join(base, 'full.jfits'))
        raised = False
    except OSError:
        raised = True
    finally:
        jlib.write_npz = real_npz
    check('L2e failed save_as raises', raised)
    check('L2e failed save_as keeps the library in memory', mem.path is None
          and [s.id for s in mem.list()] == ids)
    ok = all(jlib.snapshots_equal(mem.snapshot(i), jf.last_snapshot)[0] for i in ids)
    check('L2e every entry still readable after the failure', ok
          and [mem.get(i).name for i in ids] == ['one', 'two'])
    good = os.path.join(base, 'good.jfits')
    mem.save_as(good)
    check('L2e retried save_as succeeds', mem.path == os.path.normpath(good)
          and [s.id for s in jlib.FitLibrary(good).list()] == ids)
    # 2. a read-only folder: the index cannot be rewritten, the library still opens
    os.remove(os.path.join(good, 'index.json'))
    real_replace = os.replace

    def denied(*a, **k):
        raise PermissionError(13, 'Access is denied')
    os.replace = denied
    try:
        ro, err = jlib.FitLibrary(good), ''
    except Exception as e:                      # noqa: BLE001
        ro, err = None, '%s: %s' % (type(e).__name__, e)
    finally:
        os.replace = real_replace
    check('L2e read-only folder opens', ro is not None, err)
    if ro is not None:
        check('L2e entries listed from the entry files', [s.id for s in ro.list()] == ids)
        check('L2e index failure reported in problems',
              any('index.json not written' in p for p in ro.problems), repr(ro.problems))
        check('L2e entries readable', ro.get(ids[0]).name == 'one')
    # 3. the degraded store path records the settings run and where the data is
    data = _lfolder(os.path.join('L2e', 'data'))
    jff, paths = files_jf(2, folder=data); fit(jff)
    lib = jlib.FitLibrary(os.path.join(base, 'deg.jfits'))
    real_sfj = jfspec.spec_from_jointfit

    def broken(*a, **k):
        raise RuntimeError('a future JointFit feature')
    jfspec.spec_from_jointfit = broken
    try:
        i_f, i_m = lib.add(jff, 'files'), lib.add(jf, 'arrays')
    finally:
        jfspec.spec_from_jointfit = real_sfj
    rf, rm = lib.get(i_f), lib.get(i_m)
    check('L2e degraded entry not reopenable, with the reason',
          rf.reopenable[0] is False and 'RuntimeError' in rf.reopenable[1], repr(rf.reopenable))
    want = real_sfj(jff)[1]          # what the normal path records for this fit
    check('L2e degraded settings are the ones run', rf.settings == want, repr(rf.settings))
    check('L2e degraded file-backed refs keep their paths',
          [(d.path, d.embedded) for d in rf.datasets]
          == [('../data/D0.txt', False), ('../data/D1.txt', False)],
          repr([(d.path, d.embedded) for d in rf.datasets]))
    check('L2e degraded array refs are embedded, data kept',
          all(d.embedded and d.path is None for d in rm.datasets)
          and np.array_equal(lib.embedded(i_m)['D0']['y'], jf.objectives[0]['y']))
    # 4. list() hands out copies
    s = lib.list()
    s[0].stale.append('x'); s[0].displays.append('y'); s[0].refs.append(('z', 'h'))
    t = lib.list()[0]
    check('L2e list() returns copies of its lists', t.stale == [] and len(t.displays) == 2
          and len(t.refs) == 2, repr(t))



# ---------------------------------------------------------------------- E --
def test_e1_embedded():                        # T-E1
    import joint_fit_library as jlib
    from joint_fit_spec import spec_from_jointfit
    base = _lfolder('E1')
    libdir = os.path.join(base, 'e.jfits')
    lib = jlib.FitLibrary(libdir)
    jf = make_jf(3, cov=private_cov)
    jf.objectives[1]['mask'] = np.arange(len(X)) % 7 != 3
    fit(jf)
    i = lib.add(jf, 'emb')
    r = lib.get(i)
    check('E1 datasets embedded', all(d.embedded and d.path is None for d in r.datasets),
          repr(r.datasets))
    check('E1 file_hash over the embedded data', all(
        d.file_hash == jdio.file_hash(o['x'], o['y'], o['yerr'])
        for d, o in zip(r.datasets, jf.objectives)))
    with np.load(os.path.join(libdir, i + '.snapshot.npz'), allow_pickle=False) as z:
        names = set(z.files)
    check('E1 embedded arrays under emb/<k>/',
          {'emb/0/x', 'emb/0/y', 'emb/0/yerr', 'emb/1/mask', 'emb/1/cov/x'} <= names
          and 'z_fit' in names, repr(sorted(names)))
    _, _, want, _ = spec_from_jointfit(jf)
    lib2 = jlib.FitLibrary(libdir)
    got = lib2.embedded(i)
    ok, where = jlib.snapshots_equal(got, want)
    check('E1 embedded dict rebuilt exactly', ok, where)
    with open(os.path.join(libdir, i + '.jpar')) as fh:
        text = fh.read()
    spec, _, dout, rep = jio.spec_from_jpar(text, libdir, classes=CLASSES, embedded=got)
    check('E1 reopens with the stored arrays', len(spec.datasets) == 3 and not rep.skipped
          and not rep.notes, repr(rep))
    jf2 = spec.compile(dout)
    check('E1 mask and cov back', np.array_equal(jf2.objectives[1]['mask'],
                                                 jf.objectives[1]['mask'])
          and all(cov_same(o2['cov'], o['cov']) for o2, o in zip(jf2.objectives,
                                                                 jf.objectives)))
    ok, where = jlib.snapshots_equal(lib2.snapshot(i), jf.last_snapshot)
    check('E1 snapshot identical', ok, where)
    p = os.path.join(_lfolder(os.path.join('E1', 'out')), 'e.jpar')
    lib.export(i, p)
    with open(p) as fh:
        etext = fh.read()
    _, _, _, rep = jio.spec_from_jpar(etext, os.path.dirname(p), classes=CLASSES)
    check('E1 standalone export says it cannot reopen the embedded datasets',
          len(rep.skipped) == 3 and all('embedded' in why for _, why in rep.skipped),
          repr(rep.skipped))
    # in memory, the same arrays come back
    mem = jlib.FitLibrary(None)
    m = mem.add(jf, 'emb')
    ok, where = jlib.snapshots_equal(mem.embedded(m), want)
    check('E1 in memory embedded dict', ok, where)
    # a file-backed dataset with an embedded (in-memory) covariance: its label is the
    # .jpar's relative #Dataset: label
    data = _lfolder(os.path.join('E1', 'data'))
    jf3, paths = files_jf(2, cov=private_cov, folder=data)
    jf3.objectives[0]['cov'].source = '<in memory>'     # no sidecar to point at: embedded
    fit(jf3)
    k = lib.add(jf3, 'filecov')
    emb3 = lib.embedded(k)
    check('E1 file-backed embedded cov keyed by the relative label',
          list(emb3) == ['../data/D0.txt'] and 'cov' in emb3['../data/D0.txt'],
          repr(list(emb3)))
    with open(os.path.join(libdir, k + '.jpar')) as fh:
        text = fh.read()
    spec3, _, _, rep3 = jio.spec_from_jpar(text, libdir, classes=CLASSES, embedded=emb3)
    check('E1 file-backed embedded cov reattached', not rep3.notes and
          cov_same(spec3.datasets[0].cov, jf3.objectives[0]['cov']), repr(rep3))

# -------------------------------------------------------------------- L-b --
class FileLine(Line):
    """A PDB-like test model: it must construct against a real file (its ``fname``),
    from which it reads one number; ``filepaths`` names the file, as XLayersPDB does."""

    def __init__(self, x=0, fname=None, **kw):
        if fname is None:
            raise ValueError('FileLine needs fname')
        with open(fname) as fh:
            self.scale = float(fh.read().strip())
        self.fname = fname
        Line.__init__(self, x=x, **kw)
        self.filepaths = {'fname': fname}


CLASSES_F = {'Line': Line, 'FileLine': FileLine}


def fitted_state(jf):
    """``master_state`` at the fitted values (perform_fit never updates master_params)."""
    return {k: (p.value, p.vary, p.min, p.max, p.expr) for k, p in jf.result.params.items()}


def counting(fn):
    """A ``resolve`` callback that records each path it is asked about."""
    calls = []

    def look(p):
        calls.append(p)
        return fn(p)
    look.calls = calls
    return look


def L_used_by_emcee(jf):
    """``jf._L`` after perform_fit returns (emcee freezes it there)."""
    return np.array(jf._L, float)


def emcee(jf):
    return jf.perform_fit(X[0], X[-1], fit_scale='Linear', fit_method='emcee',
                          emcee_walkers=8, emcee_steps=10)


def _restored(jf2, i):
    return (jf2 is not None and jf2.result is not None
            and getattr(jf2.result, '_from_library', None) == i)


def test_l1_live_reproduces():                  # T-L1
    import lmfit
    import joint_fit_library as jlib
    base = _lfolder('L1')
    data = _lfolder(os.path.join('L1', 'data'))
    lib = jlib.FitLibrary(os.path.join(base, 'l.jfits'))
    jf, paths = files_jf(4, cov=private_cov, folder=data); fit(jf)
    i = lib.add(jf, 'x')
    before = lib.list()
    rec = lib.get(i)
    jf2, rep = lib.live(i, classes=CLASSES)
    check('L1 live returns a fit', jf2 is not None, repr(rep))
    if jf2 is None:
        return
    check('L1 masters', master_state(jf2) == fitted_state(jf))
    check('L1 result restored', _restored(jf2, i))
    check('L1 spec', groups_of_jf(jf2) == groups_of_jf(jf))
    check('L1 residual', rel_err(quiet_rows(jf2), jf.last_snapshot.z_fit) <= 1e-10,
          '%.3g' % rel_err(quiet_rows(jf2), jf.last_snapshot.z_fit))
    check('L1 the same datasets, in order',
          [abspath_of(o['name']) for o in jf2.objectives] == paths)
    check('L1 windows as fitted', jf2._fit_args['windows'] == {
        o2['name']: jf._fit_args['windows'][o['name']]
        for o, o2 in zip(jf.objectives, jf2.objectives)})
    check('L1 fit state restored', jf2._fit_scale == 'Linear' and jf2._fit_method == 'leastsq'
          and jf2.covariance_mode == 'model' and jf2._fit_args['fit_scale'] == 'Linear'
          and jf2._fit_args['xmin'] == X[0] and jf2._fit_args['xmax'] == X[-1]
          and jf2.cov_info.get('mode') == 'model')
    check('L1 lineage and record', jf2.library_parent == i and jf2.library_record.id == i
          and jf.library_parent is None and jf.library is None and jf.library_record is None)
    ok, where = jlib.snapshots_equal(jf2.last_snapshot, lib.snapshot(i))
    check('L1 last_snapshot is the stored one', ok, where)
    r, r0 = jf2.result, jf.result
    check('L1 stand-in is a MinimizerResult',
          isinstance(r, lmfit.minimizer.MinimizerResult))
    check('L1 stand-in statistics', r.chisqr == jf.last_snapshot.chisqr
          and r.redchi == r0.redchi and r.ndata == r0.ndata and r.nvarys == r0.nvarys
          and r.nfev == r0.nfev and r.method == 'leastsq' and r.success == r0.success
          and r.message == r0.message and r.nfree == r0.ndata - r0.nvarys
          and list(r.var_names) == list(r0.var_names))
    check('L1 stand-in covar and stderr', np.array_equal(r.covar, r0.covar)
          and all(r.params[k].stderr == r0.params[k].stderr for k in r0.params)
          and all(r.params[k].value == r0.params[k].value for k in r0.params))
    check('L1 stand-in stamped', r._cov_stamp == jf2._cov_data_stamp())
    check('L1 stand-in params are a copy', r.params is not jf2.master_params)
    try:
        txt = lmfit.fit_report(r)
    except Exception as e:                       # noqa: BLE001
        txt = '%s: %s' % (type(e).__name__, e)
    check('L1 fit_report works on the stand-in', '[[Variables]]' in txt, txt[:200])
    snap2 = jfst.snapshot(jf2)
    check('L1 WS2 snapshot of the reopened fit', rel_err(snap2.z_fit, jf.last_snapshot.z_fit)
          <= 1e-10 and snap2.chisqr == jf.last_snapshot.chisqr)
    check('L1 report carries no restore warning',
          not any('refit before MCMC' in n for n in rep.notes), repr(rep.notes))
    check('L1 library unchanged',
          lib.list() == before and lib.get(i).to_json() == rec.to_json())
    # ready to continue: a refit from the reopened state lands on the same minimum
    fit(jf2)
    # step 2 pushes result.json's values, exact, whatever the .jpar text holds
    jpath = os.path.join(lib.path, i + '.jpar')
    with open(jpath, encoding='utf-8', newline='') as fh:
        jt = fh.read()
    bval = jf.result.params[[k for k in jf.result.params if k != 'a'][0]].value
    jt2 = jt.replace('b	%s	' % bval, 'b	%s	' % (bval + 1e-3), 1)
    with open(jpath, 'w', encoding='utf-8', newline='') as fh:
        fh.write(jt2)
    jf7, rep7 = lib.live(i, classes=CLASSES)
    with open(jpath, 'w', encoding='utf-8', newline='') as fh:
        fh.write(jt)
    check('L1 values from result.json, not the .jpar text', jt2 != jt and
          _restored(jf7, i) and master_state(jf7) == fitted_state(jf), repr(rep7.notes))
    check('L1 the models hold the pushed values (viewers, the GUI tables read them)',
          all(jf7.objectives[n]['func'].params[lk].value == jf7.master_params[mk].value
              and getattr(jf7.objectives[n]['func'], lk) == jf7.master_params[mk].value
              for mk, eps in jf7.param_map.items() for (n, lk) in eps))
    check('L1 refit from the reopened fit', abs(jf2.result.chisqr - r0.chisqr)
          <= 1e-8 * r0.chisqr, '%r %r' % (jf2.result.chisqr, r0.chisqr))
    # no covariance, Log scale, in an in-memory library (absolute paths)
    jf3, p3 = files_jf(3, folder=_lfolder(os.path.join('L1', 'nocov')), seed=3)
    fit(jf3, scale='Log')
    mem = jlib.FitLibrary()
    k = mem.add(jf3, 'nocov')
    jf4, rep4 = mem.live(k, classes=CLASSES)
    check('L1 no covariance, Log, in memory: restored', _restored(jf4, k), repr(rep4))
    if jf4 is not None:
        check('L1 no covariance residual',
              rel_err(quiet_rows(jf4), jf3.last_snapshot.z_fit) <= 1e-10
              and jf4._fit_scale == 'Log' and jf4._L is None)
    # a data file changed since the fit: the check fails, the fit is live but unfitted
    def bump(path):
        with open(path) as fh:
            rows = fh.read().splitlines()
        vals = rows[5].split('\t')
        vals[1] = repr(float(vals[1]) + 0.3)
        rows[5] = '\t'.join(vals)
        with open(path, 'w') as fh:
            fh.write('\n'.join(rows) + '\n')
    bump(p3[1])                 # no covariance: everything located, only the check fails
    jf6, rep6 = mem.live(k, classes=CLASSES)
    w6 = [n for n in rep6.notes if 'refit before MCMC' in n]
    check('L1 changed data, no covariance: only the reproduction check fails',
          jf6 is not None and jf6.result is None and len(w6) == 1 and
          'located' not in w6[0] and 'reproduction check failed' in w6[0] and
          'D1.txt' in w6[0], repr(rep6.notes))
    bump(paths[2])              # with its covariance sidecar, whose y no longer matches
    jf5, rep5 = lib.live(i, classes=CLASSES)
    w = [n for n in rep5.notes if 'refit before MCMC' in n]
    check('L1 changed data: live but no result', jf5 is not None and jf5.result is None
          and jf5.last_snapshot is not None and jf5.library_record.id == i)
    check('L1 changed data: the warning names the check and the dataset',
          len(w) == 1 and w[0].startswith('restored without a fit result (')
          and 'reproduction' in w[0] and 'D2.txt' in w[0], repr(rep5.notes))
    check('L1 changed data: warning on the fit too',
          any('refit before MCMC' in str(x) for x in jf5.warnings))


def test_l1d_model_missing():                   # Review Focus 5
    import joint_fit_library as jlib
    base = _lfolder('L1d')
    data = _lfolder(os.path.join('L1d', 'data'))
    lib = jlib.FitLibrary(os.path.join(base, 'm.jfits'))
    jf, _ = files_jf(2, folder=data); fit(jf)
    i = lib.add(jf, 'one')
    j = lib.add(jf, 'two')
    before = [s.to_json() for s in lib.list()]
    files = {f: os.path.getmtime(os.path.join(lib.path, f)) for f in os.listdir(lib.path)}
    try:
        jf2, rep = lib.live(i, classes={})
        err = ''
    except Exception as e:                       # noqa: BLE001
        jf2, rep, err = 'raised', None, '%s: %s' % (type(e).__name__, e)
    check('L1d no fit, no exception', jf2 is None and rep is not None, err)
    if rep is not None:
        text = ' '.join([str(r) for _p, r in rep.skipped] + list(rep.notes))
        check('L1d the reason names the class', 'Line' in text and
              any('cannot be reopened' in n for n in rep.notes), repr(rep))
    check('L1d library untouched', [s.to_json() for s in lib.list()] == before and
          {f: os.path.getmtime(os.path.join(lib.path, f))
           for f in os.listdir(lib.path)} == files)
    jf3, rep3 = lib.live(j, classes=CLASSES)
    check('L1d the other entry still reopens', _restored(jf3, j), repr(rep3))

    class Broken(Line):
        def __init__(self, *a, **kw):
            raise RuntimeError('cannot construct')
    jf4, rep4 = lib.live(i, classes={'Line': Broken})
    check('L1d failing constructor: no fit, reason given', jf4 is None and
          any('Line' in r and 'constructor' in r for _p, r in rep4.skipped), repr(rep4))


def test_l3_mcmc_after_reopen():                # T-L3
    import shutil
    import joint_fit_library as jlib
    base = _lfolder('L3')
    data = _lfolder(os.path.join('L3', 'data'))
    lib = jlib.FitLibrary(os.path.join(base, 'm.jfits'))
    # 3 datasets: 4 free parameters, so 8 walkers are enough for emcee's moves
    jf, paths = files_jf(3, cov=shared_cov, folder=data)
    fit(jf, covariance_mode='model')
    L_fit = np.array(jf._L, float)
    i = lib.add(jf, 'm')
    jf2, rep = lib.live(i, classes=CLASSES)
    check('L3 reopened with a result', _restored(jf2, i), repr(rep))
    if jf2 is None:
        return
    emcee(jf2)
    check('L3 no fallback', not any('needs a prior' in str(w) for w in jf2.warnings),
          repr([str(w) for w in jf2.warnings]))
    check('L3 C frozen at the model', jf2.cov_info.get('mcmc_frozen') == 'model')
    # atol=0: allclose's default atol (1e-8) would pass any L whose entries are ~1e-6
    check('L3 frozen L', np.allclose(L_used_by_emcee(jf2), L_fit, rtol=1e-12, atol=0))
    # the same L as an MCMC run straight after the original fit freezes
    emcee(jf)
    check('L3 frozen L as after a fresh fit',
          np.allclose(L_used_by_emcee(jf2), L_used_by_emcee(jf), rtol=1e-12, atol=0))
    # one data file gone and not resolved: live, no result, the fallback as today
    gone = _lfolder(os.path.join('L3', 'gone'))
    lib2 = jlib.FitLibrary(os.path.join(base, 'g.jfits'))
    jfg, pg = files_jf(4, cov=shared_cov, folder=gone)          # 3 left after one goes
    fit(jfg, covariance_mode='model')
    k = lib2.add(jfg, 'g')
    os.remove(pg[3])
    look = counting(lambda p: None)
    jf3, rep3 = lib2.live(k, classes=CLASSES, resolve=look)
    check('L3 missing file: resolve asked once, with its path', len(look.calls) == 1 and
          os.path.normcase(look.calls[0]) == os.path.normcase(pg[3]), repr(look.calls))
    check('L3 missing file: live on 3 datasets, no result', jf3 is not None and
          len(jf3.objectives) == 3 and jf3.result is None, repr(rep3))
    if jf3 is None:
        return
    check('L3 missing file: refit before MCMC', any('refit before MCMC' in n
                                                    for n in rep3.notes), repr(rep3.notes))
    check('L3 missing file: not_found names it', [os.path.normcase(p) for p in rep3.not_found]
          == [os.path.normcase(pg[3])], repr(rep3.not_found))
    try:
        emcee(jf3)
        err = ''
    except Exception as e:                       # noqa: BLE001
        err = '%s: %s' % (type(e).__name__, e)
    check('L3 missing file: emcee runs with the needs-a-prior-fit fallback', not err and
          any('needs a prior fit' in str(w) for w in jf3.warnings), err)
    # a rescaled fit: the factors come back
    jfr, _ = files_jf(3, cov=private_cov, folder=_lfolder(os.path.join('L3', 'resc')),
                      seed=5)
    jfr.rescale_errors = 'per_dataset'
    fit(jfr)
    kr = lib.add(jfr, 'rescaled')
    jf4, rep4 = lib.live(kr, classes=CLASSES)
    check('L3 rescaled: restored', _restored(jf4, kr), repr(rep4))
    if jf4 is not None:
        check('L3 rescaled: rescale_s', jf4.rescale_s == jfr.rescale_s and
              jf4.rescale_s is not None and jf4.rescale_info == jfr.rescale_info,
              '%r %r' % (jf4.rescale_s, jfr.rescale_s))
        check('L3 rescaled: residual', rel_err(quiet_rows(jf4), jfr.last_snapshot.z_fit)
              <= 1e-10)


def _fileline_lib(name, nds=3, cls=None):
    """A file-backed FileLine (or ``cls``) fit whose template file is
    <name>/pdb/model.pdb, and a library <name>/f.jfits (nothing stored yet)."""
    cls = cls or FileLine
    import joint_fit_library as jlib
    base = _lfolder(name)
    data = _lfolder(os.path.join(name, 'data'))
    pdb = _lfolder(os.path.join(name, 'pdb'))
    tmpl = os.path.join(pdb, 'model.pdb')
    with open(tmpl, 'w') as fh:
        fh.write('2.0\n')
    jf, paths = files_jf(nds, cov=private_cov, folder=data,
                         make_model=lambda i: cls(fname=tmpl))
    fit(jf)
    lib = jlib.FitLibrary(os.path.join(base, 'f.jfits'))
    return lib, jf, paths, tmpl, data, pdb


def test_st2_moved_and_zipped():                # T-St2
    import shutil
    import joint_fit_library as jlib
    # --- the data folder moves: one resolve, every entry relocated
    base = _lfolder('St2')
    data = _lfolder(os.path.join('St2', 'data'))
    lib = jlib.FitLibrary(os.path.join(base, 's.jfits'))
    jf, paths = files_jf(3, cov=private_cov, folder=data); fit(jf)
    i = lib.add(jf, 'first')
    jfb, _ = files_jf(2, cov=private_cov, folder=data); fit(jfb)
    j = lib.add(jfb, 'second')
    other = _lfolder(os.path.join('St2', 'elsewhere'))
    jfo, _ = files_jf(2, folder=other, seed=9); fit(jfo)
    o = lib.add(jfo, 'unrelated')
    rec_o = lib.get(o)
    moved = os.path.join(base, 'moved')
    os.rename(data, moved)
    look = counting(lambda p: os.path.join(moved, os.path.basename(p)))
    jf2, rep = lib.live(i, classes=CLASSES, resolve=look)
    check('St2 moved: resolve called once', len(look.calls) == 1, repr(look.calls))
    check('St2 moved: restored', _restored(jf2, i), repr(rep))
    if jf2 is not None:
        check('St2 moved: datasets from the new folder',
              [os.path.normcase(abspath_of(o_['name'])) for o_ in jf2.objectives] ==
              [os.path.normcase(os.path.join(moved, 'D%d.txt' % n)) for n in range(3)])
        check('St2 moved: covariance from the new folder',
              all(os.path.normcase(os.path.dirname(o_['cov'].source)) ==
                  os.path.normcase(moved) for o_ in jf2.objectives))
    rel = getattr(rep, 'relocations', None)
    check('St2 moved: relocation offered and applied',
          rel is not None and len(rel) == 1 and
          os.path.normcase(rel[0][0]) == os.path.normcase(data) and
          os.path.normcase(rel[0][1]) == os.path.normcase(moved) and rel[0][2] is True
          and any('relocate' in n for n in rep.notes), repr(rel))
    for k in (i, j):
        rec = lib.get(k)
        check('St2 moved: %s record paths' % rec.name,
              all(d.path.startswith('../moved/') for d in rec.datasets) and rec.portable,
              repr([d.path for d in rec.datasets]))
        txt = lib._jpar(k)
        check('St2 moved: %s .jpar paths' % rec.name,
              '../data/' not in txt and '#Dataset: ../moved/D0.txt' in txt and
              '#Cov: ../moved/D0.cov.json' in txt)
    check('St2 moved: unrelated entry untouched', lib.get(o).to_json() == rec_o.to_json())
    look2 = counting(lambda p: None)
    jf3, rep3 = lib.live(j, classes=CLASSES, resolve=look2)
    check('St2 moved: the second entry needs no resolve', not look2.calls and
          _restored(jf3, j), repr(rep3))
    lib_re = jlib.FitLibrary(lib.path)
    check('St2 moved: persisted', lib_re.get(i).datasets[0].path == '../moved/D0.txt')
    # relocate directly: returns the ids changed; nothing matches -> []
    check('St2 relocate returns the changed ids',
          sorted(lib.relocate(moved, data)) == sorted([i, j]) and
          lib.relocate(os.path.join(base, 'nowhere'), moved) == [])
    lib.relocate(data, moved)
    # relocate_all=False: offered, applied to this load only; a mapping resolves
    moved2 = os.path.join(base, 'moved2')
    os.rename(moved, moved2)
    m = {jio._norm(os.path.join(moved, 'D%d.txt' % n)): os.path.join(moved2, 'D%d.txt' % n)
         for n in range(3)}
    jf4, rep4 = lib.live(i, classes=CLASSES, resolve=m, relocate_all=False)
    rel4 = getattr(rep4, 'relocations', None)
    check('St2 relocate_all=False: this load relocated, offer not applied',
          _restored(jf4, i) and rel4 is not None and len(rel4) == 1 and rel4[0][2] is False
          and lib.get(i).datasets[0].path == '../moved/D0.txt'
          and lib.get(j).datasets[0].path == '../moved/D0.txt', repr(rep4))
    jf5, rep5 = lib.live(i, classes=CLASSES)
    check('St2 no resolve, files gone: no result, not_found', jf5 is None or
          (jf5.result is None and len(rep5.not_found) == 3), repr(rep5))
    check('St2 no resolve, files gone: not_found names all three',
          len(rep5.not_found) == 3, repr(rep5))
    os.rename(moved2, moved)

    # --- library and data copied together: no resolve needed
    copy = os.path.join(TMP, 'St2copy')
    shutil.copytree(base, copy)
    libc = jlib.FitLibrary(os.path.join(copy, 's.jfits'))
    look3 = counting(lambda p: None)
    jf6, rep6 = libc.live(i, classes=CLASSES, resolve=look3)
    check('St2 copied: no resolve, restored', not look3.calls and _restored(jf6, i),
          repr(rep6))
    if jf6 is not None:
        check('St2 copied: reads the copy',
              all(os.path.normcase(abspath_of(o_['name'])).startswith(os.path.normcase(copy))
                  for o_ in jf6.objectives))

    # --- the PDB-like template file moves
    lib7, jf7, p7, tmpl, d7, pdb = _fileline_lib('St2pdb')
    k7 = lib7.add(jf7, 'pdb')
    rec7 = lib7.get(k7)
    txt7 = lib7._jpar(k7)
    check('St2 pdb: fname stored relative, entry portable',
          'fname\t../pdb/model.pdb' in txt7 and rec7.portable and
          rec7.datasets[0].model_files == {'fname': '../pdb/model.pdb'}, txt7[:600])
    jf8, rep8 = lib7.live(k7, classes=CLASSES_F)
    check('St2 pdb: reopens in place', _restored(jf8, k7), repr(rep8))
    pdb2 = os.path.join(os.path.dirname(pdb), 'templates')
    os.rename(pdb, pdb2)
    look4 = counting(lambda p: os.path.join(pdb2, os.path.basename(p)))
    jf9, rep9 = lib7.live(k7, classes=CLASSES_F, resolve=look4)
    check('St2 pdb moved: one resolve for the template', len(look4.calls) == 1 and
          os.path.basename(look4.calls[0]) == 'model.pdb', repr(look4.calls))
    check('St2 pdb moved: restored', _restored(jf9, k7), repr(rep9))
    if jf9 is not None:
        check('St2 pdb moved: models built on the moved file',
              all(os.path.normcase(o_['func'].fname) ==
                  os.path.normcase(os.path.join(pdb2, 'model.pdb')) for o_ in jf9.objectives))
    rec9 = lib7.get(k7)
    check('St2 pdb moved: .jpar and model_files relocated',
          'fname\t../templates/model.pdb' in lib7._jpar(k7) and
          all(d.model_files == {'fname': '../templates/model.pdb'} for d in rec9.datasets))
    os.rename(pdb2, pdb)
    jf10, rep10 = lib7.live(k7, classes=CLASSES_F)
    check('St2 pdb missing, no resolve: no result, reason names the file',
          (jf10 is None or jf10.result is None) and
          any('model.pdb' in n for n in rep10.notes), repr(rep10))

    class LaxFileLine(Line):                    # builds without its file
        def __init__(self, x=0, fname=None, **kw):
            self.fname = fname
            Line.__init__(self, x=x, **kw)
    jf12, rep12 = lib7.live(k7, classes={'FileLine': LaxFileLine})
    check('St2 template not located, model built anyway: reproduces, still no result',
          jf12 is not None and jf12.result is None and
          not any('reproduction' in n for n in rep12.notes) and
          any('model file model.pdb not found' in n for n in rep12.notes) and
          any('refit before MCMC' in n and 'located' in n for n in rep12.notes),
          repr(rep12.notes))
    # an absolute template path on another drive keeps the entry not portable
    real = os.path.relpath

    def other_drive(path, *a, **k):            # only the template is on another drive
        if os.path.basename(path) == 'model.pdb':
            raise ValueError('path is on mount C:, start on mount D:')
        return real(path, *a, **k)
    class BareFileLine(FileLine):               # names no filepaths: only fname counts
        def __init__(self, *a, **kw):
            FileLine.__init__(self, *a, **kw)
            self.filepaths = {}
    lib11, jf11, _p, _t, _d, _pp = _fileline_lib('St2far', nds=2, cls=BareFileLine)
    os.path.relpath = other_drive
    try:
        k11 = lib11.add(jf11, 'far')
    finally:
        os.path.relpath = real
    rec11 = lib11.get(k11)
    check('St2 pdb on another drive: data relative, template absolute, not portable',
          rec11.datasets[0].path == '../data/D0.txt' and not rec11.portable and
          rec11.datasets[0].model_files == {}, repr(rec11.datasets[0]))
    # in memory every path is absolute: a moved template is relocated there too
    mem = jlib.FitLibrary()
    km = mem.add(jf7, 'mem')
    jm = mem.add(jf7, 'mem2')
    check('St2 pdb in memory: fname absolute',
          ('fname	' + tmpl) in mem._jpar(km), mem._jpar(km)[:400])
    pdb3 = os.path.join(os.path.dirname(pdb), 'pdb3')
    os.rename(pdb, pdb3)
    look5 = counting(lambda p: os.path.join(pdb3, os.path.basename(p)))
    jf13, rep13 = mem.live(km, classes=CLASSES_F, resolve=look5)
    new_t = os.path.join(pdb3, 'model.pdb')
    check('St2 pdb in memory moved: one resolve, restored, both entries relocated',
          len(look5.calls) == 1 and _restored(jf13, km) and
          all(('fname	' + new_t) in mem._jpar(e) and tmpl not in mem._jpar(e)
              for e in (km, jm)) and
          mem.get(jm).datasets[0].model_files == {'fname': new_t}, repr(rep13))
    os.rename(pdb3, pdb)


def test_st2b_partial_move():                   # Task 7 fix round 1
    import json
    import shutil
    import joint_fit_library as jlib
    import Joint_Fit_Routines as JFR
    # --- item 1: only D1 moved from X to Y; D0 stays in X
    base = _lfolder('St2b')
    xdir = _lfolder(os.path.join('St2b', 'X'))
    ydir = _lfolder(os.path.join('St2b', 'Y'))
    lib = jlib.FitLibrary(os.path.join(base, 'p.jfits'))
    jf, paths = files_jf(2, folder=xdir); fit(jf)
    i = lib.add(jf, 'first')
    j = lib.add(jf, 'second')                   # also uses D0 (and D1)
    shutil.move(paths[1], os.path.join(ydir, 'D1.txt'))
    look = counting(lambda p: os.path.join(ydir, os.path.basename(p)))
    jf2, rep = lib.live(i, classes=CLASSES, resolve=look)
    check('St2b partial: one resolve, for D1 only', len(look.calls) == 1 and
          os.path.basename(look.calls[0]) == 'D1.txt', repr(look.calls))
    check('St2b partial: restored', _restored(jf2, i), repr(rep))
    for k in (i, j):
        rec = lib.get(k)
        check('St2b partial: %s keeps D0 in X, D1 now in Y' % rec.name,
              [d.path for d in rec.datasets] == ['../X/D0.txt', '../Y/D1.txt'] and
              '#Dataset: ../X/D0.txt' in lib._jpar(k) and
              '#Dataset: ../Y/D1.txt' in lib._jpar(k), repr([d.path for d in rec.datasets]))
    note = [n for n in rep.notes if 'relocate(' in n]
    check('St2b partial: the note counts rewritten and left paths', len(note) == 1 and
          '1 path rewritten, 1 left (still at the old place)' in note[0], repr(note))
    look2 = counting(lambda p: None)
    jf3, rep3 = lib.live(j, classes=CLASSES, resolve=look2)
    check('St2b partial: the second entry reopens with no prompt',
          not look2.calls and _restored(jf3, j), repr(rep3))
    # relocate() itself stays purely textual
    check('St2b relocate() is textual', sorted(lib.relocate(xdir, ydir)) == sorted([i, j])
          and lib.get(i).datasets[0].path == '../Y/D0.txt')
    lib.relocate(os.path.join(ydir, 'D0.txt'), os.path.join(xdir, 'D0.txt'))

    # --- item 2: a failed reopen changes nothing on disk, even after a resolved move
    zdir = os.path.join(base, 'Z')
    os.rename(ydir, zdir)
    before = {f: open(os.path.join(lib.path, f), 'rb').read() for f in os.listdir(lib.path)}
    look3 = counting(lambda p: os.path.join(zdir, os.path.basename(p)))
    jf4, rep4 = lib.live(i, classes={}, resolve=look3)
    after = {f: open(os.path.join(lib.path, f), 'rb').read() for f in os.listdir(lib.path)}
    rel4 = getattr(rep4, 'relocations', None)
    check('St2b failed reopen after a resolved move: no fit, library bytes unchanged',
          jf4 is None and len(look3.calls) == 1 and before == after and
          rel4 is not None and len(rel4) == 1 and rel4[0][2] is False and
          any('not applied (the entry could not be reopened)' in n for n in rep4.notes),
          repr(rep4.notes))
    jf5, rep5 = lib.live(i, classes=CLASSES, resolve=look3)
    check('St2b then a good reopen applies it', _restored(jf5, i) and
          lib.get(i).datasets[1].path == '../Z/D1.txt', repr(rep5.notes))

    # --- item 3: NaN in a stored record is not "changed" on every relocate
    rpath = os.path.join(lib.path, i + '.result.json')
    with open(rpath, encoding='utf-8') as fh:
        doc = json.load(fh)
    rec = doc['record']
    cov = rec['covar']['__ndarray__']
    cov[0][0] = float('nan')
    first = next(iter(rec['params']))
    rec['params'][first]['stderr'] = float('nan')
    with open(rpath, 'w', encoding='utf-8') as fh:
        json.dump(doc, fh)
    lib_n = jlib.FitLibrary(lib.path)
    check('St2b NaN record: relocate with no match changes nothing',
          lib_n.relocate(os.path.join(base, 'nowhere'), zdir) == [] and
          np.isnan(lib_n.get(i).covar[0, 0]))

    # --- item 4: the stand-in always has aic/bic, fit_report never fails
    import dataclasses
    import lmfit
    rec0 = lib.get(j)
    for chi in (0.0, -1.0):
        rz = dataclasses.replace(rec0, result=dict(rec0.result, chisqr=chi))
        try:
            r = JFR._library_result(jf3, rz)
            txt = lmfit.fit_report(r)
            ok = np.isfinite(r.aic) and np.isfinite(r.bic) and '[[Fit Statistics]]' in txt
            err = ''
        except Exception as e:                   # noqa: BLE001
            ok, err = False, '%s: %s' % (type(e).__name__, e)
        check('St2b stand-in with chisqr=%g: aic/bic set, fit_report works' % chi, ok, err)
    rz = dataclasses.replace(rec0, result=dict(rec0.result, ndata=0, nvarys=0))
    r = JFR._library_result(jf3, rz)
    check('St2b stand-in with ndata=0: aic/bic NaN, not unset',
          np.isnan(r.aic) and np.isnan(r.bic))


# -------------------------------------------------------------------- St-a --
def _bump(path, dt=10.0):
    """Move a file's mtime on by ``dt`` seconds (a coarse clock must not hide an edit)."""
    st = os.stat(path)
    os.utime(path, (st.st_atime + dt, st.st_mtime + dt))


def _rewrite_y(path, dy):
    """Edit a data file's y column in place (the first point shifted by ``dy``)."""
    curves, _, _ = jdio.read_data_file(path)
    d = next(iter(curves.values()))
    y = np.array(d['y'], float)
    y[0] += dy
    write_data(path, d['x'], y, d['yerr'])
    _bump(path)


def test_st1_stale():                           # T-St1
    import json
    import joint_fit_library as jlib
    base = _lfolder('St1')
    data = _lfolder(os.path.join('St1', 'data'))
    elsewhere = _lfolder(os.path.join('St1', 'elsewhere'))
    lib = jlib.FitLibrary(os.path.join(base, 's.jfits'))
    jf, _ = files_jf(2, folder=data, seed=0); fit(jf)
    i_a = lib.add(jf, 'a')
    jf, _ = files_jf(2, folder=data, seed=0); fit(jf)         # same bytes, newer mtime
    i_b = lib.add(jf, 'b')
    jf, _ = files_jf(2, folder=elsewhere, seed=9); fit(jf)
    i_c = lib.add(jf, 'c')
    check('St1 fresh library: nothing stale', lib.check_stale() == {} and
          all(s.stale == [] for s in lib.list()))
    snap_a_old = lib.snapshot(i_a)
    d1 = os.path.join(data, 'D1.txt')
    t0 = os.stat(d1).st_mtime
    _rewrite_y(d1, 0.05)
    st = lib.check_stale()
    check('St1 flags exactly', set(st) == {i_a, i_b}, repr(st))
    check('St1 reason text', st.get(i_a) == ['1<>D1.txt changed since this fit'], repr(st))
    check('St1 summaries carry it', {s.id: s.stale for s in lib.list()} ==
          {i_a: st[i_a], i_b: st[i_b], i_c: []})
    # a write (rename, a new entry) keeps the reasons
    lib.update(i_a, name='a2')
    jfx, _ = files_jf(2, folder=elsewhere, seed=9); fit(jfx)
    lib.add(jfx, 'd')
    check('St1 survive writes', [s.stale for s in lib.list() if s.id in (i_a, i_b)] ==
          [st[i_a], st[i_b]], repr([s.stale for s in lib.list()]))
    # list() returns copies
    lib.list()[0].stale.append('junk')
    check('St1 list copies', all('junk' not in s.stale for s in lib.list()))
    # index.json holds them; a reopen keeps them; a rebuilt index too
    ip = os.path.join(lib.path, 'index.json')
    with open(ip) as fh:
        ent = {e['id']: e for e in json.load(fh)['entries']}
    check('St1 index holds reasons and stamps',
          ent[i_a]['stale'] == st[i_a] and len(ent[i_a]['stamps']) == 2 and
          all(len(v) == 3 for v in ent[i_a]['stamps'].values()), repr(ent[i_a]))
    lib2 = jlib.FitLibrary(lib.path)
    check('St1 reopen keeps reasons', [s.stale for s in lib2.list() if s.id == i_a] ==
          [st[i_a]])
    os.remove(ip)
    lib3 = jlib.FitLibrary(lib.path)
    check('St1 rebuilt index keeps reasons',
          {s.id: s.stale for s in lib3.list()} == {s.id: s.stale for s in lib.list()})
    # hashing only when (mtime, size) moved
    real = jlib.dataset_file_hash
    calls = []

    def spy(path, columns=None):
        calls.append(os.path.basename(path))
        return real(path, columns)
    jlib.dataset_file_hash = spy
    try:
        lib.check_stale()
        check('St1 unchanged stamps: no rehash', calls == [], repr(calls))
        d0 = os.path.join(elsewhere, 'D0.txt')
        _bump(d0)                                       # mtime only, same content
        st2 = lib.check_stale()
        check('St1 mtime only: rehashed once per entry, not stale',
              calls == ['D0.txt'] and i_c not in st2, repr((calls, st2)))
        calls[:] = []
        lib.check_stale()
        check('St1 new stamp remembered', calls == [], repr(calls))
        # a write keeps the reasons and the stamps: visible at once, nothing rehashed
        lib.update(i_a, name='a3')
        check('St1 write keeps reasons in the summary', lib._summaries[i_a].stale ==
              st[i_a] and len(lib._summaries[i_a].stamps) == 2,
              repr(lib._summaries[i_a]))
        lib.list()
        check('St1 write keeps stamps: no rehash', calls == [], repr(calls))
    finally:
        jlib.dataset_file_hash = real
    # live adds the reason to the report before proceeding
    jf2, rep = lib.live(i_a, classes=CLASSES)
    check('St1 live notes the reason', any('1<>D1.txt changed since this fit' in n
                                           for n in rep.notes), repr(rep.notes))
    check('St1 live of the stale entry has no result', jf2 is not None and jf2.result is None)
    jf3, rep3 = lib.live(i_c, classes=CLASSES)
    check('St1 live of a fresh entry: no stale note', not any('changed since' in n
                                                           for n in rep3.notes))
    # a fresh fit on the edited data is refused; two entries on the old data compare
    jfe, _ = files_jf(2, folder=_lfolder(os.path.join('St1', 'edited')), seed=0)
    jfe.objectives[1]['y'] = np.array(jfe.objectives[1]['y'], float) + 0.05
    fit(jfe)
    try:
        jfst.check_comparable(jfe.last_snapshot, snap_a_old)
        msg = None
    except jfst.NotComparable as e:
        msg = str(e)
    check('St1 fresh fit on edited data refused, names D1',
          msg is not None and 'D1' in msg and 'differs' in msg, repr(msg))
    try:
        jfst.check_comparable(lib.snapshot(i_a), lib.snapshot(i_b))
        ok = True
    except jfst.NotComparable as e:
        ok = repr(e)
    check('St1 two stale entries on the same old data compare', ok is True, repr(ok))
    # a file that is gone
    os.remove(os.path.join(elsewhere, 'D0.txt'))
    st3 = lib.check_stale()
    check('St1 missing file', st3.get(i_c) == ['0<>D0.txt not found'], repr(st3))
    jf4, rep4 = lib.live(i_c, classes=CLASSES)
    check('St1 live notes not found', any('0<>D0.txt not found' in n for n in rep4.notes))
    # it comes back: not stale again
    write_data(os.path.join(elsewhere, 'D0.txt'), *[
        np.array(next(iter(jdio.read_data_file(os.path.join(data, 'D0.txt'))[0].values()))[k],
                 float) for k in ('x', 'y')])
    st4 = lib.check_stale()
    check('St1 restored with other content is stale again', i_c in st4, repr(st4))


def test_st1b_other_files():
    """Covariance sidecar and model file: sha1 recorded at add time."""
    import json
    import joint_fit_library as jlib
    lib, jf, paths, tmpl, data, pdb = _fileline_lib('St1b', nds=2)
    i = lib.add(jf, 'x')
    mem = jlib.FitLibrary(None)
    j = mem.add(jf, 'm')
    check('St1b fresh', lib.check_stale() == {} and mem.check_stale() == {})
    doc = json.load(open(os.path.join(lib.path, i + '.result.json')))
    check('St1b hashes recorded', len(doc.get('aux', [])) >= 3 and
          all(a.get('sha1') for a in doc['aux']), repr(doc.get('aux')))
    cp = os.path.join(data, 'D1.cov.json')
    with open(cp) as fh:
        txt = fh.read()
    with open(cp, 'w') as fh:
        fh.write(txt.replace('"terms"', ' "terms"'))        # content differs, size moves
    _bump(cp)
    st = lib.check_stale()
    check('St1b covariance changed', st.get(i) == ['D1.cov.json changed since this fit'],
          repr(st))
    with open(tmpl, 'w') as fh:
        fh.write('3.0\n')
    _bump(tmpl)
    st = lib.check_stale()
    check('St1b model file changed too', st.get(i) == [
        'D1.cov.json changed since this fit', 'model.pdb changed since this fit'] or
        sorted(st.get(i, [])) == ['D1.cov.json changed since this fit',
                                  'model.pdb changed since this fit'], repr(st))
    # an entry written before the hashes existed: "cannot check", not stale
    ids = lib.list()[0].id
    rp = os.path.join(lib.path, ids + '.result.json')
    doc = json.load(open(rp))
    doc.pop('aux')
    with open(rp, 'w') as fh:
        json.dump(doc, fh)
    _bump(rp)                                 # newer than index.json
    lib2 = jlib.FitLibrary(lib.path)
    st = lib2.check_stale()
    check('St1b old entry: data checked, others "cannot check"',
          st == {} and any('cannot check' in p and 'model.pdb' in p for p in lib2.problems),
          repr((st, lib2.problems)))
    # in memory: no stamps on disk, still works
    check('St1b in memory flags changes', set(mem.check_stale()) == {j})


def test_st1c_relocate_and_names():
    """Fix round 1: stamps follow the record (also from disk after a relocate, and
    against a corrupted index); a reason names the dataset by its display."""
    import json
    import shutil
    import joint_fit_library as jlib
    base = _lfolder('St1c')
    data = _lfolder(os.path.join('St1c', 'data'))
    lib = jlib.FitLibrary(os.path.join(base, 's.jfits'))
    jf, _ = files_jf(2, folder=data, seed=0); fit(jf)
    i = lib.add(jf, 'x')
    lib.check_stale()
    moved = os.path.join(base, 'moved')
    shutil.copytree(data, moved)
    check('St1c bare relocate changes the entry', lib.relocate(data, moved) == [i])
    # no list() before the restart: index.json must not hold the old-path stamps
    with open(os.path.join(lib.path, 'index.json')) as fh:
        ent = json.load(fh)['entries'][0]
    check('St1c index has no old-path stamps', not any(
        os.path.normcase(k).startswith(os.path.normcase(data)) for k in ent['stamps']),
        repr(ent['stamps']))
    shutil.rmtree(data)
    _rewrite_y(os.path.join(moved, 'D1.txt'), 0.05)
    lib2 = jlib.FitLibrary(lib.path)
    st = lib2.check_stale()
    check('St1c after relocate and restart: new paths checked',
          st == {i: ['1<>D1.txt changed since this fit']}, repr(st))
    # stamps keyed by paths the record does not hold are dropped, never trusted
    ip = os.path.join(lib.path, 'index.json')
    with open(ip) as fh:
        doc = json.load(fh)
    doc['entries'][0]['stamps'] = {os.path.join(data, 'D0.txt'): [1.0, 2, 'ok']}
    doc['entries'][0]['stale'] = ['junk']
    with open(ip, 'w') as fh:
        json.dump(doc, fh)
    _bump(ip, 1000)
    lib3 = jlib.FitLibrary(lib.path)
    st = lib3.check_stale()
    keys = sorted(os.path.normcase(k) for k in lib3._summaries[i].stamps)
    check('St1c corrupted stamps re-derived from the record',
          st == {i: ['1<>D1.txt changed since this fit']} and keys == sorted(
              os.path.normcase(os.path.join(moved, n)) for n in ('D0.txt', 'D1.txt')),
          repr((st, keys)))
    # two datasets with one file name in different folders: the reason says which
    fa = _lfolder(os.path.join('St1c', 'a'))
    fb = _lfolder(os.path.join('St1c', 'b'))
    jfa, _ = files_jf(1, folder=fa, seed=1)
    jfb, _ = files_jf(1, folder=fb, seed=2)
    from Joint_Fit_Routines import JointFit
    jj = JointFit()
    for n, (src, p) in enumerate(((jfa, fa), (jfb, fb))):
        o = src.objectives[0]
        jj.add_dataset('%d<>%s' % (n, os.path.join(p, 'D0.txt')), funcClass=Line,
                       x=o['x'], y=o['y'], yerr=o['yerr'])
    jj.build_master_params(groups=[jj.share_all('a')])
    for k in jj.master_params:
        jj.master_params[k].vary = True
    fit(jj)
    j = lib.add(jj, 'same names')
    check('St1c twin names: fresh', j not in lib.check_stale())
    _rewrite_y(os.path.join(fb, 'D0.txt'), 0.05)
    st = lib.check_stale()
    check('St1c twin names: the reason names the edited one',
          st.get(j) == ['1<>D0.txt changed since this fit'], repr(st.get(j)))


# ------------------------------------------------- C, D (Task 10): comparisons --
def _counting_y():
    """Patch ``Line.y`` to count model evaluations; returns ``(calls, restore)``."""
    calls = [0]
    orig = Line.y

    def y(self):
        calls[0] += 1
        return orig(self)
    Line.y = y

    def restore():
        Line.y = orig
    return calls, restore


def _ascii(text):
    try:
        text.encode('ascii')
        return True
    except UnicodeEncodeError:
        return False


def _row(text, name):
    """The first table line of ``text`` that names ``name``."""
    return next((ln for ln in text.splitlines() if name in ln), '')


def test_c1_compare_from_snapshots():           # T-C1
    import validate_joint_stats as vjs
    import joint_fit_library as jlib
    import joint_fit_compare as jcmp
    A, B, (za, zb, la, lb) = vjs._m1_pair()
    jf = make_jf(5)
    jf.perform_fit(X[0], X[-1])
    libdir = os.path.join(_lfolder('C1'), 'c.jfits')
    lib = jlib.FitLibrary(libdir)
    jf.last_snapshot = A
    ia = lib.add(jf, 'M1 A')
    jf.last_snapshot = B
    ib = lib.add(jf, 'M1 B')
    lib2 = jlib.FitLibrary(libdir)              # reopened from disk
    calls, restore = _counting_y()
    try:
        sa, sb = lib2.snapshot(ia), lib2.snapshot(ib)
        c = jfst.compare_fits(sa, sb)
        txt = jlib.format_library_table(lib2)
        txt2 = jcmp.format_param_diff(lib2, ia, ib)
        h = jlib.dataset_history(lib2, lib2.get(ia).datasets[2], correlations=True)
        ht = jlib.format_dataset_history(h)
    finally:
        restore()
    d = np.array([0.5 * ((np.sum(za[i] ** 2) + 2 * np.sum(la[i])) -
                         (np.sum(zb[i] ** 2) + 2 * np.sum(lb[i]))) for i in range(5)])
    vjs._close('C1 sum_d from reloaded snapshots', c.sum_d, d.sum())
    vjs._close('C1 sd_d from reloaded snapshots', c.sd_d, np.std(d, ddof=1))
    vjs._close('C1 z from reloaded snapshots',
               c.z, abs(d.sum()) / (np.std(d, ddof=1) * np.sqrt(5)))
    c0 = jfst.compare_fits(A, B)
    check('C1 identical to the in-memory comparison',
          (c.sum_d, c.sd_d, c.z, c.d) == (c0.sum_d, c0.sd_d, c0.z, c0.d))
    check('C1 no model evaluation (compare, table, diff, history)', calls[0] == 0,
          str(calls[0]))
    calls2, restore2 = _counting_y()
    try:
        jf.evaluate()
    finally:
        restore2()
    check('C1 the counter sees an evaluation', calls2[0] > 0, str(calls2[0]))
    first, second = ('M1 B', 'M1 A') if c.sum_d > 0 else ('M1 A', 'M1 B')
    body = ' '.join(txt.splitlines()[2:])      # the table rows, below the header
    check('C1 table ranks the preferred fit first', body.index(first) < body.index(second),
          txt)
    check('C1 table shows the reloaded sum_d', ('%+.4g' % c.sum_d) in _row(txt, 'M1 B'), txt)
    check('C1 texts are ASCII', all(_ascii(t) for t in (txt, txt2, ht)))
    check('C1 history: both entries, quality from the terms',
          h.ids == [ia, ib] and h.quality[ia] == lib2.get(ia).terms[0][2].chi2_per_point
          and h.quality[ib] == lib2.get(ib).terms[0][2].chi2_per_point, repr(h.quality))
    check('C1 re-exported names', jlib.format_param_diff is jcmp.format_param_diff
          and jlib.DatasetHistory is jcmp.DatasetHistory
          and jlib.format_library_table is jcmp.format_library_table)


def _c2_lib():
    """ref (a shared), b fixed on D1 (autosaved), a unshared, ref on other windows."""
    import joint_fit_library as jlib
    base = _lfolder('C2')
    data = _lfolder(os.path.join('C2', 'data'))
    lib = jlib.FitLibrary(os.path.join(base, 'c2.jfits'))
    jr, paths = files_jf(4, folder=data)
    fit(jr)
    ir = lib.add(jr, 'reference')
    jfx, _p = files_jf(4, folder=data)
    jfx.master_params['d1_b'].vary = False
    fit(jfx)
    ix = lib.autosave(jfx)
    ju, _p = files_jf(4, share=None, folder=data)
    fit(ju)
    iu = lib.add(ju, 'a unshared')
    jw, _p = files_jf(4, folder=data)
    jw.perform_fit(X[3], X[-1], fit_scale='Linear', fit_method='leastsq')
    iw = lib.add(jw, 'other window')
    return lib, paths, (ir, ix, iu, iw), (jr, jfx, ju, jw)


class Cubic(Line):
    """y = a x + b + c x^2 + d x^3 (four parameters, for the differences cap)."""
    def init_params(self):
        self.c = getattr(self, 'c', 0.0)
        self.d = getattr(self, 'd', 0.0)
        Line.init_params(self)
        self.params.add('c', value=self.c, vary=0, min=-np.inf, max=np.inf)
        self.params.add('d', value=self.d, vary=0, min=-np.inf, max=np.inf)

    def y(self):
        x = np.asarray(self.x, float)
        return self.a * x + self.b + self.c * x ** 2 + self.d * x ** 3


def test_c2_table():                            # T-C2
    import joint_fit_library as jlib
    import joint_fit_compare as jcmp
    lib, paths, (ir, ix, iu, iw), (jr, jfx, ju, jw) = _c2_lib()
    txt = jlib.format_library_table(lib)
    lines = txt.splitlines()
    nc = [k for k, ln in enumerate(lines) if ln.startswith('not comparable with reference:')]
    check('C2 a trailing not-comparable list', len(nc) == 1, txt)
    head = '\n'.join(lines[:nc[0]] if nc else lines)
    tail = '\n'.join(lines[nc[0]:] if nc else [])
    name_x = lib.get(ix).name
    check('C2 three ranked rows, the windows one only under not comparable',
          all(n in head for n in ('reference', name_x, 'a unshared'))
          and 'other window' not in head and 'other window' in tail, txt)
    pos = {n: next((k for k, ln in enumerate(lines[:nc[0] if nc else None])
                    if (' %s ' % n) in ln), None) for n in ('a unshared', 'reference', name_x)}
    check('C2 rows ranked by Delta (unshared, reference, b fixed)',
          None not in pos.values()
          and pos['a unshared'] < pos['reference'] < pos[name_x], repr(pos) + '\n' + txt)
    s_u = jfst.compare_fits(lib.snapshot(ir), lib.snapshot(iu)).sum_d
    s_x = jfst.compare_fits(lib.snapshot(ir), lib.snapshot(ix)).sum_d
    check('C2 the ranking agrees with compare_fits', s_u > 0 > s_x, '%g %g' % (s_u, s_x))
    ru, rx = _row(head, ' a unshared '), _row(head, ' %s ' % name_x)
    check('C2 differences: +fixed: b', '+fixed: b' in rx, rx)
    check('C2 differences: -shared: a', '-shared: a' in ru, ru)
    check('C2 differences: not repeated per dataset', ru.count('-shared: a') == 1, ru)
    check('C2 kind column: saved / auto', rx.lstrip().split()[1] == 'auto'
          and ru.lstrip().split()[1] == 'saved', txt)
    check('C2 sum_d shown', ('%+.4g' % s_u) in ru, ru)
    check('C2 counts: n datasets, n free, n shared', ' 4 ' in ru and ' 8 ' in ru, ru)
    try:
        jfst.check_comparable(lib.snapshot(ir), lib.snapshot(iw))
        msg = None
    except jfst.NotComparable as e:
        msg = str(e)
    check('C2 the NotComparable message is shown', msg is not None and msg in tail, tail)
    check('C2 ASCII', _ascii(txt))
    # reference given, ids restricted
    t2 = jlib.format_library_table(lib, ids=[iu, ir], reference=iu)
    check('C2 reference= and ids=', 'other window' not in t2 and name_x not in t2
          and 'not comparable' not in t2 and '+shared: a' in _row(t2, ' reference '), t2)
    # more than 4 differences are capped (a 4-parameter model: 5 distinct changes)
    data = os.path.dirname(paths[0])
    jc, _p = files_jf(4, folder=data, make_model=lambda i: Cubic())
    fit(jc)
    ic = lib.add(jc, 'cubic ref')
    jm, _p = files_jf(4, share='d', folder=data, make_model=lambda i: Cubic())
    for i in range(4):
        jm.master_params['d%d_a' % i].vary = False
        jm.master_params['d%d_a' % i].value = A_TRUE
        jm.master_params['d%d_b' % i].vary = False
        jm.master_params['d%d_b' % i].value = B_TRUE
    for i in range(1, 4):
        jm.master_params['d%d_c' % i].expr = 'd0_c'
    fit(jm)
    im = lib.add(jm, 'many')
    t3 = jlib.format_library_table(lib, ids=[ic, im])
    rm = _row(t3, ' many ')
    check('C2 at most 4 items plus (+N more)', '(+1 more)' in rm and rm.count(': ') == 4
          and '-shared: a' in rm and '+fixed: a' in rm and '+fixed: b' in rm, rm)
    full = jcmp._differences(lib, ic, im)
    check('C2 the full list of differences', full == [
        '-shared: a', '+fixed: a', '+fixed: b', '+expr: c', '+shared: d'], repr(full))
    # compatible_with / containing
    check('C2 compatible_with(id): the others, never itself',
          lib.compatible_with(ir) == [ix, iu, ic, im] and lib.compatible_with(iw) == [],
          repr(lib.compatible_with(ir)))
    check('C2 compatible_with(key)', lib.compatible_with(lib.get(ir).key)
          == [ir, ix, iu, ic, im])
    check('C2 containing(path)', lib.containing(paths[1]) == [ir, ix, iu, iw, ic, im])
    check('C2 containing(DatasetRef)', lib.containing(lib.get(ir).datasets[3])
          == [ir, ix, iu, iw, ic, im])
    # a param diff lines up by (dataset, local key); shared listed once
    pd = jlib.format_param_diff(lib, ir, iu)
    pl = pd.splitlines()
    rA, rU = jr.result.params, ju.result.params
    want = '%.6g +- %.2g [free]' % (rU['d1_a'].value, rU['d1_a'].stderr)
    check('C2 diff: per-dataset a of D1 lines up with the shared a',
          any('1<>D1.txt' in ln and want in ln and '[shared(4)]' in ln for ln in pl), pd)
    want_b = '%.6g +- %.2g [free]' % (rA['d2_b'].value, rA['d2_b'].stderr)
    check('C2 diff: b per dataset', any('2<>D2.txt' in ln and want_b in ln for ln in pl), pd)
    check('C2 diff ASCII', _ascii(pd))
    pd2 = jlib.format_param_diff(lib, ir, ix)
    sa = '%.6g +- %.2g [shared(4)]' % (rA['a'].value, rA['a'].stderr)
    shared_lines = [ln for ln in pd2.splitlines() if sa in ln]
    pl2 = pd2.splitlines()
    check('C2 diff: a shared in both is listed once, under shared',
          len(shared_lines) == 1 and 'shared' in pl2
          and pl2.index('shared') < pl2.index(shared_lines[0]), pd2)
    check('C2 diff: the b fixed on D1', any('1<>D1.txt' in ln and '[fixed]' in ln
                                            for ln in pd2.splitlines()), pd2)


def _d1_lib():
    """D1.txt in fits A (4 datasets, a shared), B (3, a per dataset), C (2, a fixed on
    D1, autosaved), W (4, another window)."""
    import joint_fit_library as jlib
    base = _lfolder('D1')
    data = _lfolder(os.path.join('D1', 'data'))
    lib = jlib.FitLibrary(os.path.join(base, 'd1.jfits'))
    jA, paths = files_jf(4, folder=data)
    fit(jA)
    iA = lib.add(jA, 'fit A')
    jB, _p = files_jf(3, share=None, folder=data)
    fit(jB)
    iB = lib.add(jB, 'fit B')
    jC, _p = files_jf(2, share=None, folder=data)
    jC.master_params['d1_a'].vary = False
    fit(jC)
    iC = lib.autosave(jC)
    jW, _p = files_jf(4, folder=data)
    jW.perform_fit(X[5], X[-1], fit_scale='Linear', fit_method='leastsq')
    iW = lib.add(jW, 'fit W')
    return lib, paths, (iA, iB, iC, iW), (jA, jB, jC, jW)


def test_d1_history():                          # T-D1
    import joint_fit_library as jlib
    lib, paths, (iA, iB, iC, iW), (jA, jB, jC, jW) = _d1_lib()
    h = jlib.dataset_history(lib, paths[1])
    check('D1 columns: every entry with D1, in order', h.ids == [iA, iB, iC, iW], repr(h.ids))
    check('D1 rows by local key', h.rows == ['a', 'b'], repr(h.rows))
    check('D1 states', [h.cells[('a', i)][2] for i in (iA, iB, iC)]
          == ['shared(4)', 'free', 'fixed'],
          repr([h.cells.get(('a', i)) for i in (iA, iB, iC)]))
    pa, pb, pc = jA.result.params, jB.result.params, jC.result.params
    check('D1 values: shared a in A, d1_a in B, fixed d1_a in C',
          h.cells[('a', iA)][:2] == (pa['a'].value, pa['a'].stderr)
          and h.cells[('a', iB)][:2] == (pb['d1_a'].value, pb['d1_a'].stderr)
          and h.cells[('a', iC)][0] == pc['d1_a'].value
          and h.cells[('b', iB)][0] == pb['d1_b'].value, repr(h.cells))
    check('D1 quality blank when window differs', h.quality[iW] is None
          and bool(h.comparable[iW]) and 'window' in h.comparable[iW], repr(h.comparable))
    check('D1 values kept where not comparable', h.cells[('b', iW)][0]
          == jW.result.params['d1_b'].value)
    tA = lib.get(iA).terms[0][1]
    check('D1 quality = the marginal chi2/n of D1 in each fit',
          h.quality[iA] == tA.chi2_per_point and tA.name.endswith('D1.txt')
          and h.quality[iB] == lib.get(iB).terms[0][1].chi2_per_point
          and h.quality[iC] == lib.get(iC).terms[0][1].chi2_per_point
          and h.quality[iA] != h.quality[iB], repr(h.quality))
    check('D1 comparable columns', [h.comparable[i] for i in (iA, iB, iC)] == [None] * 3,
          repr(h.comparable))
    check('D1 no correlations by default', h.correlations is None)
    txt = jlib.format_dataset_history(h)
    tl = txt.splitlines()
    check('D1 text: a chi2/n row after the parameter rows',
          any(ln.startswith('chi2/n') for ln in tl)
          and [k for k, ln in enumerate(tl) if ln.startswith('chi2/n')][0]
          > max(k for k, ln in enumerate(tl) if ln.startswith(('a ', 'b ')))
          and 'correlation' not in txt.lower(), txt)
    chi_line = _row(txt, 'chi2/n')
    check('D1 text: quality values, blank for W', chi_line.split()[1:]
          == ['%.4g' % h.quality[c] for c in (iA, iB, iC)], chi_line)
    check('D1 text: one not-comparable line, naming the column',
          sum(1 for ln in tl if 'not comparable here: ' in ln) == 1
          and any('fit W' in ln and 'not comparable here: ' in ln and 'window' in ln
                  for ln in tl), txt)
    check('D1 text: header names and kinds', all(s in txt for s in (
        'fit A', 'fit B', 'fit W', 'saved', 'auto', 'shared(4)', 'fixed', 'free')), txt)
    check('D1 ASCII', _ascii(txt))
    hc = jlib.dataset_history(lib, paths[1], correlations=True)
    r = jA.result
    vn = list(r.var_names)
    i, j = vn.index('d1_b'), vn.index('a')
    want = r.covar[i, j] / np.sqrt(r.covar[i, i] * r.covar[j, j])
    got = (hc.correlations or {}).get(('b', 'a', iA))
    check('D1 correlation b~a in A from covar', got is not None
          and abs(got - want) <= 1e-12 * abs(want), '%r %r' % (got, want))
    check('D1 correlations only of free rows with shared rows',
          set(k[2] for k in hc.correlations) == {iA, iW}
          and all(k[:2] == ('b', 'a') for k in hc.correlations), repr(hc.correlations))
    tc = jlib.format_dataset_history(hc)
    check('D1 correlations printed when asked', 'correlation' in tc.lower()
          and ('%+.3f' % want) in tc, tc)
    check('D1 correlations ASCII', _ascii(tc))
    hc.correlations[('b', 'a', iA)] = -0.95
    check('D1 |r| > 0.9 flagged', '-0.950*' in jlib.format_dataset_history(hc))
    # reference and ids
    h2 = jlib.dataset_history(lib, paths[1], ids=[iW, iA, iB], reference=iW)
    check('D1 reference=: the full-window fits are now the odd ones',
          h2.ids == [iW, iA, iB] and h2.comparable[iW] is None
          and bool(h2.comparable[iA]) and h2.quality[iA] is None, repr(h2.comparable))
    # a DatasetRef finds the same entries; a dataset absent from a fit
    h3 = jlib.dataset_history(lib, lib.get(iA).datasets[3])
    check('D1 D3 by DatasetRef: only A and W', h3.ids == [iA, iW], repr(h3.ids))
    check('D1 containing', lib.containing(paths[3]) == [iA, iW]
          and lib.containing(paths[1]) == [iA, iB, iC, iW])
    # rows follow the model's order, not the master order (shared masters come first)
    import joint_fit_compare as jcmp
    from Joint_Fit_Routines import JointFit
    lib_b = jlib.FitLibrary(None)
    jb2, _p = files_jf(2, share='b', folder=os.path.dirname(paths[0]))
    fit(jb2)
    ib2 = lib_b.add(jb2, 'b shared')
    check('D1 precondition: local_map lists b first', list(lib_b.get(ib2).local_map[1])
          == ['b', 'a'], repr(lib_b.get(ib2).local_map))
    check('D1 rows in model order', jlib.dataset_history(lib_b, paths[1]).rows == ['a', 'b'])
    # a diff lines datasets up by identity, not position: D1 then D0
    jr = JointFit()
    for k, p in enumerate((paths[1], paths[0])):
        curves, _, _ = jdio.read_data_file(p)
        d = next(iter(curves.values()))
        jr.add_dataset('%d<>%s' % (k, p), funcClass=Line, x=d['x'], y=d['y'], yerr=d['yerr'])
    jr.build_master_params()
    for k in jr.master_params:
        jr.master_params[k].vary = True
    fit(jr)
    iR = lib.add(jr, 'reversed')
    pd = jlib.format_param_diff(lib, iA, iR)
    rr = jr.result.params
    ca = '%.6g +- %.2g [free]' % (pa['d0_b'].value, pa['d0_b'].stderr)
    cr = '%.6g +- %.2g [free]' % (rr['d1_b'].value, rr['d1_b'].stderr)
    check('D1 diff pairs D0 of A with D0 of the reversed fit (its position 1)',
          any(ln.lstrip().startswith('0<>D0.txt') and ca in ln and ln.endswith(cr)
              for ln in pd.splitlines()), pd)
    check('D1 diff lists the datasets only A has', 'only in A: 2<>D2.txt, 3<>D3.txt' in pd,
          pd)
    # a share group over other datasets: ~shared
    jg, _p = files_jf(4, share=None, folder=os.path.dirname(paths[0]))
    jg.build_master_params(groups=[jg.share_within('a', [0, 1])])
    for k in jg.master_params:
        jg.master_params[k].vary = True
    fit(jg)
    iG = lib.add(jg, 'a on D0, D1')
    check('D1 differences: a shared over a subgroup', jcmp._differences(lib, iA, iG)
          == ['~shared: a', '-shared: a'], repr(jcmp._differences(lib, iA, iG)))
    # an edited file is another dataset (identity = path + file_hash)
    write_data(paths[3], X, A_TRUE * X, E * np.ones_like(X))
    check('D1 containing: an edited file matches nothing', lib.containing(paths[3]) == [])
    he = jlib.dataset_history(lib, paths[3])
    check('D1 history of an unknown dataset is empty and says so',
          he.ids == [] and 'no entry' in jlib.format_dataset_history(he))


def test_d1b_same_file_twice():                 # two datasets on one file stay apart
    import joint_fit_library as jlib
    from Joint_Fit_Routines import JointFit
    data = _lfolder(os.path.join('D1b', 'data'))
    _jf, paths = files_jf(2, folder=data)
    jf = JointFit()
    for i, p in enumerate((paths[0], paths[1], paths[1])):
        curves, _, _ = jdio.read_data_file(p)
        d = next(iter(curves.values()))
        jf.add_dataset('%d<>%s' % (i, p), funcClass=Line, x=d['x'], y=d['y'], yerr=d['yerr'])
    jf.build_master_params(groups=[jf.share_all('a')])
    for k in jf.master_params:
        jf.master_params[k].vary = True
    jf.master_params['d2_b'].value = 0.25
    jf.master_params['d2_b'].vary = False
    fit(jf)
    lib = jlib.FitLibrary(os.path.join(_lfolder('D1b'), 'd.jfits'))
    i = lib.add(jf, 'twice')
    refs = lib.get(i).datasets
    check('D1b setup: second D1 embedded with the same file_hash',
          refs[2].embedded and refs[2].file_hash == refs[1].file_hash, repr(refs))
    check('D1b containing lists the entry once', lib.containing(paths[1]) == [i])
    h = jlib.dataset_history(lib, paths[1])
    check('D1b two columns, one per dataset', len(h.ids) == 2 and len(set(h.ids)) == 2,
          repr(h.ids))
    check('D1b each column keeps its own b', len(h.ids) == 2
          and sorted(h.cells[('b', c)][2] for c in h.ids) == ['fixed', 'free']
          and {h.cells[('b', c)][0] for c in h.ids}
          == {jf.result.params['d1_b'].value, 0.25}, repr(h.cells))
    txt = jlib.format_dataset_history(h)
    check('D1b both shown', '0.25 ' in txt and ('%.6g' % jf.result.params['d1_b'].value) in txt
          and _ascii(txt), txt)
    pd = jlib.format_param_diff(lib, i, i)
    check('D1b diff keeps both b rows',
          ('0.25 [fixed]' in pd) and ('%.6g' % jf.result.params['d1_b'].value) in pd, pd)


def _two_window_jf(paths, order):
    """D0, then D1 twice at the windows ``order`` ('full' / 'low'); fitted."""
    from Joint_Fit_Routines import JointFit
    jf = JointFit()
    for k, p in enumerate((paths[0], paths[1], paths[1])):
        curves, _, _ = jdio.read_data_file(p)
        d = next(iter(curves.values()))
        jf.add_dataset('%d<>%s' % (k, p), funcClass=Line, x=d['x'], y=d['y'], yerr=d['yerr'])
    jf.build_master_params(groups=[jf.share_all('a')])
    for k in jf.master_params:
        jf.master_params[k].vary = True
    win = {'full': (X[0], X[-1]), 'low': (X[0], X[20])}
    fit(jf, ranges={1: win[order[0]], 2: win[order[1]]})
    return jf


def test_c3_fix_round1():                        # Task 10 fix round 1
    import dataclasses as dc
    import joint_fit_library as jlib
    import joint_fit_compare as jcmp
    data = _lfolder(os.path.join('C3', 'data'))
    lib = jlib.FitLibrary(None)
    # 1. fixing a shared parameter is a difference, and is shown
    jr, paths = files_jf(3, folder=data)
    fit(jr)
    ir = lib.add(jr, 'a shared free')
    jx, _p = files_jf(3, folder=data)
    jx.master_params['a'].vary = False
    jx.master_params['a'].value = A_TRUE
    fit(jx)
    ix = lib.add(jx, 'a shared fixed')
    check('C3 precondition: param_state unchanged (shared(3))',
          lib.get(ix).param_state['a'] == 'shared(3)' and not lib.get(ix).params['a']['vary'])
    check('C3 fixing a shared a: +fixed: a', jcmp._differences(lib, ir, ix) == ['+fixed: a'],
          repr(jcmp._differences(lib, ir, ix)))
    check('C3 the reverse: -fixed: a', jcmp._differences(lib, ix, ir) == ['-fixed: a'],
          repr(jcmp._differences(lib, ix, ir)))
    t = jlib.format_library_table(lib)
    check('C3 the table shows it', '+fixed: a' in _row(t, ' a shared fixed '), t)
    h = jlib.dataset_history(lib, paths[1])
    check('C3 history cell state', h.cells[('a', ix)][2] == 'shared(3), fixed'
          and h.cells[('a', ir)][2] == 'shared(3)', repr(h.cells))
    ht = jlib.format_dataset_history(h)
    check('C3 history text: fixed marker, no +-', ('%.6g [shared(3), fixed]' % A_TRUE) in ht,
          ht)
    pd = jlib.format_param_diff(lib, ir, ix)
    check('C3 diff text: fixed marker', ('%.6g [shared(3), fixed]' % A_TRUE) in pd, pd)
    # 2. one file at two windows in both entries, in opposite orders
    j1 = _two_window_jf(paths, ('full', 'low'))
    i1 = lib.add(j1, 'full then low')
    j2 = _two_window_jf(paths, ('low', 'full'))
    i2 = lib.add(j2, 'low then full')
    r1, r2 = lib.get(i1), lib.get(i2)
    check('C3 precondition: the windows differ by position',
          r1.key['datasets'][1]['window'] == r2.key['datasets'][2]['window']
          != r2.key['datasets'][1]['window'], repr(r1.key['datasets']))
    check('C3 pairing by window', jcmp._pair(lib, r1, r2) == {0: 0, 1: 2, 2: 1},
          repr(jcmp._pair(lib, r1, r2)))
    p1, p2 = j1.result.params, j2.result.params
    ca = '%.6g +- %.2g [free]' % (p1['d1_b'].value, p1['d1_b'].stderr)
    cb = '%.6g +- %.2g [free]' % (p2['d2_b'].value, p2['d2_b'].stderr)
    pd2 = jlib.format_param_diff(lib, i1, i2)
    check('C3 the full-window b lines up with the full-window b',
          any(ca in ln and ln.endswith(cb) for ln in pd2.splitlines()), pd2)
    # 3. a failing differences read degrades to 'could not be compared'
    orig = jcmp._differences

    def boom(lib_, a, b):
        if b == ix:
            raise RuntimeError('boom')
        return orig(lib_, a, b)
    jcmp._differences = boom
    try:
        t3 = jlib.format_library_table(lib, ids=[ir, ix])
    finally:
        jcmp._differences = orig
    tail = t3.split('could not be compared:')[-1]
    check('C3 differences failure: listed, not ranked', 'could not be compared:' in t3
          and 'a shared fixed (saved): differences could not be read (RuntimeError: boom)'
          in tail and ' a shared fixed ' not in t3.split('could not be compared:')[0], t3)
    osnap = lib.snapshot
    lib.snapshot = lambda eid: (_ for _ in ()).throw(OSError('gone')) if eid == ir \
        else osnap(eid)
    try:
        jlib.format_library_table(lib, ids=[ir, ix])
        msg = None
    except ValueError as e:
        msg = str(e)
    finally:
        del lib.snapshot
    check('C3 reference snapshot failure: a clear error', msg is not None
          and "reference entry 'a shared free'" in msg and 'OSError: gone' in msg, repr(msg))
    # 4. a None value; a NaN Delta
    check('C3 None value renders as -', jcmp._cell({'value': None, 'stderr': None}, 'free')
          == '-' and jcmp._cell({'value': None}, None) == '-')
    ocmp = jfst.compare_fits

    def nan_cmp(a, b):
        c = ocmp(a, b)
        return dc.replace(c, sum_d=float('nan')) if b is lib.snapshot(ix) or \
            np.array_equal(b.z, lib.snapshot(ix).z) else c
    jfst.compare_fits = nan_cmp
    try:
        t4 = jlib.format_library_table(lib, ids=[ir, ix, i1])
    finally:
        jfst.compare_fits = ocmp
    head4, _s, tail4 = t4.partition('could not be compared:')
    check('C3 NaN Delta: not ranked, reported', ' a shared fixed ' not in head4
          and 'a shared fixed (saved): Delta is not finite (nan)' in tail4, t4)


# ---------------------------------------------------------------------- V --
def local_values(jf, k):
    """``{local: value}`` of dataset ``k`` of ``jf``, read through ``param_map`` (from
    the fit result when there is one: perform_fit never updates master_params)."""
    P = jf.result.params if getattr(jf, 'result', None) is not None else jf.master_params
    return {lk: P[mk].value for mk, eps in jf.param_map.items()
            for (i, lk) in eps if i == k}


def local_values_of(state, jf, k):
    """``local_values`` read off a ``master_state`` dict taken earlier."""
    return {lk: state[mk][0] for mk, eps in jf.param_map.items() for (i, lk) in eps if i == k}


def settings_of(state):
    """``master_state`` without the values: ``{k: (vary, min, max, expr)}``."""
    return {k: v[1:] for k, v in state.items()}


def master_of(jf, k, lk):
    return next(mk for mk, eps in jf.param_map.items() if (k, lk) in eps)


def fix_b_on(jf, k):
    """``vary=False`` on dataset ``k``'s ``b`` master."""
    jf.master_params[master_of(jf, k, 'b')].vary = False


def write_par(path, func, rows, category=''):
    """A stock .par as xmodfit.saveParameters writes it; ``rows`` are
    ``(name, value, fit, min, max, expr)``."""
    with open(path, 'w') as fh:
        fh.write('#File saved on Thu Dec  3 12:00:00 2026\n')
        fh.write('#Category: %s\n#Function: %s\n' % (category, func))
        fh.write('#Xrange=np.linspace(0.1, 2.0, 40)\n#Fit Range=0.1:2.0\n')
        fh.write('#Fit Method=leastsq\n#Fit Scale=Linear\n#Fit Iterations=1000\n')
        fh.write('#Fixed Parameters:\n#param\tvalue\n')
        fh.write('#Single fitting parameters:\n#param\tvalue\tfit\tmin\tmax\texpr\tbrute_step\n')
        for r in rows:
            fh.write('%s\t%r\t%d\t%r\t%r\t%s\tNone\n' % (r[0], float(r[1]), r[2], float(r[3]),
                                                       float(r[4]), r[5]))
    return path


def _v_lib(name, nds=3, share='a', fix=None, make_model=None):
    """A library in TMP/<name> holding one fitted files_jf fit ('src')."""
    import joint_fit_library as jlib
    base = _lfolder(name)
    data = _lfolder(os.path.join(name, 'data'))
    lib = jlib.FitLibrary(os.path.join(base, 'v.jfits'))
    src, paths = files_jf(nds, share=share, folder=data, make_model=make_model)
    if fix:
        fix(src)
    fit(src)
    return lib, lib.add(src, 'src'), src, paths, data


def test_v1_values_only():                      # T-V1
    import joint_fit_values as jval
    lib, i, src, paths, data = _v_lib('V1')
    tgt, tpaths = files_jf(4, share=None, folder=data)    # the same D0..D2 plus a new D3
    check('V1 precondition: same files', tpaths[:3] == paths)
    fix_b_on(tgt, 1)
    before = master_state(tgt); groups_before = groups_of_jf(tgt)
    tgt.result = object(); tgt.last_snapshot = object()   # as after a fit
    vs = jval.values_from_entry(lib, i)
    check('V1 source: one per dataset, a shared', len(vs.datasets) == 3
          and set(vs.shared) == {'a'} and vs.datasets[1][1] == '1<>D1.txt'
          and vs.datasets[1][2] == 'Line'
          and vs.datasets[1][3]['b'].value == src.result.params['d1_b'].value
          and vs.shared['a'].value == src.result.params['a'].value, repr(vs.datasets[1]))
    r = jval.apply_values(vs, tgt)
    check('V1 matched datasets copied', all(local_values(tgt, k) == local_values(src, k)
                                            for k in range(3)),
          repr([local_values(tgt, k) for k in range(3)]))
    check('V1 new dataset untouched', local_values(tgt, 3) == local_values_of(before, tgt, 3))
    check('V1 settings kept', settings_of(master_state(tgt)) == settings_of(before))
    check('V1 b on dataset 1 still fixed, value copied',
          tgt.master_params['d1_b'].vary is False
          and tgt.master_params['d1_b'].value == src.result.params['d1_b'].value)
    check('V1 sharing kept', groups_of_jf(tgt) == groups_before)
    check('V1 unmatched listed', r.unmatched == [tgt.objectives[3]['name']], repr(r.unmatched))
    check('V1 result cleared', tgt.result is None and tgt.last_snapshot is None)
    check('V1 pushed to the models', all(
        tgt.objectives[k]['func'].params['b'].value == tgt.master_params['d%d_b' % k].value
        and tgt.objectives[k]['func'].b == tgt.master_params['d%d_b' % k].value
        for k in range(4)))
    check('V1 copied lists every written key', sorted((n, k) for (n, k, _o, _n) in r.copied)
          == sorted((tgt.objectives[k]['name'], lk) for k in range(3) for lk in ('a', 'b'))
          and not r.skipped and not r.clipped, repr(r))
    old_new = {(n, k): (o, nw) for (n, k, o, nw) in r.copied}
    check('V1 copied old and new', old_new.get((tgt.objectives[0]['name'], 'b'))
          == (before['d0_b'][0], src.result.params['d0_b'].value), repr(old_new))
    jval.apply_values(jval.values_from_entry(lib, i), tgt,
                      dataset_map={tgt.objectives[3]['name']: 0})
    check('V1 dataset_map', local_values(tgt, 3) == local_values(src, 0))
    # an identity tuple names a source dataset too
    r2 = jval.apply_values(vs, tgt, dataset_map={tgt.objectives[3]['name']: vs.datasets[2][0]})
    check('V1 dataset_map by identity', local_values(tgt, 3) == local_values(src, 2)
          and not r2.unmatched)
    for bad in ({tgt.objectives[3]['name']: 7}, {'nope': 0}):
        try:
            jval.apply_values(vs, tgt, dataset_map=bad)
            check('V1 bad dataset_map refused %r' % list(bad.values()), False)
        except ValueError as e:
            check('V1 bad dataset_map refused %r' % list(bad.values()),
                  '1<>D1.txt' in str(e) or '3<>D3.txt' in str(e), str(e))
    # a datasets in another folder are other datasets
    tgt3, _p = files_jf(2, share=None, folder=_lfolder(os.path.join('V1', 'other')))
    r3 = jval.apply_values(vs, tgt3)
    check('V1 other folder: unmatched', r3.unmatched == [o['name'] for o in tgt3.objectives]
          and not r3.copied, repr(r3.unmatched))
    # a source read from the entry's .jpar
    vj = jval.values_from_jpar(lib._file(i, '.jpar'))
    check('V1 values_from_jpar = values_from_entry (identity, values, shared)',
          [d[0] for d in vj.datasets] == [d[0] for d in vs.datasets]
          and [d[1] for d in vj.datasets] == [d[1] for d in vs.datasets]
          and [d[3]['b'].value for d in vj.datasets] == [d[3]['b'].value for d in vs.datasets]
          and set(vj.shared) == {'a'} and vj.shared['a'].value == vs.shared['a'].value,
          repr([d[:2] for d in vj.datasets]) + repr([d[:2] for d in vs.datasets]))
    # a JointFitSpec target (before compile); an edited file is not the same dataset
    tgt2, _p = files_jf(3, share=None, folder=data)
    spec = spec_for(tgt2, paths)
    _rewrite_y(paths[2], 0.25)
    rs = jval.apply_values(vj, spec)
    check('V1 spec target: models written', all(
        spec.datasets[k].model.params['b'].value == src.result.params['d%d_b' % k].value
        and spec.datasets[k].model.b == src.result.params['d%d_b' % k].value
        for k in range(2)), repr(rs))
    check('V1 spec target: the edited D2 is unmatched', rs.unmatched == [spec.datasets[2].name],
          repr(rs.unmatched))


def test_v2_with_settings():                    # T-V2
    import joint_fit_values as jval

    def fixb(jf):
        jf.master_params['d0_b'].set(vary=False, min=-1.0, max=1.0)
    lib, i, src, paths, data = _v_lib('V2', nds=2, fix=fixb)
    vs = jval.values_from_entry(lib, i)
    st = vs.datasets[0][3]['b']
    check('V2 source state', (st.vary, st.min, st.max) == (False, -1.0, 1.0), repr(st))
    t1, _p = files_jf(2, share='a', folder=data)
    jval.apply_values(vs, t1)
    p = t1.master_params['d0_b']
    check('V2 values only: settings not copied', (p.vary, p.min, p.max) == (True, -np.inf, np.inf)
          and p.value == src.result.params['d0_b'].value)
    t2, _p = files_jf(2, share='a', folder=data)
    r = jval.apply_values(vs, t2, settings=True)
    p = t2.master_params['d0_b']
    lp = t2.objectives[0]['func'].params['b']
    check('V2 with settings: copied', (p.vary, p.min, p.max) == (False, -1.0, 1.0)
          and p.value == src.result.params['d0_b'].value, repr(p))
    check('V2 with settings: local bounds follow', (lp.min, lp.max) == (-1.0, 1.0))
    check('V2 report says values plus settings', r.settings is True
          and jval.format_apply_report(r).startswith('values plus settings:'),
          jval.format_apply_report(r))
    # a .par source with expressions, onto a model (an individual fit)
    pp = write_par(os.path.join(data, 'e.par'), 'Line',
                   [('a', 2.5, 1, -10, 10, 'None'), ('b', 0.7, 1, -5, 5, 'zz*2')])
    vp = jval.values_from_par(pp)
    check('V2 values_from_par: one dataset, no identity', len(vp.datasets) == 1
          and vp.datasets[0][0] == (None, None) and vp.datasets[0][2] == 'Line'
          and vp.datasets[0][3]['b'].expr == 'zz*2' and vp.datasets[0][3]['a'].min == -10.0
          and vp.datasets[0][3]['a'].expr is None, repr(vp))
    m = Line(x=X)
    r = jval.apply_values(vp, m, settings=True)
    sk = [s for s in r.skipped if s[1] == 'b']
    check('V2 unknown expr skipped, naming zz', len(sk) == 1 and 'zz' in sk[0][2]
          and m.params['b'].expr is None, repr(r.skipped))
    check('V2 the rest of b and a copied', m.params['b'].value == 0.7 and m.b == 0.7
          and (m.params['a'].value, m.params['a'].min, m.params['a'].max, m.params['a'].vary)
          == (2.5, -10.0, 10.0, True) and m.a == 2.5)
    pp2 = write_par(os.path.join(data, 'e2.par'), 'Line',
                    [('a', 2.5, 1, -10, 10, 'None'), ('b', 0.7, 1, -5, 5, 'a*0.5')])
    m = Line(x=X)
    r = jval.apply_values(jval.values_from_par(pp2), m, settings=True)
    check('V2 a known expr is copied', m.params['b'].expr == 'a*0.5'
          and abs(m.params['b'].value - 1.25) < 1e-12 and not r.skipped, repr(r.skipped))
    m = Line(x=X)
    m.params['b'].set(expr='a*3')
    r = jval.apply_values(jval.values_from_par(pp2), m)
    check('V2 values only: the target expression is kept', m.params['b'].expr == 'a*3'
          and any(s[1] == 'b' and 'expression' in s[2] for s in r.skipped), repr(r.skipped))
    m = Line(x=X)
    jval.apply_values(jval.values_from_par(pp2), m)
    check('V2 values only: no expression or bound copied', m.params['b'].expr is None
          and m.params['b'].value == 0.7 and m.params['a'].min == -np.inf)
    # an expression between masters, on a JointFit
    t3, _p = files_jf(2, share='a', folder=data)
    t4, _p = files_jf(2, share='a', folder=data)
    t3.master_params['d1_b'].set(expr='d0_b + 0.01')
    fit(t3)
    i3 = lib.add(t3, 'expr')
    r = jval.apply_values(jval.values_from_entry(lib, i3), t4, settings=True)
    check('V2 master expression copied with settings', t4.master_params['d1_b'].expr
          == 'd0_b + 0.01' and not r.skipped, repr(r.skipped))


def test_v3_individual():                       # T-V3
    import joint_fit_values as jval
    lib, i, src, paths, data = _v_lib('V3')
    vs = jval.values_from_entry(lib, i)
    m = Line(x=X)
    jval.apply_values(vs, m, dataset_map=1)
    check('V3 model target', m.params['b'].value == src.result.params['d1_b'].value
          and m.params['a'].value == src.result.params['a'].value and m.b == m.params['b'].value)
    try:
        jval.apply_values(vs, Line(x=X))
        check('V3 several source datasets need a choice', False)
    except ValueError as e:
        check('V3 several source datasets need a choice', '0<>D0.txt' in str(e)
              and '2<>D2.txt' in str(e), str(e))
    p = os.path.join(TMP, 'd1.par')
    notes = jval.export_par(lib, i, paths[1], p, classes=CLASSES)
    par = jio.parse_par(open(p).read())
    m2 = Line(x=X)
    jio.apply_block(m2, par['fixed'], par['sfit'], par['mfit'])
    check('V3 same values both ways', m.params['b'].value == m2.params['b'].value
          and m.params['a'].value == m2.params['a'].value and not notes, repr(notes))
    with open(p) as fh:
        lines = fh.readlines()
    check('V3 header as loadParameters reads it', lines[0].startswith('#File saved on')
          and lines[1].split(': ')[1].strip() == '' and lines[2].split(': ')[1].strip() == 'Line'
          and '#Fixed Parameters:\n' in lines and '#Single fitting parameters:\n' in lines
          and lines[lines.index('#Fixed Parameters:\n') + 1] == '#param\tvalue\n'
          and lines[lines.index('#Single fitting parameters:\n') + 1]
          == '#param\tvalue\tfit\tmin\tmax\texpr\tbrute_step\n'
          and par['xrange'] == 'np.linspace(0.1, 2.0, 40)'
          and par['settings'] == {'fit_range': '0.1:2.0', 'fit_method': 'leastsq',
                                  'fit_scale': 'Linear', 'fit_iterations': '1000'},
          ''.join(lines))
    check('V3 seven fields per parameter line', len(par['sfit']) == 2
          and all(len(ln.split('\t')) == 7 for ln in par['sfit']), repr(par['sfit']))
    p2 = os.path.join(TMP, 'd1b.par')
    notes2 = jval.export_par(lib, i, 1, p2)        # by position; Line is not under Functions
    with open(p2) as fh:
        t2 = fh.read().splitlines()[1:]
    with open(p) as fh:
        t1 = fh.read().splitlines()[1:]
    check('V3 export degrades to the stored lines', t2 == t1 and len(notes2) == 1
          and 'Line' in notes2[0], repr(notes2))
    m3 = Line(x=X)
    r = jval.apply_values(jval.values_from_par(p), m3)
    check('V3 one-dataset source needs no choice', m3.params['b'].value == m.params['b'].value
          and not r.unmatched)
    try:
        jval.export_par(lib, i, os.path.join(data, 'nothere.txt'), p2)
        check('V3 export of a dataset not in the entry refused', False)
    except ValueError as e:
        check('V3 export of a dataset not in the entry refused', '0<>D0.txt' in str(e), str(e))


def test_v4_edge_cases():                       # T-V4
    import joint_fit_values as jval
    lib, i, src, paths, data = _v_lib('V4', nds=2)
    vs = jval.values_from_entry(lib, i)
    b0, b1 = src.result.params['d0_b'].value, src.result.params['d1_b'].value
    tgt, _p = files_jf(2, share='b', folder=data)
    r = jval.apply_values(vs, tgt)
    check('V4 shared b takes the first value', tgt.master_params['b'].value == b0
          and all(o['func'].params['b'].value == b0 for o in tgt.objectives))
    check('V4 notes list both values', any(jval._num(b0) in n and jval._num(b1) in n
                                           for n in r.notes), repr(r.notes))
    check('V4 shared copy reported once', [c for c in r.copied if c[1] == 'b']
          == [('shared', 'b', 0.0, b0)], repr(r.copied))
    t5, _p = files_jf(2, share=None, folder=data)
    spec = spec_for(t5, paths)
    spec.set_shared('b')
    r = jval.apply_values(vs, spec)
    check('V4 spec share group: every endpoint takes the first value',
          [e.model.params['b'].value for e in spec.datasets] == [b0, b0]
          and [e.model.b for e in spec.datasets] == [b0, b0]
          and any(jval._num(b1) in n for n in r.notes), repr(r.notes))
    tgt, _p = files_jf(2, share='a', folder=data)
    tgt.master_params['d0_b'].set(min=-1.0, max=0.1)
    r = jval.apply_values(vs, tgt)
    check('V4 clipped named', len(r.clipped) == 1 and r.clipped[0][:2]
          == (tgt.objectives[0]['name'], 'b') and r.clipped[0][2] == b0
          and r.clipped[0][3] == 0.1 and tuple(r.clipped[0][4:]) == (-1.0, 0.1), repr(r.clipped))
    check('V4 clipped value stored', tgt.master_params['d0_b'].value == 0.1)
    tgt, _p = files_jf(2, share='a', folder=data, make_model=lambda k: Cubic(x=X))
    r = jval.apply_values(vs, tgt)
    sk = sorted((n, k) for (n, k, _w) in r.skipped)
    check('V4 keys only in the target skipped', sk == sorted(
        (o['name'], k) for o in tgt.objectives for k in ('c', 'd'))
          and all('not in the source' in w for (_n, _k, w) in r.skipped), repr(r.skipped))
    check('V4 classes differ noted', any('Line' in n and 'Cubic' in n for n in r.notes),
          repr(r.notes))
    lib2, ic, jc, _p2, _d2 = _v_lib('V4c', nds=2, make_model=lambda k: Cubic(x=X))
    m = Line(x=X)
    r = jval.apply_values(jval.values_from_entry(lib2, ic), m, dataset_map=0)
    check('V4 source keys the target lacks skipped', sorted(k for (_n, k, _w) in r.skipped)
          == ['c', 'd'] and all('not in the target' in w for (_n, _k, w) in r.skipped),
          repr(r.skipped))
    txt = jval.format_apply_report(r)
    check('V4 report text', _ascii(txt) and txt.splitlines()[0].startswith('values only:')
          and 'skipped:' in txt and 'not in the target' in txt, txt)
    tgt, _p = files_jf(3, share='a', folder=data)
    tgt.master_params['d1_b'].set(min=-1.0, max=0.1)
    r = jval.apply_values(vs, tgt)
    txt = jval.format_apply_report(r)
    check('V4 report sections', _ascii(txt) and 'copied:' in txt and 'clipped:' in txt
          and 'unmatched' in txt and '2<>D2.txt' in txt and '1<>D1.txt' in txt
          and data not in txt, txt)


def jf_from_paths(paths, share='a'):
    """A JointFit over the data files ``paths`` in that order, named like files_jf."""
    from Joint_Fit_Routines import JointFit
    jf = JointFit()
    for i, p in enumerate(paths):
        curves, _, _ = jdio.read_data_file(p)
        d = next(iter(curves.values()))
        jf.add_dataset('%d<>%s' % (i, p), funcClass=Line, x=d['x'], y=d['y'], yerr=d['yerr'])
    jf.build_master_params(groups=[jf.share_all(share)] if share else None)
    for k in jf.master_params:
        jf.master_params[k].vary = True
    return jf


def test_v5_fix_round1():                       # Task 11 fix round 1
    import joint_fit_values as jval

    def tie(jf):
        jf.master_params['d1_b'].set(expr='d0_b + 0.01')
    lib, i, src, paths, data = _v_lib('V5', nds=2, fix=tie)
    vs = jval.values_from_entry(lib, i)
    b0 = src.result.params['d0_b'].value
    check('V5 source masters', vs.masters == {'a': [(0, 'a'), (1, 'a')], 'd0_b': [(0, 'b')],
                                              'd1_b': [(1, 'b')]}, repr(vs.masters))
    # item 1: the same files in reversed order -- D1 is target 0, D0 target 1
    t = jf_from_paths([paths[1], paths[0]])
    r = jval.apply_values(vs, t, settings=True)
    check('V5 reordered: the expression ties the right dataset',
          t.master_params['d0_b'].expr == 'd1_b + 0.01' and t.master_params['d1_b'].expr is None
          and abs(t.master_params['d0_b'].value - (b0 + 0.01)) < 1e-12
          and not r.skipped, repr((t.master_params['d0_b'].expr, r.skipped)))
    # a dataset_map-mapped dataset: the expression follows the map
    other = write_data(os.path.join(data, 'D9.txt'), X, A_TRUE * X + 0.4, E * np.ones_like(X))
    t = jf_from_paths([other, paths[1]], share=None)
    r = jval.apply_values(vs, t, settings=True, dataset_map={t.objectives[0]['name']: 0})
    check('V5 mapped: d0_b becomes the mapped dataset\'s master',
          t.master_params['d1_b'].expr == 'd0_b + 0.01' and not r.skipped, repr(r.skipped))
    # a source dataset absent from the target: skipped and reported
    t = jf_from_paths([paths[1], other], share=None)
    r = jval.apply_values(vs, t, settings=True)
    sk = [s for s in r.skipped if 'expression' in s[2]]
    check('V5 absent dataset: expression skipped, naming d0_b',
          t.master_params['d0_b'].expr is None and len(sk) == 1 and 'd0_b' in sk[0][2]
          and sk[0][:2] == (t.objectives[0]['name'], 'b')
          and 'no parameter of a matched target dataset' in sk[0][2], repr(r.skipped))
    # a shared source master over matched endpoints with different target masters
    def tie_a(jf):
        jf.master_params['d1_b'].set(expr='a * 0.1')
    lib2, i2, _s, paths2, data2 = _v_lib('V5b', nds=2, fix=tie_a)
    t = jf_from_paths(paths2, share=None)
    r = jval.apply_values(jval.values_from_entry(lib2, i2), t, settings=True)
    sk = [s for s in r.skipped if 'expression' in s[2]]
    check('V5 shared source master, two target masters: skipped',
          t.master_params['d1_b'].expr is None and len(sk) == 1
          and 'several target parameters (d0_a, d1_a)' in sk[0][2], repr(r.skipped))
    t = jf_from_paths(paths2, share='a')
    r = jval.apply_values(jval.values_from_entry(lib2, i2), t, settings=True)
    check('V5 shared source master, one target master: copied',
          t.master_params['d1_b'].expr == 'a * 0.1' and not r.skipped, repr(r.skipped))
    # spec and model targets: names translate to the model's own keys
    sp = spec_for(jf_from_paths(paths2, share='a'), paths2)
    r = jval.apply_values(jval.values_from_entry(lib2, i2), sp, settings=True)
    check('V5 spec: own-dataset names translate', sp.datasets[1].model.params['b'].expr
          == 'a * 0.1' and not r.skipped, repr(r.skipped))
    m = Line(x=X)
    r = jval.apply_values(vs, m, settings=True, dataset_map=1)
    sk = [s for s in r.skipped if 'expression' in s[2]]
    check("V5 model: an unmatched dataset's parameter is skipped", m.params['b'].expr is None
          and len(sk) == 1 and 'd0_b' in sk[0][2]
          and 'no parameter of a matched target dataset' in sk[0][2],
          repr(r.skipped))
    sp = spec_for(jf_from_paths(paths, share='a'), paths)
    r = jval.apply_values(vs, sp, settings=True)
    sk = [s for s in r.skipped if 'expression' in s[2]]
    check("V5 spec: another dataset's parameter is skipped",
          sp.datasets[1].model.params['b'].expr is None and len(sk) == 1
          and 'another dataset' in sk[0][2], repr(r.skipped))
    # tokenised, not replaced: a name that contains another is left alone
    pp = write_par(os.path.join(data, 'tok.par'), 'Line',
                   [('a', 2.0, 1, -10, 10, 'None'), ('b', 0.5, 1, -5, 5, 'a+tan(a*0)')])
    t = jf_from_paths(paths2, share=None)
    r = jval.apply_values(jval.values_from_par(pp), t, settings=True,
                          dataset_map={t.objectives[1]['name']: 0})
    check('V5 .par local names become the masters of their dataset (rewritten at ast positions)',
          t.master_params['d1_b'].expr == 'd1_a+tan(d1_a*0)' and not r.skipped,
          repr((t.master_params['d1_b'].expr, r.skipped)))
    # item 2: last_diagnostics reset with the result
    t = jf_from_paths(paths)
    fit(t)
    check('V5 precondition: a fit has diagnostics', t.last_diagnostics is not None)
    jval.apply_values(vs, t)
    check('V5 last_diagnostics reset', t.result is None and t.last_snapshot is None
          and t.last_diagnostics is None)
    # item 3: a no-op apply leaves the result
    t = jf_from_paths([other, other])
    fit(t)
    res, snap, diag = t.result, t.last_snapshot, t.last_diagnostics
    r = jval.apply_values(vs, t)
    check('V5 nothing copied: the result is kept', not r.copied
          and len(r.unmatched) == 2 and t.result is res and t.last_snapshot is snap
          and t.last_diagnostics is diag)
    # item 4: spec share group, per-endpoint expression and bounds
    sp = spec_for(jf_from_paths(paths, share=None), paths)
    sp.set_shared('b')
    sp.datasets[1].model.params['b'].set(expr='a * 0.0 + 0.2')
    r = jval.apply_values(vs, sp)
    m0, m1 = sp.datasets[0].model, sp.datasets[1].model
    check('V5 group: an endpoint with an expression keeps it under values only',
          m1.params['b'].expr == 'a * 0.0 + 0.2' and m0.params['b'].value == b0
          and m0.b == b0 and any(s[:2] == (sp.datasets[1].name, 'b') for s in r.skipped),
          repr(r.skipped))
    sp = spec_for(jf_from_paths(paths, share=None), paths)
    sp.set_shared('b')
    sp.datasets[1].model.params['b'].set(min=-1.0, max=0.1)
    r = jval.apply_values(vs, sp)
    m1 = sp.datasets[1].model
    check('V5 group: clipping checked per endpoint', len(r.clipped) == 1
          and r.clipped[0][:2] == (sp.datasets[1].name, 'b') and r.clipped[0][3] == 0.1
          and m1.b == 0.1 and sp.datasets[0].model.b == b0, repr(r.clipped))
    # item 5: a dataset_map entry overridden by identity is noted
    t = jf_from_paths(paths)
    r = jval.apply_values(vs, t, dataset_map={t.objectives[0]['name']: 1})
    check('V5 ignored dataset_map entry noted', any('dataset_map entry 1 ignored' in n
                                                     and '0<>D0.txt' in n for n in r.notes)
          and local_values(t, 0)['b'] == b0, repr(r.notes))


# ---------------------------------------------------------------------- F --
# The final-review fix wave (spec 24 13.9): I1 (the covariance file's path is not part
# of the comparability key), M5 (adding an unrefitted reopened fit), C1 (spec_from_jpar
# does not bind a host dataset read on other columns).
def test_f1_cov_moved_comparable():             # final review I1
    import json
    import shutil
    import joint_fit_library as jlib
    import joint_fit_compare as jfc
    proj = _lfolder('F1')
    data = os.path.join(proj, 'data')
    os.makedirs(data)
    lib = jlib.FitLibrary(os.path.join(proj, 'p.jfits'))
    jf, paths = files_jf(2, cov=private_cov, folder=data)
    fit(jf)
    eid = lib.add(jf, 'orig')
    stored = lib.get(eid).key['datasets'][0]['cov']
    check('F1 the stored key still carries the covariance path (messages only)',
          stored is not None and os.path.isabs(str(stored[0])), repr(stored))
    proj2 = proj + '_moved'
    shutil.move(proj, proj2)                     # a collaborator unzips it elsewhere
    lib2 = jlib.FitLibrary(os.path.join(proj2, 'p.jfits'))
    jf2, rep = lib2.live(eid, classes=CLASSES)
    check('F1 moved: reopened with the result restored',
          jf2 is not None and jf2.result is not None, repr(getattr(rep, 'notes', rep)))
    if jf2 is None:
        return
    check('F1 moved: the covariance is read from the new place',
          all(os.path.normcase(o['cov'].source).startswith(os.path.normcase(proj2))
              for o in jf2.objectives))
    fit(jf2)
    msg = jfst._first_difference(lib2.get(eid).key, jfst.comparability_key(jf2.last_snapshot))
    check('F1 moved: the refit is comparable with the stored entry', msg is None, repr(msg))
    k = lib2.add(jf2, 'refit after move')
    check('F1 moved: compatible_with(entry) includes the refit',
          k in lib2.compatible_with(eid) and eid in lib2.compatible_with(k),
          (lib2.compatible_with(eid), lib2.compatible_with(k)))
    h = jfc.dataset_history(lib2, os.path.join(proj2, 'data', 'D0.txt'))
    check('F1 moved: the dataset history calls both columns comparable',
          len(h.comparable) == 2 and all(v is None for v in h.comparable.values()),
          h.comparable)
    # a changed covariance file is still refused, naming the content
    cp = os.path.join(proj2, 'data', 'D0.cov.json')
    doc = json.load(open(cp))
    doc['terms'][0]['cov'] = (2.0 * np.asarray(doc['terms'][0]['cov'])).tolist()
    json.dump(doc, open(cp, 'w'))
    jf3, _ = lib2.live(eid, classes=CLASSES)
    fit(jf3)
    msg = jfst._first_difference(lib2.get(eid).key, jfst.comparability_key(jf3.last_snapshot))
    check('F1 a changed covariance file is still refused (content)',
          msg is not None and 'covariance content differs' in msg, repr(msg))
    k3 = lib2.add(jf3, 'changed cov')
    check('F1 the changed-covariance refit is not compatible with the entry',
          k3 not in lib2.compatible_with(eid))
    # the mode is still compared
    import copy

    def with_cov(key, i, v):
        k2 = copy.deepcopy(key)
        c = list(k2['datasets'][0]['cov'])
        c[i] = v
        k2['datasets'][0]['cov'] = tuple(c)
        return k2
    ka = lib2.get(eid).key
    other = 'data' if ka['datasets'][0]['cov'][2] != 'data' else 'model'
    msg = jfst._first_difference(ka, with_cov(ka, 2, other))
    check('F1 a different covariance mode is still refused',
          msg is not None and 'covariance mode' in msg, repr(msg))
    kc = with_cov(ka, 0, 'somewhere/else.cov.json')
    check('F1 the covariance source alone is not compared',
          jfst._first_difference(ka, kc) is None)


def test_f2_add_unrefitted_reopen():           # final review M5
    import joint_fit_library as jlib
    base = _lfolder('F2')
    lib = jlib.FitLibrary(os.path.join(base, 'p.jfits'))
    jf, _paths = files_jf(2, folder=base)
    fit(jf)
    eid = lib.add(jf, 'orig')
    n0 = len(lib.list())
    jf2, rep = lib.live(eid, classes=CLASSES)
    check('F2 reopened with the result restored', jf2 is not None and jf2.result is not None
          and getattr(jf2.result, '_from_library', None) == eid, repr(rep))
    del lib.problems[:]
    k = lib.add(jf2, 'stored again')
    check('F2 adding the unrefitted reopened fit returns the existing id',
          k == eid and len(lib.list()) == n0 and lib.get(eid).name == 'orig',
          (k, eid, [s.name for s in lib.list()]))
    check('F2 ... with a note in problems naming the entry',
          any('already stored as' in p and 'orig' in p and eid in p for p in lib.problems),
          lib.problems)
    # another library does not have that entry: stored there as usual
    lib_b = jlib.FitLibrary(os.path.join(base, 'b.jfits'))
    kb = lib_b.add(jf2, 'copy in B')
    check('F2 another library stores it', kb != eid and len(lib_b.list()) == 1)
    # refitted: a new entry, started from the reopened one
    fit(jf2)
    k2 = lib.add(jf2, 'refit')
    check('F2 refitted: a new entry with the reopened entry as parent',
          k2 != eid and len(lib.list()) == n0 + 1 and lib.get(k2).parent == eid)
    # a changed snapshot with the stand-in result still on (values pushed, not refitted
    # through perform_fit): not the stored fit, so stored
    jf3, _ = lib.live(eid, classes=CLASSES)
    import dataclasses as dc
    jf3.last_snapshot = dc.replace(jf3.last_snapshot, chisqr=jf3.last_snapshot.chisqr + 1.0)
    k3 = lib.add(jf3, 'changed snapshot')
    check('F2 a changed snapshot is stored as a new entry', k3 not in (eid, k2))


def test_f3_host_columns():                     # final review C1 (headless half)
    import joint_fit_library as jlib
    base = _lfolder('F3')
    lib = jlib.FitLibrary(os.path.join(base, 'p.jfits'))
    jf, paths = files_jf(2, folder=base)
    fit(jf)
    names = [str(c) for c in jdio.read_data_file(paths[0])[1].columns]
    dflt = {'x': names[0], 'y': names[1], 'yerr': names[2]}
    noerr = {'x': names[0], 'y': names[1], 'yerr': None}
    eid = lib.add(jf, 'cols', sources={o['name']: {'path': p, 'columns': dict(dflt)}
                                       for o, p in zip(jf.objectives, paths)})
    text = lib._jpar(eid)
    check('F3 the entry records its columns', text.count('#Columns=') == 2, text[:300])
    host = {'0<>%s' % paths[0]: jdio.read_data_file(paths[0], dflt)[0],
            '1<>%s' % paths[1]: jdio.read_data_file(paths[1], noerr)[0]}
    hc = {'0<>%s' % paths[0]: dict(dflt), '1<>%s' % paths[1]: dict(noerr)}
    check('F3 same_columns', jio.same_columns(dflt, dict(dflt))
          and not jio.same_columns(dflt, noerr)
          and jio.same_columns(noerr, {'x': names[0], 'y': names[1], 'yerr': 'None'}))
    # the GUI switch: a host dataset on other columns is skipped, with the reason
    sp, _st, _d, rep = jio.spec_from_jpar(text, lib.path, classes=CLASSES, data=host, host_columns=hc,
                                          read_unmatched=False)
    check('F3 read_unmatched=False: the other-columns dataset is skipped, saying why',
          sp.dataset_names == ['0<>%s' % paths[0]] and len(rep.skipped) == 1
          and 'other columns' in rep.skipped[0][1] and names[2] in rep.skipped[0][1],
          (sp.dataset_names, rep.skipped))
    # scripts: the file is read with the stored columns under a fresh name, noted
    sp, _st, d2, rep = jio.spec_from_jpar(text, lib.path, classes=CLASSES, data=host, host_columns=hc)
    n1 = sp.dataset_names[1] if len(sp.dataset_names) == 2 else None
    check('F3 read_unmatched=True: read from disk on the stored columns, noted',
          n1 is not None and n1 not in host and np.array_equal(
              d2[n1][names[1]]['yerr'], jdio.read_data_file(paths[1], dflt)[0][names[1]]['yerr'])
          and any('other columns' in n for n in rep.notes), (sp.dataset_names, rep.notes))
    # a second copy of the file on the stored columns is the one bound
    host2 = dict(host)
    host2['2<>%s' % paths[1]] = jdio.read_data_file(paths[1], dflt)[0]
    hc2 = dict(hc)
    hc2['2<>%s' % paths[1]] = dict(dflt)
    sp, _st, _d, rep = jio.spec_from_jpar(text, lib.path, classes=CLASSES, data=host2, host_columns=hc2,
                                          read_unmatched=False)
    check('F3 the loaded copy on the stored columns is bound',
          sp.dataset_names == ['0<>%s' % paths[0], '2<>%s' % paths[1]] and not rep.skipped,
          (sp.dataset_names, rep.skipped))
    # no host_columns: bound as before (scripts that pass only data)
    sp, _st, _d, rep = jio.spec_from_jpar(text, lib.path, classes=CLASSES, data=host, read_unmatched=False)
    check('F3 without host_columns the host key is bound as before',
          sp.dataset_names == list(host), sp.dataset_names)
    # live passes them through
    jf2, rep2 = lib.live(eid, data=host, classes=CLASSES, host_columns=hc)
    check('F3 live(host_columns=): the reopened fit uses the stored columns and reproduces',
          jf2 is not None and jf2.result is not None
          and np.array_equal(np.asarray(jf2.objectives[1]['yerr']),
                             np.asarray(jf.objectives[1]['yerr'])),
          None if jf2 is None else rep2.notes)


def test_o1_optional_terms():                   # spec 27 3.3, Review Focus 3 (doc 28 T2)
    """A 2-dataset joint fit on on_ref (between_scan applied, so promoted), stored in a
    FitLibrary file-backed and with the covariance embedded, and file-backed with the
    'none' policy: each reopens live with a passing reproduction check; the embedded
    record keeps optional_offered and optional_policy."""
    import dataclasses
    import joint_fit_library as jlib
    from Joint_Fit_Routines import JointFit
    from validate_covariance import ON_REF, C10_NOTE, _c10_data, _c10_line
    names = lambda d: [t.name for t in d.terms]
    for label, pol, embed in (('file-backed', 'applied', False), ('embedded', 'applied', True),
                              ('file-backed none', 'none', False)):
        base = _lfolder(os.path.join('O1', label.replace(' ', '_')))
        x, y, s, paths = _c10_data(base)
        jf = JointFit()
        for i, p in enumerate(paths):
            c = cc.load_covariance(ON_REF, optional=pol)
            if embed:
                c = dataclasses.replace(c, source='')
            jf.add_dataset('%d<>%s' % (i, p), func=_c10_line(x), x=x, y=y, yerr=s, cov=c)
        jf.build_master_params()
        for k in jf.master_params:
            jf.master_params[k].vary = True
        jf.perform_fit(x[0], x[-1], fit_scale='Linear', fit_method='leastsq')
        lib = jlib.FitLibrary(os.path.join(base, 'o.jfits'))
        i = lib.add(jf, 'x')
        jt = lib._jpar(i)
        check('O1 %s: .jpar #Cov / #EmbeddedCov / #CovOptional lines' % label,
              (jt.count('#EmbeddedCov:') == 2 and '#Cov: ' not in jt) if embed
              else (jt.count('#Cov: ') == 2 and '#EmbeddedCov' not in jt
                    and jt.count('#CovOptional: %s\n' % pol) == 2),
              [l for l in jt.splitlines() if 'Cov' in l])
        if embed:
            emb = lib.embedded(i)
            got = [v.get('cov') for v in emb.values()]
            check('O1 embedded record keeps optional_offered, optional_policy, both terms',
                  len(got) == 2 and all(
                      g is not None and g.optional_policy == 'applied'
                      and g.optional_offered == jf.objectives[0]['cov'].optional_offered
                      and names(g) == ['stitch', 'between_scan'] for g in got),
                  str([(getattr(g, 'optional_policy', None), getattr(g, 'optional_offered', None))
                       for g in got]))
        jf2, rep = lib.live(i, classes=CLASSES)
        check('O1 %s: live returns a fit' % label, jf2 is not None, repr(rep))
        if jf2 is None:
            continue
        check('O1 %s: reproduction check passes (stand-in result restored)' % label,
              _restored(jf2, i), repr(rep.notes))
        check('O1 %s: reopened covariances hold the fitted terms and policy' % label,
              [names(o['cov']) for o in jf2.objectives]
              == [names(o['cov']) for o in jf.objectives]
              and [o['cov'].optional_policy for o in jf2.objectives] == [pol, pol])
        check('O1 %s: residual reproduces to 1e-10' % label,
              rel_err(quiet_rows(jf2), jf.last_snapshot.z_fit) <= 1e-10,
              '%.3g' % rel_err(quiet_rows(jf2), jf.last_snapshot.z_fit))
        ok, where = jlib.snapshots_equal(jf2.last_snapshot, lib.snapshot(i))
        check('O1 %s: snapshots_equal' % label, ok, where)
        check('O1 %s: the reopen gives no 3.4 note' % label,
              not any(C10_NOTE in str(w) for w in jf2.warnings)
              and not any(C10_NOTE in str(n) for n in rep.notes), str(jf2.warnings))
        if label == 'file-backed none':
            # a real pre-change entry (final review, finding 2): fitted without the term
            # (XModFit ignored it), stored with no #CovOptional line, reopened under the
            # new default, which includes it -- the residual no longer reproduces
            jpath = os.path.join(lib.path, i + '.jpar')
            with open(jpath, encoding='utf-8', newline='') as fh:
                jt0 = fh.read()
            jt1 = ''.join(l for l in jt0.splitlines(True) if not l.startswith('#CovOptional'))
            with open(jpath, 'w', encoding='utf-8', newline='') as fh:
                fh.write(jt1)
            try:
                jf3, rep3 = lib.live(i, classes=CLASSES)
            finally:
                with open(jpath, 'w', encoding='utf-8', newline='') as fh:
                    fh.write(jt0)
            ws = [str(w) for w in (jf3.warnings if jf3 is not None else [])]
            n3 = [w for w in ws if C10_NOTE in w]
            rw = [w for w in ws if 'reproduction check failed' in w]
            check('O1 real pre-change entry: reopens without a result, one 3.4 note per '
                  'dataset, both terms now in',
                  jt1 != jt0 and jf3 is not None and not _restored(jf3, i) and len(n3) == 2
                  and all(names(o['cov']) == ['stitch', 'between_scan']
                          for o in jf3.objectives), str(ws) + repr(getattr(rep3, 'notes', None)))
            check('O1 real pre-change entry: the reproduction warning says the term is now '
                  'included, once',
                  len(rw) == 1 and rw[0].count('which explains the mismatch') == 1
                  and 'between_scan' in rw[0].split('refit before MCMC', 1)[-1]
                  and rw[0] in [str(n) for n in rep3.notes], str(rw))
        if label == 'file-backed':
            # a pre-change entry: its .jpar without the #CovOptional lines
            jpath = os.path.join(lib.path, i + '.jpar')
            with open(jpath, encoding='utf-8', newline='') as fh:
                jt0 = fh.read()
            jt1 = ''.join(l for l in jt0.splitlines(True) if not l.startswith('#CovOptional'))
            with open(jpath, 'w', encoding='utf-8', newline='') as fh:
                fh.write(jt1)
            try:
                jf3, rep3 = lib.live(i, classes=CLASSES)
            finally:
                with open(jpath, 'w', encoding='utf-8', newline='') as fh:
                    fh.write(jt0)
            n3 = [str(w) for w in (jf3.warnings if jf3 is not None else []) if C10_NOTE in str(w)]
            check('O1 pre-change entry (lines removed): reopens, one 3.4 note per dataset',
                  jt1 != jt0 and jf3 is not None and _restored(jf3, i) and len(n3) == 2,
                  str(n3) + repr(getattr(rep3, 'notes', None)))


def main():
    app = QApplication.instance() or QApplication([])
    for t in (test_io3_reader_matches_dialog, test_io3b_columns_and_mask, test_io3c_hash,
              test_io1_roundtrip, test_io1b_compile, test_io1c_columns_embedded,
              test_io1d_same_basename, test_io1e_build_model, test_io2_old_files_load,
              test_io2d_moved_files, test_io2b_new_file_old_parser, test_io2c_crlf,
              test_io2e_reader_column_errors, test_io4_reconstruct, test_io4b_file_backed,
              test_io4c_unsorted_x, test_io4d_remove_prunes_priors, test_io4e_same_file_twice,
              test_k1_names_ignored, test_k1b_refusals_kept, test_s0_cases_meaningful,
              test_s1_roundtrip, test_s2_renderers_identical, test_l2_store_reopen_library,
              test_l2b_half_written, test_l2c_update_remove_promote_export,
              test_l2d_other_drive, test_a1_autosave, test_a1b_cap, test_e1_embedded,
              test_l2e_failures_degrade, test_l1_live_reproduces, test_l1d_model_missing,
              test_l3_mcmc_after_reopen, test_st2_moved_and_zipped,
              test_st2b_partial_move, test_st1_stale, test_st1b_other_files,
              test_st1c_relocate_and_names, test_c1_compare_from_snapshots, test_c2_table,
              test_d1_history, test_d1b_same_file_twice, test_c3_fix_round1,
              test_v1_values_only, test_v2_with_settings, test_v3_individual,
              test_v4_edge_cases, test_v5_fix_round1, test_f1_cov_moved_comparable,
              test_f2_add_unrefitted_reopen, test_f3_host_columns, test_o1_optional_terms):
        t()
    return finish()


if __name__ == '__main__':
    sys.exit(main())
