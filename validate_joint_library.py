"""
validate_joint_library.py -- WS3 joint-fit library harness.

Section IO-a (Task 1): joint_data_io, the Qt-free data-file reader.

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
        module=r'(joint_data_io|joint_fit_io|joint_fit_spec|joint_fit_library|joint_fit_values)$')

import tempfile
import numpy as np
from PyQt5.QtWidgets import QApplication

from tests.harness import check, finish
from validate_joint_stats import Line, X, A_TRUE, B_TRUE, E, make_jf, private_cov, shared_cov

import joint_data_io as jdio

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


def main():
    app = QApplication.instance() or QApplication([])
    for t in (test_io3_reader_matches_dialog, test_io3b_columns_and_mask, test_io3c_hash):
        t()
    return finish()


if __name__ == '__main__':
    sys.exit(main())
