"""
joint_data_io -- Qt-free data-file reader for the joint-fit library (WS3 Task 1).

Reads a data file exactly as ``Data_Dialog.readData`` does and builds the curve dict
exactly as ``Data_Dialog.addPlots`` / ``updatePlot`` do, so a file loaded through
this module and through the GUI gives bit-identical x, y, yerr arrays. No widgets,
no dialogs, no QApplication.
"""
from __future__ import annotations

import hashlib
import os

import numpy as np
import pandas as pd


def _read_frame(path):
    """(meta, frame) following Data_Dialog.readData (Data_Dialog.py:498-545)."""
    comment = '#'
    delimiter = r'\s+'
    with open(path, 'r') as fh:
        lines = fh.readlines()
    meta = {}
    for line in lines:
        if line[:1] == comment:
            try:
                key, value = line[1:].strip().split('=')
            except ValueError:
                continue
            try:
                # Same as the dialog: numbers, lists, dicts; local trusted files.
                meta[key] = eval(value)
            except Exception:
                meta[key] = value
        else:
            if '\t' in line:
                delimiter = '\t'
            elif ',' in line:
                delimiter = ','
            elif ' ' in line:
                delimiter = ' '
            break
    names = meta.get('col_names')
    if names is not None:
        frame = pd.read_csv(path, comment=comment, names=names, header=None, sep=delimiter,
                            float_precision='round_trip')
    else:
        frame = pd.read_csv(path, comment=comment, header=None, sep=delimiter,
                            float_precision='round_trip')
    # The dialog re-reads the values with numpy.loadtxt (its isnull test is always
    # true for these frames), and loadtxt can differ from the pandas parser in the
    # last bit. Take loadtxt's values where it can read the file, so the arrays are
    # bit-identical to the GUI's; keep the pandas frame where it cannot (e.g. a
    # comma-separated file, on which the dialog itself raises).
    try:
        arr = np.loadtxt(path)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1) if frame.shape[1] == 1 else arr.reshape(1, -1)
        if arr.shape == frame.shape:
            frame = pd.DataFrame(arr, columns=list(frame.columns))
    except ValueError:
        pass
    if names is None:
        frame.columns = ['Col_%d' % i for i in range(frame.shape[1])]
        meta['col_names'] = frame.columns.values.tolist()
    return meta, frame


def read_data_file(path, columns=None):
    """Read ``path``; return ``(curves, frame, meta)``.

    ``curves`` is ``{y_col_name: {'x', 'y', 'yerr'}}`` (XModFit's ``data[key]`` shape
    with one curve). ``columns`` is ``{'x': name, 'y': name, 'yerr': name | None}``;
    the default is x = column 0, y = column 1, yerr = column 2 when there are three
    or more columns, otherwise ones. Raises FileNotFoundError naming ``path``, and
    KeyError naming the column and the file when ``columns`` names a column the file
    does not have.
    """
    if not os.path.exists(os.path.abspath(path)):
        raise FileNotFoundError('data file not found: %s' % path)
    meta, frame = _read_frame(os.path.abspath(path))
    names = frame.columns.tolist()
    if columns is None:
        if len(names) < 2:
            raise ValueError('data file %s has fewer than two columns' % path)
        xc, yc = names[0], names[1]
        ec = names[2] if len(names) > 2 else None
    else:
        xc, yc, ec = columns['x'], columns['y'], columns.get('yerr')
        missing = [c for c in (xc, yc, ec) if c is not None and c not in names]
        if missing:
            raise KeyError('data file %s has no column %s (columns: %s)'
                           % (path, ', '.join(repr(c) for c in missing),
                              ', '.join(str(c) for c in names)))
    x = np.array(frame[xc].values)
    y = np.array(frame[yc].values)
    yerr = np.ones_like(x) if ec is None else np.array(frame[ec].values)
    return {yc: {'x': x, 'y': y, 'yerr': yerr}}, frame, meta


def column_mask(frame, limits):
    """Boolean eligibility mask over ``frame`` rows, or None if nothing is limited.

    Same semantics as ``xmodfit._column_mask``: only non-'x' columns contribute,
    bounds are inclusive, a column missing from the frame is skipped, and a length
    mismatch prints a notice and returns None.
    """
    cols = [(c, v) for (c, v) in (limits or {}).items()
            if c != 'x' and v is not None and (v[0] is not None or v[1] is not None)]
    if not cols:
        return None
    n = len(frame.index)
    m = None
    for c, (lo, hi) in cols:
        if c not in frame.columns:
            continue
        v = np.asarray(frame[c].values, float)
        if len(v) != n:
            print('XModFit: column %r has %d rows but x has %d -- '
                  'column limits ignored for this dataset' % (c, len(v), n))
            return None
        k = np.ones(len(v), bool)
        if lo is not None:
            k &= v >= lo
        if hi is not None:
            k &= v <= hi
        m = k if m is None else (m & k)
    return m


def file_hash(x, y, yerr):
    """sha1 over the three float arrays, all rows (as joint_fit_stats._hash)."""
    h = hashlib.sha1()
    for a in (x, y, yerr):
        h.update(np.ascontiguousarray(np.asarray(a, float)).tobytes())
    return h.hexdigest()
