"""
joint_fit_library.py -- WS3 joint-fit library (spec handoff/24-spec-ws3-library.md).

This part (Task 5, spec 5.4 and 2): the exact on-disk form of a ``JointSnapshot``,
a JSON-able dict plus a dict of numeric/bool arrays for one ``.npz``. Later tasks
extend the module with the library itself.

Qt-free; no pickling anywhere. Lives at the repo root, never in Functions/<category>/.
"""
from __future__ import annotations

import dataclasses
import os

import numpy as np

import covariance_core as cc
import joint_fit_stats as jfst

FORMAT = 1
_TUPLE, _ARRAY, _DICT = '__tuple__', '__array__', '__dict__'
_MARKERS = (_TUPLE, _ARRAY, _DICT)
_ARRAY_KINDS = 'biuf'           # bool, int, uint, float: never object or strings

# the four dataclasses a snapshot is made of; JSON names the class of each record
_CLASSES = {c.__name__: c for c in (jfst.JointSnapshot, jfst.SnapDataset,
                                    cc.DatasetCovariance, cc.CovTerm)}
# array-key prefix of each element of these sequence fields ('ds<k>', 't<j>')
_ITEM_PREFIX = {'datasets': 'ds', 'terms': 't'}


# ------------------------------------------------------------------ encode --
def _join(prefix, name):
    return name if not prefix else prefix + '/' + name


def _enc(v, key, arrays):
    """JSON-able form of ``v``; arrays go to ``arrays[key]`` and leave a reference."""
    if v is None or isinstance(v, str):
        return v
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return float(v)
    if isinstance(v, np.ndarray):
        if v.dtype.kind not in _ARRAY_KINDS:
            raise TypeError('array %r has dtype %s; only numeric or bool arrays are stored'
                            % (key, v.dtype))
        if key in arrays:
            raise ValueError('array key %r used twice' % key)
        arrays[key] = v
        return {_ARRAY: key}
    if dataclasses.is_dataclass(v) and not isinstance(v, type):
        name = type(v).__name__
        if name not in _CLASSES:
            raise TypeError('cannot store a %s' % name)
        fields = {}
        for f in dataclasses.fields(v):
            fv = getattr(v, f.name)
            pre = _ITEM_PREFIX.get(f.name)
            if pre is not None and isinstance(fv, (tuple, list)):
                items = [_enc(it, _join(key, pre + str(k)), arrays) for k, it in enumerate(fv)]
                fields[f.name] = {_TUPLE: items} if isinstance(fv, tuple) else items
            else:
                fields[f.name] = _enc(fv, _join(key, f.name), arrays)
        return {'__class__': name, 'fields': fields}
    if isinstance(v, tuple):
        return {_TUPLE: [_enc(it, _join(key, str(k)), arrays) for k, it in enumerate(v)]}
    if isinstance(v, list):
        return [_enc(it, _join(key, str(k)), arrays) for k, it in enumerate(v)]
    if isinstance(v, dict):
        out = {}
        for k, it in v.items():
            if not isinstance(k, str):
                raise TypeError('dict key %r under %r is not a string' % (k, key))
            out[k] = _enc(it, _join(key, k), arrays)
        if any(m in out for m in _MARKERS + ('__class__',)):
            return {_DICT: out}
        return out
    raise TypeError('cannot store %s at %r' % (type(v).__name__, key))


def snapshot_to_files(snap):
    """``(json_dict, arrays)`` for one ``JointSnapshot``: every ndarray goes to ``arrays``
    under ``'<field>'``, ``'ds<k>/<field>'``, ``'ds<k>/cov/<field>'`` and
    ``'ds<k>/cov/t<j>/<field>'`` and is referenced in JSON as ``{"__array__": key}``;
    ``None`` stays ``null``; tuples are ``{"__tuple__": [...]}``; every number is a
    Python float/int/bool."""
    if not isinstance(snap, jfst.JointSnapshot):
        raise TypeError('snapshot_to_files needs a JointSnapshot, got %s' % type(snap).__name__)
    arrays = {}
    doc = _enc(snap, '', arrays)
    return {'format': FORMAT, 'snapshot': doc}, arrays


# ------------------------------------------------------------------ decode --
def _dec(v, arrays):
    if v is None or isinstance(v, (str, bool, int, float)):
        return v
    if isinstance(v, list):
        return [_dec(it, arrays) for it in v]
    if not isinstance(v, dict):
        raise TypeError('unexpected JSON value %r' % (v,))
    if set(v) == {_ARRAY}:
        key = v[_ARRAY]
        if key not in arrays:
            raise KeyError('array %r is missing from the .npz' % key)
        return np.asarray(arrays[key])
    if set(v) == {_TUPLE}:
        return tuple(_dec(it, arrays) for it in v[_TUPLE])
    if set(v) == {_DICT}:
        return {k: _dec(it, arrays) for k, it in v[_DICT].items()}
    if set(v) == {'__class__', 'fields'}:
        cls = _CLASSES.get(v['__class__'])
        if cls is None:
            raise TypeError('unknown record class %r' % (v['__class__'],))
        known = {f.name for f in dataclasses.fields(cls)}
        kw = {k: _dec(it, arrays) for k, it in v['fields'].items() if k in known}
        return cls(**kw)
    return {k: _dec(it, arrays) for k, it in v.items()}


def snapshot_from_files(json_dict, arrays):
    """The exact inverse of ``snapshot_to_files``."""
    fmt = json_dict.get('format')
    if fmt != FORMAT:
        raise ValueError('snapshot format %r is not supported (this code reads %d)'
                         % (fmt, FORMAT))
    snap = _dec(json_dict['snapshot'], arrays)
    if not isinstance(snap, jfst.JointSnapshot):
        raise TypeError('stored record is a %s, not a JointSnapshot' % type(snap).__name__)
    return snap


# --------------------------------------------------------------------- npz --
def write_npz(path, arrays):
    """``np.savez_compressed`` to ``<path>.tmp``, then ``os.replace`` onto ``path``."""
    for k, a in arrays.items():
        if not isinstance(a, np.ndarray) or a.dtype.kind not in _ARRAY_KINDS:
            raise TypeError('array %r is not a numeric or bool ndarray' % k)
    tmp = path + '.tmp'
    try:
        with open(tmp, 'wb') as fh:        # a file object: savez adds no '.npz' suffix
            np.savez_compressed(fh, **arrays)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def read_npz(path):
    """Every array of a ``.npz`` (``allow_pickle=False``), loaded into memory."""
    with np.load(path, allow_pickle=False) as z:
        return {k: np.array(z[k]) for k in z.files}


# --------------------------------------------------------------- compare --
def _is_num(v):
    return isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(
        v, (bool, np.bool_))


def _diff(a, b, where):
    """``None`` when equal, else the path of the first difference and why."""
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        if not (isinstance(a, np.ndarray) and isinstance(b, np.ndarray)):
            return '%s: array vs %s' % (where, type(b if isinstance(a, np.ndarray) else a).__name__)
        if a.dtype != b.dtype:
            return '%s: dtype %s vs %s' % (where, a.dtype, b.dtype)
        if a.shape != b.shape:
            return '%s: shape %s vs %s' % (where, a.shape, b.shape)
        if np.ascontiguousarray(a).tobytes() != np.ascontiguousarray(b).tobytes():
            return '%s: values differ' % where
        return None
    if dataclasses.is_dataclass(a) and not isinstance(a, type):
        if type(a) is not type(b):
            return '%s: %s vs %s' % (where, type(a).__name__, type(b).__name__)
        for f in dataclasses.fields(a):
            d = _diff(getattr(a, f.name), getattr(b, f.name), where + '.' + f.name)
            if d:
                return d
        return None
    if isinstance(a, (tuple, list)) or isinstance(b, (tuple, list)):
        if type(a) is not type(b):
            return '%s: %s vs %s' % (where, type(a).__name__, type(b).__name__)
        if len(a) != len(b):
            return '%s: length %d vs %d' % (where, len(a), len(b))
        for k, (x, y) in enumerate(zip(a, b)):
            d = _diff(x, y, '%s[%d]' % (where, k))
            if d:
                return d
        return None
    if isinstance(a, dict) or isinstance(b, dict):
        if not (isinstance(a, dict) and isinstance(b, dict)):
            return '%s: %s vs %s' % (where, type(a).__name__, type(b).__name__)
        if set(a) != set(b):
            return '%s: keys differ (%s)' % (where, sorted(map(str, set(a) ^ set(b))))
        for k in a:
            d = _diff(a[k], b[k], '%s[%r]' % (where, k))
            if d:
                return d
        return None
    if _is_num(a) and _is_num(b):
        if isinstance(a, (int, np.integer)) != isinstance(b, (int, np.integer)):
            return '%s: %r vs %r (int vs float)' % (where, a, b)
        fa, fb = float(a), float(b)
        if fa == fb or (fa != fa and fb != fb):
            return None
        return '%s: %r vs %r' % (where, a, b)
    if type(a) is not type(b) and not (isinstance(a, (bool, np.bool_))
                                       and isinstance(b, (bool, np.bool_))):
        return '%s: %s vs %s' % (where, type(a).__name__, type(b).__name__)
    return None if a == b else '%s: %r vs %r' % (where, a, b)


def snapshots_equal(a, b):
    """``(True, '')`` when ``a`` and ``b`` are equal field by field (arrays bit-identical,
    same dtype and shape; tuples stay tuples; NaN equals NaN), else ``(False, where)``
    naming the first differing field. Works on any nesting of the snapshot's records,
    dicts, sequences and scalars (the tests compare WS2 outputs with it too)."""
    d = _diff(a, b, 'snapshot' if isinstance(a, jfst.JointSnapshot) else 'value')
    return (d is None), (d or '')
