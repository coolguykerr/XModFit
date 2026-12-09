"""
joint_fit_library.py -- WS3 joint-fit library (spec handoff/24-spec-ws3-library.md).

Task 5 (spec 5.4 and 2): the exact on-disk form of a ``JointSnapshot``, a JSON-able
dict plus a dict of numeric/bool arrays for one ``.npz``.

Task 6 (spec 4, 5.1, 5.3, 6.1): the library itself. ``FitRecord`` / ``DatasetRef`` /
``FitSummary`` and ``FitLibrary``: a folder (conventionally ``<name>.jfits``) holding,
per entry, ``<id>.snapshot.npz`` (the snapshot arrays plus embedded data under
``emb/<k>/``), ``<id>.jpar`` (an ordinary ``.jpar``, paths relative to the folder) and
``<id>.result.json`` (the record, the embedded-data index and the snapshot's JSON
part), written in that order, each to ``<file>.tmp`` then ``os.replace``; then
``index.json`` (one summary per entry, a cache rebuilt from ``*.result.json``). A
single writer is assumed, not enforced. ``FitLibrary(None)`` keeps the same three
files in memory until ``save_as``.

Task 10 (spec 7.1, 7.2): ``FitLibrary.compatible_with`` / ``containing`` here; the
comparison renderers (``format_library_table``, ``format_param_diff``,
``dataset_history``, ``format_dataset_history``) are in ``joint_fit_compare`` and
re-exported at the end of this module.

Qt-free; no pickling anywhere. Lives at the repo root, never in Functions/<category>/.
"""
from __future__ import annotations

import dataclasses
import datetime as _dt
import glob
import hashlib
import json
import os
import uuid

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


# ======================================================================= #
#  Task 6: records and the library (spec 4, 5.1, 5.3, 6.1)
# ======================================================================= #
_ND = '__ndarray__'
_REC_MARKERS = (_TUPLE, _ARRAY, _DICT, _ND, '__class__')
_INDEX = 'index.json'
_EXT_NPZ, _EXT_JPAR, _EXT_RESULT = '.snapshot.npz', '.jpar', '.result.json'


@dataclasses.dataclass
class DatasetRef:
    """One dataset of a stored fit (spec 4). ``path`` is relative to the library folder
    when possible ('/' separators), else absolute; None for an embedded dataset.
    ``file_hash`` is ``joint_data_io.file_hash`` over the file's full x, y, yerr (or
    over the embedded data); ``model_files`` are the model's file paths, relative like
    ``path``; ``display`` is the WS2 short name."""
    path: str | None
    embedded: bool
    file_hash: str
    columns: dict | None
    model_class: str
    model_files: dict
    display: str


@dataclasses.dataclass
class FitRecord:
    """A stored joint fit (spec 4), plus ``portable`` (False when a stored path had to
    stay absolute, e.g. another drive) and ``reopenable`` (``(ok, reason)``; the reason
    lists what ``spec_from_jointfit`` could not keep as it was, ``ok`` is False when
    some of it is not representable in a ``.jpar`` plus the entry's arrays)."""
    id: str
    name: str
    kind: str                   # 'saved' | 'autosaved'
    created: str                # ISO 8601 local time with offset
    notes: str
    parent: str | None
    format: int
    datasets: list              # [DatasetRef], in fit order
    settings: object            # joint_fit_io.JointSettings as run
    key: dict                   # joint_fit_stats.comparability_key
    params: dict                # {master: {value, stderr, vary, min, max, expr}}
    param_state: dict           # {master: 'free' | 'fixed' | 'shared(n)' | 'expr'}
    local_map: list             # per dataset {local_key: master_key}
    result: dict
    terms: object               # joint_fit_stats.per_dataset_objective(snapshot)
    ic: dict                    # joint_fit_stats.information_criteria(snapshot)
    diagnostics: dict | None    # the WS2 diagnostics dict, when the fit computed one
    var_names: tuple
    covar: np.ndarray | None
    portable: bool = True
    reopenable: tuple = (True, '')

    def to_json(self):
        """A JSON-able dict (``"format": 1``); exact inverse ``FitRecord.from_json``."""
        return {f.name: _jenc(getattr(self, f.name)) for f in dataclasses.fields(self)}

    @classmethod
    def from_json(cls, d):
        if d.get('format') != FORMAT:
            raise ValueError('record format %r is not supported (this code reads %d)'
                             % (d.get('format'), FORMAT))
        known = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: _jdec(v) for k, v in d.items() if k in known})


@dataclasses.dataclass
class FitSummary:
    """One line of ``index.json`` / ``FitLibrary.list()``. ``refs`` are
    ``(path, file_hash)`` per dataset. ``stale`` (reasons) and ``stamps`` (per referenced
    file ``[mtime, size, state]`` as last hashed, state ok/changed/unreadable/missing/
    unknown) are written by ``FitLibrary.check_stale`` (spec 5.1, 5.2)."""
    id: str
    name: str
    kind: str
    created: str
    displays: list
    refs: list
    n_free: int
    n_shared: int
    chisqr: float | None
    redchi: float | None
    label: str | None
    parent: str | None
    stale: list
    portable: bool
    reopenable: bool
    stamps: dict = dataclasses.field(default_factory=dict)

    def to_json(self):
        return {f.name: _jenc(getattr(self, f.name)) for f in dataclasses.fields(self)}

    @classmethod
    def from_json(cls, d):
        known = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: _jdec(v) for k, v in d.items() if k in known})


def _rec_classes():
    import joint_fit_io as jio
    return {c.__name__: c for c in (DatasetRef, jfst.DatasetTerm, jio.JointSettings)}


# ----------------------------------------------------- record JSON (inline) --
def _jenc(v):
    """JSON-able form of a record value, self-contained (arrays inline, so ``get``
    needs no ``.npz``): ndarray -> ``{"__ndarray__": list, "dtype", "shape"}``,
    tuple -> ``{"__tuple__": [...]}``, a record dataclass -> ``{"__class__", "fields"}``;
    every number through ``float``/``int``/``bool``."""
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
            raise TypeError('array of dtype %s cannot be stored' % v.dtype)
        return {_ND: v.tolist(), 'dtype': v.dtype.str, 'shape': [int(n) for n in v.shape]}
    if dataclasses.is_dataclass(v) and not isinstance(v, type):
        name = type(v).__name__
        if name not in _rec_classes():
            raise TypeError('cannot store a %s in a record' % name)
        return {'__class__': name,
                'fields': {f.name: _jenc(getattr(v, f.name)) for f in dataclasses.fields(v)}}
    if isinstance(v, tuple):
        return {_TUPLE: [_jenc(it) for it in v]}
    if isinstance(v, list):
        return [_jenc(it) for it in v]
    if isinstance(v, dict):
        out = {}
        for k, it in v.items():
            if not isinstance(k, str):
                raise TypeError('dict key %r is not a string' % (k,))
            out[k] = _jenc(it)
        return {_DICT: out} if any(m in out for m in _REC_MARKERS) else out
    raise TypeError('cannot store %s in a record' % type(v).__name__)


def _jdec(v):
    if v is None or isinstance(v, (str, bool, int, float)):
        return v
    if isinstance(v, list):
        return [_jdec(it) for it in v]
    if not isinstance(v, dict):
        raise TypeError('unexpected JSON value %r' % (v,))
    keys = set(v)
    if keys == {_ND, 'dtype', 'shape'}:
        return np.array(v[_ND], dtype=np.dtype(v['dtype'])).reshape(tuple(v['shape']))
    if keys == {_TUPLE}:
        return tuple(_jdec(it) for it in v[_TUPLE])
    if keys == {_DICT}:
        return {k: _jdec(it) for k, it in v[_DICT].items()}
    if keys == {'__class__', 'fields'}:
        cls = _rec_classes().get(v['__class__'])
        if cls is None:
            raise TypeError('unknown record class %r' % (v['__class__'],))
        known = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: _jdec(it) for k, it in v['fields'].items() if k in known})
    return {k: _jdec(it) for k, it in v.items()}


# ------------------------------------------------------------------- paths --
def _pathlike(p):
    return isinstance(p, str) and bool(p) and not p.startswith('<')


def _mapper(old_base, new_base):
    """label -> label: a path stored relative to ``old_base`` (or absolute) re-expressed
    relative to ``new_base`` (absolute when ``new_base`` is None or on another drive)."""
    import joint_fit_io as jio

    def fn(p):
        if not _pathlike(p):
            return p
        return jio._portable(jio._resolve(p, old_base), new_base)
    return fn


def _rewrite_jpar(text, fn, fname_fn=None):
    """``(text', paths)``: ``text`` with every file path mapped through ``fn`` --
    ``#Dataset:`` of file-backed blocks, ``#Cov:``, ``#Raw:``, the ``#Embedded*``
    labels and share endpoints that name a file -- and every ``fname`` fixed parameter
    (the PDB template, relative or absolute) through ``fname_fn`` (default ``fn``).
    ``paths`` are the mapped data/cov/raw/fname paths (what decides ``portable``).
    Embedded datasets' labels are names, not paths, and are left alone."""
    import joint_fit_io as jio
    fname_fn = fn if fname_fn is None else fname_fn
    emb = {b['path'] for b in jio.parse_jpar(text)['blocks'] if b['embedded']}

    def lab(p):
        return p if p in emb else fn(p)
    out, paths = [], []
    section, in_shares, in_group = None, False, False
    for line in text.splitlines():
        if line.startswith('#Dataset:'):
            p = line.split(':', 1)[1].strip()
            line = '#Dataset: ' + lab(p)
            if p not in emb:
                paths.append(lab(p))
            section, in_shares, in_group = None, False, False
        elif line.startswith(('#Cov:', '#Raw:')):
            tag, _, p = line.partition(':')
            p = p.strip()
            if p:
                line = '%s: %s' % (tag, fn(p))
                paths.append(fn(p))
        elif line.startswith(('#EmbeddedCov:', '#EmbeddedMask:', '#Embedded:')):
            tag, _, p = line.partition(':')
            line = '%s: %s' % (tag, lab(p.strip()))
        elif line.startswith('#Fixed Parameters:'):
            section = 'fixed'
        elif line.startswith(('#Single fitting parameters:', '#Multiple fitting parameters:')):
            section = None
        elif line.startswith('#Shared:'):
            in_shares, in_group, section = True, False, None
        elif in_shares and line.startswith('#group'):
            in_group = True
        elif in_shares and line.startswith(('#Priors:', '#SharedExpr:')):
            in_group = False
        elif line and not line.startswith('#'):
            if in_shares:
                if in_group and '\t' in line:
                    p, k = line.split('\t', 1)
                    line = lab(p) + '\t' + k
            elif section == 'fixed':
                k, _, v = line.partition('\t')
                if k == 'fname' and _pathlike(v) and v not in ('None', 'none'):
                    line = 'fname\t' + fname_fn(v)
                    paths.append(fname_fn(v))
        out.append(line)
    return '\n'.join(out) + '\n', paths


def _all_relative(paths, base):
    return base is None or not any(_pathlike(p) and os.path.isabs(p) for p in paths)


def _rebase(jtext, doc, old_base, new_base):
    """The entry's ``.jpar`` text and ``result.json`` doc with every stored path moved
    from ``old_base`` to ``new_base`` (spec 5.3; ``save_as``, ``export``)."""
    return _rewrite_entry(jtext, doc, _mapper(old_base, new_base), new_base)


def _rewrite_entry(jtext, doc, fn, new_base):
    """``_rebase`` with any path map ``fn`` (``relocate`` passes a prefix map): the
    ``.jpar``, the record's dataset paths and model files, and the embedded labels of
    file-backed datasets; ``portable`` recomputed against ``new_base``."""
    jtext2, paths = _rewrite_jpar(jtext, fn)
    rec = FitRecord.from_json(doc['record'])
    for d in rec.datasets:
        if d.path is not None:
            d.path = fn(d.path)
            paths.append(d.path)
        d.model_files = {k: fn(v) if _pathlike(v) else v for k, v in d.model_files.items()}
        paths.extend(v for v in d.model_files.values() if _pathlike(v))
    rec.portable = _all_relative(paths, new_base)
    items = []
    for it in doc.get('embedded', []):
        it = dict(it)
        if not it.get('embedded_dataset'):
            it['label'] = fn(it['label'])
        items.append(it)
    doc2 = dict(doc)
    doc2['record'] = rec.to_json()
    doc2['embedded'] = items
    return jtext2, doc2


def _jpar_files(text, base):
    """``[(what, abspath)]``: every file a ``.jpar`` needs, resolved against ``base``
    -- the data of file-backed blocks, ``#Cov:`` (unless the covariance is embedded),
    ``#Raw:`` and the ``fname`` template."""
    import joint_fit_io as jio
    out = []
    for b in jio.parse_jpar(text)['blocks']:
        if not b.get('embedded') and _pathlike(b.get('path')):
            out.append(('data file', jio._resolve(b['path'], base)))
        if b.get('cov') and not b.get('embedded_cov'):
            out.append(('covariance file', jio._resolve(b['cov'], base)))
        if b.get('raw'):
            out.append(('raw file', jio._resolve(b['raw'], base)))
        for line in b.get('fixed') or ():
            k, _, v = line.partition('\t')
            if k == 'fname' and _pathlike(v) and v not in ('None', 'none'):
                out.append(('model file', jio._resolve(v, base)))
    return out


def _prefix_fn(old_prefix, new_prefix, base, guard=False, counts=None):
    """label -> label: a stored path (relative to ``base``) under ``old_prefix`` moved
    to the same place under ``new_prefix``, re-expressed relative to ``base`` when
    possible; any other label unchanged (its text kept exactly).

    ``guard`` (the moves ``live`` finds): a path is moved only when its file is not at
    the old place and is at the new one, so a partial move never breaks the files that
    stayed. ``counts`` ({'moved': set, 'kept': set}) collects the absolute paths moved
    and those left because they still exist at the old place."""
    import joint_fit_io as jio
    old = jio._norm(old_prefix).rstrip('\\/')
    new = jio._norm(new_prefix).rstrip('\\/')
    old_c = os.path.normcase(old)

    def fn(p):
        if not _pathlike(p):
            return p
        a = jio._resolve(p, base)
        ac = os.path.normcase(a)
        if ac == old_c:
            rest = ''
        elif ac.startswith(old_c + os.sep):
            rest = a[len(old):]
        else:
            return p
        if guard:
            if os.path.exists(a):
                if counts is not None:
                    counts['kept'].add(ac)
                return p
            if not os.path.exists(new + rest):
                return p
        if counts is not None:
            counts['moved'].add(ac)
        return jio._portable(new + rest, base)
    return fn


def _move_note(counts):
    return '%d path%s rewritten, %d left (still at the old place)' % (
        len(counts['moved']), '' if len(counts['moved']) == 1 else 's', len(counts['kept']))


def dataset_file_hash(path, columns=None):
    """``joint_data_io.file_hash`` of a data file's first curve, all rows (the
    ``DatasetRef.file_hash`` of a file-backed dataset)."""
    import joint_data_io as jdio
    curves, _, _ = jdio.read_data_file(path, columns=columns)
    d = next(iter(curves.values()))
    return jdio.file_hash(d['x'], d['y'], d['yerr'])


# ------------------------------------------------------------- staleness --
_SETTLED = ('ok', 'changed', 'unreadable', 'unknown')
_REASON = {'changed': '%s changed since this fit', 'missing': '%s not found',
           'unreadable': '%s cannot be read'}


def _sha1_file(path):
    h = hashlib.sha1()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _aux_files(jtext, datasets, base):
    """``[(what, abspath)]``: the non-data files an entry references (covariance, raw,
    model files), in a fixed order, each path once; the order pairs them with the
    ``aux`` hashes stored in ``result.json``."""
    import joint_fit_io as jio
    out = [(w, q) for w, q in _jpar_files(jtext, base) if w != 'data file']
    for d in datasets:
        for v in (d.model_files or {}).values():
            if _pathlike(v) and v not in ('None', 'none'):
                out.append(('model file', jio._resolve(v, base)))
    seen, res = set(), []
    for w, q in out:
        if os.path.normcase(q) not in seen:
            seen.add(os.path.normcase(q))
            res.append((w, q))
    return res


def _aux_hashes(jtext, datasets, base):
    """The ``aux`` list of ``result.json``: ``{'what', 'sha1'}`` per ``_aux_files``
    entry (sha1 None when the file is not there to read)."""
    out = []
    for w, q in _aux_files(jtext, datasets, base):
        try:
            h = _sha1_file(q) if os.path.isfile(q) else None
        except OSError:
            h = None
        out.append({'what': w, 'sha1': h})
    return out


def embedded_from_files(doc, arrays):
    """Rebuild the ``embedded`` dict ``joint_fit_io.spec_from_jpar(embedded=...)`` takes
    from an entry's ``result.json`` doc and ``.npz`` arrays: ``{label: {'x', 'y',
    'yerr', 'mask', 'cov'}}`` (each key only when stored), labels as in the entry's
    ``.jpar``."""
    out = {}
    for it in doc.get('embedded', []):
        k, v = int(it['k']), {}
        for part in ('x', 'y', 'yerr', 'mask'):
            key = 'emb/%d/%s' % (k, part)
            if key in arrays:
                v[part] = np.asarray(arrays[key])
        if it.get('cov') is not None:
            v['cov'] = _dec(it['cov'], arrays)
        out[it['label']] = v
    return out


# kept as it was, only differently (embedded, window by index): still reopenable
_KEPT = ('embedded', 'kept by index', 'ignored, the fit has no mask')


def _num(v):
    return None if v is None else float(v)


def _atomic_text(path, text):
    tmp = path + '.tmp'
    try:
        with open(tmp, 'w', encoding='utf-8', newline='') as fh:
            fh.write(text)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _atomic_json(path, doc):
    _atomic_text(path, json.dumps(doc, indent=1))     # allow_nan: NaN/Infinity kept


def _read_json(path):
    with open(path, encoding='utf-8') as fh:
        return json.load(fh)


def _when(created):
    try:
        return _dt.datetime.fromisoformat(created)
    except (TypeError, ValueError):
        return None


def _order(s):
    w = _when(s.created)
    return (w.timestamp() if w is not None else float('-inf'), s.created, s.id)


class FitLibrary:
    """A library of stored joint fits (spec 5.1): a folder, or in memory when ``path``
    is None (until ``save_as``). ``problems`` lists entries that could not be read
    (e.g. no ``result.json``: a write that did not finish); they are ignored."""

    def __init__(self, path=None, autosave_cap=50):
        self.path = None if path is None else os.path.normpath(os.path.abspath(path))
        self.autosave_cap = int(autosave_cap)
        self.problems = []
        self._mem = {}          # in memory: {id: (jpar_text, result_doc, arrays)}
        self._docs = {}         # cache of result.json docs (on disk)
        self._summaries = {}    # {id: FitSummary}
        self._checked = False   # check_stale has run since the last write
        if self.path is not None:
            os.makedirs(self.path, exist_ok=True)
            self._open()

    # ------------------------------------------------------------ storage --
    def _file(self, eid, ext):
        return os.path.join(self.path, eid + ext)

    def _result_ids(self):
        n = len(_EXT_RESULT)
        return {os.path.basename(p)[:-n] for p in glob.glob(os.path.join(self.path,
                                                                         '*' + _EXT_RESULT))}

    def _open(self):
        """Read ``index.json``; rebuild it (``_scan``) when it is missing, unreadable,
        older than an entry, or does not list exactly the entries on disk."""
        ids = self._result_ids()
        orphans = set()
        for ext in (_EXT_NPZ, _EXT_JPAR):
            for p in glob.glob(os.path.join(self.path, '*' + ext)):
                eid = os.path.basename(p)[:-len(ext)]
                if eid not in ids:
                    orphans.add(eid)
        for eid in sorted(orphans):
            self.problems.append('%s: no result.json (an unfinished write); the entry is '
                                 'ignored' % eid)
        ipath = os.path.join(self.path, _INDEX)
        try:
            idx = _read_json(ipath)
            if idx.get('format') != FORMAT:
                raise ValueError('index format %r' % idx.get('format'))
            sums = [FitSummary.from_json(e) for e in idx['entries']]
            newest = max([os.path.getmtime(self._file(i, _EXT_RESULT)) for i in ids],
                         default=0.0)
            if os.path.getmtime(ipath) < newest or {s.id for s in sums} != ids:
                raise ValueError('index out of date')
        except Exception:                        # noqa: BLE001 -- a cache: rebuild it
            self._scan()
            return
        self._summaries = {s.id: s for s in sums}

    def _scan(self):
        """Rebuild ``index.json`` from ``*.result.json``. An unreadable entry is listed
        in ``problems`` and ignored."""
        prev = self._summaries
        self._summaries, self._docs, self._checked = {}, {}, False
        for eid in sorted(self._result_ids()):
            try:
                doc = _read_json(self._file(eid, _EXT_RESULT))
                rec = FitRecord.from_json(doc['record'])
            except Exception as e:               # noqa: BLE001 -- degrade, report
                self.problems.append('%s: result.json unreadable (%s: %s); the entry is '
                                     'ignored' % (eid, type(e).__name__, e))
                continue
            self._summaries[eid] = _summary(rec, prev.get(eid))
        self._write_index()

    def _write_index(self):
        """Rewrite ``index.json``. It is a cache: a failed write (read-only folder,
        disk full) goes into ``problems`` and the library keeps working from the entry
        files."""
        if self.path is None:
            return
        try:
            _atomic_json(os.path.join(self.path, _INDEX),
                         {'format': FORMAT, 'entries': [s.to_json() for s in self._listed()]})
        except OSError as e:
            msg = ('index.json not written (%s: %s); it is rebuilt from the entries on '
                   'the next open' % (type(e).__name__, e))
            if msg not in self.problems:
                self.problems.append(msg)

    def _write_entry(self, eid, jtext, doc, arrays):
        """``.npz``, ``.jpar``, ``.result.json`` (each atomic), then the summary; the
        caller writes the index."""
        if self.path is None:
            self._mem[eid] = (jtext, doc, arrays)
        else:
            write_npz(self._file(eid, _EXT_NPZ), arrays)
            _atomic_text(self._file(eid, _EXT_JPAR), jtext)
            _atomic_json(self._file(eid, _EXT_RESULT), doc)
            self._docs[eid] = doc
        self._summaries[eid] = _summary(FitRecord.from_json(doc['record']),
                                        self._summaries.get(eid))
        self._checked = False

    def _write_doc(self, eid, doc):
        """Rewrite only ``result.json`` (a rename, notes, promote) and the index."""
        if self.path is None:
            jtext, _, arrays = self._mem[eid]
            self._mem[eid] = (jtext, doc, arrays)
        else:
            _atomic_json(self._file(eid, _EXT_RESULT), doc)
            self._docs[eid] = doc
        self._summaries[eid] = _summary(FitRecord.from_json(doc['record']),
                                        self._summaries.get(eid))
        self._checked = False
        self._write_index()

    def _need(self, eid):
        if eid not in self._summaries:
            raise KeyError('no entry %r in this library' % (eid,))

    def _doc(self, eid):
        self._need(eid)
        if self.path is None:
            return self._mem[eid][1]
        if eid not in self._docs:
            self._docs[eid] = _read_json(self._file(eid, _EXT_RESULT))
        return self._docs[eid]

    def _arrays(self, eid):
        self._need(eid)
        if self.path is None:
            return self._mem[eid][2]
        return read_npz(self._file(eid, _EXT_NPZ))

    def _jpar(self, eid):
        self._need(eid)
        if self.path is None:
            return self._mem[eid][0]
        with open(self._file(eid, _EXT_JPAR), encoding='utf-8', newline='') as fh:
            return fh.read()

    def _load(self, eid):
        """``(jpar_text, result_doc, arrays)`` of one entry."""
        return self._jpar(eid), self._doc(eid), self._arrays(eid)

    def _created(self):
        """Now, ISO 8601 with offset; strictly later than every entry (so the autosave
        order is the creation order even when the clock is coarse)."""
        now = _dt.datetime.now().astimezone()
        last = [w for w in (_when(s.created) for s in self._summaries.values()) if w]
        if last and now <= max(last):
            now = max(last) + _dt.timedelta(microseconds=1)
        return now.isoformat(timespec='microseconds')

    # -------------------------------------------------------------- public --
    def add(self, jf, name, notes='', kind='saved', parent=None, sources=None):
        """Store the fit ``jf`` last ran (``jf.last_snapshot``) as a new entry; returns
        its id. Raises ``ValueError('no snapshot: ...')`` when there is none. ``parent``
        defaults to the entry ``jf`` was reopened from (``jf.library_parent``); a parent
        that is not an entry of this library (e.g. one from another library) is dropped,
        with a note in ``problems``.

        A fit reopened from an entry of this library and not refitted since (its result
        is the stand-in ``_from_library == id`` and its snapshot equals the entry's) is
        that entry: nothing is stored, the entry's id is returned, and ``problems`` says
        "already stored as <name> (<id>)" (WS3 final review M5)."""
        dup = self.stored_as(jf)
        if dup is not None:
            self.problems.append('the fit is already stored as %s (%s): it was reopened '
                                 'from that entry and not refitted; nothing stored'
                                 % (self._summaries[dup].name, dup))
            return dup
        if parent is None:
            parent = getattr(jf, 'library_parent', None)
        if parent is not None and parent not in self._summaries:
            self.problems.append('parent %s is not an entry of this library; the new entry '
                                 'is stored without a parent' % (parent,))
            parent = None
        if kind not in ('saved', 'autosaved'):
            raise ValueError("kind must be 'saved' or 'autosaved', got %r" % (kind,))
        jtext, doc, arrays = _build_entry(jf, name, notes, kind, parent, sources,
                                          self.path, uuid.uuid4().hex, self._created())
        eid = doc['record']['id']
        self._write_entry(eid, jtext, doc, arrays)
        self._refresh(eid, trust=True)          # the files are as they were just read
        self._write_index()
        return eid

    def stored_as(self, jf):
        """The id of the entry ``jf`` is, unchanged, or None: ``jf`` was reopened from an
        entry of this library (``jf.result._from_library``) and its ``last_snapshot``
        still equals that entry's snapshot (no refit since). A snapshot that cannot be
        read counts as different."""
        eid = getattr(getattr(jf, 'result', None), '_from_library', None)
        snap = getattr(jf, 'last_snapshot', None)
        if eid is None or snap is None or eid not in self._summaries:
            return None
        try:
            same, _where = snapshots_equal(snap, self.snapshot(eid))
        except Exception:                        # noqa: BLE001 -- unreadable: store anew
            return None
        return eid if same else None

    def autosave(self, jf, parent=None, sources=None):
        """``add`` as an autosaved entry named ``'autosave <local time>'``, then drop
        the oldest autosaved entries beyond ``autosave_cap`` (saved ones never).
        ``sources`` as for ``add`` (``spec_from_jointfit``)."""
        name = 'autosave ' + _dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        eid = self.add(jf, name, kind='autosaved', parent=parent, sources=sources)
        auto = self._listed('autosaved')
        for s in auto[:max(0, len(auto) - max(0, self.autosave_cap))]:
            self.remove(s.id)
        return eid

    def promote(self, eid, name=None):
        """Turn an autosaved entry into a saved one (optionally renamed)."""
        doc = dict(self._doc(eid))
        rec = FitRecord.from_json(doc['record'])
        rec.kind = 'saved'
        if name is not None:
            rec.name = str(name)
        doc['record'] = rec.to_json()
        self._write_doc(eid, doc)

    def update(self, eid, name=None, notes=None):
        doc = dict(self._doc(eid))
        rec = FitRecord.from_json(doc['record'])
        if name is not None:
            rec.name = str(name)
        if notes is not None:
            rec.notes = str(notes)
        doc['record'] = rec.to_json()
        self._write_doc(eid, doc)

    def get(self, eid):
        """The entry's ``FitRecord`` (reads only ``result.json``)."""
        return FitRecord.from_json(self._doc(eid)['record'])

    def snapshot(self, eid):
        """The entry's ``JointSnapshot`` (reads the ``.npz``)."""
        return snapshot_from_files(self._doc(eid)['snapshot'], self._arrays(eid))

    def embedded(self, eid):
        """The ``embedded`` dict for ``spec_from_jpar`` on this entry's ``.jpar``."""
        return embedded_from_files(self._doc(eid), self._arrays(eid))

    def list(self, kind=None):
        """Summaries in creation order, optionally only ``kind`` ('saved'/'autosaved')."""
        if not self._checked:
            self.check_stale()
        return self._listed(kind)

    def _listed(self, kind=None):
        """``list`` without the staleness check; copies, so a caller cannot alias the
        internal summaries."""
        out = sorted(self._summaries.values(), key=_order)
        return [dataclasses.replace(s, displays=list(s.displays), refs=list(s.refs),
                                    stale=list(s.stale),
                                    stamps={k: list(v) for k, v in s.stamps.items()})
                for s in out if kind is None or s.kind == kind]

    def remove(self, eid):
        """Delete the entry's three files (``result.json`` first, so an interrupted
        removal leaves an entry the scanner ignores and reports)."""
        self._need(eid)
        if self.path is None:
            self._mem.pop(eid, None)
        else:
            for ext in (_EXT_RESULT, _EXT_JPAR, _EXT_NPZ):
                p = self._file(eid, ext)
                if os.path.exists(p):
                    os.remove(p)
            self._docs.pop(eid, None)
        del self._summaries[eid]
        self._checked = False
        self._write_index()

    # ------------------------------------------------ staleness (Task 8) --
    def check_stale(self):
        """Spec 5.2: ``{id: [reason, ...]}`` for the entries with a referenced file
        (data, covariance, raw, model file) that changed or is gone. A file is
        re-hashed only when its ``(mtime, size)`` differs from the stamp in the index
        (a changed mtime with the same content is not stale). Reasons read
        ``'<file> changed since this fit'`` / ``'<file> not found'``; they and the
        stamps are written to the summaries and ``index.json``. Embedded datasets have
        no file. Never raises: a file that cannot be checked is reported in
        ``problems`` (``list`` calls this once after each write)."""
        memo, flagged, dirty = {}, {}, False
        for eid in sorted(self._summaries):
            try:
                dirty |= self._check(eid, memo)
            except Exception as e:               # noqa: BLE001 -- degrade, report
                msg = '%s: cannot check for stale files (%s: %s)' % (eid, type(e).__name__, e)
                if msg not in self.problems:
                    self.problems.append(msg)
            if self._summaries[eid].stale:
                flagged[eid] = list(self._summaries[eid].stale)
        self._checked = True
        if dirty:
            self._write_index()
        return flagged

    def _refresh(self, eid, trust=False, write=True):
        """Check one entry now (and persist a change); its reasons. ``trust``: files
        with no stamp are taken as unchanged (a fit just stored)."""
        try:
            if self._check(eid, {}, trust) and write:
                self._write_index()
        except Exception as e:                   # noqa: BLE001 -- degrade, report
            self.problems.append('%s: cannot check for stale files (%s: %s)'
                                 % (eid, type(e).__name__, e))
        return list(self._summaries[eid].stale)

    def _expect(self, eid):
        """``{normcase path: (path, kind, expected hash | None, columns, display)}`` in
        a fixed order: the data files of the record (display: the dataset's), then
        ``_aux_files`` with their ``aux`` hashes (None for an entry stored before they
        were recorded; display: the file name, with its folder when two share one)."""
        import joint_fit_io as jio
        doc = self._doc(eid)
        rec = FitRecord.from_json(doc['record'])
        out = {}
        for d in rec.datasets:
            if not d.embedded and _pathlike(d.path):
                q = jio._resolve(d.path, self.path)
                out.setdefault(os.path.normcase(q), (q, 'data', d.file_hash, d.columns, d.display))
        aux = doc.get('aux') or []
        files = _aux_files(self._jpar(eid), rec.datasets, self.path)
        names = [os.path.basename(q) for _w, q in files]
        for n, (what, q) in enumerate(files):
            h = aux[n].get('sha1') if n < len(aux) and aux[n].get('what') == what else None
            shown = os.path.basename(q)
            if names.count(shown) > 1:
                shown = os.path.basename(os.path.dirname(q)) + '/' + shown
            out.setdefault(os.path.normcase(q), (q, what, h, None, shown))
        return out

    def _check(self, eid, memo, trust=False):
        """Update one summary's ``stamps`` and ``stale``; True when either changed."""
        s = self._summaries[eid]
        exp = self._expect(eid)         # the record decides what is checked; stamps cache it
        new, reasons = {}, []
        for q, _k, _w, _c, shown in exp.values():
            try:
                st = os.stat(q)
                cur = (float(st.st_mtime), int(st.st_size))
            except OSError:
                cur = None
            prev = s.stamps.get(q)
            if cur is None:
                state, cur = 'missing', (0.0, -1)
            elif trust and prev is None:
                state = 'ok'
            elif prev and (prev[0], prev[1]) == cur and prev[2] in _SETTLED:
                state = prev[2]
            else:
                state = self._hash_state(q, _k, _w, _c, cur, memo)
            new[q] = [cur[0], cur[1], state]
            if state in _REASON:
                reasons.append(_REASON[state] % shown)
            elif state == 'unknown':
                msg = ('cannot check %s: no hash of it was recorded with this entry'
                       % shown)
                if msg not in self.problems:
                    self.problems.append(msg)
        changed = new != s.stamps or reasons != s.stale
        s.stamps, s.stale = new, reasons
        return changed

    @staticmethod
    def _hash_state(q, kind, want, cols, cur, memo):
        if want is None:
            return 'unknown'
        key = (os.path.normcase(q), cur, kind == 'data', repr(cols))
        if key not in memo:
            try:
                memo[key] = (dataset_file_hash(q, cols) if kind == 'data'
                             else _sha1_file(q))
            except Exception:                    # noqa: BLE001 -- reported as unreadable
                memo[key] = None
        got = memo[key]
        return 'unreadable' if got is None else ('ok' if got == want else 'changed')

    # ------------------------------------------------ reopening (Task 7) --
    def spec(self, eid, data=None, resolve=None, classes=None, relocate_all=True):
        """The entry as a starting point (spec 6.3): ``(JointFitSpec, JointSettings,
        data, LoadReport)`` from its ``.jpar`` and embedded arrays, models carrying the
        stored values. Missing files are located as in ``live``."""
        spec, settings, data_out, report, _missing = self._load_spec(
            eid, data, resolve, classes, relocate_all)
        self._apply_moves(report, relocate_all)
        spec.library_parent = eid
        return spec, settings, data_out, report

    def live(self, eid, data=None, resolve=None, classes=None, relocate_all=True,
             with_spec=False, host_columns=None, read_unmatched=True):
        """Reopen the entry as a live fit (spec 6.4): ``(JointFit | None, LoadReport)``.

        Step 1 is ``spec`` -> ``compile`` -> ``_set_ranges`` with the stored windows;
        ``JointFit.restore_from_record`` does steps 2-6. A file that is not where the
        entry says (data, covariance, raw, the ``fname`` template) is passed to
        ``resolve(path) -> path | None`` (a callable or a mapping), once; a new location
        is offered to ``relocate`` as ``(old_dir, new_dir)`` (``report.relocations``,
        ``report.notes``) and applied to every entry when ``relocate_all``. The fit gets
        a stand-in result (ready for MCMC) only when everything was located and the
        residual reproduces; else ``result`` is None and the report says why. When the
        entry cannot be compiled at all (a model class gone, fewer than 2 datasets) the
        fit is None, the report names the reason, and the library is untouched (a move
        found on the way is applied only once the entry compiles).

        ``with_spec`` (WS3 T13, for the GUI): return ``(jf | None, report, spec,
        settings)`` instead, where ``spec`` is the very spec ``jf`` was compiled from
        (its entries' models are ``jf``'s models; ``spec.library_parent`` is ``eid``).

        ``host_columns`` and ``read_unmatched`` go to ``spec_from_jpar`` with ``data``
        (the GUI passes the columns each Data-list dataset was read on, so a dataset
        loaded on other columns than the entry's is never bound; final review C1)."""
        import joint_fit_io as jio
        rec = self.get(eid)
        spec, settings, data_out, report, missing = self._load_spec(
            eid, data, resolve, classes, relocate_all, host_columns=host_columns,
            read_unmatched=read_unmatched)
        try:
            jf = spec.compile(data_out, masks=None)
            xmin, xmax = jio.parse_fitrange(settings.fit_range)
            jf._set_ranges(xmin, xmax, ranges=spec.fit_ranges())
        except Exception as e:                   # noqa: BLE001 -- degrade, report
            why = ['%s: %s' % (os.path.basename(str(p)) if p else p, r)
                   for p, r in report.skipped]
            why += ['%s not found' % p for p in report.not_found]
            report.notes.append('the entry cannot be reopened as a live fit (%s: %s)%s'
                                % (type(e).__name__, e,
                                   ('; ' + '; '.join(why)) if why else ''))
            self._apply_moves(report, False, why='the entry could not be reopened')
            report.notes.extend(self._refresh(eid, write=False))   # nothing on disk
            return (None, report, spec, settings) if with_spec else (None, report)
        self._apply_moves(report, relocate_all)
        report.notes.extend(self._refresh(eid))
        lost = [n for n in report.notes if 'fitted without it' in n]
        cov_lost = [w for o in jf.objectives for w in (o.get('cov_notes') or [])]
        complete = (not missing and not report.not_found and not report.skipped
                    and not lost and not cov_lost
                    and len(jf.objectives) == len(rec.datasets))
        report.notes.extend(jf.restore_from_record(rec, self.snapshot(eid), complete))
        jf.library_parent = eid
        if with_spec:
            spec.library_parent = eid
            return jf, report, spec, settings
        return jf, report

    def _load_spec(self, eid, data, resolve, classes, relocate_all, host_columns=None,
                   read_unmatched=True):
        """``spec_from_jpar`` on the entry after locating its files: every stored path
        that does not exist (and is not a loaded host dataset) is passed to ``resolve``
        once; a found file gives a ``(old, new)`` folder pair (the file pair when it was
        renamed), applied (guarded: see ``_prefix_fn``) to this load's text only. The
        caller persists the pairs with ``_apply_moves``. Returns ``(spec, settings,
        data, report, missing)``; ``missing`` are the paths still not found;
        ``report.relocations`` lists ``(old, new, applied)`` (applied False until
        ``_apply_moves``)."""
        import joint_fit_io as jio
        look = resolve
        if isinstance(resolve, dict):
            table = {os.path.normcase(jio._norm(k)): v for k, v in resolve.items()}

            def look(p):
                return table.get(os.path.normcase(jio._norm(p)))
        jtext = self._jpar(eid)
        notes, relocs, asked, pending = [], [], set(), []

        def gone(text):
            return [(what, q) for what, q in _jpar_files(text, self.path)
                    if not os.path.exists(q) and not (
                        what == 'data file' and data and jio.loaded_key_for_path(data, q))]
        while look is not None:
            todo = [(w, q) for w, q in gone(jtext) if os.path.normcase(q) not in asked]
            if not todo:
                break
            what, q = todo[0]
            asked.add(os.path.normcase(q))
            try:
                new = look(q)
            except Exception as e:               # noqa: BLE001 -- the load goes on
                notes.append('resolve(%s) failed (%s: %s)' % (q, type(e).__name__, e))
                new = None
            if not new or not os.path.exists(new):
                continue
            new = jio._norm(new)
            same_name = (os.path.normcase(os.path.basename(new))
                         == os.path.normcase(os.path.basename(q)))
            if same_name:                        # the folder moved
                old_p, new_p = os.path.dirname(q), os.path.dirname(new)
            else:
                old_p, new_p = q, new
            counts = {'moved': set(), 'kept': set()}
            jtext, _ = _rewrite_jpar(jtext, _prefix_fn(old_p, new_p, self.path,
                                                       guard=True, counts=counts))
            relocs.append((old_p, new_p, False))
            pending.append({'what': what, 'q': q, 'old': old_p, 'new': new_p,
                            'counts': counts})
        missing = gone(jtext)
        spec, settings, data_out, report = jio.spec_from_jpar(
            jtext, self.path, data=data, resolve=None, classes=classes,
            embedded=self.embedded(eid), host_columns=host_columns,
            read_unmatched=read_unmatched)
        for what, q in missing:
            if what != 'data file':              # spec_from_jpar lists those as not_found
                notes.append('%s %s not found (%s)' % (what, os.path.basename(q), q))
        report.notes[:0] = notes
        report.relocations = relocs
        report._pending_moves = pending
        return spec, settings, data_out, report, [q for _w, q in missing]

    def _apply_moves(self, report, relocate_all, why='relocate_all=False'):
        """Persist the moves ``_load_spec`` found (guarded ``relocate`` over every
        entry) when ``relocate_all``; else only report them as offered. Notes say how
        many paths were rewritten and how many were left at the old place."""
        pending = getattr(report, '_pending_moves', None) or []
        report._pending_moves = []
        for k, mv in enumerate(pending):
            head = '%s %s not found at %s; found in %s: ' % (
                mv['what'], os.path.basename(mv['q']), mv['q'], mv['new'])
            if relocate_all:
                ids, counts = self._relocate(mv['old'], mv['new'], guard=True)
                report.notes.append(head + 'relocate(%r, %r) applied to %d entr%s, %s'
                                    % (mv['old'], mv['new'], len(ids),
                                       'y' if len(ids) == 1 else 'ies', _move_note(counts)))
                report.relocations[k] = (mv['old'], mv['new'], True)
            else:
                report.notes.append(head + 'relocate(%r, %r) offered, not applied (%s); in '
                                    'this load %s' % (mv['old'], mv['new'], why,
                                                      _move_note(mv['counts'])))

    def relocate(self, old_prefix, new_prefix):
        """Moved files (spec 5.3): in every entry's ``.jpar`` and record, rewrite each
        stored path under ``old_prefix`` (a folder, or one file) to the same place under
        ``new_prefix`` -- data, covariance and raw files, embedded labels, the
        ``fname`` template and the records' model files -- stored relative to the
        library when possible. Returns the ids changed. Purely textual: whether the
        files exist is not checked (``live`` applies the moves it finds guarded)."""
        return self._relocate(old_prefix, new_prefix)[0]

    def _relocate(self, old_prefix, new_prefix, guard=False):
        """``relocate``; ``(ids changed, {'moved', 'kept'} path sets)``. With ``guard`` a
        path moves only when its file is gone from the old place and is at the new."""
        counts = {'moved': set(), 'kept': set()}
        fn = _prefix_fn(old_prefix, new_prefix, self.path, guard=guard, counts=counts)
        same = lambda p: p                      # noqa: E731
        changed = []
        for s in self._listed():
            jtext, doc = self._jpar(s.id), self._doc(s.id)
            j0, d0 = _rewrite_entry(jtext, doc, same, self.path)
            j2, d2 = _rewrite_entry(jtext, doc, fn, self.path)
            # JSON text, not ==: a NaN (stderr, covar) never equals itself
            if j2 == j0 and json.dumps(d2, sort_keys=True) == json.dumps(d0, sort_keys=True):
                continue
            if self.path is None:
                _, d, arrays = self._mem[s.id]
                self._mem[s.id] = (j2, d, arrays)
            else:
                _atomic_text(self._file(s.id, _EXT_JPAR), j2)
            self._summaries[s.id].stamps = {}     # the paths moved: re-stamp them (before
            self._summaries[s.id].stale = []      # the write, so index.json holds none)
            self._write_doc(s.id, d2)
            changed.append(s.id)
        return changed, counts

    def export(self, eid, path, with_results=True):
        """Write the entry as a standalone ``.jpar`` at ``path``, paths relative to its
        folder (spec 5.3); with ``with_results`` also ``<stem>.snapshot.npz`` and
        ``<stem>.result.json`` beside it. Embedded data is only in those files, so a
        standalone ``.jpar`` reports that it cannot reopen an embedded dataset."""
        jtext, doc, arrays = self._load(eid)
        path = os.path.abspath(path)
        dest = os.path.dirname(path)
        os.makedirs(dest, exist_ok=True)
        jtext2, doc2 = _rebase(jtext, doc, self.path, dest)
        stem = path[:-len(_EXT_JPAR)] if path.lower().endswith(_EXT_JPAR) else path
        if with_results:
            write_npz(stem + _EXT_NPZ, arrays)
        _atomic_text(path, jtext2)
        if with_results:
            _atomic_json(stem + _EXT_RESULT, doc2)
        return path

    def save_as(self, path):
        """Write every entry into the folder ``path`` (paths rebased to it) and use it
        from now on; an in-memory library becomes a folder library."""
        new = os.path.normpath(os.path.abspath(path))
        os.makedirs(new, exist_ok=True)
        moved = [(s.id,) + _rebase(*self._load(s.id)[:2], self.path, new)
                 + (self._arrays(s.id),) for s in self._listed()]
        # a write that fails part-way leaves this library as it was: nothing is lost
        old = self.path, self._mem, self._docs, self._summaries
        self.path, self._mem, self._docs, self._summaries = new, {}, {}, {}
        try:
            for eid, jtext, doc, arrays in moved:
                self._write_entry(eid, jtext, doc, arrays)
        except BaseException:
            self.path, self._mem, self._docs, self._summaries = old
            raise
        self._write_index()

    # ------------------------------------------ comparisons (Task 10) --
    def compatible_with(self, id_or_key):
        """Spec 7.1: the ids (creation order) whose whole fit is comparable (WS2 4) with
        the entry ``id_or_key`` (never the entry itself) or with a ``comparability_key``
        dict. Reads only ``result.json``; an entry that cannot be read is skipped and
        reported in ``problems``."""
        own = None
        if isinstance(id_or_key, dict):
            key = id_or_key
        else:
            own = id_or_key
            key = self.get(own).key
        out = []
        for s in self._listed():
            if s.id == own:
                continue
            try:
                k = self.get(s.id).key
            except Exception as e:                   # noqa: BLE001 -- degrade, report
                self._problem('%s: cannot read its comparability key (%s: %s)'
                              % (s.id, type(e).__name__, e))
                continue
            if jfst._first_difference(key, k) is None:
                out.append(s.id)
        return out

    def containing(self, dataset):
        """Spec 7.2: the ids (creation order) of the entries that include ``dataset``, a
        data-file path or a ``DatasetRef``. Identity is the normalised resolved path
        plus ``file_hash``; an embedded dataset (either side) matches by ``file_hash``
        only. A path whose file cannot be read matches by path alone."""
        return list(self._positions(dataset))

    def _problem(self, msg):
        if msg not in self.problems:
            self.problems.append(msg)

    def _ref_path(self, ref):
        """The normcased absolute path of a stored ``DatasetRef``, None when embedded."""
        import joint_fit_io as jio
        if ref.embedded or not _pathlike(ref.path):
            return None
        return os.path.normcase(jio._resolve(ref.path, self.path))

    def _query(self, dataset):
        """``(normcased path | None, hash_of(columns) -> str | None)`` of a query."""
        import joint_fit_io as jio
        if isinstance(dataset, DatasetRef):
            p = self._ref_path(dataset)
            return p, (lambda cols, h=dataset.file_hash: h)
        p = jio._norm(str(dataset))
        memo = {}

        def hash_of(cols):
            k = repr(cols)
            if k not in memo:
                try:
                    memo[k] = dataset_file_hash(p, cols)
                except Exception:                    # noqa: BLE001 -- match by path
                    memo[k] = None
            return memo[k]
        return os.path.normcase(p), hash_of

    def _positions(self, dataset):
        """``{id: [dataset positions]}`` of the entries that include ``dataset`` (every
        position, so two datasets on one file stay apart), in creation order."""
        qpath, qhash = self._query(dataset)
        out = {}
        for s in self._listed():
            try:
                refs = self.get(s.id).datasets
            except Exception as e:                   # noqa: BLE001 -- degrade, report
                self._problem('%s: cannot read its datasets (%s: %s)'
                              % (s.id, type(e).__name__, e))
                continue
            pos = [i for i, r in enumerate(refs) if _same_dataset(
                qpath, qhash, self._ref_path(r), r)]
            if pos:
                out[s.id] = pos
        return out


def _same_dataset(qpath, qhash, rpath, ref):
    """True when the stored ``ref`` (at ``rpath``, None when embedded) is the queried
    dataset: path and ``file_hash`` agree; with an embedded side, ``file_hash`` alone."""
    h = qhash(ref.columns)
    if qpath is None or rpath is None:
        return h is not None and h == ref.file_hash
    return rpath == qpath and (h is None or h == ref.file_hash)

def _summary(rec, prev=None):
    """The index line of ``rec``; the staleness state of ``prev`` (the entry's earlier
    summary) is carried over, so a rebuild never loses it."""
    res = rec.result or {}
    return FitSummary(
        id=rec.id, name=rec.name, kind=rec.kind, created=rec.created,
        displays=[d.display for d in rec.datasets],
        refs=[(d.path, d.file_hash) for d in rec.datasets],
        n_free=sum(1 for p in rec.params.values() if p.get('vary')),
        n_shared=sum(1 for s in rec.param_state.values() if s.startswith('shared(')),
        chisqr=res.get('chisqr'), redchi=res.get('redchi'), label=res.get('label'),
        parent=rec.parent, portable=bool(rec.portable),
        reopenable=bool(rec.reopenable[0]),
        stale=list(prev.stale) if prev else [],
        stamps={k: list(v) for k, v in prev.stamps.items()} if prev else {})


def _settings_as_run(jf, snap):
    """The ``JointSettings`` of the last fit from the snapshot and ``jf._fit_args``
    (what ``spec_from_jointfit`` records; used on the degraded store path)."""
    import joint_fit_io as jio
    fa = getattr(jf, '_fit_args', None) or {}

    def num(v):
        return '' if v is None else repr(float(v))
    rescale = None
    if getattr(jf, 'rescale_errors', None):
        rescale = jf.rescale_errors + (' inflate_only' if jf.rescale_inflate_only else '')
    return jio.JointSettings(
        fit_range=('%s:%s' % (num(fa.get('xmin')), num(fa.get('xmax')))) if fa else '',
        fit_method=str(snap.method or fa.get('fit_method') or ''),
        fit_scale=str(snap.fit_scale or fa.get('fit_scale') or ''),
        fit_iterations=('' if fa.get('maxiter') is None else str(int(fa['maxiter']))),
        cov_mode=snap.cov_mode if snap.cov_in_use else None, rescale_errors=rescale)


def _fallback_datasets(jf):
    """``(spec-like, embedded)`` when ``spec_from_jointfit`` failed: a dataset whose
    name names a file that holds its data is file-backed; every other one is embedded
    (its full x, y, yerr kept in the entry), so the refs say where the data is."""
    import types
    import joint_data_io as jdio
    import joint_fit_io as jio
    entries, embedded = [], {}
    for o in jf.objectives:
        p = jio._path_part(o['name'])
        fb = False
        if os.path.isfile(p):
            try:
                fb = dataset_file_hash(p) == jdio.file_hash(o['x'], o['y'], o['yerr'])
            except Exception:                    # noqa: BLE001 -- then embed it
                fb = False
        if fb:
            name = '%d<>%s' % (len(entries), jio._norm(p))
        else:
            name = o['name']
            embedded[name] = {'x': np.asarray(o['x'], float),
                              'y': np.asarray(o['y'], float),
                              'yerr': np.asarray(o['yerr'], float)}
        entries.append(types.SimpleNamespace(name=name, embedded=not fb, columns=None))
    return types.SimpleNamespace(datasets=entries), embedded


def _build_entry(jf, name, notes, kind, parent, sources, base, eid, created):
    """``(jpar_text, result_doc, arrays)`` of a new entry for the fit ``jf`` last ran;
    paths relative to ``base`` (absolute when None)."""
    import joint_data_io as jdio
    import joint_fit_io as jio
    import joint_fit_spec as jfspec
    snap = getattr(jf, 'last_snapshot', None)
    if snap is None:
        raise ValueError('no snapshot: the fit has not run, or its snapshot failed; '
                         'nothing to store')
    try:
        spec, settings, embedded, sp_notes = jfspec.spec_from_jointfit(jf, sources)
        jtext = jio.jpar_text(spec, settings, base_dir=base)
        lossy = [n for n in sp_notes if not any(k in n for k in _KEPT)]
        reopenable = (not lossy, '; '.join(sp_notes))
    except Exception as e:                       # noqa: BLE001 -- degrade, report
        spec, embedded = _fallback_datasets(jf)
        settings = _settings_as_run(jf, snap)
        jtext = jio._MAGIC + '\n'
        reopenable = (False, 'the fit could not be written as a .jpar (%s: %s)'
                      % (type(e).__name__, e))
    # the PDB template ('fname') relative to the library, like the data (spec 5.3);
    # build_model resolves a relative fname against the .jpar folder
    jtext, paths = _rewrite_jpar(jtext, lambda p: p, fname_fn=lambda p: (
        jio._portable(p, base) if os.path.isabs(p) else p))

    snap_json, arrays = snapshot_to_files(snap)
    short = jfst.short_names([o['name'] for o in jf.objectives])
    refs, items = [], []
    for idx, o in enumerate(jf.objectives):
        e = spec.datasets[idx]
        emb = bool(e.embedded)
        path = None
        if not emb:
            absp = jio._path_part(e.name)
            path = jio._portable(absp, base)
            paths.append(path)
            try:
                fh = dataset_file_hash(absp, e.columns)
            except Exception:                    # noqa: BLE001 -- the data as fitted
                fh = jdio.file_hash(o['x'], o['y'], o['yerr'])
        else:
            fh = jdio.file_hash(o['x'], o['y'], o['yerr'])
        sd = snap.datasets[idx]
        files = {k: jio._portable(v, base) if _pathlike(v) else v
                 for k, v in (sd.model_files or {}).items()}
        paths.extend(v for v in files.values() if _pathlike(v))
        refs.append(DatasetRef(path=path, embedded=emb, file_hash=fh,
                               columns=dict(e.columns) if e.columns else None,
                               model_class=sd.model_class, model_files=files,
                               display=short[o['name']]))
        old = e.name if emb else jio._path_part(e.name)
        if old not in embedded:
            continue
        v, k = embedded[old], len(items)
        for part in ('x', 'y', 'yerr', 'mask'):
            if part in v and v[part] is not None:
                a = np.asarray(v[part], bool if part == 'mask' else float)
                arrays['emb/%d/%s' % (k, part)] = a
        items.append({'k': k, 'dataset': idx, 'embedded_dataset': emb,
                      'label': e.name if emb else jio._portable(old, base),
                      'parts': sorted(p for p in v if v[p] is not None),
                      'cov': (_enc(v['cov'], 'emb/%d/cov' % k, arrays)
                              if v.get('cov') is not None else None)})

    res = getattr(jf, 'result', None)
    rp = getattr(res, 'params', None)
    if rp is None or set(rp.keys()) != set(jf.master_params.keys()):
        rp = jf.master_params
    params = {k: {'value': float(p.value), 'stderr': _num(p.stderr), 'vary': bool(p.vary),
                  'min': _num(p.min), 'max': _num(p.max), 'expr': p.expr or None}
              for k, p in rp.items()}
    state = {}
    for k, p in jf.master_params.items():
        n = len(jf.param_map.get(k, ()))
        state[k] = ('expr' if p.expr else 'shared(%d)' % n if n > 1
                    else 'free' if p.vary else 'fixed')
    local_map = [{} for _ in jf.objectives]
    for mk, eps in jf.param_map.items():
        for (i, lk) in eps:
            local_map[int(i)][lk] = mk
    terms = jfst.per_dataset_objective(snap)
    diag = getattr(jf, 'last_diagnostics', None)
    try:
        _jenc(diag)
    except TypeError:
        diag = None                              # not storable: the record has none
    result = {'method': snap.method, 'scale': snap.fit_scale,
              'success': bool(getattr(res, 'success', False)),
              'message': str(getattr(res, 'message', '') or ''),
              'nfev': None if getattr(res, 'nfev', None) is None else int(res.nfev),
              'chisqr': float(snap.chisqr), 'redchi': _num(getattr(res, 'redchi', None)),
              'ndata': int(snap.ndata), 'nvarys': int(snap.nvarys),
              'label': terms[1].get('objective_label'), 'fit_label': snap.label,
              'warnings': [str(w) for w in snap.warnings]}
    mcmc = getattr(jf, 'mcmc_summary', None)
    if snap.method == 'emcee' and mcmc:
        # spec 34 5.10: the convergence summary (with frozen_c_check and the LOO rows when
        # they were shown); a plain dict, so FORMAT stays 1 and older readers ignore it
        result['mcmc'] = json.loads(json.dumps(mcmc))
    rec = FitRecord(
        id=eid, name=str(name), kind=kind, created=created, notes=str(notes or ''),
        parent=parent, format=FORMAT, datasets=refs, settings=settings,
        key=jfst.comparability_key(snap), params=params, param_state=state,
        local_map=local_map, result=result, terms=terms,
        ic=jfst.information_criteria(snap), diagnostics=diag,
        var_names=tuple(snap.var_names), covar=snap.covar,
        portable=_all_relative(paths, base), reopenable=reopenable)
    doc = {'format': FORMAT, 'record': rec.to_json(), 'embedded': items,
           'snapshot': snap_json, 'aux': _aux_hashes(jtext, refs, base)}
    return jtext, doc, arrays


# Task 10: the comparison renderers live in joint_fit_compare (it imports this module,
# so the names are re-exported here at the end, once FitLibrary exists).
from joint_fit_compare import (DatasetHistory, dataset_history,  # noqa: E402,F401
                               format_dataset_history, format_library_table,
                               format_param_diff)
