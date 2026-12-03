"""
joint_fit_compare.py -- WS3 comparisons of stored joint fits (spec
handoff/24-spec-ws3-library.md 7.1, 7.2).

* ``format_library_table(lib, ids=None, reference=None)``: whole fit against whole fit,
  one row per entry, ranked by the calibrated WS2 Delta (``compare_fits``) against a
  reference, with a differences column read off ``param_state``.
* ``format_param_diff(lib, id_a, id_b)``: two entries parameter by parameter, lined up
  by ``(dataset identity, local key)``.
* ``dataset_history(lib, dataset, ...)`` / ``format_dataset_history(h)``: one dataset
  across many joint fits; its parameters (shared and fit), its own chi2/n, and on
  request the correlations of its free parameters with the shared ones.

Everything is read from the library's stored records and snapshots: nothing here
evaluates a model. Report text is ASCII. Qt-free; at the repo root, never in
Functions/<category>/. ``joint_fit_library`` re-exports these names; it is imported
lazily here, because it imports this module at its end.
"""
from __future__ import annotations

import dataclasses

import numpy as np

import joint_fit_stats as jfst

MAX_DIFFERENCES = 4            # items in the differences column before '(+N more)'
CORR_FLAG = 0.9                # correlations above this |r| are flagged '*'
_FLAGS = ('shared', 'fixed', 'expr')


# ----------------------------------------------------------------- helpers --
def _kind(k):
    return 'auto' if k == 'autosaved' else str(k)


def _date(created):
    return (created or '')[:16].replace('T', ' ')


def _cat(state):
    """'shared' | 'fixed' | 'expr' | 'free' | None (no such parameter)."""
    if state is None:
        return None
    return 'shared' if state.startswith('shared(') else state


def _shown(rec, mk):
    """The state of master ``mk`` as shown: ``param_state``, plus ``', fixed'`` for a
    shared master that does not vary (``param_state`` says only ``shared(n)``)."""
    s = rec.param_state.get(mk)
    if s and s.startswith('shared(') and not (rec.params.get(mk) or {}).get('vary', True):
        return s + ', fixed'
    return s


def _flags(state):
    """The set of ``_FLAGS`` a shown state carries (``'shared(4), fixed'``: both)."""
    if state is None:
        return None
    out = set()
    if state.startswith('shared('):
        out.add('shared')
    if state == 'fixed' or state.endswith(', fixed'):
        out.add('fixed')
    if state == 'expr':
        out.add('expr')
    return out


def _num(v, fmt='%.4g'):
    return '-' if v is None else fmt % v


def _cell(par, state):
    """``value +- stderr [state]`` (no ``+-`` without a stderr, or when fixed); ``-``
    when there is no value."""
    if par is None or par.get('value') is None:
        return '-'
    if par.get('stderr') is None or 'fixed' in _flags(state or ''):
        return '%.6g [%s]' % (par['value'], state)
    return '%.6g +- %.2g [%s]' % (par['value'], par['stderr'], state)


def _table(rows, right=()):
    """Rows of strings as aligned text (columns in ``right`` right-aligned)."""
    if not rows:
        return []
    w = [max(len(r[c]) for r in rows) for c in range(len(rows[0]))]
    out = []
    for r in rows:
        cells = [(r[c].rjust(w[c]) if c in right else r[c].ljust(w[c]))
                 for c in range(len(r))]
        out.append('  '.join(cells).rstrip())
    return out


def _model_order(lib, eid, rec):
    """Per dataset position, the local keys of ``rec.local_map`` in the model's own
    order (the parameter lines of the entry's ``.jpar`` block); the ``local_map``
    order when the ``.jpar`` does not have the blocks (a degraded entry)."""
    import joint_fit_io as jio
    blocks = []
    try:
        blocks = jio.parse_jpar(lib._jpar(eid)).get('blocks') or []
    except Exception:                            # noqa: BLE001 -- local_map order
        blocks = []
    out = []
    for i, lm in enumerate(rec.local_map):
        names = []
        if len(blocks) == len(rec.local_map):
            b = blocks[i]
            for ln in list(b.get('sfit') or []) + list(b.get('mfit') or []):
                n = ln.split('\t', 1)[0].strip()
                if n in lm and n not in names:
                    names.append(n)
        out.append(names + [k for k in lm if k not in names])
    return out


def _pair(lib, ra, rb):
    """``{a position: b position}``: each dataset of A with the same dataset of B
    (identity: path + ``file_hash``, embedded by ``file_hash``), each B dataset used
    once. Among the matches, one with the same window and data_hash (``key``) comes
    first (one file fitted at two windows), then the same position, then order."""
    import joint_fit_library as jlib
    pa = [lib._ref_path(r) for r in ra.datasets]
    pb = [lib._ref_path(r) for r in rb.datasets]

    def kd(rec, i):
        try:
            d = rec.key['datasets'][i]
            return (tuple(d['window']), d['data_hash'])
        except Exception:                        # noqa: BLE001 -- no key: identity only
            return None
    used, out = set(), {}
    for i, r in enumerate(ra.datasets):
        ka = kd(ra, i)
        cand = [j for j in range(len(rb.datasets)) if j not in used
                and jlib._same_dataset(pa[i], lambda cols, h=r.file_hash: h, pb[j],
                                       rb.datasets[j])]
        cand.sort(key=lambda j: (ka is None or kd(rb, j) != ka, j != i, j))
        if cand:
            used.add(cand[0])
            out[i] = cand[0]
    return out


def _endpoints(rec):
    """``{master: {(position, local key)}}``."""
    out = {}
    for i, lm in enumerate(rec.local_map):
        for lk, mk in lm.items():
            out.setdefault(mk, set()).add((i, lk))
    return out


def _state(rec, pos, lk):
    if pos is None:
        return None
    mk = rec.local_map[pos].get(lk)
    return None if mk is None else _shown(rec, mk)


def _differences(lib, id_ref, id_e):
    """The differences of entry ``id_e`` against ``id_ref`` read off ``param_state``,
    keyed by ``(dataset identity, local key)``: ``+fixed: b`` (fixed here, not in the
    reference), ``-shared: a``, ``+expr: c``, ``~shared: a`` (shared in both, other
    datasets), ``+param: c`` / ``-param: c`` (a parameter only one side has). In model
    order of the reference, each item once."""
    rr, re_ = lib.get(id_ref), lib.get(id_e)
    pairs = _pair(lib, rr, re_)
    inv = {j: i for i, j in pairs.items()}
    order_r, order_e = _model_order(lib, id_ref, rr), _model_order(lib, id_e, re_)
    keys = []
    for ks in order_r + order_e:
        keys.extend(k for k in ks if k not in keys)
    ep_r, ep_e = _endpoints(rr), _endpoints(re_)
    items = []
    for lk in keys:
        for i, j in sorted(pairs.items()):
            sr, se = _state(rr, i, lk), _state(re_, j, lk)
            if sr is None and se is None:
                continue
            if sr is None:
                items.append('+param: %s' % lk)
                continue
            if se is None:
                items.append('-param: %s' % lk)
                continue
            fr, fe = _flags(sr), _flags(se)
            items += ['-%s: %s' % (f, lk) for f in _FLAGS if f in fr and f not in fe]
            items += ['+%s: %s' % (f, lk) for f in _FLAGS if f in fe and f not in fr]
            if 'shared' in fr and 'shared' in fe:
                gr = {(pairs.get(a), k) for a, k in ep_r[rr.local_map[i][lk]]}
                ge = {(b, k) for b, k in ep_e[re_.local_map[j][lk]] if b in inv}
                if gr != ge:
                    items.append('~shared: %s' % lk)
    out = []
    for it in items:
        if it not in out:
            out.append(it)
    return out


def _cap(items, n=MAX_DIFFERENCES):
    if not items:
        return '-'
    shown = items[:n]
    if len(items) > n:
        shown.append('(+%d more)' % (len(items) - n))
    return '; '.join(shown)


# ------------------------------------------------- whole fit vs whole fit --
def format_library_table(lib, ids=None, reference=None):
    """Spec 7.1: one row per entry (``ids``, default every entry in creation order),
    ranked by the calibrated Delta (``compare_fits(reference, entry).sum_d``; positive:
    the entry is better) against ``reference`` (default the first id). Columns: rank,
    kind (saved/auto), name, date, n datasets, n free, n shared, chi2_red, Delta, z,
    stale, objective label, differences against the reference (``param_state``, at
    most 4 items). Entries that are not comparable with the reference are listed
    after the table with the ``NotComparable`` message, never ranked. Reads stored
    snapshots only."""
    sums = {s.id: s for s in lib.list()}
    ids = list(sums) if ids is None else list(ids)
    if reference is None:
        if not ids:
            return 'the library has no entries'
        reference = ids[0]
    if reference not in ids:
        ids.insert(0, reference)
    for i in ids:
        if i not in sums:
            raise KeyError('no entry %r in the library' % (i,))
    ref = sums[reference]
    try:
        ref_snap = lib.snapshot(reference)
    except Exception as e:
        raise ValueError("the reference entry '%s' (%s) cannot be read, so nothing can "
                         "be ranked against it (%s: %s)"
                         % (ref.name, reference, type(e).__name__, e)) from e
    ranked, refused, failed = [], [], []
    for i in ids:
        if i == reference:
            ranked.append((0.0, None, i, '(reference)'))
            continue
        try:
            c = jfst.compare_fits(ref_snap, lib.snapshot(i))
        except jfst.NotComparable as e:
            refused.append((i, str(e)))
            continue
        except Exception as e:                   # noqa: BLE001 -- degrade, report
            failed.append((i, '%s: %s' % (type(e).__name__, e)))
            continue
        if not np.isfinite(c.sum_d):             # never ranked arbitrarily
            failed.append((i, 'Delta is not finite (%r)' % (c.sum_d,)))
            continue
        try:
            diff = _cap(_differences(lib, reference, i))
        except Exception as e:                   # noqa: BLE001 -- degrade, report
            failed.append((i, 'differences could not be read (%s: %s)'
                           % (type(e).__name__, e)))
            continue
        ranked.append((c.sum_d, c.z, i, diff))
    order = sorted(range(len(ranked)), key=lambda k: (-ranked[k][0], k))
    rows = [('#', 'kind', 'name', 'date', 'nds', 'free', 'shared', 'chi2_red', 'Delta',
             'z', 'stale', 'objective', 'differences')]
    for n, k in enumerate(order, 1):
        sd, z, i, diff = ranked[k]
        s = sums[i]
        rows.append((str(n), _kind(s.kind), s.name, _date(s.created), str(len(s.displays)),
                     str(s.n_free), str(s.n_shared), _num(s.redchi),
                     '%+.4g' % sd, _num(z, '%.2f'), 'yes' if s.stale else '',
                     s.label or '-', diff))
    lines = ["%d entries; ranked by Delta = Sum d against '%s' (positive: better than "
             "the reference; WS2 calibrated comparison)" % (len(ids), ref.name)]
    lines += _table(rows, right=(0, 4, 5, 6, 7, 8, 9))
    stale = [sums[i] for i in ids if sums[i].stale]
    if stale:
        lines.append('stale entries:')
        lines += ['  %s: %s' % (s.name, '; '.join(s.stale)) for s in stale]
    if refused:
        lines.append('not comparable with %s:' % ref.name)
        lines += ['  %s (%s): %s' % (sums[i].name, _kind(sums[i].kind), m)
                  for i, m in refused]
    if failed:
        lines.append('could not be compared:')
        lines += ['  %s (%s): %s' % (sums[i].name, _kind(sums[i].kind), m)
                  for i, m in failed]
    return '\n'.join(lines)


def format_param_diff(lib, id_a, id_b):
    """Spec 7.1: entries A and B parameter by parameter, one line per ``(dataset
    display, local key)`` with ``value +- stderr [state]`` for A and B side by side.
    Rows line up by dataset identity (path + ``file_hash``), so a parameter shared in
    one fit and per-dataset in the other still lines up. A key that maps to one
    master in A and one in B over several datasets (shared) is listed once under
    ``shared``."""
    ra, rb = lib.get(id_a), lib.get(id_b)
    pairs = _pair(lib, ra, rb)
    oa, ob = _model_order(lib, id_a, ra), _model_order(lib, id_b, rb)
    rows = []                                    # (a pos | None, b pos | None, local)
    for i in range(len(ra.datasets)):
        j = pairs.get(i)
        keys = list(oa[i]) + ([k for k in ob[j] if k not in oa[i]] if j is not None else [])
        rows += [(i, j, k) for k in keys]
    for j in range(len(rb.datasets)):
        if j not in pairs.values():
            rows += [(None, j, k) for k in ob[j]]

    def master(rec, pos, lk):
        return None if pos is None else rec.local_map[pos].get(lk)

    groups = {}
    for r in rows:
        groups.setdefault((master(ra, r[0], r[2]), master(rb, r[1], r[2])), []).append(r)

    def cells(i, j, lk):
        ma, mb = master(ra, i, lk), master(rb, j, lk)
        return (_cell(ra.params.get(ma), _shown(ra, ma)) if ma else '-',
                _cell(rb.params.get(mb), _shown(rb, mb)) if mb else '-')

    shared, per = [], []
    done = set()
    for r in rows:
        g = (master(ra, r[0], r[2]), master(rb, r[1], r[2]))
        is_sh = len(groups[g]) > 1 and any(
            _cat(rec.param_state.get(m)) == 'shared' for rec, m in zip((ra, rb), g) if m)
        if is_sh:
            if g not in done:
                done.add(g)
                shared.append(('  %s' % r[2], '(%d datasets)' % len(groups[g]))
                              + cells(*r))
        else:
            disp = (ra.datasets[r[0]].display if r[0] is not None
                    else rb.datasets[r[1]].display)
            per.append(('  %s' % disp, r[2]) + cells(*r))
    lines = ['A: %s (%s, %s)' % (ra.name, _kind(ra.kind), _date(ra.created)),
             'B: %s (%s, %s)' % (rb.name, _kind(rb.kind), _date(rb.created)),
             'value +- stderr [state in that fit]; rows line up by dataset and local key']
    body = _table([('', '', 'A', 'B')] + shared + per)
    lines.append(body[0])
    if shared:
        lines.append('shared')
        lines += body[1:1 + len(shared)]
    if per:
        lines.append('per dataset')
        lines += body[1 + len(shared):]
    unpaired = [rb.datasets[j].display for j in range(len(rb.datasets))
                if j not in pairs.values()]
    lone = [ra.datasets[i].display for i in range(len(ra.datasets)) if i not in pairs]
    if lone:
        lines.append('only in A: %s' % ', '.join(lone))
    if unpaired:
        lines.append('only in B: %s' % ', '.join(unpaired))
    return '\n'.join(lines)


# ------------------------------------------------ one dataset, many fits --
@dataclasses.dataclass
class DatasetHistory:
    """Spec 7.2. One column per entry that includes the dataset (``ids``; an entry
    that includes it twice, e.g. two windows of one file, gets one column per dataset,
    keyed ``'<id>[<position>]'``), one row per local parameter key (``rows``).
    ``cells[(row, column)] = (value, stderr, state)``; ``quality[column]`` the
    dataset's own marginal chi2/n (None where not comparable); ``comparable[column]``
    None or the reason it differs from the reference column; ``correlations[(free row,
    shared row, column)]`` only when asked for. ``headers[column] = (name, kind,
    display)``, ``entries[column] = (entry id, dataset position)``."""
    dataset: object                              # DatasetRef
    ids: list
    rows: list
    cells: dict
    quality: dict
    comparable: dict
    correlations: dict | None
    headers: dict = dataclasses.field(default_factory=dict)
    entries: dict = dataclasses.field(default_factory=dict)
    reference: str | None = None
    notes: list = dataclasses.field(default_factory=list)


def _cov_difference(ca, cb):
    if ca is None or cb is None:
        return 'covariance %s vs %s' % ('none' if ca is None else 'attached',
                                        'none' if cb is None else 'attached')
    if ca[0] != cb[0]:
        return 'covariance source %s vs %s' % (ca[0], cb[0])
    if ca[1] != cb[1]:
        return 'covariance content differs (terms, weights or sigma_meas)'
    return 'covariance mode %s vs %s' % (ca[2], cb[2])


def _dataset_difference(ke, qe, kr, qr):
    """Why dataset ``qe`` of key ``ke`` is not comparable with dataset ``qr`` of the
    reference key ``kr`` (this vs the reference), or None: fit scale, window, active
    index, data, covariance, error rescale."""
    if ke['fit_scale'] != kr['fit_scale']:
        return 'fit scale %s vs %s' % (ke['fit_scale'], kr['fit_scale'])
    a, b = ke['datasets'][qe], kr['datasets'][qr]
    if tuple(a['window']) != tuple(b['window']):
        return 'window %s vs %s' % (jfst._fmt_window(a['window']),
                                    jfst._fmt_window(b['window']))
    if a['index_hash'] != b['index_hash']:
        return 'active index (mask) differs'
    if a['data_hash'] != b['data_hash']:
        return 'data (x, y, yerr) differs'
    if a['cov'] != b['cov']:
        return _cov_difference(a['cov'], b['cov'])
    if ke['rescale'] != kr['rescale']:
        return 'error rescale %s vs %s' % (ke['rescale'], kr['rescale'])
    return None


def _query_ref(lib, dataset, first):
    """The ``DatasetRef`` the history is about."""
    import joint_fit_io as jio
    import joint_fit_library as jlib
    if isinstance(dataset, jlib.DatasetRef):
        return dataset
    p = jio._norm(str(dataset))
    if first is not None:
        return dataclasses.replace(first, path=p, embedded=False)
    try:
        h = jlib.dataset_file_hash(p)
    except Exception:                            # noqa: BLE001 -- only a label here
        h = ''
    return jlib.DatasetRef(path=p, embedded=False, file_hash=h, columns=None,
                           model_class='', model_files={},
                           display=p.replace('\\', '/').rsplit('/', 1)[-1])


def dataset_history(lib, dataset, ids=None, correlations=False, reference=None):
    """Spec 7.2: ``dataset`` (a path or a ``DatasetRef``) across the entries that
    include it (``ids`` restricts and orders them; default every one, creation order).
    Rows are its local parameter keys (the union, in model order of the first
    column); cells come from each record's ``params`` / ``param_state`` via
    ``local_map``. A column is comparable when this dataset's key entry (data_hash,
    window, index_hash, cov) and the fit scale and rescale setting agree with the
    ``reference`` column (an entry id or column key; default the first column); a
    column that is not keeps its values but its quality is None. With
    ``correlations=True``: per column, ``covar[i,j]/sqrt(covar[i,i] covar[j,j])``
    for each free row with each shared row (both in ``var_names``)."""
    found = lib._positions(dataset)
    names = {s.id: s for s in lib._listed()}
    notes = []
    if ids is None:
        order = list(found)
    else:
        order = []
        for i in ids:
            if i in found:
                order.append(i)
            else:
                notes.append('%s: does not include this dataset'
                             % (names[i].name if i in names else i))
    recs = {i: lib.get(i) for i in order}
    first = None
    if order:
        first = recs[order[0]].datasets[found[order[0]][0]]
    h = DatasetHistory(dataset=_query_ref(lib, dataset, first), ids=[], rows=[], cells={},
                       quality={}, comparable={}, correlations={} if correlations else None,
                       notes=notes)
    for i in order:
        rec, pos = recs[i], found[i]
        model = _model_order(lib, i, rec)
        for p in pos:
            col = i if len(pos) == 1 else '%s[%d]' % (i, p)
            h.ids.append(col)
            h.entries[col] = (i, p)
            h.headers[col] = (rec.name, _kind(rec.kind), rec.datasets[p].display)
            for lk in model[p]:
                if lk not in h.rows:
                    h.rows.append(lk)
                mk = rec.local_map[p][lk]
                par = rec.params.get(mk) or {}
                h.cells[(lk, col)] = (par.get('value'), par.get('stderr'),
                                      _shown(rec, mk))
    if not h.ids:
        return h
    if reference is None:
        reference = h.ids[0]
    elif reference not in h.entries:
        cols = [c for c in h.ids if h.entries[c][0] == reference]
        if not cols:
            raise ValueError('reference %r does not include this dataset, or is not '
                             'among ids' % (reference,))
        reference = cols[0]
    h.reference = reference
    ri, rp = h.entries[reference]
    kref = recs[ri].key
    for col in h.ids:
        i, p = h.entries[col]
        rec = recs[i]
        why = _dataset_difference(rec.key, p, kref, rp)
        h.comparable[col] = why
        terms = rec.terms[0] if rec.terms else []
        h.quality[col] = (terms[p].chi2_per_point
                          if why is None and p < len(terms) else None)
        if correlations:
            _add_correlations(h, col, rec, p)
    return h


def _add_correlations(h, col, rec, pos):
    if rec.covar is None:
        return
    cv = np.asarray(rec.covar, float)
    vn = list(rec.var_names)
    lm = rec.local_map[pos]
    free = [k for k in h.rows if k in lm and rec.param_state.get(lm[k]) == 'free'
            and lm[k] in vn]
    shared = [k for k in h.rows if k in lm and _cat(rec.param_state.get(lm[k])) == 'shared'
              and lm[k] in vn]
    for r in free:
        a = vn.index(lm[r])
        for s in shared:
            b = vn.index(lm[s])
            den = np.sqrt(cv[a, a] * cv[b, b])
            if den > 0:
                h.correlations[(r, s, col)] = float(cv[a, b] / den)


def format_dataset_history(h):
    """Spec 7.2 as text: one column per entry (header: name, kind; the dataset's
    display too when an entry includes it twice), one row per parameter with ``value
    +- stderr [state]``, a ``chi2/n`` row last (blank where not comparable), a ``not
    comparable here: <reason>`` line per marked column; correlations only when the
    history has them, ``*`` above |0.9|."""
    shown = getattr(h.dataset, 'display', None) or str(getattr(h.dataset, 'path', ''))
    if not h.ids:
        lines = ['no entry in the library includes %s' % shown]
        return '\n'.join(lines + h.notes)
    twice = {c for c in h.ids if '[' in c}

    def head(c):
        name, kind, disp = h.headers[c]
        return name + (': ' + disp if c in twice else '')
    rn, rk, _rd = h.headers[h.reference]
    lines = ['dataset %s across %d fits (reference column: %s, %s)'
             % (shown, len(h.ids), rn, rk),
             'value +- stderr [state in that fit]; quality row: the dataset\'s own '
             'marginal term per point']
    rows = [[''] + [head(c) for c in h.ids], [''] + [h.headers[c][1] for c in h.ids]]
    for r in h.rows:
        row = [r]
        for c in h.ids:
            v = h.cells.get((r, c))
            row.append('' if v is None else _cell({'value': v[0], 'stderr': v[1]}, v[2]))
        rows.append(row)
    rows.append(['chi2/n'] + ['' if h.quality.get(c) is None else '%.4g' % h.quality[c]
                              for c in h.ids])
    lines += _table(rows)
    for c in h.ids:
        if h.comparable.get(c):
            lines.append('%s (%s): not comparable here: %s'
                         % (head(c), h.headers[c][1], h.comparable[c]))
    if h.correlations:
        pairs = []
        for (r, s, _c) in h.correlations:
            if (r, s) not in pairs:
                pairs.append((r, s))
        lines.append('correlations of free with shared parameters (* above |%.1f|):'
                     % CORR_FLAG)
        crow = [[''] + [head(c) for c in h.ids]]
        for r, s in pairs:
            row = ['%s ~ %s' % (r, s)]
            for c in h.ids:
                v = h.correlations.get((r, s, c))
                row.append('' if v is None else
                           '%+.3f%s' % (v, '*' if abs(v) > CORR_FLAG else ''))
            crow.append(row)
        lines += _table(crow)
    lines += h.notes
    return '\n'.join(lines)
