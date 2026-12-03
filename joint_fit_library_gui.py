"""joint_fit_library_gui.py -- the File > Fit library actions of the XModFit window.

WS3 (spec 24 8): every function of the joint-fit library (``joint_fit_library``,
``joint_fit_values``) reachable from the GUI with the plainest widgets: a submenu,
``QInputDialog`` / ``QFileDialog`` prompts and a read-only text window. Moved out of
``xmodfit.py`` (final review M1) so the upstream-shared file carries only the hookup:
``XModFit`` inherits ``FitLibraryGuiMixin``, calls ``_create_library_menu()`` while
building the File menu, and ``run_joint_fit`` attaches the open library to each fit.

The mixin defines no ``__init__`` and holds no Qt objects at class level; its two class
attributes are immutable defaults that the window shadows on assignment. Qt classes a
test replaces on the ``xmodfit`` module (``QMessageBox``, ``QFileDialog``) are looked up
there at call time (``_HostQt``), so stand-ins apply here exactly as they did when this
code lived in ``xmodfit.py``.
"""
from __future__ import annotations

import os
import sys
import traceback
from functools import partial

from PyQt5 import QtWidgets as _QtWidgets
from PyQt5.QtWidgets import QAction, QCheckBox, QDialog, QDialogButtonBox, QVBoxLayout
from PyQt5.QtGui import QFont
from PyQt5.QtCore import Qt


class _HostQt:
    """``QMessageBox`` / ``QFileDialog`` as the host module (``xmodfit``) holds them at
    call time, else PyQt's own: attribute access is forwarded."""

    def __init__(self, name):
        self._name = name

    def _target(self):
        mod = sys.modules.get('xmodfit')
        obj = getattr(mod, self._name, None) if mod is not None else None
        return obj if obj is not None else getattr(_QtWidgets, self._name)

    def __getattr__(self, attr):
        return getattr(self._target(), attr)


QMessageBox = _HostQt('QMessageBox')
QFileDialog = _HostQt('QFileDialog')


class FitLibraryGuiMixin:
    """The File > Fit library slots and helpers of ``XModFit`` (WS3 Tasks 12-13)."""
    # Every action takes its inputs as arguments (each bypasses its dialog when
    # given); results are plain text in _showLibraryText. Each slot reports its own
    # errors (degrade and report): nothing raises into Qt.
    fitLibrary = None           # the session's joint_fit_library.FitLibrary, or None
    _library_parent = None      # the library entry the current joint fit came from
    _library_parent_datasets = None     # ... and the panel datasets it was reopened with

    def _create_library_menu(self):
        menu = self.fileMenu.addMenu('Fit &library')
        items = [('&New / Open library...', self.openFitLibrary),
                 ('&Store current joint fit...', self.storeJointFit),
                 ('Library &contents...', self.showFitLibrary),
                 None,
                 ('&Reopen...', self.reopenLibraryFit),
                 ('Co&mpare...', self.compareLibraryFits),
                 ('Dataset &history...', self.showDatasetHistory),
                 None,
                 ('&Promote...', partial(self.editLibraryEntry, 'promote')),
                 ('Rena&me...', partial(self.editLibraryEntry, 'rename')),
                 ('No&tes...', partial(self.editLibraryEntry, 'notes')),
                 ('Remo&ve...', partial(self.editLibraryEntry, 'remove')),
                 ('&Export...', partial(self.editLibraryEntry, 'export')),
                 None,
                 ('Load values from library &entry...', self.loadValuesFromEntry),
                 ('Load values from &file (.jpar / .par)...', self.loadValuesFromFile),
                 ('Export dataset as .&par...', self.exportEntryPar)]
        for it in items:
            if it is None:
                menu.addSeparator()
                continue
            act = QAction(it[0], self)
            act.triggered.connect(lambda checked=False, fn=it[1]: fn())
            menu.addAction(act)
        self.fitLibraryMenu = menu

    def _librarySettings(self):
        from PyQt5.QtCore import QSettings
        return QSettings('XModFit', 'XModJointFit')

    def _libraryFailed(self, what):
        QMessageBox.warning(self, 'Fit library', '%s failed:\n%s' % (what, traceback.format_exc()))

    def _showLibraryText(self, title, text, toggle=None, checked=False):
        """A read-only monospace text window; with ``toggle`` (``fn(bool) -> text``) a
        "show correlations" checkbox that re-renders the text. Not modal."""
        from PyQt5.QtWidgets import QPlainTextEdit
        dlg = QDialog(self)
        dlg.setWindowTitle(title)
        dlg.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        lay = QVBoxLayout(dlg)
        ed = QPlainTextEdit()
        ed.setReadOnly(True)
        ed.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        font = QFont('Courier New')
        font.setStyleHint(QFont.StyleHint.Monospace)
        ed.setFont(font)
        ed.setPlainText(text)
        if toggle is not None:
            cb = QCheckBox('show correlations')
            cb.setChecked(bool(checked))

            def _rerender(_state=None):
                try:
                    ed.setPlainText(toggle(cb.isChecked()))
                except Exception:
                    ed.setPlainText('could not render:\n' + traceback.format_exc())
            cb.toggled.connect(_rerender)
            lay.addWidget(cb)
        lay.addWidget(ed)
        box = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        box.rejected.connect(dlg.close)
        lay.addWidget(box)
        dlg.resize(1000, 500)
        dlg.show()
        return dlg

    def _needLibrary(self):
        if self.fitLibrary is None:
            QMessageBox.warning(self, 'Fit library', 'Open a fit library first '
                                '(File > Fit library > New / Open library...).')
        return self.fitLibrary

    def _libraryEntry(self, id_or_name, what='Choose an entry'):
        """The id of the entry named by ``id_or_name`` (an id, a unique name, or a
        ``'name  [id]'`` list item); None after a warning. None asks."""
        import re
        lib = self._needLibrary()
        if lib is None:
            return None
        entries = lib.list()
        if id_or_name is None:
            from PyQt5.QtWidgets import QInputDialog
            if not entries:
                QMessageBox.warning(self, 'Fit library', 'The library has no entries.')
                return None
            items = ['%s  [%s]' % (s.name, s.id) for s in entries]
            text, ok = QInputDialog.getItem(self, 'Fit library', what + ' (a name or an id):',
                                            items, len(items) - 1, True)
            if not ok or not str(text).strip():
                return None
            id_or_name = text
        t = str(id_or_name).strip()
        ids = [s.id for s in entries]
        m = re.match(r'^.*\s\[([0-9A-Za-z]+)\]$', t)
        if m and m.group(1) in ids:
            return m.group(1)
        if t in ids:
            return t
        hits = [s for s in entries if s.name == t]
        if len(hits) == 1:
            return hits[0].id
        if not hits:
            QMessageBox.warning(self, 'Fit library',
                                'No library entry is named %r or has that id.' % t)
        else:
            QMessageBox.warning(self, 'Fit library', '%d entries are named %r; give the id '
                                'of one:\n%s' % (len(hits), t, '\n'.join(
                                    '  %s  %s  %s' % (s.id, s.kind, s.created) for s in hits)))
        return None

    def _library_sources(self, jf):
        """``{objective name: {'path', 'limits', 'columns', 'xrange'}}`` for
        ``FitLibrary.add`` / ``autosave`` (``spec_from_jointfit``): the data file, the
        limit text, the plotted columns and the model x expression, as saveJointFit
        writes them. None (with a printed note) when it cannot be built."""
        import joint_fit_io as jio
        try:
            by = {e.name: e for e in self.jointFitPanel.spec.datasets}
            out = {}
            for o in jf.objectives:
                name = o['name']
                path = jio._path_part(name)
                e = by.get(name)
                lim = (getattr(e, 'limits', None) if e is not None else None) \
                    or self._joint_main_limits(name)
                out[name] = {'path': path if path and os.path.isfile(path) else None,
                             'limits': jio.format_column_limits(lim) or None,
                             'columns': self._joint_columns_of(name),
                             'xrange': self._joint_xexpr_of(name)}
            return out
        except Exception as e:
            print('fit library: the dataset sources could not be collected (%s)' % e)
            return None

    @staticmethod
    def _library_report_text(head, report):
        lines = [head]
        if getattr(report, 'skipped', None):
            lines += ['', 'Skipped:'] + ['  %s  (%s)' % (os.path.basename(p) if p else p, r)
                                         for p, r in report.skipped]
        if getattr(report, 'not_found', None):
            lines += ['', 'Not found:'] + ['  %s' % p for p in report.not_found]
        if getattr(report, 'notes', None):
            lines += ['', 'Notes:'] + ['  %s' % n for n in report.notes]
        return '\n'.join(lines)

    def _attach_library(self, jf):
        """Attach the open library (and the dataset sources) to ``jf``, so that its next
        finished fit -- a refit or an MCMC run -- is autosaved (spec 6.1; final review
        I2). With no library open, ``jf`` gets none."""
        if jf is None:
            return
        jf.library = self.fitLibrary
        jf.library_sources = (self._library_sources(jf)
                              if self.fitLibrary is not None else None)

    def _current_library_parent(self):
        """The entry the next GUI fit started from: the reopened entry while the Joint
        Fit panel still holds the datasets it was reopened with (the same Data-list
        keys, in order), else None. A panel rebuilt with other datasets is an
        unrelated fit, so the lineage is dropped from the window, the current joint
        fit and the panel spec (final review I4)."""
        parent = self._library_parent
        if parent is None:
            return None
        spec = getattr(getattr(self, 'jointFitPanel', None), 'spec', None)
        names = list(getattr(spec, 'dataset_names', []) or [])
        if names == list(self._library_parent_datasets or []):
            return parent
        self._clear_library_parent()
        return None

    def _clear_library_parent(self):
        self._library_parent = None
        self._library_parent_datasets = None
        for o in (getattr(self, 'jointFit', None),
                  getattr(getattr(self, 'jointFitPanel', None), 'spec', None)):
            if o is not None and getattr(o, 'library_parent', None) is not None:
                o.library_parent = None

    def _host_columns(self):
        """``{Data-list key: {'x','y','yerr'}}``: the columns each loaded dataset is
        plotted from (``spec_from_jpar(host_columns=)``)."""
        out = {}
        for k in self.data:
            c = self._joint_columns_of(k)
            if c is not None:
                out[k] = c
        return out

    def _has_loaded(self, path, columns):
        """True when ``path`` is in the Data list (``_loaded_key_for_path``) and, when
        ``columns`` are known, one of its loaded copies is read on those columns."""
        import joint_fit_io as jio
        key = self._loaded_key_for_path(path)
        if key is None:
            return False
        if not columns:
            return True
        target = os.path.normcase(jio._norm(jio._path_part(key)))
        return any(jio.same_columns(self._joint_columns_of(k), columns) for k in self.data
                   if os.path.normcase(jio._norm(jio._path_part(k))) == target
                   and self._joint_columns_of(k) is not None)

    def _apply_stored_columns(self, key, columns):
        """Re-read Data-list dataset ``key`` on ``columns`` (a stored ``#Columns=`` /
        ``DatasetRef.columns``) when the Data dialog's default choice differs, and set
        ``data`` / ``plotColIndex`` / ``plotColors`` / the plot to match, so the fit,
        the plots and later saves agree (final review C1). The curve dict keeps
        XModFit's shape (``{y column: {'x','y','yerr','color'}}``,
        ``joint_data_io.read_data_file``). Returns None, or a note when the columns
        could not be applied (the dataset then keeps the dialog's columns)."""
        import numpy as np
        import joint_data_io as jdio
        import joint_fit_io as jio
        if not columns or key not in self.data:
            return None
        cur = self._joint_columns_of(key)
        if cur is not None and jio.same_columns(cur, columns):
            return None
        path = jio._path_part(key)
        try:
            curves, _frame, _meta = jdio.read_data_file(path, columns=columns)
            names = [str(c) for c in self.dlg_data[key]['data'].columns]
            ei = 0 if columns.get('yerr') in (None, 'None') else                 names.index(str(columns['yerr'])) + 1
            idx = [names.index(str(columns['x'])), names.index(str(columns['y'])), ei]
        except (OSError, ValueError, KeyError) as e:
            return ('%s: the stored columns (%s) could not be applied (%s); it stays on '
                    'the Data dialog columns' % (os.path.basename(path),
                                                 jio.format_columns(columns), e))
        old = self.data.get(key) or {}
        old_curve = next(iter(old), None)
        color = (old.get(old_curve) or {}).get('color')
        ycol, curve = next(iter(curves.items()))
        if color is not None:
            curve['color'] = color
        self.data[key] = {ycol: curve}
        self.plotColIndex[key] = {ycol: idx}
        pcol = (self.plotColors.get(key) or {}).get(old_curve, color)
        self.plotColors[key] = {ycol: pcol}
        self.xmin[key] = float(np.min(curve['x']))
        self.xmax[key] = float(np.max(curve['x']))
        fnum = key.split('<>', 1)[0]
        try:
            self.plotWidget.remove_data(datanames=['%s:%s' % (fnum, old_curve)])
            self.plotWidget.add_data(curve['x'], curve['y'], yerr=curve['yerr'],
                                     name='%s:%s' % (fnum, ycol), color=pcol)
        except Exception as e:                  # noqa: BLE001 -- the plot only
            print('fit library: %s was not replotted (%s)' % (key, e))
        return None

    def _load_with_columns(self, wanted):
        """Load ``wanted`` (``[(path, columns | None)]``) into the Data list with
        ``addData``, then put each new dataset on its stored columns. Returns
        ``(new keys, notes)``."""
        import joint_fit_io as jio
        if not wanted:
            return [], []
        before = set(self.data.keys())
        self.addData(fnames=[p for p, _c in wanted])
        pending = {}
        for p, c in wanted:
            pending.setdefault(os.path.normcase(jio._norm(p)), []).append(c)
        new, notes = [k for k in self.data if k not in before], []
        for k in new:
            cs = pending.get(os.path.normcase(jio._norm(jio._path_part(k))))
            c = cs.pop(0) if cs else None
            n = self._apply_stored_columns(k, c) if c else None
            if n:
                notes.append(n)
        return new, notes

    def openFitLibrary(self, path=None):
        """New / Open library: a folder (created when new); remembered for next time."""
        try:
            import joint_fit_library as jlib
            st = self._librarySettings()
            if path is None:
                start = st.value('fitLibrary/last', '') or self.curDir
                path = QFileDialog.getExistingDirectory(
                    self, 'New / open fit library (a folder)', start)
                if not path:
                    return
            lib = jlib.FitLibrary(path)
            old = getattr(self.fitLibrary, 'path', None)
            if old is not None and os.path.normcase(old) != os.path.normcase(lib.path):
                # lineage is per library: an entry id of the old one means nothing here
                self._clear_library_parent()
            self.fitLibrary = lib
            # the current joint fit's next run (e.g. MCMC) is autosaved here too
            self._attach_library(getattr(self, 'jointFit', None))
            st.setValue('fitLibrary/last', path)
            entries = lib.list()
            n_saved = sum(1 for s in entries if s.kind == 'saved')
            msg = ('Fit library: %s\n%d entries (%d saved, %d autosaved).\n\nEvery joint fit '
                   'run from now on is autosaved here.' % (lib.path, len(entries), n_saved,
                                                         len(entries) - n_saved))
            if lib.problems:
                msg += '\n\nProblems:\n' + '\n'.join('  ' + p for p in lib.problems)
            QMessageBox.information(self, 'Fit library', msg)
        except Exception:
            self._libraryFailed('Opening the fit library')

    def storeJointFit(self, name=None, notes=None):
        """Store the current joint fit (its last run) as a saved entry."""
        try:
            lib = self._needLibrary()
            if lib is None:
                return
            jf = getattr(self, 'jointFit', None)
            if jf is None or getattr(jf, 'last_snapshot', None) is None:
                QMessageBox.warning(self, 'Fit library', 'There is no finished joint fit to '
                                    'store: run (or reopen) a joint fit first.')
                return
            if name is None:
                from PyQt5.QtWidgets import QInputDialog
                name, ok = QInputDialog.getText(self, 'Store joint fit', 'Name:')
                if not ok or not str(name).strip():
                    return
                if notes is None:
                    notes, ok = QInputDialog.getMultiLineText(self, 'Store joint fit',
                                                              'Notes (optional):')
                    notes = notes if ok else ''
            dup = lib.stored_as(jf)
            if dup is not None:         # reopened and not refitted: it is that entry
                s = lib.get(dup)
                QMessageBox.information(
                    self, 'Fit library', 'This fit is already stored as %s (%s): it was '
                    'reopened from that entry and has not been refitted.%s'
                    % (s.name, dup, '\n\nUse Promote to keep an autosaved entry.'
                       if s.kind == 'autosaved' else ''))
                return
            eid = lib.add(jf, str(name).strip(), notes=notes or '',
                          sources=self._library_sources(jf))
            rec = lib.get(eid)
            msg = 'Stored %r (id %s) in\n%s' % (rec.name, eid, lib.path)
            if rec.reopenable[1]:
                msg += '\n\nNotes:\n  ' + rec.reopenable[1]
            QMessageBox.information(self, 'Fit library', msg)
        except Exception:
            self._libraryFailed('Storing the joint fit')

    def showFitLibrary(self):
        """Library contents: the comparison table, then each entry's id and lineage."""
        try:
            import joint_fit_library as jlib
            lib = self._needLibrary()
            if lib is None:
                return
            entries = lib.list()
            if not entries:
                txt = 'The library %s has no entries.' % lib.path
            else:
                names = {s.id: s.name for s in entries}
                txt = jlib.format_library_table(lib)
                txt += '\n\nentries (name  [id]  kind  created  started from):\n' + '\n'.join(
                    '  %s  [%s]  %s  %s  %s' % (s.name, s.id, s.kind, s.created,
                                                names.get(s.parent, s.parent or '-'))
                    for s in entries)
            if lib.problems:
                txt += '\n\nproblems:\n' + '\n'.join('  ' + p for p in lib.problems)
            self._showLibraryText('Fit library: %s' % lib.path, txt)
        except Exception:
            self._libraryFailed('Showing the library')

    def reopenLibraryFit(self, id_or_name=None):
        """Reopen an entry as the current joint fit (``FitLibrary.live``): its data
        files join the Data list first (a moved one is asked for), then the fit is
        installed as loadJointFit installs a .jpar. A fit that cannot be reopened
        leaves the current one untouched and shows why."""
        try:
            import joint_fit_io as jio
            eid = self._libraryEntry(id_or_name, 'Reopen which entry?')
            if eid is None:
                return
            lib = self.fitLibrary
            rec = lib.get(eid)
            asked = {}

            def _ask(p):            # once per path
                k = os.path.normcase(os.path.abspath(p))
                if k not in asked:
                    f = QFileDialog.getOpenFileName(
                        self, 'Locate moved file: %s' % os.path.basename(p), self.curDir,
                        'All files (*)')[0]
                    asked[k] = f or None
                return asked[k]
            to_load, before = [], set(self.data.keys())
            for d in rec.datasets:
                if d.embedded or not d.path:
                    continue
                p = jio._resolve(d.path, lib.path)
                # loaded on the stored columns already (or columns unknown): bound as is;
                # loaded on other columns: a second copy on the stored ones (C1)
                if self._has_loaded(p, d.columns):
                    continue
                q = p if os.path.exists(p) else _ask(p)
                if q and os.path.exists(q) and not self._has_loaded(q, d.columns) \
                        and (q, d.columns) not in to_load:
                    to_load.append((q, d.columns))
            _new, col_notes = self._load_with_columns(to_load)
            # the spec live compiled: its models are the installed fit's models, so
            # table edits and the next run_joint_fit act on the same objects. Only
            # Data-list datasets on the stored columns are bound (host_columns).
            jf, report, spec, settings = lib.live(eid, data=self.data, resolve=_ask,
                                                  with_spec=True,
                                                  host_columns=self._host_columns(),
                                                  read_unmatched=False)
            report.notes[:0] = col_notes
            if jf is None:
                added = [k for k in self.data if k not in before]
                if added:               # this reopen's datasets leave the Data list again
                    self._remove_library_data(added)
                self._showLibraryText('Reopen %s' % rec.name, self._library_report_text(
                    'The entry %r could not be reopened; the current joint fit and the '
                    'Data list are unchanged.' % rec.name, report))
                return
            self._apply_joint_settings(spec, settings)
            self._install_loaded_joint(spec, jf, report)
            self._library_parent = eid
            self._library_parent_datasets = list(self.jointFitPanel.spec.dataset_names)
            self._attach_library(jf)    # MCMC or a refit on it is autosaved (I2)
            try:
                self.fit.set_current(self.jointFitPanel.datasetSelector.currentData()
                                     or self.fit.objective_names[0])
                self.refresh_param_tables()
            except Exception as e:
                print('fit library: the parameter tables were not refreshed (%s)' % e)
            head = ('Reopened %r (%d datasets). %s' % (
                rec.name, len(jf.objectives),
                'The stored result is restored: ready for MCMC.' if jf.result is not None
                else 'No result was restored: refit before MCMC (see the notes).'))
            self._showLibraryText('Reopen %s' % rec.name,
                                  self._library_report_text(head, report))
        except Exception:
            self._libraryFailed('Reopening the entry')

    def _remove_library_data(self, keys):
        """Remove Data-list datasets ``keys`` through the Data list's own removal; the
        current fit and the rest of the selection are kept as they were."""
        lw = self.dataListWidget
        fit = getattr(self, 'fit', None)
        keep = [it.text() for it in lw.selectedItems() if it.text() not in keys]
        try:
            lw.blockSignals(True)           # selecting them must not switch the view
            try:
                for i in range(lw.count()):
                    lw.item(i).setSelected(lw.item(i).text() in keys)
            finally:
                lw.blockSignals(False)
            self.removeData()
        except Exception as e:
            print('fit library: the datasets this reopen loaded were not removed (%s)' % e)
        finally:
            lw.blockSignals(True)
            try:
                for i in range(lw.count()):
                    lw.item(i).setSelected(lw.item(i).text() in keep)
            finally:
                lw.blockSignals(False)
            self.fit = fit

    def compareLibraryFits(self, names=None):
        """Compare two or more entries (the first is the reference); for two, also the
        parameter-by-parameter difference."""
        try:
            import joint_fit_library as jlib
            lib = self._needLibrary()
            if lib is None:
                return
            if names is None:
                from PyQt5.QtWidgets import QInputDialog
                text, ok = QInputDialog.getText(
                    self, 'Compare library fits', 'Entries to compare, names or ids '
                    'separated by ";" (the first is the reference):')
                if not ok:
                    return
                names = [t for t in str(text).split(';') if t.strip()]
            ids = []
            for n in names:
                eid = self._libraryEntry(n)
                if eid is None:
                    return
                if eid not in ids:
                    ids.append(eid)
            if len(ids) < 2:
                QMessageBox.warning(self, 'Fit library', 'Choose two or more entries.')
                return
            txt = jlib.format_library_table(lib, ids=ids, reference=ids[0])
            if len(ids) == 2:
                txt += '\n\n' + jlib.format_param_diff(lib, ids[0], ids[1])
            self._showLibraryText('Compare library fits', txt)
        except Exception:
            self._libraryFailed('Comparing')

    def showDatasetHistory(self, dataset=None, correlations=None):
        """One dataset across every library entry that includes it. ``dataset`` is a
        Data-list key or a file path; the window has a "show correlations" checkbox."""
        try:
            import joint_fit_io as jio
            import joint_fit_library as jlib
            lib = self._needLibrary()
            if lib is None:
                return
            if dataset is None:
                from PyQt5.QtWidgets import QInputDialog
                keys = list(self.data.keys())
                if not keys:
                    QMessageBox.warning(self, 'Fit library', 'Load a dataset first.')
                    return
                dataset, ok = QInputDialog.getItem(self, 'Dataset history',
                                                   'Dataset (from the Data list):', keys, 0, False)
                if not ok:
                    return
            path = jio._path_part(dataset) if dataset in self.data else dataset

            def render(corr):
                h = jlib.dataset_history(lib, path, correlations=bool(corr))
                txt = jlib.format_dataset_history(h)
                if h.entries:
                    names = {s.id: s.name for s in lib.list()}
                    # a column key is the entry id, or '<id>[<pos>]' for a twin dataset
                    txt += '\n\ncolumns (entry ids):\n' + '\n'.join(
                        '  %s  [%s]%s' % (names.get(ent[0], '?'), ent[0],
                                          '  dataset %d' % ent[1] if col != ent[0] else '')
                        for col, ent in h.entries.items())
                return txt
            self._showLibraryText('Dataset history: %s' % os.path.basename(str(path)),
                                  render(correlations), toggle=render,
                                  checked=bool(correlations))
        except Exception:
            self._libraryFailed('The dataset history')

    def editLibraryEntry(self, action, id_or_name=None, value=None):
        """``action`` is 'promote' (``value``: the saved name), 'rename', 'notes',
        'remove' (``value`` True: confirmed) or 'export' (``value``: the .jpar path)."""
        try:
            from PyQt5.QtWidgets import QInputDialog
            eid = self._libraryEntry(id_or_name, '%s which entry?' % action.capitalize())
            if eid is None:
                return
            lib = self.fitLibrary
            rec = lib.get(eid)
            if action in ('promote', 'rename'):
                if value is None:
                    value, ok = QInputDialog.getText(self, 'Fit library', 'Name:', text=rec.name)
                    if not ok or not str(value).strip():
                        return
                if action == 'promote':
                    lib.promote(eid, name=str(value).strip())
                else:
                    lib.update(eid, name=str(value).strip())
                msg = '%s %r -> %r' % ('Promoted' if action == 'promote' else 'Renamed',
                                       rec.name, str(value).strip())
            elif action == 'notes':
                if value is None:
                    value, ok = QInputDialog.getMultiLineText(self, 'Fit library', 'Notes:',
                                                              rec.notes)
                    if not ok:
                        return
                lib.update(eid, notes=str(value))
                msg = 'Notes of %r updated.' % rec.name
            elif action == 'remove':
                if value is None:
                    SB = QMessageBox.StandardButton
                    ans = QMessageBox.question(
                        self, 'Fit library', 'Remove %r (%s) from the library?' % (rec.name, eid),
                        SB.Yes | SB.No, SB.No)
                    value = ans == SB.Yes
                if not value:
                    return
                lib.remove(eid)
                if self._library_parent == eid:
                    self._clear_library_parent()
                msg = 'Removed %r.' % rec.name
            elif action == 'export':
                if value is None:
                    value = QFileDialog.getSaveFileName(self, 'Export library entry',
                                                        self.curDir, 'Joint fit (*.jpar)')[0]
                    if not value:
                        return
                value = str(value)
                if os.path.splitext(value)[1] == '':
                    value += '.jpar'
                msg = 'Exported %r to\n%s' % (rec.name, lib.export(eid, value))
            else:
                raise ValueError('unknown library action %r' % (action,))
            QMessageBox.information(self, 'Fit library', msg)
        except Exception:
            self._libraryFailed('The library %s' % action)

    def loadValuesFromEntry(self, id_or_name=None, settings=None, dataset_map=None):
        """Starting values from a library entry, onto the current fit (spec 6.5)."""
        try:
            import joint_fit_values as jval
            eid = self._libraryEntry(id_or_name, 'Load values from which entry?')
            if eid is None:
                return
            self._loadValues(jval.values_from_entry(self.fitLibrary, eid), settings,
                             dataset_map, 'library entry %r' % self.fitLibrary.get(eid).name)
        except Exception:
            self._libraryFailed('Loading values')

    def loadValuesFromFile(self, fname=None, settings=None, dataset_map=None):
        """Starting values from a .jpar or .par, onto the current fit (spec 6.5)."""
        try:
            import joint_fit_values as jval
            if fname is None:
                fname = QFileDialog.getOpenFileName(
                    self, 'Load values from file', self.curDir,
                    'Fit files (*.jpar *.par);;All files (*)')[0]
                if not fname:
                    return
            src = (jval.values_from_jpar(fname) if fname.lower().endswith('.jpar')
                   else jval.values_from_par(fname))
            self._loadValues(src, settings, dataset_map, os.path.basename(fname))
        except Exception:
            self._libraryFailed('Loading values')

    def _loadValues(self, src, settings, dataset_map, what):
        """Apply ``src`` (a ``joint_fit_values.ValueSource``) to the joint fit's spec
        (then recompile, as loadParIntoJoint does) when a joint fit is active, else to
        ``self.fit.func``; refresh the tables and show the report."""
        import joint_fit_values as jval
        from PyQt5.QtWidgets import QInputDialog
        from joint_fit_panel import display_name
        fit = getattr(self, 'fit', None)
        joint = hasattr(fit, 'objectives')
        if joint:
            target = self.jointFitPanel.spec
        else:
            target = getattr(fit, 'func', None)
            if target is None or getattr(target, 'params', None) is None:
                QMessageBox.warning(self, 'Load values', 'Choose a model (or a joint fit) '
                                    'to load the values into first.')
                return
        if settings is None:
            SB = QMessageBox.StandardButton
            ans = QMessageBox.question(
                self, 'Load values', 'Copy the parameter values only?\n\nYes: values only '
                '(this fit keeps its fixed/free choices, bounds and expressions)\nNo: values '
                'plus settings (vary, min, max and expressions too)',
                SB.Yes | SB.No | SB.Cancel, SB.Yes)
            if ans == SB.Cancel:
                return
            settings = ans == SB.No
        choices = ['%d: %s (%s)' % (j, d[1], d[2] or '?') for j, d in enumerate(src.datasets)]
        not_compiled = False
        if joint:
            dmap = dict(dataset_map or {})
            report = jval.apply_values(src, target, settings=settings, dataset_map=dmap)
            if dataset_map is None and report.unmatched:
                for name in report.unmatched:
                    item, ok = QInputDialog.getItem(
                        self, 'Load values', 'Dataset %s is not in %s.\nCopy its values from '
                        'which source dataset?' % (display_name(name), what),
                        ['leave untouched'] + choices, 0, False)
                    if ok and item in choices:
                        dmap[name] = choices.index(item)
                if dmap:
                    report = jval.apply_values(src, target, settings=settings,
                                               dataset_map=dmap)
            if len(target.datasets) >= 2:
                _jf = self._compile_joint_guarded(target)
                if _jf is not None:
                    self.jointFit = self._apply_joint_ranges(_jf, target)
                    self.fit = self.jointFit
                else:
                    not_compiled = True
            try:
                self.jointFitPanel._resync_all()
                self.fit.set_current(self.jointFitPanel.datasetSelector.currentData()
                                     or self.fit.objective_names[0])
                self.refresh_param_tables()
            except Exception as e:
                print('load values: the joint view was not refreshed (%s)' % e)
        else:
            dm = dataset_map
            if dm is None and len(src.datasets) != 1:
                cur = os.path.normcase(os.path.abspath(self.sfnames[-1].split('<>', 1)[-1])) \
                    if self.sfnames else None
                start = next((j for j, d in enumerate(src.datasets) if d[0][0] == cur), 0)
                item, ok = QInputDialog.getItem(self, 'Load values', 'Copy the values from '
                                                'which dataset of %s?' % what, choices,
                                                start, False)
                if not ok or item not in choices:
                    return
                dm = choices.index(item)
            report = jval.apply_values(src, target, settings=settings, dataset_map=dm)
            if report.copied:
                fit.result = None           # the values are a starting point
            self._activate_dataset_fit(fit)
            try:
                if len(self.dataListWidget.selectedItems()) > 0:
                    self.xminmaxChanged()
                else:
                    self.xChanged()
            except Exception as e:
                print('load values: the plot was not refreshed (%s)' % e)
        text = jval.format_apply_report(report)
        if not_compiled:
            text += ('\n\nThe values went into the joint-fit definition, but the fit was not '
                     'recompiled (see the message shown before); the current joint fit still '
                     'has its old values.')
        self._showLibraryText('Load values from %s' % what, text)

    def exportEntryPar(self, id_or_name=None, dataset=None, fname=None):
        """Write one dataset of an entry as a stock .par (for Load Parameters)."""
        try:
            import joint_fit_io as jio
            import joint_fit_values as jval
            from PyQt5.QtWidgets import QInputDialog
            eid = self._libraryEntry(id_or_name, 'Export a dataset of which entry?')
            if eid is None:
                return
            lib = self.fitLibrary
            rec = lib.get(eid)
            if dataset is None:
                choices = ['%d: %s' % (j, d.display) for j, d in enumerate(rec.datasets)]
                item, ok = QInputDialog.getItem(self, 'Export dataset as .par', 'Dataset:',
                                                choices, 0, False)
                if not ok or item not in choices:
                    return
                dataset = choices.index(item)
            elif isinstance(dataset, str) and dataset in self.data:
                dataset = jio._path_part(dataset)
            if fname is None:
                fname = QFileDialog.getSaveFileName(self, 'Export dataset as .par', self.curDir,
                                                    'Parameter files (*.par)')[0]
                if not fname:
                    return
            if os.path.splitext(fname)[1] == '':
                fname += '.par'
            notes = jval.export_par(lib, eid, dataset, fname)
            msg = 'Wrote %s' % fname
            if notes:
                msg += '\n\nNotes:\n' + '\n'.join('  ' + n for n in notes)
            QMessageBox.information(self, 'Fit library', msg)
        except Exception:
            self._libraryFailed('Exporting the dataset')
