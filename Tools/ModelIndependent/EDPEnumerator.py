"""Model-independent EDP enumeration (the grid route) for ONE individual dataset.

A Tools plugin: zero edits to ``xmodfit.py``. ``create_menus`` globs
``Tools/<category>/*.py`` and ``launch_tApp`` instantiates the class named after the
file with the ``XModFit`` instance as ``parent``. Keep this the only ``.py`` in this
folder -- every one becomes a menu entry. The engine is the Qt-free ``edpscan`` package.

What it does:

1. enumerates the electron-density profiles on a resolution-limited grid that are
   consistent with the selected curve -- kinematic autocorrelation fit (convex), exact
   zero-flip family, Parratt polish, FULL-Hessian certification, optional Sobol audit;
2. shows them (profiles with Hessian bands, reflectivity, Patterson, a report that
   always states q range, grid, K and the chi2 spread with any count);
3. fits the CURRENT model (XLayers, Biphasic/Triphasic coherent, XLayersPDB_XPR, others
   uncertified) to every distinct EDP in z-space, checks each against the reflectivity,
   optionally refines it against R on a copy, and pushes one into the main window --
   resizing the layer table when the EDP wants a different box count.

It refuses joint fits, multi-column data and footprint-uncorrected raw R.
"""
import copy
import os
import sys
import traceback

import numpy as np
import time
from collections import deque

from PyQt5.QtCore import Qt, QObject, QThread, QTimer, pyqtSignal
from PyQt5.QtGui import QColor, QCursor
from PyQt5.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QComboBox, QDialog, QLineEdit,
                             QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout,
                             QHeaderView, QLabel, QMessageBox, QProgressBar, QPushButton, QScrollArea,
                             QSpinBox, QSplitter, QTableWidget, QTableWidgetItem, QTabWidget,
                             QTextEdit, QVBoxLayout, QWidget)

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(_HERE))
for _p in (_REPO, os.path.join(_REPO, 'Functions')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# guarded engine import; must never rebind QDialog (the loader does tclass(self))
_ENGINE_ERR = None
try:
    from edpscan import adapters as ES_AD
    from edpscan import data as ES_DATA
    from edpscan import edpfit as ES_FIT
    from edpscan import family as ES_FAM
    from edpscan import grid as ES_GRID
    from edpscan import results as ES_RES
    from edpscan import scan as ES_SCAN
    from edpscan import seams as ES_SEAMS
    from edpscan import boxes as ES_BOX
    from edpscan import workers as ES_WK
except Exception as _ex:                         # noqa: BLE001
    ES_AD = ES_DATA = ES_FIT = ES_FAM = ES_GRID = ES_RES = ES_SCAN = ES_SEAMS = ES_BOX = ES_WK = None
    _ENGINE_ERR = '%s: %s' % (type(_ex).__name__, _ex)

try:
    import pyqtgraph as pg
except Exception:                                # noqa: BLE001
    pg = None

LATERAL = [('coherent', 'coherent (lateral average)'),
           ('incoherent', 'incoherent (domains)'),
           ('unknown', 'unknown')]


class _Worker(QObject):
    progress = pyqtSignal(float, str)
    snapshot = pyqtSignal(object)                # live results (``run_scan(snapshot=...)``)
    finished = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, fn):
        QObject.__init__(self)
        self.fn = fn
        self.cancelled = False

    def run(self):
        try:
            out = self.fn(lambda f, m: self.progress.emit(f, m), lambda: self.cancelled,
                          lambda d: self.snapshot.emit(d))
            self.finished.emit(out)
        except Exception as ex:                  # noqa: BLE001
            if ES_SCAN is not None and isinstance(ex, ES_SCAN.Cancelled):
                self.failed.emit('cancelled')
            else:
                self.failed.emit(traceback.format_exc()[-3000:])


class EDPEnumerator(QDialog):
    """Model-independent EDP enumeration + EDP-to-model fitting."""

    def __init__(self, parent=None):
        QDialog.__init__(self, parent)
        self.host = parent
        self.setWindowTitle('Model-independent EDP enumeration')
        self.resize(1300, 860)
        self.prep = None
        self.res = None
        self.fits = []
        self._thread = None
        self._worker = None
        self._revert = None
        self._seam_text = {}                     # dataset path -> its seams field (detected or typed)
        self._seam_path = None                   # the dataset the seams field currently belongs to
        self._res_path = None                    # the dataset self.res was computed for
        self._preview_shown = False              # the views hold the pre-run preview, not self.res
        self._live = None
        self._screens = {}                       # minimum index -> box screen (boxes.screen_many)
        self._boxN = {}                          # minimum index -> box count chosen for it
        self._t_start = None
        self._t_last = None
        self._clock = QTimer(self)
        self._clock.setInterval(1000)
        self._clock.timeout.connect(self._tick_clock)

        lay = QVBoxLayout(self)
        self.guidance = QLabel('')
        self.guidance.setWordWrap(True)
        self.guidance.setStyleSheet('padding:14px; font-size:11pt;')
        lay.addWidget(self.guidance)
        self.body = QWidget()
        lay.addWidget(self.body)
        b = QHBoxLayout(self.body)
        split = QSplitter(Qt.Horizontal)
        b.addWidget(split)
        split.addWidget(self._scrolled(self._build_left()))
        split.addWidget(self._build_centre())
        split.setStretchFactor(1, 3)
        self.body.hide()
        self._fit_to_screen()

    @staticmethod
    def _scrolled(w):
        """``w`` in a scroll area, so a panel taller or wider than the screen scrolls instead of
        setting the window's minimum size (2026-12-21: the window could not be made smaller
        than about 3800 x 1350 offscreen units)."""
        sa = QScrollArea()
        sa.setWidgetResizable(True)
        sa.setFrameShape(QScrollArea.NoFrame)
        sa.setWidget(w)
        return sa

    def _fit_to_screen(self):
        """Open at most 95 % x 90 % of the available screen."""
        try:
            scr = (self.screen() if hasattr(self, 'screen') else None) or QApplication.primaryScreen()
            g = scr.availableGeometry()
            self.resize(min(self.width(), int(0.95 * g.width())), min(self.height(), int(0.9 * g.height())))
        except Exception:                        # noqa: BLE001
            pass

    # ================================================================ readiness ===
    def _not_ready(self):
        if ES_SCAN is None:
            return ('The edpscan engine could not be imported.\n\n%s\n\nThe `edpscan` package must '
                    'sit at the repository root next to `xmodfit.py`.' % _ENGINE_ERR)
        if pg is None:
            return 'pyqtgraph is not available.'
        try:
            chk = getattr(self, 'covChk', None)
            self.prep = ES_DATA.from_host(self.host, use_covariance=chk is None or chk.isChecked())
        except ES_DATA.NotApplicable as ex:
            return str(ex)
        except Exception as ex:                  # noqa: BLE001
            return 'The selected dataset could not be prepared: %s' % ex
        return None

    def showEvent(self, ev):
        QDialog.showEvent(self, ev)
        self.refresh()

    def refresh(self):
        why = self._not_ready()
        if why:
            self.guidance.setText(why)
            self.guidance.show()
            self.body.hide()
            return
        self.guidance.hide()
        self.body.show()
        p = self.prep
        has_cov = p.C is not None
        detect, why = ES_DATA.seam_policy(p)
        self.seamGroup.setEnabled(not has_cov)
        self.seamGroup.setTitle('Scan seams%s' % (' (sidecar used)' if has_cov else ''))
        self.seamGroup.setToolTip(why)
        if p.path != self._seam_path:
            # Another dataset: the field holds the previous file's seams. Keep them for that file,
            # and give this one what it had before (typed or detected), else detect afresh. Until
            # 2026-12-16 the old seams stayed and were modelled at the wrong q.
            if self._seam_path is not None:
                self._seam_text[self._seam_path] = self.seamEdit.text()
            self.seamEdit.setText(self._seam_text.get(p.path, ''))
            self._seam_path = p.path
        if not detect and not has_cov and not getattr(self, '_seam_user', False):
            # a sidecar exists but is not used: no automatic seams (they would double-count the
            # stitch variance the error column already carries); typed-in seams still count
            self.seamChk.blockSignals(True)
            self.seamChk.setChecked(False)
            self.seamChk.blockSignals(False)
            if why and why not in p.notes:
                p.notes.append(why)
                self.notesLabel.setText('<br>'.join(p.notes))
        if detect and not self.seamEdit.text().strip():
            self._detect_seams()
        self.dsLabel.setText('<b>%s</b><br>%d points, q %.4f..%.4f<br>model: %s<br>errors: %s'
                             % (os.path.basename(p.path), len(p.q), p.q.min(), p.q.max(), p.model,
                                ('full covariance (%s)' % p.cov_source) if p.C is not None
                                else 'independent (error column)'))
        self.notesLabel.setText('<br>'.join(p.notes))
        if self.res is None:
            self.rtSpin.setValue(p.rho_top)
            self.rbSpin.setValue(p.rho_bottom)
            self.eSpin.setValue(p.E)
            self.lateralCombo.setCurrentIndex([k for k, _ in LATERAL].index(p.lateral))
        self._refresh_fit_tab()
        if self.res is not None and self._res_path == p.path:
            if self._preview_shown:              # back on the dataset of the result: show it again
                self._show_result()
                self._selected_changed()
        else:
            self._draw_preview()

    def _arrays(self, st):
        """q, R/R_F, err of the selected dataset; when the tool did the Fresnel division itself,
        it is redone with the bulks/energy in ``st`` (what the scan will fit)."""
        p = self.prep
        q, r, e = p.q.copy(), p.r.copy(), p.e.copy()
        if (st.rho_top, st.rho_bottom, st.E) != (p.rho_top, p.rho_bottom, p.E) and p.normalised_here:
            from edpscan import parratt as PP
            rf_old = PP.fresnel(q, p.rho_top, p.rho_bottom, PP.lam_from_E(p.E))
            rf_new = PP.fresnel(q, st.rho_top, st.rho_bottom, PP.lam_from_E(st.E))
            r, e = r * rf_old / rf_new, e * rf_old / rf_new
        return q, r, e

    def _draw_preview(self, *_):
        self._drawn = None
        """Before a run: the R/R_F the scan will fit (window, seams) and its Patterson with the
        span, which sets the starting grid size. Not drawn while a run is going, nor over the
        result of the selected dataset."""
        if not pg or ES_SCAN is None or self.prep is None or not self.body.isVisibleTo(self) \
                or (self._thread is not None and self._thread.isRunning()) \
                or (self.res is not None and self._res_path == self.prep.path):
            return
        self.rPlot.clear()
        self.patPlot.clear()
        self.edpPlot.clear()
        self._title(self.edpPlot, '')
        self._preview_shown = True
        try:
            st = self._settings()
            q, r, e = self._arrays(st)
            idx, qmin, qmax = ES_SCAN._window_index(q, r, e, st)
            if len(idx) < 10:
                raise ValueError('fewer than 10 points in the q window (%.4g..%.4g)' % (qmin, qmax))
            qw, rw, ew = q[idx], r[idx], e[idx]
            pat = ES_GRID.patterson_span(qw, rw, ew)
        except Exception as ex:                  # noqa: BLE001
            self._title(self.rPlot, 'PREVIEW unavailable: %s' % ex)
            self._title(self.patPlot, '')
            return
        out = np.ones(len(q), bool)
        out[idx] = False
        good = out & (r > 0)
        if good.any():
            self.rPlot.plot(q[good], r[good], pen=None, symbol='o', symbolSize=4,
                            symbolBrush=pg.mkBrush(95, 95, 95), symbolPen=None)
        self.rPlot.plot(qw, np.maximum(rw, 1e-12), pen=None, symbol='o', symbolSize=5,
                        symbolBrush=pg.mkBrush(225, 225, 225), symbolPen=None)
        seams = self._seams() or []
        for sq in seams:
            if qw.min() <= sq <= qw.max():
                self.rPlot.addItem(pg.InfiniteLine(sq, angle=90, pen=pg.mkPen(150, 150, 150, style=Qt.DotLine)))
        self._title(self.rPlot, 'PREVIEW -- R/R_F, the %d points the scan fits (q %.4f..%.4f)%s%s'
                            % (len(idx), qw.min(), qw.max(),
                               '; dim points = outside the window' if good.any() else '',
                               '; dotted = %d modelled seam(s)' % len(seams) if seams else ''))
        z, G = np.asarray(pat['z']), np.asarray(pat['G'])
        span = float(pat['span'])
        dz = np.pi / (st.oversample * qmax)
        k_floor = max(2, int(np.ceil(span / dz)))
        k = z <= max(3 * span, 60)
        self.patPlot.plot(z[k], G[k], pen=pg.mkPen(110, 170, 255, width=1.5))
        self.patPlot.addItem(pg.InfiniteLine(span, angle=90, pen=pg.mkPen(255, 110, 90, style=Qt.DashLine)))
        self._title(self.patPlot, 'PREVIEW -- Patterson of R/R_F; dashed = span %.1f A (outermost peak): the model '
                              'order starts at K = %d cells of %.2f A%s' % (span, k_floor, dz,
                                                                            ' (outer peak faint: uncertain)'
                                                                            if pat['faint_outer'] else ''))

    def _auto_rho_hi(self, *_):
        if not self._rhohi_user and ES_SCAN is not None:
            self.rhoHi.setValue(ES_SCAN.auto_rho_hi(self.rtSpin.value(), self.rbSpin.value()))

    # ================================================================ layout =======
    def _dspin(self, lo, hi, val, dec=4, step=0.01):
        s = QDoubleSpinBox()
        s.setRange(lo, hi); s.setDecimals(dec); s.setSingleStep(step); s.setValue(val)
        return s

    def _build_left(self):
        w = QWidget()
        v = QVBoxLayout(w)
        g = QGroupBox('Dataset')
        gv = QVBoxLayout(g)
        self.dsLabel = QLabel(''); self.dsLabel.setWordWrap(True)
        self.notesLabel = QLabel(''); self.notesLabel.setWordWrap(True)
        self.notesLabel.setStyleSheet('color:#a05000;')
        gv.addWidget(self.dsLabel); gv.addWidget(self.notesLabel)
        self.covChk = QCheckBox('use the covariance sidecar when one is attached')
        self.covChk.setChecked(True)
        self.covChk.setToolTip('An LSS_Reader2 sidecar carries the stitch term: the per-scan scale '
                               'uncertainty as a correlated error. Without it the scan steps between '
                               'segments can be fitted as profile structure (doc 37, seams).')
        self.covChk.stateChanged.connect(lambda *_: self.refresh())
        gv.addWidget(self.covChk)
        v.addWidget(g)

        g = QGroupBox('Scan seams')
        gs = QFormLayout(g)
        self.seamChk = QCheckBox('model scan seams')
        self.seamChk.setChecked(True)
        self.seamChk.setToolTip(
            'Legacy files carry no record of which points came from which scan. The seams are found '
            'from the error column: within a scan sigma/R follows the count rate, and it drops '
            'abruptly where the next scan starts with fewer absorbers. Each seam gets a prior level '
            'step (a stitch covariance, like an LSS_Reader2 sidecar). Unmodelled, 1-2 % steps were '
            'fitted as profile structure on Lipid1_Data1 (doc 37).')
        self.seamChk.toggled.connect(lambda *_: setattr(self, '_seam_user', True))
        self.seamEdit = QLineEdit('')
        self.seamEdit.setPlaceholderText('first q of each new segment, comma separated')
        self.seamBtn = QPushButton('Detect')
        self.seamBtn.clicked.connect(self._detect_seams)
        self.seamStep = self._dspin(0.1, 20.0, 100 * (ES_SEAMS.DEFAULT_STEP if ES_SEAMS else 0.02), 2, 0.5)
        self.seamStep.setToolTip('size of the level step at each seam, % (random walk). With "estimate" ticked '
                                 'this is only the starting value.')
        self.seamAuto = QCheckBox('estimate')
        self.seamAuto.setChecked(True)
        self.seamAuto.setToolTip('estimate the step from the data (maximum likelihood on the kinematic fit\'s '
                                 'residual). A fixed 2 % inflated the errors 2-6x on real TIM/bilayer files and '
                                 'hid misfits.')
        gs.addRow(self.seamChk)
        gs.addRow('seams (q)', self._pair(self.seamEdit, self.seamBtn))
        gs.addRow('step per seam (%)', self._pair(self.seamStep, self.seamAuto))
        self.covMode = QComboBox()
        self.covMode.addItems(['the model (recommended)', 'the data'])
        self.covMode.setToolTip('How the multiplicative stitch term (modelled seams, or a covariance sidecar) is '
                                'scaled. By the data, a GLS fit is pulled below the data points (Peelle\'s '
                                'Pertinent Puzzle). By the model: a pilot scan with independent errors, then the '
                                'scan with the covariance loaded by its best fit, repeated until that fit\'s chi2 '
                                'moves by < 1 (about one extra short scan of run time).')
        gs.addRow('stitch term loaded by', self.covMode)
        self.seamGroup = g
        v.addWidget(g)

        s = ES_RES.Settings() if ES_RES is not None else None
        g = QGroupBox('Search (changes need a new run)')
        f = QFormLayout(g)
        self.rtSpin = self._dspin(-1, 5, 0.0); f.addRow('rho top (e/A^3)', self.rtSpin)
        self.rbSpin = self._dspin(-1, 5, 0.334); f.addRow('rho bottom (e/A^3)', self.rbSpin)
        self.eSpin = self._dspin(1, 100, 10.0, 3, 0.1); f.addRow('energy (keV)', self.eSpin)
        self.qminSpin = self._dspin(0, 1, 0.0, 4, 0.001)
        self.qminSpin.setSpecialValueText('auto (1.15 q_c)')
        f.addRow('q min', self.qminSpin)
        self.osSpin = self._dspin(1.0, 2.0, 1.25 if s is None else s.oversample, 2, 0.05)
        self.osSpin.setToolTip('dz = pi / (oversample * q_max). 1.0 cannot represent off-lattice '
                               'interfaces (measured chi2/N 7.5 vs 0.8 on synthetic data); 1.25 '
                               'was the measured sweet spot; >= 1.4 rails sigma and degrades '
                               'conditioning.')
        f.addRow('grid oversample', self.osSpin)
        self.sigLo = self._dspin(0.3, 10, 1.0, 2, 0.1); self.sigHi = self._dspin(1, 20, 8.0, 2, 0.5)
        f.addRow('sigma min / max (A)', self._pair(self.sigLo, self.sigHi))
        self.kminSpin = QSpinBox(); self.kminSpin.setRange(0, 200); self.kminSpin.setValue(0)
        self.kminSpin.setSpecialValueText('auto')
        self.kminSpin.setToolTip('smallest grid size tried. auto = the Patterson floor ceil(span/dz) (shown on the '
                                 'Patterson tab before a run). Set it when the floor is too large or too small for '
                                 'the film; the model order then still runs upward from here by AIC.')
        self.kmaxSpin = QSpinBox(); self.kmaxSpin.setRange(0, 200); self.kmaxSpin.setValue(0)
        self.kmaxSpin.setSpecialValueText('auto')
        self.kmaxSpin.setToolTip('largest grid size tried. auto = model order by Parratt AIC: start at the '
                                 'Patterson floor ceil(span/dz) and stop after 3 grid sizes that do not improve '
                                 'the best AIC by 2 (hard cap 3x the floor). The Patterson span is a floor only: '
                                 'it measures the strongest steps, not a protein film\'s gradual tail.')
        f.addRow('K min / max', self._pair(self.kminSpin, self.kmaxSpin))
        self.blSpin = self._dspin(0.0, 100.0, 0.0, 2, 0.5)
        self.blSpin.setSpecialValueText('off')
        self.blSpin.setToolTip('band-limit penalty lambda: adds lambda * N * (mean kinematic R/R_F of the profile over '
                               '(q_max, pi/dz]) to chi2. That band is carried by the grid but measured by no data '
                               'point, so it penalises only structure finer than the data resolve (cell-to-cell '
                               'zigzag), not structure the data require. Measured: lambda 1 raised chi2/N 1.21 -> '
                               '1.27 and cut the profile roughness 60 % on a TIM3 film. off = no penalty.')
        f.addRow('band-limit penalty', self.blSpin)
        self.curvSpin = self._dspin(0.0, 1000.0, 0.0, 3, 0.1)
        self.curvSpin.setSpecialValueText('off')
        self.curvSpin.setToolTip('curvature penalty lambda: adds lambda * N * roughness to the objective, roughness = '
                                 'int rho\'\'^2 dz relative to one interface blurred at 1/q_max (1 = as curved as a '
                                 'single resolution-limited interface). It prefers profiles with fewer or smaller '
                                 'wiggles, and broader interfaces. It never decides which solutions fit the data '
                                 '(acceptance uses the data chi2 alone); see "curvature acts" for whether it also '
                                 'moves the minima.')
        self.curvAuto = QCheckBox('auto')
        self.curvAuto.setToolTip('choose lambda from the data: the largest whose regularised fit of the best EDP stays '
                                 'within one standard deviation of chi2 (sqrt(2 nu)) of the unregularised fit')
        self.curvAuto.toggled.connect(lambda on: self.curvSpin.setEnabled(not on))
        f.addRow('curvature penalty', self._pair(self.curvSpin, self.curvAuto))
        self.curvMode = QComboBox()
        self.curvMode.addItem('in the fit', 'fit')
        self.curvMode.addItem('rank only', 'rank')
        self.curvMode.setToolTip('in the fit: the curvature term is part of every polish, so each minimum moves toward '
                                 'a smoother profile (at some data chi2) and shallow wiggly minima can merge into '
                                 'smoother ones; with "auto" the model-order endpoints are polished again under the '
                                 'chosen lambda. rank only: every polish fits the data alone; the term only scores the '
                                 'endpoints (table order, prior wt), so the minima are exactly those of the data.')
        f.addRow('curvature acts', self.curvMode)
        self.ysLo = self._dspin(0.1, 1.0, 0.95, 3, 0.01); self.ysHi = self._dspin(1.0, 10.0, 1.10, 3, 0.01)
        self.ysLo.setToolTip('bounds on the profiled intensity scale in every Parratt fit. A free scale runs away '
                             'on grids that are too small (1.2-1.4) and keeps the model order growing.')
        f.addRow('scale min / max', self._pair(self.ysLo, self.ysHi))
        self.famChk = QCheckBox('exact families')
        self.famChk.setChecked(True)
        self.famChk.setToolTip('after the search: for each parent, every flip of the complex zeros of the reflection '
                               'amplitude -- partners with the same |r| at every q under the full (Parratt) '
                               'calculation, inverted onto the grid and polished. Off: only the kinematic '
                               '(Born) families seed the search, and partners are not labelled.')
        self.famSpin = QSpinBox(); self.famSpin.setRange(0, 20); self.famSpin.setValue(3)
        self.famSpin.setSpecialValueText('auto')
        self.famSpin.setToolTip('parents whose exact family is enumerated, in the preferred order; a candidate already '
                                'known to be a partner of an earlier parent is skipped (its family is the same). '
                                'auto = every distinct accepted EDP is a candidate, in one run (the search is not '
                                'repeated). N = the best N distinct certified minima.')
        f.addRow(self._pair(self.famChk, self.famSpin))
        self.qoffSpin = self._dspin(0, 0.01, 1e-3, 5, 1e-4); f.addRow('|qoff| max', self.qoffSpin)
        self.rhoLo = self._dspin(-1, 5, -0.02, 3); self.rhoHi = self._dspin(0, 5, 0.62, 3)
        self.rhoHi.setToolTip('upper density bound of the grid cells. Follows the bulks (0.62, or the densest '
                              'bulk + 0.15 for a substrate such as Si or quartz) until you edit it.')
        self._rhohi_user = False
        self.rhoHi.editingFinished.connect(lambda: setattr(self, '_rhohi_user', True))
        self.rtSpin.valueChanged.connect(self._auto_rho_hi)
        self.rbSpin.valueChanged.connect(self._auto_rho_hi)
        # the pre-run preview follows everything that changes the fitted data or the K floor
        for sp in (self.rtSpin, self.rbSpin, self.eSpin, self.qminSpin, self.osSpin):
            sp.valueChanged.connect(self._draw_preview)
        self.seamEdit.editingFinished.connect(self._draw_preview)
        self.seamChk.toggled.connect(self._draw_preview)
        f.addRow('rho window', self._pair(self.rhoLo, self.rhoHi))
        self.acceptSpin = self._dspin(0, 1000, 10.0, 1, 1.0)
        self.acceptSpin.setToolTip('accept certified minima with AIC = chi2 + 2(K+3) <= best + T*max(1, chi2/nu). '
                                   'A convention, reported with every result.')
        self.tolSpin = self._dspin(0.001, 0.2, 0.01, 3, 0.005)
        self.auditSpin = QSpinBox(); self.auditSpin.setRange(0, 1024); self.auditSpin.setValue(64)
        self.auditSpin.setToolTip('Sobol starts per K for the completeness audit (0 = off)')
        f.addRow('audit starts / K', self.auditSpin)
        self.polishSpin = QSpinBox(); self.polishSpin.setRange(10, 5000); self.polishSpin.setValue(600)
        f.addRow('max members polished', self.polishSpin)
        self.workersSpin = QSpinBox(); self.workersSpin.setRange(0, 256); self.workersSpin.setValue(0)
        self.workersSpin.setSpecialValueText('auto')
        self.workersSpin.setToolTip('processes that polish independent starts in parallel (model-order starts, '
                                    'enumeration, audit, exact-family patterns). auto = cores - 1, at most 16; '
                                    '1 = serial. Results are identical for any number; workers take ~3 s to start.')
        f.addRow('worker processes', self.workersSpin)
        self.lateralCombo = QComboBox()
        for _, t in LATERAL:
            self.lateralCombo.addItem(t)
        self.lateralCombo.setToolTip(
            'Coherent: the result is the laterally AVERAGED profile. Incoherent: R is a sum of '
            'domain reflectivities; any such curve also has single-profile "effective" solutions '
            '(Fejer-Riesz), which are neither the average nor any phase. One curve cannot tell '
            'the two apart.')
        v.addWidget(g)

        h = QHBoxLayout()
        self.runBtn = QPushButton('Run'); self.runBtn.clicked.connect(self._run)
        self.cancelBtn = QPushButton('Cancel'); self.cancelBtn.clicked.connect(self._cancel)
        self.cancelBtn.setEnabled(False)
        h.addWidget(self.runBtn); h.addWidget(self.cancelBtn)
        v.addLayout(h)
        self.prog = QProgressBar(); self.prog.setRange(0, 1000)
        self.status = QLabel(''); self.status.setWordWrap(True)
        self.clock = QLabel('')
        self.clock.setToolTip('Time since the run started, and since the last progress message. The engine '
                              'reports at least every few seconds while it works; a single polish at a large '
                              'grid can take a minute or more.')
        v.addWidget(self.prog); v.addWidget(self.status); v.addWidget(self.clock)
        gr = QGroupBox('Result (no new run)')
        gr.setToolTip('these act on the result shown: "Apply to this result" recomputes acceptance, clusters and '
                      'the ranking from its saved endpoints')
        fr = QFormLayout(gr)
        fr.addRow('accept window T', self.acceptSpin)
        fr.addRow('identity tol (e/A^3)', self.tolSpin)
        self.dipSpin = self._dspin(0.0, 10.0, 1.0, 2, 0.25)
        self.dipSpin.setSpecialValueText('off')
        self.dipSpin.setToolTip('leave out every endpoint whose model R/R_F drops further than this (decades) between '
                                'two neighbouring data points: structure the points do not sample (a zero of the '
                                'amplitude placed between them). Also used by the model order of a new run. off = keep all.')
        fr.addRow('dip limit (decades)', self.dipSpin)
        self.rankCurvSpin = self._dspin(0.0, 1000.0, 0.0, 3, 0.1)
        self.rankCurvSpin.setSpecialValueText('off')
        self.rankCurvSpin.setToolTip('curvature penalty lambda used only to RANK the endpoints of this result (the '
                                     'polished endpoints stay as they are). Not available when the result was '
                                     'polished with the curvature "in the fit" -- that needs a new run.')
        fr.addRow('curvature, rank only', self.rankCurvSpin)
        fr.addRow('lateral regime', self.lateralCombo)
        self.applyBtn = QPushButton('Apply to this result')
        self.applyBtn.setToolTip('recompute acceptance, identity clusters and the ranking of the result shown with '
                                 'the settings in this box (from the saved endpoints: no polish). Save to keep it.')
        self.applyBtn.clicked.connect(self._apply_result)
        self.applyBtn.setEnabled(False)
        fr.addRow(self.applyBtn)
        v.addWidget(gr)
        h = QHBoxLayout()
        for txt, fn in (('Load...', self._load), ('Save...', self._save), ('Export EDPs...', self._export)):
            bb = QPushButton(txt); bb.clicked.connect(fn); h.addWidget(bb)
        v.addLayout(h)
        self.famResBtn = QPushButton('Exact families on this result')
        self.famResBtn.setToolTip('run the exact-family stage on the result shown (e.g. a loaded .edpscan) without '
                                  'searching again: parents from the number next to "exact families" (auto = every '
                                  'distinct accepted EDP), skipping any already in a family, so running it again only '
                                  'extends the coverage. Acceptance is recomputed; Save to keep it.')
        self.famResBtn.clicked.connect(self._families_on_result)
        self.famResBtn.setEnabled(False)
        fr.addRow(self.famResBtn)
        v.addStretch(1)
        return w

    def _detect_seams(self):
        p = self.prep
        if p is None or ES_SEAMS is None:
            return
        try:
            found = ES_SEAMS.detect(p.q, p.r, p.e, self.rtSpin.value(), self.rbSpin.value(), self.eSpin.value())
        except Exception as ex:                  # noqa: BLE001
            self.status.setText('seam detection failed: %s' % ex)
            return
        self.seamEdit.setText(', '.join('%.5g' % x for x in found))
        self.status.setText('%d seam(s) detected from the error column -- check them on the reflectivity plot'
                            % len(found))
        self._draw_preview()

    def _seams(self):
        """The seams to model, or None (sidecar in use, unticked, or none listed)."""
        if self.prep is not None and self.prep.C is not None:
            return None
        if not self.seamChk.isChecked():
            return None
        out = []
        for t in self.seamEdit.text().replace(';', ',').split(','):
            t = t.strip()
            if t:
                try:
                    out.append(float(t))
                except ValueError:
                    pass
        return sorted(out) or None

    def _pair(self, a, b):
        w = QWidget(); h = QHBoxLayout(w); h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(a); h.addWidget(b)
        return w

    def _build_centre(self):
        w = QWidget()
        v = QVBoxLayout(w)
        top = QSplitter(Qt.Horizontal)
        self.views = QTabWidget()
        self.edpPlot = pg.PlotWidget() if pg else QWidget()
        self.rPlot = pg.PlotWidget() if pg else QWidget()
        self.patPlot = pg.PlotWidget() if pg else QWidget()
        if pg:
            self.edpPlot.setLabel('bottom', 'z (A)'); self.edpPlot.setLabel('left', 'rho (e/A^3)')
            self.rPlot.setLabel('bottom', 'q (1/A)'); self.rPlot.setLabel('left', 'R/R_F')
            self.rPlot.setLogMode(False, True)
            self.patPlot.setLabel('bottom', 'z (A)'); self.patPlot.setLabel('left', 'G(z)')
        self.report = QTextEdit(); self.report.setReadOnly(True)
        self.views.addTab(self.edpPlot, 'EDPs')
        self.views.addTab(self.rPlot, 'Reflectivity')
        self.views.addTab(self.patPlot, 'Patterson')
        self.views.addTab(self.report, 'Report')
        # Plot descriptions go in a word-wrapped caption under the tabs: pyqtgraph titles do not
        # wrap, so the longer ones were clipped and off-centre in a narrow plot.
        self._captions = {}
        self.caption = QLabel('')
        self.caption.setWordWrap(True)
        self.caption.setStyleSheet('padding:2px 4px;')
        self.views.currentChanged.connect(self._show_caption)
        self.logChk = QCheckBox('log R/R_F axis')
        self.logChk.setChecked(True)
        self.logChk.setToolTip('log or linear R/R_F on the Reflectivity tab')
        self.logChk.toggled.connect(lambda on: self.rPlot.setLogMode(False, bool(on)) if pg else None)
        vw = QWidget(); vv = QVBoxLayout(vw); vv.setContentsMargins(0, 0, 0, 0)
        hb = QHBoxLayout(); hb.addStretch(1); hb.addWidget(self.logChk)
        vv.addLayout(hb)
        vv.addWidget(self.views, 1)
        vv.addWidget(self.caption)
        top.addWidget(vw)
        right = QWidget(); rv = QVBoxLayout(right)
        self.showAll = QCheckBox('show every endpoint')
        self.showAll.setToolTip('also list saddles, uncertified endpoints and those outside the accept window')
        self.showAll.stateChanged.connect(self._fill_table)
        rv.addWidget(self.showAll)
        self.table = QTableWidget()
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setToolTip('click an EDP to show it; ctrl/shift-click to select several for the box screen '
                              'and the box fits below')
        self.table.itemSelectionChanged.connect(self._selected_changed)
        self.table.currentCellChanged.connect(lambda *a: self._selected_changed())
        rv.addWidget(self.table)
        top.addWidget(right)
        top.setStretchFactor(0, 3)
        top.setStretchFactor(1, 2)
        vs = QSplitter(Qt.Vertical)
        vs.addWidget(top)
        vs.addWidget(self._scrolled(self._build_fit_tab()))
        vs.setStretchFactor(0, 3)
        vs.setStretchFactor(1, 2)
        v.addWidget(vs)
        return w

    def _build_fit_tab(self):
        g = QGroupBox('Box model')
        g.setToolTip('screen the EDPs selected above for a box count, fit them with a box model, and push one '
                     'to the main window')
        v = QVBoxLayout(g)
        self.fitInfo = QLabel(''); self.fitInfo.setWordWrap(True)
        v.addWidget(self.fitInfo)
        h = QHBoxLayout()
        self.funcCombo = QComboBox()
        self.funcCombo.setToolTip('the box model the EDPs are fitted with and pushed as. Pushing selects it in the '
                                  'main window (no function needs to be set there first).')
        self.funcCombo.currentIndexChanged.connect(lambda *_: self._refresh_fit_tab())
        self.perSigChk = QCheckBox('roughness per interface'); self.perSigChk.setChecked(True)
        self.perSigChk.setToolTip('one roughness for every box interface (XLayers fix_sig off). Measured on a protein '
                                  'film: 1.5-6x closer to the EDP\'s fit at 12-14 boxes than one shared roughness.')
        self.maxBoxSpin = QSpinBox(); self.maxBoxSpin.setRange(0, 200); self.maxBoxSpin.setValue(0)
        self.maxBoxSpin.setSpecialValueText('auto (K/2.5)')
        self.maxBoxSpin.setToolTip('largest box count the screen tries. auto = K/2.5 (K cells carry ~K/1.25 numbers; '
                                   'a box costs two). Each larger N costs more starts: set it lower for a faster screen.')
        self.screenBtn = QPushButton('Screen selected EDPs')
        self.screenBtn.setToolTip('for every EDP selected in the table above and N = 1, 2, ... boxes: refit the N-box '
                                  'model to the REFLECTIVITY (fast Parratt, exact Jacobian, starts from the EDP\'s optimal '
                                  'N-split and from the N-1 fit with a box split) and plot AIC - AIC(EDP) against N. '
                                  'The suggested box count is the lowest AIC. Runs in the worker processes.')
        self.screenBtn.clicked.connect(self._screen_selected)
        self.screenBtn.setEnabled(False)
        for wdg in (QLabel('model'), self.funcCombo, self.perSigChk):
            h.addWidget(wdg)
        h.addStretch(1)
        v.addLayout(h)
        h = QHBoxLayout()
        for wdg in (QLabel('max boxes'), self.maxBoxSpin, self.screenBtn):
            h.addWidget(wdg)
        h.addStretch(1)
        v.addLayout(h)
        mid = QHBoxLayout()
        self.boxPlot = pg.PlotWidget() if pg else QWidget()
        if pg:
            self.boxPlot.setLabel('bottom', 'boxes N')
            self.boxPlot.setLabel('left', 'AIC - AIC(EDP) [acceptance windows]')
            self.boxPlot.setLogMode(False, True)
        self.boxPlot.setMinimumHeight(150)
        mid.addWidget(self.boxPlot, 1)
        col = QVBoxLayout()
        col.addWidget(QLabel('boxes for this EDP'))
        self.boxNSpin = QSpinBox(); self.boxNSpin.setRange(1, 200); self.boxNSpin.setEnabled(False)
        self.boxNSpin.setToolTip('box count used for the EDP shown above when it is fitted (default: the screen\'s '
                                 'lowest AIC). Its row in the table shows the count.')
        self.boxNSpin.valueChanged.connect(self._box_n_changed)
        col.addWidget(self.boxNSpin)
        self.boxInfo = QLabel('not screened'); self.boxInfo.setWordWrap(True)
        self.boxInfo.setMinimumWidth(220)
        col.addWidget(self.boxInfo)
        col.addStretch(1)
        mid.addLayout(col)
        v.addLayout(mid)
        h = QHBoxLayout()
        self.resizeChk = QCheckBox('resize to the box count')
        self.resizeChk.setToolTip('give each fit the box count chosen above (the screen\'s lowest AIC unless changed), '
                                  'and resize the main window\'s layer table to it on push')
        self.resizeChk.setChecked(True)
        self.weightCombo = QComboBox(); self.weightCombo.addItems(['uniform', 'band (1/sigma_rho)'])
        self.weightCombo.setToolTip('uniform was measured best: band weighting and data-metric '
                                    'whitening gave worse reflectivity chi2 of the box fits')
        self.blurSpin = self._dspin(0, 10, 0.0, 2, 0.5)
        self.blurSpin.setToolTip('Gaussian blur (A) of the MODEL EDP before comparison: use for PDB '
                                 'templates whose detail is finer than pi/q_max')
        self.refineChk = QCheckBox('refine against R'); self.refineChk.setChecked(True)
        self.refineChk.setToolTip('after the z-space fit, refine each box model against the reflectivity with the '
                                  'model\'s own forward model (on a copy; the main window is untouched)')
        self.fitBtn = QPushButton('Fit selected EDPs'); self.fitBtn.clicked.connect(self._fit_all)
        self.fitBtn.setToolTip('fit the box model to each EDP selected above (z-space, then refined against R with '
                               'the model\'s own forward model). EDPs not screened yet are screened first.')
        for wdg in (QLabel('weights'), self.weightCombo, QLabel('blur'), self.blurSpin):
            h.addWidget(wdg)
        h.addStretch(1)
        v.addLayout(h)
        h = QHBoxLayout()
        for wdg in (self.resizeChk, self.refineChk, self.fitBtn):
            h.addWidget(wdg)
        h.addStretch(1)
        v.addLayout(h)
        self.fitTable = QTableWidget()
        self.fitTable.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.fitTable.setSelectionMode(QAbstractItemView.SingleSelection)
        self.fitTable.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.fitTable.itemSelectionChanged.connect(self._fit_selected)
        v.addWidget(self.fitTable)
        h = QHBoxLayout()
        self.useRefined = QCheckBox('push the R-refined values'); self.useRefined.setChecked(True)
        self.pushBtn = QPushButton('Push to main window'); self.pushBtn.clicked.connect(lambda: self._push(False))
        self.pushFitBtn = QPushButton('Push + fit in main window'); self.pushFitBtn.clicked.connect(lambda: self._push(True))
        self.revertBtn = QPushButton('Revert push'); self.revertBtn.clicked.connect(self._do_revert)
        self.revertBtn.setEnabled(False)
        v.addWidget(self.useRefined)
        for wdg in (self.pushBtn, self.pushFitBtn, self.revertBtn):
            h.addWidget(wdg)
        h.addStretch(1)
        v.addLayout(h)
        return g

    # ------------------------------------------------------------ the box screen --
    def _window_of(self, i):
        m = self.res.minima[i]
        nu = max(len(self.res.q) - (m.K + 3), 1)
        return self.res.settings.accept_T * max(1.0, m.chi2 / nu)

    def _boxes_text(self, i):
        sc = self._screens.get(i)
        if not sc or not sc.get('fits'):
            return ''
        n = self._boxN.get(i, sc['best'])
        return '%d%s' % (n, '' if n == sc['best'] else ' (AIC %d)' % sc['best'])

    def _screen_selected(self):
        if self.res is None:
            return
        idx = self._selected_indices()
        if not idx:
            QMessageBox.information(self, 'Nothing selected', 'Select one or more EDPs in the table first.',
                                    QMessageBox.Ok)
            return
        res = self.res
        per = self.perSigChk.isChecked()
        nmx = self.maxBoxSpin.value() or None
        workers = self.workersSpin.value()
        self.status.setText('box screen of %d EDP(s)...' % len(idx))
        self._start_thread(lambda prog, canc, snap: self._screen_job(res, idx, nmx, per, workers, prog, canc),
                           self._screen_done, 'Box screen')

    @staticmethod
    def _screen_job(res, idx, nmx, per, workers, prog, canc):
        def chk(*_):
            if canc is not None and canc():
                raise ES_SCAN.Cancelled()
        pool = ES_WK.Polisher(dict(q=res.q, r=res.r, noise=ES_SCAN.noise_of(res), st=res.settings, dz=res.dz),
                              workers, chk)
        try:
            info = ES_BOX.screen_many(res, idx, n_max=nmx, pool=pool, per_sigma=per, cancel=canc,
                                      progress=None if prog is None else
                                      (lambda n, t: prog(n / max(t, 1), 'box screen: N %d of %d' % (n, t))))
        finally:
            pool.close()
        for sc in info.values():
            sc['per_sigma'] = bool(per)
        return info

    def _screen_done(self, info):
        self._set_busy(False)
        self.prog.setValue(1000)
        self._screens.update(info or {})
        for i in (info or {}):
            self._boxN.pop(i, None)              # a new screen: back to its lowest AIC
        self._fill_table()
        self._update_box_panel()
        self.status.setText('box screen of %d EDP(s): lowest-AIC box counts %s' % (
            len(info or {}), ', '.join(str(v['best']) for v in (info or {}).values())))

    def _update_box_panel(self):
        i = self._current_index()
        if pg:
            self.boxPlot.clear()
        sc = self._screens.get(i) if (i is not None and self.res is not None) else None
        if not sc or not sc.get('fits'):
            self.boxNSpin.setEnabled(False)
            self.boxInfo.setText('not screened' if self.res is not None else '')
            return
        win = self._window_of(i)
        Ns = sorted(sc['fits'])
        y = [max((sc['fits'][n]['aic'] - sc['edp_aic']) / win, 1e-3) for n in Ns]
        n_use = self._boxN.get(i, sc['best'])
        if pg:
            self.boxPlot.plot(Ns, y, pen=pg.mkPen(60, 60, 160, width=2), symbol='o', symbolSize=6)
            if n_use in sc['fits']:
                k = Ns.index(n_use)
                self.boxPlot.plot([n_use], [y[k]], pen=None, symbol='o', symbolSize=11,
                                  symbolBrush=pg.mkBrush(220, 60, 20))
        self.boxNSpin.blockSignals(True)
        self.boxNSpin.setRange(1, max(Ns))
        self.boxNSpin.setValue(n_use)
        self.boxNSpin.blockSignals(False)
        self.boxNSpin.setEnabled(True)
        f = sc['fits'].get(n_use)
        self.boxInfo.setText('lowest AIC at N = %d (tried 1..%d, %s)<br>N = %d: AIC - AIC(EDP) = %.3g windows'
                             % (sc['best'], max(Ns), 'roughness per interface' if sc.get('per_sigma') else
                                'one roughness', n_use, (f['aic'] - sc['edp_aic']) / win if f else float('nan')))

    def _box_n_changed(self, n):
        i = self._current_index()
        if i is None or i not in self._screens:
            return
        self._boxN[i] = int(n)
        for r_ in range(self.table.rowCount()):
            it = self.table.item(r_, 0)
            if it is not None and it.data(Qt.UserRole) == i:
                c = [self.table.horizontalHeaderItem(k).text() for k in range(self.table.columnCount())].index('boxes')
                self.table.item(r_, c).setText(self._boxes_text(i))
        self._update_box_panel()

    # ------------------------------------------------------------ result box -----
    def _sync_result_box(self):
        if self.res is None:
            return
        st = self.res.settings
        pn = self.res.audit.get('penalties') or {}
        for wdg, val in ((self.acceptSpin, st.accept_T), (self.tolSpin, st.dedup_tol),
                         (self.dipSpin, float(getattr(st, 'dip_max', 0.0) or 0.0))):
            wdg.blockSignals(True); wdg.setValue(float(val)); wdg.blockSignals(False)
        ok = ES_SCAN.rank_curvature_allowed(self.res)
        self.rankCurvSpin.setEnabled(ok)
        self.rankCurvSpin.blockSignals(True)
        self.rankCurvSpin.setValue(float(pn.get('curvature', st.curvature) or 0.0) if ok else 0.0)
        self.rankCurvSpin.blockSignals(False)
        self.lateralCombo.blockSignals(True)
        self.lateralCombo.setCurrentIndex([k for k, _ in LATERAL].index(st.lateral))
        self.lateralCombo.blockSignals(False)
        self.applyBtn.setEnabled(not self.cancelBtn.isEnabled())

    def _apply_result(self):
        if self.res is None:
            return
        ch = dict(accept_T=self.acceptSpin.value(), dedup_tol=self.tolSpin.value(), dip_max=self.dipSpin.value(),
                  lateral=LATERAL[self.lateralCombo.currentIndex()][0])
        if ES_SCAN.rank_curvature_allowed(self.res):
            ch['curvature'] = self.rankCurvSpin.value()
        try:
            new = ES_SCAN.reapply(self.res, **ch)
        except ValueError as ex:
            QMessageBox.information(self, 'Not applied', str(ex), QMessageBox.Ok)
            return
        self.res = new
        s = new.summary()
        self._show_result()
        self.status.setText('applied to the result: %d accepted, %d distinct -- unsaved' % (s['n_accepted'],
                                                                                          s['n_distinct']))

    # ================================================================ settings =====
    def _settings(self):
        return ES_RES.Settings(rho_top=self.rtSpin.value(), rho_bottom=self.rbSpin.value(), E=self.eSpin.value(),
                               qmin=(self.qminSpin.value() or None), oversample=self.osSpin.value(),
                               K_min=(self.kminSpin.value() or None), K_max=(self.kmaxSpin.value() or None),
                               bandlimit=self.blSpin.value(), curvature=self.curvSpin.value(),
                               curvature_auto=self.curvAuto.isChecked(),
                               curvature_mode=self.curvMode.currentData() or 'fit',
                               ys_lo=self.ysLo.value(), ys_hi=self.ysHi.value(),
                               exact_family=self.famChk.isChecked(), family_parents=self.famSpin.value(),
                               seams=self._seams(), seam_step=self.seamStep.value() / 100.0,
                               seam_step_auto=self.seamAuto.isChecked(),
                               cov_mode='model' if self.covMode.currentIndex() == 0 else 'data',
                               sig_lo=self.sigLo.value(), sig_hi=self.sigHi.value(),
                               qoff_max=self.qoffSpin.value(), rho_lo=self.rhoLo.value(), rho_hi=self.rhoHi.value(),
                               accept_T=self.acceptSpin.value(), dedup_tol=self.tolSpin.value(),
                               audit_n=self.auditSpin.value(), max_polish=self.polishSpin.value(),
                               dip_max=self.dipSpin.value(),
                               workers=self.workersSpin.value(),
                               lateral=LATERAL[self.lateralCombo.currentIndex()][0])

    # ================================================================ running ======
    def _start_thread(self, fn, done, what):
        self._worker = _Worker(fn)
        self._thread = QThread(self)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.progress.connect(self._on_progress)
        self._worker.snapshot.connect(self._on_snapshot)
        self._worker.finished.connect(done)
        self._worker.failed.connect(lambda msg: self._on_failed(msg, what))
        self._worker.finished.connect(self._thread.quit)
        self._worker.failed.connect(self._thread.quit)
        self._set_busy(True)
        self._t_start = self._t_last = time.time()
        self._tick_clock()
        self._clock.start()
        self._thread.start()

    def _title(self, pw, text):
        """Describe a plot in the caption under the tabs (shown while its tab is current)."""
        self._captions[id(pw)] = text or ''
        if self.views.currentWidget() is pw:
            self.caption.setText(text or '')

    def caption_of(self, pw):
        return self._captions.get(id(pw), '')

    def _show_caption(self, *_):
        self.caption.setText(self._captions.get(id(self.views.currentWidget()), ''))

    def _set_busy(self, busy):
        if not busy:
            self._clock.stop()
            self._tick_clock()
        self.runBtn.setEnabled(not busy)
        self.fitBtn.setEnabled(not busy)
        self.screenBtn.setEnabled(not busy and self.res is not None)
        self.applyBtn.setEnabled(not busy and self.res is not None)
        self.famResBtn.setEnabled(not busy and self.res is not None)
        self.cancelBtn.setEnabled(busy)
        for b in (self.pushBtn, self.pushFitBtn):
            b.setEnabled(not busy)

    def _on_progress(self, f, msg):
        self.prog.setValue(int(1000 * f))
        self.status.setText(msg)
        self._t_last = time.time()

    @staticmethod
    def _mmss(t):
        t = int(max(t, 0))
        return '%d:%02d:%02d' % (t // 3600, t // 60 % 60, t % 60) if t >= 3600 else '%d:%02d' % (t // 60, t % 60)

    def _tick_clock(self):
        if self._t_start is None:
            self.clock.setText('')
            return
        now = time.time()
        if self._clock.isActive():
            self.clock.setText('running %s -- last update %s ago' % (self._mmss(now - self._t_start),
                                                                    self._mmss(now - self._t_last)))
        else:
            self.clock.setText('last run took %s' % self._mmss((self._t_last or now) - self._t_start))

    # ------------------------------------------------------------- live plots (while running)
    def _reset_live(self):
        self._live = dict(data=None, best=None, recent=deque(maxlen=30), n=0, n_cert=0, drawn=0.0)
        if pg:
            for w in (self.edpPlot, self.rPlot, self.patPlot):
                w.clear()
                self._title(w, '')

    def _on_snapshot(self, d):
        """Live results from the running scan; the final result replaces them."""
        if self._live is None or not pg:
            return
        L = self._live
        kind = d.get('kind')
        if kind == 'data':
            L['data'] = d
            self._draw_live_reflectivity()
        elif kind == 'patterson':
            self.patPlot.clear()
            z, G = np.asarray(d['z']), np.asarray(d['G'])
            k = z <= max(3 * d['span'], 60)
            self.patPlot.plot(z[k], G[k], pen=pg.mkPen(110, 170, 255, width=1.5))
            self.patPlot.addItem(pg.InfiniteLine(d['span'], angle=90, pen=pg.mkPen(255, 110, 90, style=Qt.DashLine)))
            self._title(self.patPlot, 'Patterson of R/R_F; dashed = span %.1f A (outermost peak)' % d['span'])
        elif kind == 'minimum':
            L['n'] += 1
            L['n_cert'] += int(d['certified'])
            L['recent'].append(d)
            key = lambda m: (not m['certified'], m['aic'])
            if L['best'] is None or key(d) < key(L['best']):
                L['best'] = d
            now = time.time()
            if now - L['drawn'] >= 0.4 or d is L['best']:
                L['drawn'] = now
                self._draw_live_edps()
                self._draw_live_reflectivity()

    def _draw_live_edps(self):
        L = self._live
        self.edpPlot.clear()
        for m in L['recent']:
            if m is not L['best']:
                self.edpPlot.plot(m['z'], m['rho'], pen=pg.mkPen(150, 150, 150, 120, width=1))
        b = L['best']
        if b is not None:
            self.edpPlot.plot(b['z'], b['rho'], pen=pg.mkPen(220, 60, 20, width=2.5))
            self._title(self.edpPlot, 'RUNNING -- %d endpoints so far (%d certified); grey = latest, red = best so far '
                                  '(K=%d, chi2/N %.3f, %s)' % (L['n'], L['n_cert'], b['K'], b['chi2n'],
                                                               b['label'] if b['certified'] else 'not certified'))

    def _draw_live_reflectivity(self):
        L = self._live
        d = L['data']
        if d is None:
            return
        self.rPlot.clear()
        self.rPlot.plot(d['q'], np.maximum(d['r'], 1e-12), pen=None, symbol='o', symbolSize=5,
                        symbolBrush=pg.mkBrush(225, 225, 225), symbolPen=None)
        for sq in d.get('seams') or []:
            if d['q'].min() <= sq <= d['q'].max():
                self.rPlot.addItem(pg.InfiniteLine(sq, angle=90, pen=pg.mkPen(150, 150, 150, style=Qt.DotLine)))
        b = L['best']
        if b is not None:
            self.rPlot.plot(b['qq'], np.maximum(b['model'], 1e-12), pen=pg.mkPen(220, 60, 20, width=2))
            self._title(self.rPlot, 'RUNNING -- best so far: chi2/N %.4f (K=%d, sigma %.2f)' % (b['chi2n'], b['K'], b['sigma']))
        else:
            self._title(self.rPlot, 'RUNNING -- data (R/R_F, fitted window)')

    def _on_failed(self, msg, what):
        self._set_busy(False)
        if msg == 'cancelled':
            self.status.setText('%s cancelled' % what)
            return
        self.status.setText('%s failed' % what)
        QMessageBox.warning(self, '%s failed' % what, msg, QMessageBox.Ok)

    def _cancel(self):
        if self._worker is not None:
            self._worker.cancelled = True
            self.status.setText('cancelling ... (stops at the next objective evaluation)')

    def _run(self):
        why = self._not_ready()
        if why:
            QMessageBox.information(self, 'Not available', why, QMessageBox.Ok)
            return
        p = self.prep
        st = self._settings()
        q, r, e = p.q.copy(), p.r.copy(), p.e.copy()
        C = None if p.C is None else p.C.copy()
        if (st.rho_top, st.rho_bottom, st.E) != (p.rho_top, p.rho_bottom, p.E) and p.normalised_here:
            # the Fresnel division must use the bulks/energy the user set
            from edpscan import parratt as PP
            rf_old = PP.fresnel(q, p.rho_top, p.rho_bottom, PP.lam_from_E(p.E))
            rf_new = PP.fresnel(q, st.rho_top, st.rho_bottom, PP.lam_from_E(st.E))
            f = rf_old / rf_new
            r, e = r * f, e * f
            if C is not None:
                C = C * f[:, None] * f[None, :]
        cov_model = None
        if C is not None and getattr(p, 'cov_native', None) is not None:
            # model mode (Settings.cov_mode): the sidecar's multiplicative terms loaded by a curve in the
            # scan's R/R_F units -- times R_F back to the native units when R was divided here
            from edpscan import parratt as PP
            rf_run = PP.fresnel(q, st.rho_top, st.rho_bottom, PP.lam_from_E(st.E)) if p.normalised_here else None

            def cov_model(fv, rf_run=rf_run, build=p.cov_native):
                if rf_run is None:
                    return build(fv)
                return build(np.asarray(fv) * rf_run) / rf_run[:, None] / rf_run[None, :]
        name = os.path.basename(p.path)
        self._run_path = p.path
        self.fits = []
        self._reset_live()
        self._start_thread(lambda prog, canc, snap: ES_SCAN.run_scan(q, r, e, st, dataset=name, progress=prog, C=C,
                                                                     cancel=canc, snapshot=snap, cov_model=cov_model),
                           self._scan_done, 'Enumeration')

    def _families_on_result(self):
        if self.res is None:
            return
        base, n = self.res, self.famSpin.value()
        self._start_thread(lambda prog, canc, snap: ES_SCAN.add_exact_families(base, parents=n, progress=prog,
                                                                               cancel=canc),
                           self._families_done, 'Exact families')

    def _families_done(self, res):
        n_new = len(res.minima) - len(self.res.minima) if self.res is not None else 0
        self.res = res
        self._set_busy(False)
        self.prog.setValue(1000)
        fp = res.audit.get('family_parents') or {}
        s = res.summary()
        self.status.setText('exact families: %d parents (%d candidates, %d skipped as partners), %d new partners; '
                            '%d accepted, %d distinct -- unsaved'
                            % (fp.get('parents', 0), fp.get('candidates', 0), len(fp.get('skipped') or []), n_new,
                               s['n_accepted'], s['n_distinct']))
        self._show_result()

    def _scan_done(self, res):
        self._set_busy(False)
        self._live = None
        self.res = res
        self._screens, self._boxN = {}, {}
        self._res_path = getattr(self, '_run_path', None)
        self.prog.setValue(1000)
        s = res.summary()
        self.status.setText('%d certified minima accepted, %d distinct (tol %.3g)  -- %.0f s'
                            % (s['n_accepted'], s['n_distinct'], res.settings.dedup_tol, res.timings['total']))
        self._show_result()

    # ================================================================ display ======
    def _rows(self):
        if self.res is None:
            return []
        if self.showAll.isChecked():
            return sorted(range(len(self.res.minima)), key=lambda i: self.res.score(self.res.minima[i]))
        return list(self.res.reps)

    def _fill_table(self):
        res = self.res
        rows = self._rows()
        cols = ['chi2/N', 'chi2/N (error column)', 'dAIC', 'K', 'sigma', 'qoff', 'yscale', 'label', 'origin',
                'family', 'n', 'roughness', 'prior wt', 'dip (dec)', 'boxes', 'flags']
        self.table.blockSignals(True)
        self.table.clear()
        self.table.setColumnCount(len(cols))
        self.table.setHorizontalHeaderLabels(cols)
        self.table.setRowCount(len(rows))
        if res is None:
            self.table.blockSignals(False)
            return
        bm = res.best_fit                       # dAIC is a data quantity: relative to the best fit
        best = res.aic(bm) if bm is not None else 0.0
        acc = set(res.accepted)
        pen_on = bool((res.audit.get('penalties') or {}).get('curvature') or res.settings.bandlimit)
        csize = {}
        for i in res.accepted:
            csize[res.minima[i].cluster] = csize.get(res.minima[i].cluster, 0) + 1
        for r_, i in enumerate(rows):
            m = res.minima[i]
            cd = getattr(m, 'chi2_diag', float('nan'))
            vals = ['%.4f' % (m.chi2 / len(res.q)), '%.4f' % (cd / len(res.q)) if np.isfinite(cd) else '',
                    '%.2f' % (res.aic(m) - best), str(m.K), '%.2f' % m.sigma,
                    '%+.5f' % m.qoff, '%.3f' % m.yscale, m.label + ('' if m.converged else ' (unconv)'),
                    m.origin, self._family_text(i, m), str(csize.get(m.cluster, '')) if i in acc else '',
                    '%.3g' % getattr(m, 'roughness', float('nan')),
                    ('%.3g' % res.prior_weight(m)) if (pen_on and i in acc) else '',
                    ('%.2f' % m.dip) if np.isfinite(getattr(m, 'dip', float('nan'))) else '',
                    self._boxes_text(i),
                    ', '.join(m.flags + (['dips > %g decades' % res.settings.dip_max]
                                         if ES_RES.dips_too_far(m, res.settings) else []))]
            for c, t in enumerate(vals):
                it = QTableWidgetItem(t)
                it.setData(Qt.UserRole, i)
                if i not in acc:
                    it.setForeground(QColor('#909090'))
                if c == cols.index('dip (dec)') and ES_RES.dips_too_far(m, res.settings):
                    it.setForeground(QColor('#c03020'))
                if 'audit-only' in m.flags:
                    it.setBackground(QColor('#ffe0e0'))
                self.table.setItem(r_, c, it)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.blockSignals(False)
        if rows:
            self.table.selectRow(0)

    def _family_text(self, i, m):
        """'#p' for a parent, '#p:pattern' for an exact partner, '' otherwise."""
        fam = getattr(m, 'family', -1)
        if fam is None or fam < 0:
            return ''
        pat = getattr(m, 'pattern', '')
        return '#%d' % fam if (i == fam or not pat) else '#%d:%s' % (fam, pat)

    def _current_index(self):
        r_ = self.table.currentRow()
        if r_ < 0 or self.table.item(r_, 0) is None:
            it = self.table.selectedItems()
            return it[0].data(Qt.UserRole) if it else None
        return self.table.item(r_, 0).data(Qt.UserRole)

    def _selected_indices(self):
        """The minima selected in the EDP table (ctrl/shift-click), in table order; the current one
        when nothing else is selected."""
        rows = sorted({it.row() for it in self.table.selectedItems()})
        out = [self.table.item(r_, 0).data(Qt.UserRole) for r_ in rows if self.table.item(r_, 0) is not None]
        if not out and self._current_index() is not None:
            out = [self._current_index()]
        return out

    def _zgrid(self):
        res = self.res
        L = max(m.K * m.dz for m in res.minima) if res.minima else 40.0
        pad = 4.0 * res.settings.sig_hi
        return np.arange(-pad, L + pad, res.dz / ES_SCAN.SAMPLES_PER_CELL)

    def _aligned_profiles(self, idx, z):
        """profiles on z, each shifted (whole cells) onto the best representative."""
        res = self.res
        out = {}
        ref = None
        ms = ES_SCAN.SAMPLES_PER_CELL * (max(m.K for m in res.minima) + 1)
        for i in idx:
            p = ES_SCAN.profile_of(res, res.minima[i], z)
            if ref is None:
                ref = p
                out[i] = (p, 0)
                continue
            sh = ES_FAM.best_shift(ref, p, ms, ES_SCAN.SAMPLES_PER_CELL)
            out[i] = (p, sh)
        return out

    @staticmethod
    def _shifted(p, sh):
        if sh > 0:
            return np.concatenate([np.full(sh, p[0]), p[:-sh]])
        if sh < 0:
            return np.concatenate([p[-sh:], np.full(-sh, p[-1])])
        return p

    def _show_result(self):
        self._preview_shown = False
        self._drawn = None                       # the views must be drawn again (not skipped as a repeat)
        self.famResBtn.setEnabled(self.res is not None and not self.cancelBtn.isEnabled())
        self._sync_result_box()
        self._fill_table()
        self._draw_patterson()
        self._write_report()
        self._refresh_fit_tab()

    def _selected_changed(self):
        i = self._current_index()
        if i is None or self.res is None:
            return
        key = (id(self.res), i)
        if key == getattr(self, '_drawn', None):
            return                           # the other selection signal of the same click
        self._drawn = key
        self._draw_edps(i)
        self._draw_reflectivity(i)
        self._update_box_panel()

    def _profile_cache(self):
        """Per result: the z grid, every distinct EDP aligned onto the best one, the envelope, the
        grey curves as one NaN-separated line, and the bands computed so far."""
        res = self.res
        c = getattr(self, '_pcache', None)
        if c is not None and c['res'] is res:
            return c
        z = self._zgrid()
        al = self._aligned_profiles(list(res.reps), z)
        prof = {i: self._shifted(p, sh) for i, (p, sh) in al.items()}
        acc = [prof[i] for i in res.reps]
        c = dict(res=res, z=z, al=al, prof=prof, band={},
                 lo=np.min(acc, axis=0) if acc else None, hi=np.max(acc, axis=0) if acc else None)
        self._pcache = c
        return c

    def _draw_edps(self, sel):
        res = self.res
        self.edpPlot.clear()
        c = self._profile_cache()
        z = c['z']
        prof, al = c['prof'], c['al']
        if sel not in prof:                  # an endpoint outside the distinct set ("show every")
            ref = prof[res.reps[0]] if res.reps else None
            p = ES_SCAN.profile_of(res, res.minima[sel], z)
            ms = ES_SCAN.SAMPLES_PER_CELL * (max(m.K for m in res.minima) + 1)
            sh = ES_FAM.best_shift(ref, p, ms, ES_SCAN.SAMPLES_PER_CELL) if ref is not None else 0
            al = dict(al); al[sel] = (p, sh)
            prof = dict(prof); prof[sel] = self._shifted(p, sh)
        if c['lo'] is not None:
            c1 = self.edpPlot.plot(z, c['lo'], pen=None); c2 = self.edpPlot.plot(z, c['hi'], pen=None)
            self.edpPlot.addItem(pg.FillBetweenItem(c1, c2, brush=pg.mkBrush(120, 120, 200, 50)))
        others = [i for i in res.reps if i != sel]
        if others:
            # one item for all the grey curves (NaN-separated): ~200 items added one by one made
            # each switch take ~1.7 s, pyqtgraph recomputing the view range on every add
            xs = np.concatenate([np.r_[z, np.nan] for _ in others])
            ys = np.concatenate([np.r_[prof[i], np.nan] for i in others])
            self.edpPlot.plot(xs, ys, pen=pg.mkPen(150, 150, 150, 160, width=1), connect='finite')
        m = res.minima[sel]
        if sel not in c['band']:
            c['band'][sel] = self._shifted(ES_SCAN.band_of(res, m, z), al[sel][1])
        band = c['band'][sel]
        pb1 = self.edpPlot.plot(z, prof[sel] - band, pen=None)
        pb2 = self.edpPlot.plot(z, prof[sel] + band, pen=None)
        self.edpPlot.addItem(pg.FillBetweenItem(pb1, pb2, brush=pg.mkBrush(230, 80, 40, 80)))
        self.edpPlot.plot(z, prof[sel], pen=pg.mkPen(220, 60, 20, width=2.5))
        lab = 'effective profiles (not structures)' if res.settings.lateral != 'coherent' else \
            'laterally averaged EDPs consistent with the data'
        self._title(self.edpPlot, '%s -- %d distinct; grey band = envelope, red = selected +/- 1 sigma'
                              % (lab, len(res.reps)))

    def _draw_reflectivity(self, sel):
        res = self.res
        self.rPlot.clear()
        self.rPlot.plot(res.q, np.maximum(res.r, 1e-12), pen=None, symbol='o', symbolSize=5,
                        symbolBrush=pg.mkBrush(225, 225, 225), symbolPen=None)
        m = res.minima[sel]
        for sq in (res.settings.seams or []):
            if res.q.min() <= sq <= res.q.max():
                self.rPlot.addItem(pg.InfiniteLine(sq, angle=90, pen=pg.mkPen(150, 150, 150, style=Qt.DotLine)))
        qq = np.linspace(res.q.min(), res.q.max(), 400)
        self.rPlot.plot(qq, np.maximum(ES_SCAN.model_of(res, m, qq), 1e-12), pen=pg.mkPen(220, 60, 20, width=2))
        cd = getattr(m, 'chi2_diag', float('nan'))
        self._title(self.rPlot, 'chi2/N %.4f%s (K=%d, sigma %.2f, qoff %+.5f, yscale %.3f)'
                            % (m.chi2 / len(res.q),
                               (' [%.3f on the error column]' % (cd / len(res.q))) if np.isfinite(cd) else '',
                               m.K, m.sigma, m.qoff, m.yscale))

    def _draw_patterson(self):
        res = self.res
        self.patPlot.clear()
        z, G = np.asarray(res.patterson_z), np.asarray(res.patterson_G)
        k = z <= max(3 * res.span, 60)
        self.patPlot.plot(z[k], G[k], pen=pg.mkPen(110, 170, 255, width=1.5))
        self.patPlot.addItem(pg.InfiniteLine(res.span, angle=90, pen=pg.mkPen(255, 110, 90, style=Qt.DashLine)))
        self._title(self.patPlot, 'Patterson of R/R_F; dashed = span %.1f A (outermost peak)' % res.span)

    def _write_report(self):
        res = self.res
        s = res.summary()
        L = ['<h3>%s</h3>' % s['dataset'],
             '<b>%d distinct EDPs</b> (identity: translation-aligned max |drho| &le; %.3g e/A^3) from '
             '%d accepted certified minima.' % (s['n_distinct'], res.settings.dedup_tol, s['n_accepted']),
             'q %.4f..%.4f (%d points), grid dz = %.3f A (oversample %.2f), K = %s, Patterson span %.1f A.'
             % (s['q_min'], s['q_max'], s['n_points'], s['dz'], s['oversample'], s['K'], s['span']),
             'chi2/N spread of the accepted set: %.4f..%.4f (dchi2 %.2f); accepted when AIC = chi2 + 2(K+3) '
             '&le; %.1f (best + T).' % (s['chi2n_spread'][0], s['chi2n_spread'][1], s['dchi2_spread'],
                                       s['window_aic'])]
        a = res.audit.get('summary') or {}
        if a:
            L.append('Distinct count vs identity tolerance: %s -- a count is only meaningful with its '
                     'tolerance.' % ', '.join('%s: %d' % kv for kv in a.get('dedup_sweep', {}).items()))
            if a.get('distinct_per_K'):
                L.append('Distinct EDPs per grid size: %s -- larger grids carry more freedom, so the count '
                         'grows with K.' % ', '.join('K %s: %d' % kv for kv in a['distinct_per_K'].items()))
        L.append('Audit: %d Sobol starts%s; accepted minima found ONLY by the audit: %d.'
                 % (res.audit.get('n', 0), ' (on every K tried: nothing certified)' if res.audit.get('uncertified_run')
                    else '', a.get('audit_only_accepted', 0)))
        mo = res.audit.get('model_order')
        if mo:
            aic = mo.get('aic', {})
            L.append('Model order (Parratt AIC, scale in [%s, %s]): %s. K* = %s, kept K = %s; floor %s (Patterson), '
                     'hard cap %s%s.'
                     % (mo.get('ys_bounds', [None, None])[0], mo.get('ys_bounds', [None, None])[1],
                        ', '.join('K %s: %.1f' % (k, v) for k, v in sorted(aic.items(), key=lambda kv: int(kv[0]))),
                        mo.get('K_star'), mo.get('kept'), mo.get('K_floor'), mo.get('K_hard'),
                        ' -- REACHED (raise K max)' if mo.get('reached_cap') else ''))
        fp = res.audit.get('family_parents')
        if fp:
            sk = fp.get('skipped') or []
            L.append('Exact-family parents (%s%s): %d candidates in the preferred order, %d enumerated, %d skipped as '
                     'already in a family (partners of an earlier parent: zero-flip families are closed)%s.'
                     % (fp.get('mode'), ', on a saved result' if fp.get('on_saved_result') else '',
                        fp.get('candidates', 0), fp.get('parents', 0), len(sk),
                        (': #' + ', #'.join(str(i) for i in sk[:20]) + (' ...' if len(sk) > 20 else '')) if sk else ''))
        for fs in res.audit.get('families') or []:
            L.append('Exact family of #%d (K=%d): %d flip units (%d not tracked), %d patterns; %d exact and %d near '
                     'inversions (residual max %.3g/pt); %d physical partners, %d new, %d already found by the '
                     'enumeration. Largest dynamical zero shift %.4f 1/A.'
                     % (fs['parent'], fs['K'], fs['units'], fs['lost'], fs['patterns'], fs['inverted'],
                        fs.get('near', fs['inverted']) - fs['inverted'], fs['max_resid'], fs['physical'],
                        fs['added'], fs['matched'], fs['zero_shift']))
        pn = res.audit.get('penalties') or {}
        if pn.get('curvature') or pn.get('bandlimit'):
            ci = res.audit.get('curvature') or {}
            cm = pn.get('curvature_mode', 'fit')
            L.append('Penalties: band-limit %s, curvature %s%s. They order the table (preferred first) and set the '
                     '"prior wt" column, exp(-(penalty - smallest)/2); they never decide acceptance, which uses '
                     'the data chi2 alone. Both depend on the profile only through |F(k)|^2, so exact homometric '
                     'partners score the same: they separate families with more or fewer wiggles, not phase partners.'
                     % (('lambda %g' % pn['bandlimit']) if pn.get('bandlimit') else 'off',
                        (('lambda %g, ' % pn['curvature']) + ('in the fit (minima of data + curvature)' if cm == 'fit'
                                                              else 'rank only (minima of the data alone)'))
                        if pn.get('curvature') else 'off',
                        (' (chosen from the data: largest lambda with dchi2 &le; %.1f at K=%d; %s)'
                         % (ci['tol'], ci['K'], ', '.join('%g: %+.1f' % (d_['lam'], d_['dchi2']) for d_ in ci['scan'])))
                        if ci.get('auto') else ''))
        kp = res.audit.get('k_probe')
        if kp:                                     # files written by v1
            L.append('(v1 file) K cap %d; probed K = %s beyond it: best kinematic AIC change %+.1f.'
                     % (kp['cap'], kp['probed'], -kp['gain_aic']))
        if res.settings.seams:
            si = res.audit.get('seam_step')
            L.append('Scan seams modelled at q = %s, step %.2f %% per seam (%s).'
                     % (', '.join('%.4f' % x for x in res.settings.seams), 100 * res.settings.seam_step,
                        ('estimated from the data; starting value %.2f %%' % (100 * si['prior'])) if si else 'fixed'))
        labs = [m.label for m in res.minima]
        L.append('All endpoints: %s.' % ', '.join('%s %d' % (l, labs.count(l)) for l in sorted(set(labs))))
        L.append('Timings: %s.' % ', '.join('%s %.0f s' % kv for kv in res.timings.items()))
        if res.settings.lateral != 'coherent':
            L.append('<b style="color:#b00000">Lateral regime "%s": these are EFFECTIVE profiles. An incoherent '
                     'mixture always has single-profile solutions with the same kinematic |F|^2; they are '
                     'neither the area average nor any phase. Fitting a model to them is disabled.</b>'
                     % res.settings.lateral)
        for w in res.warnings:
            L.append('<span style="color:#a05000">warning: %s</span>' % w)
        L.append('<i>Every listed EDP is a curvature-certified local minimum (full finite-difference '
                 'Hessian, Newton decrement &le; %.0e) of a smooth Parratt objective on a fixed grid. Exact '
                 'partners (family column: parent and flip pattern) have the same |r(q)| at every q as their parent '
                 '-- the data cannot tell them apart; "~" marks a partner only nearly representable on this grid.</i>'
                 % 1e-3)
        self.report.setHtml('<br>'.join(L))

    # ================================================================ EDP fit ======
    def _func(self):
        fit = getattr(self.host, 'fit', None)
        return getattr(fit, 'func', None) if fit is not None else None

    def _model_kind(self):
        return self.funcCombo.currentData() or 'XLayers'

    def _refresh_fit_tab(self):
        if ES_AD is None:
            self.fitInfo.setText('The edpscan engine is not available.')
            self.fitBtn.setEnabled(False)
            return
        f = self._func()
        host_kind = type(f).__name__ if f is not None else None
        want = [('XLayers', 'XLayers')]
        if host_kind is not None and host_kind != 'XLayers':
            # the main window's own model, whatever it is (mixtures, and any other through the
            # generic adapter -- as before 2026-12-21, when only the main window's model was used)
            want.append(('%s (main window)' % host_kind, host_kind))
        cur = self.funcCombo.currentData()
        if [self.funcCombo.itemData(k) for k in range(self.funcCombo.count())] != [k for _, k in want]:
            self.funcCombo.blockSignals(True)
            self.funcCombo.clear()
            for txt, k in want:
                self.funcCombo.addItem(txt, k)
            pick = cur if cur in [k for _, k in want] else (host_kind if host_kind in [k for _, k in want] else 'XLayers')
            self.funcCombo.setCurrentIndex([k for _, k in want].index(pick))
            self.funcCombo.blockSignals(False)
        kind = self._model_kind()
        lateral = self.res.settings.lateral if self.res is not None else LATERAL[self.lateralCombo.currentIndex()][0]
        can_resize = kind in ES_AD.LAYER_MODELS
        self.resizeChk.setEnabled(can_resize)
        self.perSigChk.setEnabled(can_resize)
        if not can_resize:
            self.resizeChk.setChecked(False)
        if host_kind == kind:
            src = 'the main window\'s %s (its table and bounds are the starting point)' % kind
        else:
            src = 'a new %s (pushing selects it in the main window%s)' % (
                kind, '' if host_kind is None else ', replacing %s' % host_kind)
        msg = 'Model <b>%s</b>: %s.' % (kind, src)
        if kind in ES_AD.MIXTURE_MODELS:
            msg += (' The fit compares the model\'s AREA-AVERAGED EDP; the split into phases is not '
                    'determined by one curve -- read the per-phase parameters as unidentified.')
        ok = self.res is not None and lateral == 'coherent'
        if lateral != 'coherent':
            msg += ' <b>Disabled: the lateral regime is "%s", so the enumerated profiles are effective ' \
                   'profiles, not structures.</b>' % lateral
        if not can_resize:
            msg += ' The layer table is used as is (no resizing for this model).'
        self.fitInfo.setText(msg)
        self.fitBtn.setEnabled(ok and not self.cancelBtn.isEnabled())
        self.screenBtn.setEnabled(self.res is not None and can_resize and not self.cancelBtn.isEnabled())

    def _fit_function(self):
        """(func, params, native) for the box fits: a copy of the main window's function when it is
        the model chosen, else a new XLayers in R/R_F with the result's bulks and energy (the
        tool's own data, and its covariance if it used one, then serve as ``native``)."""
        kind = self._model_kind()
        hf = self._func()
        per = self.perSigChk.isChecked()
        if hf is not None and type(hf).__name__ == kind:
            func = copy.deepcopy(hf)
            params = copy.deepcopy(self.host.fit.fit_params)
            func.params = params
            return func, params, self._native()
        if kind != 'XLayers':
            raise RuntimeError('%s is only available as the main window\'s own function' % kind)
        from Functions.XRR.XLayers import XLayers
        st = self.res.settings
        mp = {'Model': {'Layers': ['top', 'bottom'], 'd': [0.0, 1.0], 'rho': [float(st.rho_top), float(st.rho_bottom)],
                        'mu': [0.0, 0.0], 'sig': [0.0, 3.0]}}
        func = XLayers(x=np.asarray(self.res.q, float), E=float(st.E), mpar=mp, rrf=True, fix_sig=not per)
        q = np.asarray(self.res.q, float)
        if getattr(self.res, 'C', None) is not None:
            from edpscan.grid import Noise
            err = Noise(C=np.asarray(self.res.C, float))
        else:
            err = np.maximum(np.asarray(self.res.e, float), 1e-12)
        return func, func.params, (q, np.asarray(self.res.r, float), err)

    def _native(self):
        """(q, y, err) in the MODEL's own convention, for the reflectivity check."""
        from fastscan.core import active_arrays
        fname = self.host.sfnames[-1]
        q, y, e = active_arrays(self.host.fit, self.host.xmin[fname], self.host.xmax[fname])
        st = self.res.settings
        qmin = st.qmin if st.qmin is not None else self.res.q.min()
        k = (q >= qmin - 1e-12) & (q <= self.res.q.max() + 1e-12)
        Cn = self._native_cov(q)
        if Cn is not None:
            from edpscan.grid import Noise
            return q[k], y[k], Noise(C=Cn[np.ix_(k, k)])
        return q[k], y[k], np.maximum(e[k], 1e-12)

    def _native_cov(self, q):
        """The covariance of the active points ``q`` in the model's own units for the reflectivity
        check and refine: with a model-mode result the sidecar loaded by the scan's best fit (the
        scan's own frozen C, so the refine is ranked the way the scan was), else the data-loaded
        C_native; None without a covariance."""
        p, res = self.prep, self.res
        if getattr(res, 'C', None) is None or p is None or p.C_native is None or len(p.C_native) != len(q):
            return None
        if (getattr(res, 'cov_info', None) or {}).get('mode') == 'model' and getattr(p, 'cov_native', None) is not None:
            m = res.best_fit or res.best_minimum
            if m is not None:
                st = res.settings
                f = ES_SCAN.model_of(res, m, q=np.asarray(q, float))
                if p.normalised_here:
                    from edpscan import parratt as PP
                    f = f * PP.fresnel(np.asarray(q, float), st.rho_top, st.rho_bottom, PP.lam_from_E(st.E))
                return p.cov_native(f)
        return p.C_native

    def _fit_all(self):
        if self.res is None:
            return
        idx = self._selected_indices()
        if not idx:
            QMessageBox.information(self, 'Nothing selected', 'Select one or more EDPs in the table first.',
                                    QMessageBox.Ok)
            return
        try:
            func, params, native = self._fit_function()
        except Exception as ex:                  # noqa: BLE001
            QMessageBox.warning(self, 'No model', str(ex), QMessageBox.Ok)
            return
        z = self._zgrid()
        resize = self.resizeChk.isChecked() and self.resizeChk.isEnabled()
        weighting = 'uniform' if self.weightCombo.currentIndex() == 0 else 'band'
        blur = self.blurSpin.value()
        refine = self.refineChk.isChecked()
        per = self.perSigChk.isChecked()
        nmx = self.maxBoxSpin.value() or None
        workers = self.workersSpin.value()
        res = self.res
        screens = dict(self._screens)
        boxN = dict(self._boxN)
        screen_job = self._screen_job

        def job(prog, canc, snap=None):
            new = {}
            if resize:
                todo = [i for i in idx if not screens.get(i) or bool(screens[i].get('per_sigma')) != per]
                if todo:
                    new = screen_job(res, todo, nmx, per, workers,
                                     None if prog is None else (lambda f, m: prog(0.5 * f, m)), canc)
                    screens.update(new)
            boxes = {i: ES_FIT.propose_boxes(res, i, N=boxN.get(i), screen=screens[i], per_sigma=per)
                     for i in idx if screens.get(i)} if resize else 'aic'
            fits = ES_FIT.fit_family(func, params, res, z, native=native, weighting=weighting, resize=resize,
                                     blur_sigma=blur, refine=refine, which=idx, boxes=boxes,
                                     per_sigma=per if resize else None, cancel=canc,
                                     progress=None if prog is None else (lambda f, m: prog(0.5 + 0.5 * f, m)))
            return dict(fits=fits, screens=new)
        if ES_AD.adapter_for(func).thread_safe:
            self._start_thread(job, self._fits_done, 'EDP fit')
        else:
            # XPR: one process-wide Julia slot. Run on the GUI thread WITHOUT processEvents,
            # so no plot refresh can reload the backend mid-fit.
            QApplication.setOverrideCursor(QCursor(Qt.WaitCursor))
            try:
                self._fits_done(job(None, None))
            except Exception:                    # noqa: BLE001
                QMessageBox.warning(self, 'EDP fit failed', traceback.format_exc()[-3000:], QMessageBox.Ok)
            finally:
                QApplication.restoreOverrideCursor()

    def _fits_done(self, fits):
        self._set_busy(False)
        if isinstance(fits, dict):               # from _fit_all: the fits and any screens run first
            self._screens.update(fits.get('screens') or {})
            fits = fits.get('fits')
            self._fill_table()
            self._update_box_panel()
        self.fits = fits or []
        nR = len(self.res.q)
        cols = ['target chi2/N', 'N layers', 'EDP rms', 'EDP-fit label', 'R chi2/N (EDP params)',
                'R chi2/N refined', 'railed', 'notes']
        self.fitTable.blockSignals(True)
        self.fitTable.clear()
        self.fitTable.setColumnCount(len(cols))
        self.fitTable.setHorizontalHeaderLabels(cols)
        self.fitTable.setRowCount(len(self.fits))
        order = sorted(range(len(self.fits)),
                       key=lambda k: (self.fits[k].chi2_R_refined if self.fits[k].chi2_R_refined is not None
                                      else (self.fits[k].chi2_R or np.inf)))
        self._fit_order = order
        for r_, k in enumerate(order):
            ft = self.fits[k]
            m = self.res.minima[ft.target_index]
            vals = ['%.4f' % (m.chi2 / nR), str(ft.n_layers), '%.4f' % ft.rms, ft.label,
                    '' if ft.chi2_R is None else '%.3f' % (ft.chi2_R / nR),
                    '' if ft.chi2_R_refined is None else '%.3f' % (ft.chi2_R_refined / nR),
                    ', '.join(ft.railed), '; '.join(ft.notes)]
            for c, t in enumerate(vals):
                it = QTableWidgetItem(t)
                it.setData(Qt.UserRole, k)
                self.fitTable.setItem(r_, c, it)
        self.fitTable.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.fitTable.blockSignals(False)
        if self.fits:
            self.fitTable.selectRow(0)
        sp = ES_FIT.spread(self.fits)
        self.status.setText('%d EDP fits; parameters pinned across the family (std): %s' % (
            len(self.fits), ', '.join('%s %.3g' % (k.replace('__', ''), v['std']) for k, v in list(sp.items())[:8])))

    def _fit_selected(self):
        it = self.fitTable.selectedItems()
        if not it or self.res is None:
            return
        ft = self.fits[it[0].data(Qt.UserRole)]
        # select the target EDP in the solution table and overlay the model's EDP
        for r_ in range(self.table.rowCount()):
            if self.table.item(r_, 0).data(Qt.UserRole) == ft.target_index:
                self.table.selectRow(r_)
                break
        try:
            ad = ES_AD.adapter_for(ft.func)
            pr = copy.deepcopy(ft.func.params)
            vals = ft.refined if (self.useRefined.isChecked() and ft.refined) else ft.values
            for k, v in vals.items():
                if k in pr:
                    pr[k].value = v
            z = self._zgrid()
            al = self._aligned_profiles([self.res.reps[0], ft.target_index], z)
            sh = al[ft.target_index][1]
            self.edpPlot.plot(z, self._shifted(ad.edp(pr, z - ft.z0), sh),
                              pen=pg.mkPen(20, 120, 20, width=2, style=Qt.DashLine))
        except Exception:                        # noqa: BLE001
            pass

    # ------------------------------------------------------------------ push -------
    def _selected_fit(self):
        it = self.fitTable.selectedItems()
        return self.fits[it[0].data(Qt.UserRole)] if it else None

    def _tables(self):
        h = self.host
        t = [h.sfitParamTableWidget]
        for k in range(h.mfitParamTabWidget.count()):
            t.append(h.mfitParamTableWidget[h.mfitParamTabWidget.tabText(k)])
        return t

    def _resize_layers(self, n_rows):
        """Drive the host's own add/remove machinery on the first layer tab."""
        h = self.host
        h.mfitParamTabWidget.setCurrentIndex(0)
        mkey = h.mfitParamTabWidget.tabText(0)
        # The host REBUILDS the table widget on every add/remove (update_plot ->
        # update_mfit_parameters_new), so the widget must be re-fetched each time:
        # selecting rows on a stale reference touches a deleted C++ object.
        tab = lambda: h.mfitParamTableWidget[mkey]
        guard = 0
        while tab().rowCount() < n_rows and guard < 200:
            guard += 1
            n0 = tab().rowCount()
            tab().clearSelection()
            tab().setCurrentCell(1, 0)
            h.add_mpar()
            if tab().rowCount() == n0:
                return False
        while tab().rowCount() > n_rows and guard < 400:
            guard += 1
            n0 = tab().rowCount()
            tab().clearSelection()
            tab().setCurrentCell(1, 0)
            h.remove_mpar()
            if tab().rowCount() == n0:
                return False
        self._normalise_ties(mkey)
        return tab().rowCount() == n_rows

    def _normalise_ties(self, mkey):
        """Re-impose the roughness ties after a resize. The host's row removal copies the
        Parameter of the row below INCLUDING its expr, so with fix_sig the surviving
        __<mkey>_sig_001 can end up tied to itself."""
        fp = self.host.fit.fit_params
        f = self._func()
        n = self.host.mfitParamTableWidget[mkey].rowCount()
        fix = bool(getattr(f, 'fix_sig', False))
        for i in range(n):
            name = '__%s_sig_%03d' % (mkey, i)
            if name not in fp:
                continue
            want = ('__%s_sig_%03d' % (mkey, 1)) if (fix and i >= 2) else None
            if fp[name].expr != want:
                fp[name].set(expr=want)

    def _snapshot(self):
        h = self.host
        fit = h.fit
        mkey = h.mfitParamTabWidget.tabText(0) if h.mfitParamTabWidget.count() else None
        rows = h.mfitParamTableWidget[mkey].rowCount() if mkey else None
        full = {k: (p.value, p.vary, p.min, p.max, p.expr) for k, p in fit.fit_params.items()}
        mN = dict(getattr(h, 'mpar_N', {}) or {})
        return dict(values={k: v[0] for k, v in full.items()}, full=full, rows=rows, mpar_N=mN)

    def _write_values(self, values):
        h = self.host
        fit = h.fit
        tables = self._tables()
        for t in tables:
            try:
                t.cellChanged.disconnect()
            except Exception:                    # noqa: BLE001
                pass
        try:
            for name, val in values.items():
                if name in fit.fit_params and not fit.fit_params[name].expr:
                    fit.fit_params[name].set(value=float(val))
                if not name.startswith('__') and name in fit.params:
                    fit.params[name] = float(val)
            t = h.sfitParamTableWidget
            for row in range(t.rowCount()):
                key = t.item(row, 0).text()
                if key in values and t.item(row, 1) is not None:
                    t.item(row, 1).setText(h.format % fit.fit_params[key].value)
            for k in range(h.mfitParamTabWidget.count()):
                mkey = h.mfitParamTabWidget.tabText(k)
                tab = h.mfitParamTableWidget[mkey]
                for row in range(tab.rowCount()):
                    for col in range(1, tab.columnCount()):
                        pkey = tab.horizontalHeaderItem(col).text()
                        name = '__%s_%s_%03d' % (mkey, pkey, row)
                        if name in values and name in fit.fit_params and tab.item(row, col) is not None:
                            v = fit.fit_params[name].value
                            tab.item(row, col).setText(h.format % v)
                            try:
                                fit.params['__mpar__'][mkey][pkey][row] = v
                            except Exception:    # noqa: BLE001
                                pass
                            try:
                                h.mfitParamData[mkey][row][col] = v
                            except Exception:    # noqa: BLE001
                                pass
        finally:
            h.sfitParamTableWidget.cellChanged.connect(h.sfitParamChanged)
            for k in range(h.mfitParamTabWidget.count()):
                h.mfitParamTableWidget[h.mfitParamTabWidget.tabText(k)].cellChanged.connect(h.mfitParamChanged_new)
        h.update_plot()

    def _write_vary(self, src, bounds=None):
        """Make the host's free set the one the EDP fit used (``src``: its Parameters), so
        "Push + fit" refines what was fitted. Parameters tied by an expression on the host
        keep their tie. A parameter this push FREES (it was fixed on the host, so the user
        never set it up) also gets the bounds the EDP fit used (``bounds``): left at the
        table's [0, inf), the main fit's leastsq drove a roughness to 0 and XLayers' erf
        returned NaN (measured, NX DPPC). Parameters the user had freed keep their bounds.
        Returns the names whose flag changed."""
        fp = self.host.fit.fit_params
        bounds = bounds or {}
        changed = []
        for k in src:
            if k in fp and not fp[k].expr and not src[k].expr and bool(fp[k].vary) != bool(src[k].vary):
                if src[k].vary and k in bounds:
                    lo, hi = bounds[k]
                    fp[k].set(vary=True, min=lo, max=hi, value=float(np.clip(fp[k].value, lo, hi)))
                else:
                    fp[k].set(vary=bool(src[k].vary))
                changed.append(k)
        self._sync_checkstates()
        return changed

    def _sync_checkstates(self):
        """Make the vary checkboxes of the parameter tables match fit_params (with the
        tables' cellChanged disconnected: a check-state change is a cell change)."""
        h = self.host
        tables = self._tables()
        for t in tables:
            try:
                t.cellChanged.disconnect()
            except Exception:                    # noqa: BLE001
                pass
        try:
            self._sync_checkstates_body()
        finally:
            h.sfitParamTableWidget.cellChanged.connect(h.sfitParamChanged)
            for k in range(h.mfitParamTabWidget.count()):
                h.mfitParamTableWidget[h.mfitParamTabWidget.tabText(k)].cellChanged.connect(h.mfitParamChanged_new)

    def _sync_checkstates_body(self):
        h = self.host
        fp = h.fit.fit_params
        t = h.sfitParamTableWidget
        for row in range(t.rowCount()):
            key = t.item(row, 0).text()
            if key in fp and t.item(row, 1) is not None:
                t.item(row, 1).setCheckState(Qt.Checked if fp[key].vary else Qt.Unchecked)
        for k in range(h.mfitParamTabWidget.count()):
            mkey = h.mfitParamTabWidget.tabText(k)
            tab = h.mfitParamTableWidget[mkey]
            for row in range(tab.rowCount()):
                for col in range(1, tab.columnCount()):
                    name = '__%s_%s_%03d' % (mkey, tab.horizontalHeaderItem(col).text(), row)
                    if name in fp and tab.item(row, col) is not None:
                        tab.item(row, col).setCheckState(Qt.Checked if fp[name].vary else Qt.Unchecked)

    def _host_yscale(self, ft, vals):
        """Re-profile the pushed yscale over the MAIN WINDOW's own points. The tool fits
        from 1.15 q_c up, but the main window usually also fits the critical-edge points
        below that; a yscale profiled above the edge left those ~16 % off and the main fit
        barely moved (NX DPPC, found by the stock-export session). Same error model as the
        main fit's data: the attached covariance when the tool used it, else the error
        column. Writes ``vals['yscale']``; returns a note (or '')."""
        if 'yscale' not in vals:
            return ''
        try:
            from fastscan.core import active_arrays
            fname = self.host.sfnames[-1]
            q, y, e = active_arrays(self.host.fit, self.host.xmin[fname], self.host.xmax[fname])
            noise = np.maximum(e, 1e-12)
            Cn = self._native_cov(q)
            if Cn is not None:
                from edpscan.grid import Noise
                noise = Noise(C=Cn)
            f = copy.deepcopy(ft.func)
            hf = self._func()
            if hf is not None and hasattr(hf, 'rrf') and hasattr(f, 'rrf'):
                f.rrf = hf.rrf                       # the main window's data convention (raw R or R/R_F)
            chi2, ys = ES_FIT.reflectivity_check(f, vals, q, y, noise)
            old = vals['yscale']
            vals['yscale'] = float(old) * float(ys)
            return 'yscale re-profiled over the main window (%d points): %.4f -> %.4f' % (len(q), old, vals['yscale'])
        except Exception as exc:                 # degrade and report
            return 'yscale not re-profiled over the main window (%s)' % exc

    def _off_bounds(self, vals, ft, frac=1e-4):
        """Move each value the push leaves FREE that sits exactly on a bound ``frac`` of its
        range inside. lmfit's bound transform has zero slope on the bound, so the main
        window's leastsq stalled at the pushed point (NX DPPC, 2026-12-14: sigma on 1 and a
        density on 0.62, 22 evaluations, nothing moved; nudged, chi2 32208 -> 6882).
        Returns the names moved."""
        fp = self.host.fit.fit_params
        src = ft.func.params
        bounds = ft.bounds or {}
        out = []
        for k in list(vals):
            if k not in src or not src[k].vary or src[k].expr:
                continue
            if k in bounds:
                lo, hi = bounds[k]
            elif k in fp:
                lo, hi = fp[k].min, fp[k].max
            else:
                lo, hi = src[k].min, src[k].max
            v = float(vals[k])
            if np.isfinite(lo) and np.isfinite(hi) and hi > lo:
                eps = frac * (hi - lo)
            else:
                eps = frac * max(1.0, abs(v))
            if np.isfinite(lo) and v < lo + eps:
                vals[k] = lo + eps
                out.append(k)
            elif np.isfinite(hi) and v > hi - eps:
                vals[k] = hi - eps
                out.append(k)
        return out

    def _push(self, and_fit):
        ft = self._selected_fit()
        if ft is None:
            QMessageBox.information(self, 'Nothing selected', 'Select an EDP fit first.', QMessageBox.Ok)
            return
        why = self._not_ready()
        if why:
            QMessageBox.information(self, 'Not available', why, QMessageBox.Ok)
            return
        h = self.host
        switched = None
        hf = self._func()
        if hf is None or type(ft.func).__name__ != type(hf).__name__:
            old = type(hf).__name__ if hf is not None else None
            if not self._switch_host_function(ft.func):
                QMessageBox.warning(self, 'Model not selected', 'Could not select %s in the main window.'
                                    % type(ft.func).__name__, QMessageBox.Ok)
                return
            switched = old or '(none)'
        fixed_note = self._set_host_fixed(ft.func, new_function=switched is not None)
        vals = dict(ft.refined if (self.useRefined.isChecked() and ft.refined) else ft.values)
        nudged = self._off_bounds(vals, ft)      # first: yscale is profiled for the values pushed
        ys_note = self._host_yscale(ft, vals)
        if nudged:
            ys_note = (ys_note + '; ' if ys_note else '') + '%d value(s) moved 1e-4 of their range off a bound (%s)' % (
                len(nudged), ', '.join(nudged))
        snap = self._snapshot()
        need_rows = None
        if ft.n_layers is not None and type(ft.func).__name__ in ES_AD.LAYER_MODELS:
            need_rows = ft.n_layers + 2
        try:
            resized = need_rows is not None and snap['rows'] != need_rows
            if resized:
                if not self._resize_layers(need_rows):
                    raise RuntimeError('the layer table could not be resized to %d rows' % need_rows)
            else:
                # same shape: XModFit's own Undo Fit can restore it
                h.oldParams = copy.copy(h.fit.params)
                if h.fit.params.get('__mpar__'):
                    h.oldmpar = copy.deepcopy(h.mfitParamData)
            self._write_values(vals)
            freed = self._write_vary(ft.func.params, ft.bounds)
        except Exception:                        # noqa: BLE001
            QMessageBox.warning(self, 'Push failed', traceback.format_exc()[-3000:], QMessageBox.Ok)
            return
        self._revert = snap
        self.revertBtn.setEnabled(True)
        self.status.setText('%spushed (%s values, %s layers, %d free-flag change(s); %s%s)%s' % (
            '' if switched is None else 'main window switched from %s to %s; ' % (switched, type(ft.func).__name__),
            'R-refined' if (self.useRefined.isChecked() and ft.refined) else 'EDP-fit', ft.n_layers, len(freed),
            ys_note or 'yscale as fitted', ('; ' + fixed_note) if fixed_note else '',
            '; the layer table was resized -- use "Revert push" (Undo Fit cannot undo a resize)'
            if need_rows is not None and snap['rows'] != need_rows else
            '; Undo Fit restores the values, "Revert push" also the free flags'))
        if and_fit:
            try:
                h.doFit()
            except Exception:                    # noqa: BLE001
                QMessageBox.warning(self, 'The fit failed', traceback.format_exc()[-1500:], QMessageBox.Ok)

    def _switch_host_function(self, func):
        """Select ``func``'s class in the main window (its category, then the function), as a user
        would. Returns True when the main window's function is now of that class."""
        h = self.host
        mod = type(func).__module__.split('.')
        name = type(func).__name__
        cat = mod[1] if len(mod) >= 3 and mod[0] == 'Functions' else 'XRR'
        items = h.categoryListWidget.findItems(cat, Qt.MatchExactly)
        if not items:
            return False
        h.categoryListWidget.setCurrentItem(items[0])
        QApplication.processEvents()
        it = h.funcListWidget.findItems(name, Qt.MatchExactly)
        if not it:
            return False
        h.funcListWidget.clearSelection()
        h.funcListWidget.setCurrentItem(it[0])
        it[0].setSelected(True)
        QApplication.processEvents()
        f = self._func()
        return f is not None and type(f).__name__ == name

    def _set_host_fixed(self, func, new_function=False):
        """Set the main window's fixed parameters the push depends on, through its own table:
        fix_sig as the fitted model (one roughness or one per interface), and -- for a function the
        push just selected -- rrf for the main window's data (raw R or R/R_F) and the energy.
        Returns a note (or '')."""
        h = self.host
        want = {}
        if hasattr(func, 'fix_sig'):
            want['fix_sig'] = bool(func.fix_sig)
        if new_function:
            if self.prep is not None:
                want['rrf'] = not bool(self.prep.normalised_here)
            if self.res is not None:
                want['E'] = float(self.res.settings.E)
        t = getattr(h, 'fixedParamTableWidget', None)
        done = []
        if t is None:
            return ''
        for row in range(t.rowCount()):
            key = t.item(row, 0).text() if t.item(row, 0) is not None else None
            if key not in want:
                continue
            wdg = t.cellWidget(row, 1)
            if isinstance(wdg, QComboBox):
                k = wdg.findText(str(want[key]))
                if k >= 0 and k != wdg.currentIndex():
                    wdg.setCurrentIndex(k)
                    done.append('%s=%s' % (key, want[key]))
            elif t.item(row, 1) is not None:
                cur = t.item(row, 1).text()
                try:
                    same = abs(float(cur) - float(want[key])) < 1e-12
                except Exception:                # noqa: BLE001
                    same = cur == str(want[key])
                if not same:
                    t.item(row, 1).setText(str(want[key]))
                    done.append('%s=%s' % (key, want[key]))
        QApplication.processEvents()
        return ('main window set: ' + ', '.join(done)) if done else ''

    def _do_revert(self):
        snap = self._revert
        if snap is None:
            return
        try:
            if snap['rows'] is not None:
                # a main-window fit after the push resets the host's minimum row count to the
                # current table (mpar_N), which would refuse the removal: restore it first
                h = self.host
                mkey = h.mfitParamTabWidget.tabText(0)
                if getattr(h, 'mpar_N', None) is not None and mkey in snap.get('mpar_N', {}):
                    h.mpar_N[mkey] = min(int(h.mpar_N.get(mkey, snap['rows'])), int(snap['mpar_N'][mkey]))
                if not self._resize_layers(snap['rows']):
                    raise RuntimeError('the layer table could not be restored to %d rows' % snap['rows'])
            fp = self.host.fit.fit_params
            for k, (v, vary, lo, hi, expr) in snap.get('full', {}).items():
                if k in fp:
                    fp[k].set(expr=None)
                    fp[k].set(value=v, vary=vary, min=lo, max=hi)
            for k, (v, vary, lo, hi, expr) in snap.get('full', {}).items():
                if k in fp and expr:
                    fp[k].set(expr=expr)
            self._sync_checkstates()
            self._write_values(snap['values'])
        except Exception:                        # noqa: BLE001
            QMessageBox.warning(self, 'Revert failed', traceback.format_exc()[-3000:], QMessageBox.Ok)
            return
        self._revert = None
        self.revertBtn.setEnabled(False)
        self.status.setText('reverted to the state before the push')

    # ================================================================ files ========
    def _load(self):
        d = getattr(self.host, 'curDir', '') or ''
        fn, _ = QFileDialog.getOpenFileName(self, 'Open an .edpscan result', d, 'EDP scan (*.edpscan)')
        if not fn:
            return
        try:
            self.res = ES_SCAN.reapply(ES_RES.load(fn))      # fills the dips of results saved before 2026-12-21
        except Exception:                        # noqa: BLE001
            QMessageBox.warning(self, 'Could not load', traceback.format_exc()[-1500:], QMessageBox.Ok)
            return
        self._screens, self._boxN = {}, {}
        self._res_path = self.prep.path if self.prep is not None else None
        self.fits = []
        self._show_result()

    def _save(self):
        if self.res is None:
            return
        d = ES_RES.default_path(self.prep.path) if self.prep else ''
        fn, _ = QFileDialog.getSaveFileName(self, 'Save the result', d, 'EDP scan (*.edpscan)')
        if fn:
            ES_RES.save(self.res, fn)
            self.status.setText('saved %s' % fn)

    def _export(self):
        if self.res is None:
            return
        d = os.path.splitext(ES_RES.default_path(self.prep.path))[0] + '_edps.txt' if self.prep else ''
        fn, _ = QFileDialog.getSaveFileName(self, 'Export the distinct EDPs', d, 'Text (*.txt)')
        if fn:
            ES_RES.export_profiles(self.res, fn)
            self.status.setText('exported %s' % fn)

    def closeEvent(self, ev):
        if self._worker is not None:
            self._worker.cancelled = True
        if self._thread is not None and self._thread.isRunning():
            self._thread.quit()
            self._thread.wait(3000)
        QDialog.closeEvent(self, ev)
