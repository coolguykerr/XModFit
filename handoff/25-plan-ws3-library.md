# WS3 Joint-Fit Library Implementation Plan

**Status: executed 2026-12-03, all 14 tasks** (the checkboxes below were not ticked as the
work went; the per-task commits, rulings and deviations are in spec 24 §13).

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Joint fits become durable objects. They can be stored in a project library folder, listed, compared without a refit (whole fit against whole fit, or one dataset across many fits), and reopened as live fits ready to refit or to go straight into MCMC, and used as a source of starting values for other fits. All of it works from scripts and from the GUI.

**Architecture:** `.jpar` writing and reading move out of `xmodfit.py` into Qt-free functions in `joint_fit_io.py`, backed by a Qt-free data-file reader (`joint_data_io.py`). A new Qt-free `joint_fit_library.py` stores each fit as `<id>.jpar` + `<id>.result.json` + `<id>.snapshot.npz`, with the full WS2 `JointSnapshot` rebuilt exactly on load, so every `joint_fit_stats` function runs on stored entries. `JointFit` gains an autosave hook and a restore-from-record method; the GUI gets thin wrappers and a "Fit library" submenu of plain dialogs.

**Tech Stack:** Python 3.9 (`C:/Users/kerr/.conda/envs/cmc-py39/python.exe`), numpy, pandas, lmfit, PyQt5 (offscreen for tests), the existing `covariance_core`, `joint_fit_stats`, `joint_fit_spec`.

**Spec:** `handoff/24-spec-ws3-library.md` (approved 2026-12-02). Section numbers (§3.2 etc.) refer to it. Background: `handoff/14-roadmap.md` §WS3, `handoff/20-spec-ws2-reporting.md`.

## Global Constraints

- Interpreter: `C:/Users/kerr/.conda/envs/cmc-py39/python.exe`. Headless: `QT_QPA_PLATFORM=offscreen`; GUI harnesses stub `sys.modules['xraydb']` as `validate_jointfit_gui.py` does.
- New modules live in the repo root, never in `Functions/<category>/` (CLAUDE.md rule 1). "Qt-free" = no widgets and no dialogs; an offscreen `QApplication` is still needed for models and `JointFit` (spec §9).
- Not touched: `Data_Dialog.py`, `Fit_Routines.py` (upstream-owned), `Functions/<category>/*`, `julia/bakeoff/*`, any path in `.githooks/pre-push`.
- `nan_policy='raise'` stays; masks are frozen once per `perform_fit` (rules 3, 4). Angles stay unbounded (rule 5). Never use a builtin, keyword or literal as a `choices` value (rule 2).
- The §5a invariant: `JointFit.residual` branches only on "covariance attached?". Nothing in this plan touches `residual` or `_assemble_residual`.
- With no library attached, every fit is bit-identical to today: same `result.params`, `chisqr`, `nfev`, emitted signals.
- Error policy: degrade and report. Autosave, restore and staleness failures become warnings and never alter a fit. Tests stay strict.
- Report text is ASCII (WS2 R9).
- `.jpar` stays backward compatible both ways: old files load in new code; new lines are `#`-prefixed and skipped by the old parser.
- Relative paths in a `.jpar` resolve against the folder containing the `.jpar` (§3.2 item 4).
- Autosave cap default `50`; saved entries are never deleted automatically (§6.1).
- Reproduction tolerance for reopen: `1e-10` relative on `z_fit` (§6.4).
- Library file format: every JSON carries `"format": 1`; `.npz` is written with `np.savez_compressed` and read with `allow_pickle=False` (§5.4).
- Write order per entry: `.npz`, `.jpar`, `.result.json`, then `index.json`. Each write goes to `<file>.tmp` then `os.replace` (§5.1).
- Tests: harnesses use `tests.harness.check/finish`, live in the repo root as `validate_*.py`, and are auto-discovered by `tests/run_all.py`. Every test is shown to fail when its feature is reverted (state in the commit message how).
- Commits: `git add <paths>` only (never `Data/*`, `xmodfit_old.py`, `julia/bakeoff/*`); never push; message ends with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

### Forward compatibility (user, 2026-12-03)

XModFit will later move to current Python and packages. The environment today is Python 3.9.19, numpy 1.21.6, pandas 1.4.2, lmfit 1.0.3, scipy 1.7.3, PyQt5 5.15.10. All WS3 code must run unchanged on these **and** on current releases (Python 3.13, numpy 2.x, pandas 2.x, lmfit 1.3+, and PyQt6 in GUI code where noted):

- **Syntax:** Python 3.9 syntax only (no `match`, no parenthesised context managers). Every new module starts with `from __future__ import annotations`, so `X | None` hints are strings at runtime on 3.9.
- **JSON and numpy scalars:** every number goes into JSON through `float(v)` / `int(v)` / `bool(v)`, never a numpy scalar and never `repr(np.float64)` (numpy 2 prints `np.float64(1.0)`). Types come back from JSON only through explicit constructors.
- **numpy:** no APIs removed or deprecated in numpy 2: `np.float`/`np.int`/`np.bool`, `np.in1d` (use `np.isin`), `np.trapz`, `np.product`, `np.alltrue`, `np.row_stack`, `np.NaN`/`np.Inf`, `ndarray.tostring`. Arrays saved to `.npz` are explicit numeric or bool dtypes, never `object`, and are read with `allow_pickle=False`.
- **pandas:** no `delim_whitespace=`, no `DataFrame.append`, no `inplace` chains; use `sep=r'\s+'` where whitespace is meant. Index positions are read with `.iloc`/`.values`, never `df[int]`.
- **Standard library:** no `distutils`, `imp`, `pkg_resources`, `datetime.utcnow()` or `asyncio.get_event_loop()`. Use `datetime.now().astimezone().isoformat()` for `created`.
- **lmfit:** only public `Parameters`/`Parameter` API. For the one constructed `MinimizerResult` (Task 7), set attributes on `lmfit.minimizer.MinimizerResult()` and read nothing private; keep it in one function so a future lmfit change is one edit.
- **No pickling** anywhere in the library formats; the formats are plain JSON, `.npz` and `.jpar` text, so they survive the Python upgrade unchanged.
- **Qt in `xmodfit.py` (Tasks 12, 13):**
  - Fully scoped enums (`QMessageBox.StandardButton.Yes`, `Qt.MatchFlag.MatchExactly`), which PyQt5 5.15 accepts and PyQt6 requires.
  - `dialog.exec()`, not `exec_()`.
  - `QAction` imported the way the file already imports it (do not add new PyQt5-only paths).
  - New dialog code uses no `QtWidgets.QDesktopWidget` or other APIs removed in Qt6.
- **Test guard:** `validate_joint_library.py` installs, before importing the new modules, `warnings.filterwarnings('error', category=DeprecationWarning, module=r'(joint_data_io|joint_fit_io|joint_fit_spec|joint_fit_library|joint_fit_values)$')` and the same for `FutureWarning` and `PendingDeprecationWarning`. A deprecated call in WS3 code then fails the harness, while third-party import-time warnings do not. Task 5 also checks that no stored JSON text contains `np.` (`'np.' not in json.dumps(j)`).

## Review Focus

1. **A data file whose x column is not sorted, or has duplicate x:** `x[imin]`/`x[imax]` no longer reproduces the window indices. `spec_from_jointfit` must detect this (`_window_indices(x, x[imin], x[imax]) != (imin, imax)`), store the window by index override instead, and say so. Test IO4c (Task 3).
2. **A dataset path on another drive than the library** (`os.path.relpath` raises `ValueError` on Windows): stored absolute, entry marked "not portable", no crash. Test L2d (Task 6).
3. **Two loaded datasets with the same file name in different folders:** the GUI's unique-basename fallback in `_loaded_key_for_path` must not bind the wrong one. `spec_from_jpar` matches on the full resolved path first and falls back to basename only when unique, as today. Test IO1d (Task 2).
4. **A `.jpar` with Windows CRLF line endings or a trailing blank line** (any git checkout here has `core.autocrlf=true`): it parses identically. Test IO2c (Task 2).
5. **Reopening an entry whose model class no longer exists or fails to build** (a renamed `Functions/` module): `live` returns no fit, the reason names the class, and the library and the other entries are untouched. Test L1d (Task 7).

---

## File map

| file | responsibility | tasks |
|---|---|---|
| `joint_data_io.py` (new) | `read_data_file`, `column_mask`, `file_hash` | 1 |
| `joint_fit_io.py` | `JointSettings`, `build_model`, `jpar_text`, `spec_from_jpar`, grammar items | 2 |
| `joint_fit_spec.py` | `DatasetEntry.columns/embedded`, `JointFitSpec.priors/shared_exprs`, applied in `compile`; `spec_from_jointfit` | 2, 3 |
| `joint_fit_stats.py` | content-based dataset match in the key | 4 |
| `joint_fit_library.py` (new) | snapshot (de)serialisation, `FitRecord`, `DatasetRef`, `FitLibrary`, staleness, comparisons, renderers | 5–8, 10 |
| `Joint_Fit_Routines.py` | `library`, `library_parent`, autosave hook, `restore_from_record` | 7, 9 |
| `joint_fit_values.py` (new) | starting values from another fit: `values_from_*`, `apply_values`, `export_par` | 11 |
| `xmodfit.py` | Save/Load wrappers, Fit library submenu (incl. Load values from...), autosave attach | 12, 13 |
| `validate_joint_library.py` (new) | tests IO, K, S, L, St, A, C, D, E, V | 1–11 |
| `validate_jointfit_gui.py` | tests IO5, G1 | 12, 13 |
| `validate_joint_library_real.py` (new) | real bilayer/TIM3 files, `external` | 14 |
| `tests/run_all.py`, `handoff/*.md` | registry entry, status, records | 13 |

**Shared fixtures**, defined once at the top of `validate_joint_library.py`:

- Reuse `from validate_joint_stats import Line, X, A_TRUE, B_TRUE, E, make_jf, private_cov, shared_cov`.
- `CLASSES = {'Line': Line}`: the `classes=` argument every reopen in the harness passes, because `Line` is not under `Functions/` (Task 2 `build_model`).
- `TMP = tempfile.mkdtemp(prefix='ws3_')`; `write_data(path, x, y, yerr=None, header='', delim='\t')` writes a data file the way `Data_Dialog.readData` reads it.
- `files_jf(nds, cov=None, share='a', seed=0, folder=TMP)`: like `make_jf`, but it first writes each dataset to `folder/D<i>.txt` and names the objective `'<i><>' + abs path` (the GUI naming), so the fit is file-backed. It returns `(jf, paths)`.
- `fit(jf, scale='Linear', **kw)`: `jf.perform_fit(X[0], X[-1], fit_scale=scale, fit_method='leastsq', **kw)`.
- Comparison helpers, written once in the harness: `master_state(jf) -> {k: (value, vary, min, max, expr)}`; `groups_of(spec)` / `groups_of_jf(jf)` -> a sorted tuple of each share group's endpoints as `(abspath or name, local_key)`; `abspath_of(name)` strips a `"<n><>"` prefix; `spec_for(jf, paths)` hand-builds the `JointFitSpec` the GUI would hold for `files_jf`; `quiet_rows(jf)` -> the data rows of `_assemble_residual` at `master_params` inside `jf.quiet()`; `rel_err(a, b) = max|a-b| / max|b|`.

---

### Task 1: Qt-free data-file reader

**Files:**
- Create: `joint_data_io.py`
- Test: `validate_joint_library.py` (create; fixtures above, section IO-a)

**Interfaces:**
- Produces:
  - `read_data_file(path: str, columns: dict | None = None) -> tuple[dict, pandas.DataFrame, dict]`: returns `(curves, frame, meta)`. `curves` is `{y_col_name: {'x','y','yerr'}}`, XModFit's `data[key]` shape with one curve. `columns` is `{'x': name, 'y': name, 'yerr': name | None}`. The default, mirroring `Data_Dialog.addPlots` (`Data_Dialog.py:674-707`), is x = column 0 and y = column 1; yerr = column 2 when there are 3 or more columns, otherwise `np.ones_like(x)`. Parsing mirrors `Data_Dialog.readData` (`:498-545`): `#key=value` meta with `eval` fallback to str; `col_names` from meta when present; the delimiter sniffed from the first data line (tab, then comma, then space); `Col_<i>` names otherwise. Raises `FileNotFoundError` naming the path.
  - `column_mask(frame: DataFrame, limits: dict | None) -> np.ndarray | None`: same semantics as `xmodfit._column_mask` (`xmodfit.py:1356`). Non-x columns only, inclusive bounds, `None` when nothing is limited, `None` plus a printed notice on a length mismatch.
  - `file_hash(x, y, yerr) -> str`: sha1 over the three float arrays, all rows, as `joint_fit_stats._hash` does.

- [ ] **Step 1: Write the failing tests**

```python
def test_io3_reader_matches_dialog():          # T-IO3 (spec 10)
    # files: tab 3-col; comma 3-col; space 2-col; meta header with col_names
    # (4 cols, x/y/yerr = cols 0/1/2); meta header without col_names
    for path in generated_files():
        curves, frame, meta = jdio.read_data_file(path)
        dlg = Data_Dialog(fname=path); dlg.accept()       # offscreen, as addData does
        ext = dlg.externalData
        k = next(iter(ext)); c = next(iter(curves))
        check('IO3 x ' + path, np.array_equal(curves[c]['x'], ext[k]['x']))
        check('IO3 y ' + path, np.array_equal(curves[c]['y'], ext[k]['y']))
        check('IO3 yerr ' + path, np.array_equal(curves[c]['yerr'], ext[k]['yerr']))
        check('IO3 key ' + path, c == k)

def test_io3b_columns_and_mask():
    # 4-col file, columns={'x':'Col_0','y':'Col_2','yerr':'Col_3'} picks those
    # column_mask(frame, {'Col_1': (0.2, None)}) == frame['Col_1'].values >= 0.2
    # column_mask(frame, {'x': (0, 1)}) is None; missing file -> FileNotFoundError
```

- [ ] **Step 2: Run** `"C:/Users/kerr/.conda/envs/cmc-py39/python.exe" validate_joint_library.py`. Expected: FAIL (ImportError `joint_data_io`).
- [ ] **Step 3: Implement** `joint_data_io.py` with the three functions above. For `curves`, call `Data_Dialog.updatePlot` (`:790-810`) to check which key it uses: it is the y column's name.
- [ ] **Step 4: Run** the harness. Expected: all IO-a checks PASS.
- [ ] **Step 5: Commit** `joint_data_io.py validate_joint_library.py`. Message: "WS3 T1: Qt-free data-file reader matching Data_Dialog".

### Task 2: GUI-independent `.jpar` writing and reading

**Files:**
- Modify: `joint_fit_io.py` (add after `jpar_rescale`, ~line 373; `format_jpar` 188-240; `parse_jpar` 246-345)
- Modify: `joint_fit_spec.py` (`DatasetEntry` 50-102, `JointFitSpec.__init__` 132-153, `compile` 291-371)
- Test: `validate_joint_library.py` (section IO-b)

**Interfaces:**
- Consumes: Task 1 `read_data_file`, `column_mask`.
- Produces:
  - `@dataclass JointSettings: fit_range: str = ''; column_limits: str = ''; fit_method: str = ''; fit_scale: str = ''; fit_iterations: str = ''; cov_mode: str | None = None; rescale_errors: str | None = None` (the `rescale_errors` string is the `#RescaleErrors:` value, e.g. `'per_dataset inflate_only'`).
  - `DatasetEntry` gains `columns: dict | None = None`, `embedded: bool = False`, `embedded_cov: bool = False`, `embedded_mask: bool = False`, `mask: np.ndarray | None = None` (a full-length mask used when `limits` is absent).
  - `JointFitSpec` gains `priors: dict = {}` (`{master_key: (mu, sigma)}`) and `shared_exprs: dict = {}` (`{master_key: expr}`). `compile` applies both after `build_master_params`, through `jf.set_shared_expr` and `jf.set_priors`. With no masks passed, `compile` uses `masks[name] = e.mask` for entries that carry one.
  - `build_model(block: dict, classes: dict | None = None, base_dir: str | None = None) -> object`: the body of `xmodfit._build_joint_model` (`xmodfit.py:7664-7702`). It resolves `classes[func]` first, then `Functions.<category>.<func>` (with category found by `category_of_func(func)` when blank). A relative `fname` fixed parameter resolves against `base_dir`. It **raises** `ModelBuildError(func, reason)` instead of printing and returning None.
  - `category_of_func(funcname) -> str | None` and `parse_fitrange(text) -> (lo, hi)`: moved from `xmodfit.py:7633`, `:7646` unchanged.
  - `jpar_text(spec, settings: JointSettings, base_dir: str | None = None, embedded_names=()) -> str`: what `saveJointFit` writes (`xmodfit.py:7739-7770`), built from the spec alone. Paths are written relative to `base_dir` when given and possible (`os.path.relpath`, catching `ValueError` → absolute). The fit window is written as `repr(float)`. Other lines: `#Columns=x:<c>;y:<c>;yerr:<c|None>` when `e.columns`; `#Embedded:`, `#EmbeddedCov:`, `#EmbeddedMask:` per flag; `#Priors:` and `#SharedExpr:` sections after `#Shared:` with lines `<master>\t<mu>\t<sigma>` and `<master>\t<expr>`.
  - `parse_jpar` additionally returns `parsed['priors']`, `parsed['shared_exprs']`, and per block `columns` (dict or None) and `embedded`, `embedded_cov`, `embedded_mask` (bool).
  - `spec_from_jpar(text, base_dir, data=None, resolve=None, classes=None, embedded=None) -> tuple[JointFitSpec, JointSettings, dict, LoadReport]`. `data` is a host `data` dict, used first: a block matches a loaded key by full resolved path, then by unique basename (as `_loaded_key_for_path`). Unmatched blocks are read with `read_data_file`, keyed `'<n><>' + abspath` with `n` continuing past the host's keys. A missing file calls `resolve(path) -> str | None`. `embedded` is `{name: {'x','y','yerr','cov','mask'}}` supplied by the library. `LoadReport`: `loaded_from_disk: list`, `not_found: list`, `skipped: list[(path, reason)]`, `notes: list`. Column limits become `e.limits`, and the mask is built with `column_mask` on the read frame. `#RescaleErrors:` → `spec.rescale_errors/rescale_inflate_only` via `jpar_rescale`. `#CovMode:` → `jpar_cov_mode`.

- [ ] **Step 1: Write the failing tests**

```python
def test_io1_roundtrip():                       # T-IO1
    jf, paths = files_jf(3, cov=private_cov)    # sidecar written to TMP for cov
    spec = spec_for(jf, paths)                  # helper: hand-built JointFitSpec
    spec.priors = {'D1_b': (0.5, 0.1)}; spec.shared_exprs = {}
    spec.rescale_errors = 'per_dataset'
    st = jio.JointSettings(fit_range='0.1:2.0', fit_scale='Linear', fit_method='leastsq',
                           cov_mode='data', rescale_errors='per_dataset')
    txt = jio.jpar_text(spec, st, base_dir=TMP)
    spec2, st2, data2, rep = jio.spec_from_jpar(txt, TMP, classes=CLASSES)
    check('IO1 datasets', [abspath_of(e.name) for e in spec2.datasets] == paths)
    check('IO1 values bit-identical', all(
        e2.model.params[k].value == e.model.params[k].value
        for e, e2 in zip(spec.datasets, spec2.datasets) for k in e.model.params))
    check('IO1 windows exact', [(e.fit_xmin, e.fit_xmax) for e in spec2.datasets]
          == [(e.fit_xmin, e.fit_xmax) for e in spec.datasets])   # e.g. 0.123456789
    check('IO1 groups', groups_of(spec2) == groups_of(spec))
    check('IO1 priors', spec2.priors == spec.priors)
    check('IO1 settings', st2 == st)
    check('IO1 rescale', spec2.rescale_errors == 'per_dataset')
    check('IO1 relative paths', '#Dataset: D0.txt' in txt)

def test_io1d_same_basename():                  # Review Focus 3
    # two loaded datasets sub1/D.txt and sub2/D.txt in `data`; a .jpar naming sub2/D.txt
    # binds the sub2 key, never sub1

def test_io2_old_files_load():                  # T-IO2
    # a .jpar written by the pre-WS3 GUI format: '%g' window, absolute paths, no
    # #Columns=, #CovMode absent with a #Cov: -> loads; cov_mode 'data' + PRE_MODE_NOTE

def test_io2b_new_file_old_parser():
    # parse_jpar_v0 = a frozen copy of today's parse_jpar kept in the harness: on new
    # text it returns the same blocks/shares and ignores #Columns/#Priors/#Embedded*

def test_io2c_crlf():                           # Review Focus 4
    # txt.replace('\n', '\r\n') + '\r\n' parses to the same result
```

- [ ] **Step 2: Run** the harness. Expected: FAIL (`JointSettings` missing).
- [ ] **Step 3: Implement** the Interfaces above. `format_jpar`/`parse_jpar` keep their signatures; `jpar_text` builds the `blocks`/`shares` lists and calls `format_jpar`, extended for the new lines.
- [ ] **Step 4: Run** the harness plus `validate_column_limits.py`, `validate_covariance_gui.py`, `validate_joint_stats.py` (they use `format_jpar`/`parse_jpar`). Expected: all PASS.
- [ ] **Step 5: Commit** `joint_fit_io.py joint_fit_spec.py validate_joint_library.py`. Message: "WS3 T2: GUI-independent .jpar writing and reading".

### Task 3: `spec_from_jointfit` for script-built fits

**Files:**
- Modify: `joint_fit_spec.py` (new function at module end)
- Test: `validate_joint_library.py` (section IO-c)

**Interfaces:**
- Consumes: Task 2 `DatasetEntry` fields, `JointFitSpec.priors/shared_exprs`, Task 1 `read_data_file`.
- Produces: `spec_from_jointfit(jf, sources: dict | None = None, settings: JointSettings | None = None) -> tuple[JointFitSpec, JointSettings, dict, list[str]]`. It returns `(spec, settings, embedded, notes)`, with `embedded` in Task 2's format and spec §3.1 rules per item:
  - Source: `sources[name]`, else the path part of `name` when the file exists and `read_data_file` reproduces `x`, `y`, `yerr` exactly, else embedded. A `legacy_y` objective whose cov `source` is a file uses that file pair.
  - Window: `fit_xmin, fit_xmax = x[imin], x[imax]` as Python floats. When `_window_indices(x, x[imin], x[imax]) != (imin, imax)`, the spec carries `window_override = {name: (imin, imax)}`, applied by `compile` through `jf._window_override`, and a note is added (Review Focus 1). `JointFitSpec.window_override: dict = {}` is added for this.
  - Mask: `limits` from `sources` when given as `{name: (path, limit_text)}`, else `embedded_mask` with the full mask.
  - Covariance: a `cov` with a readable `source` file becomes `cov_path`, plus `raw_path` from `cov.data_file` for `*_c_factors.txt`. Otherwise `embedded_cov`, with the full `DatasetCovariance`.
  - Groups: every master key in `jf.param_map` with more than one endpoint becomes a `ShareGroup` with `bare = not master.startswith('__g')` (check `_group_master_key` at `Joint_Fit_Routines.py:554` for the exact naming) and `name` = the master key.
  - `priors = dict(jf._priors)`; `shared_exprs = {k: p.expr for k, p in jf.master_params.items() if p.expr}`.
  - Settings: from `jf._fit_args` when present (`fit_scale`, `fit_method`, `maxiter` → `fit_iterations`, `covariance_mode`, `xmin:xmax` → `fit_range`), plus `rescale_errors`.

- [ ] **Step 1: Write the failing tests**

```python
def test_io4_reconstruct():                     # T-IO4
    jf = make_jf(3, cov=private_cov, share='a')            # in-memory, no files
    jf.objectives[2]['cov'] = None
    jf.share_endpoints([(0, 'b'), (1, 'b')])               # a subset group on b
    jf.build_master_params(groups=[jf.share_all('a'), jf.share_endpoints([(0,'b'),(1,'b')])])
    jf.set_shared_expr(<D2 b master>, '2*' + <a master>)
    jf.set_priors({<a master>: (3.0, 0.1)})
    jf.objectives[1]['mask'] = X > 0.3                     # mask-only limit
    spec, st, emb, notes = jfs.spec_from_jointfit(jf)
    jf2 = spec.compile(data_from(emb), masks=None)
    check('IO4 param_map', jf2.param_map == jf.param_map)
    check('IO4 masters', master_state(jf2) == master_state(jf))   # value, vary, expr
    check('IO4 priors', jf2._priors == jf._priors)
    check('IO4 mask', np.array_equal(jf2.objectives[1]['mask'], jf.objectives[1]['mask']))
    check('IO4 cov embedded', jfs_cov_equal(jf2.objectives[0]['cov'], jf.objectives[0]['cov']))

def test_io4b_file_backed():
    # files_jf(2): spec entries name the files, nothing embedded, cov_path set when the
    # cov came from a sidecar

def test_io4c_unsorted_x():                     # Review Focus 1
    # one dataset with x reversed: window_override recorded, note says so, compile
    # reproduces imin/imax
```

- [ ] **Step 2: Run.** Expected: FAIL (`spec_from_jointfit` missing).
- [ ] **Step 3: Implement** `spec_from_jointfit`, plus `window_override` support in `compile`.
- [ ] **Step 4: Run.** Expected: IO-c PASS, and IO-a/IO-b still PASS.
- [ ] **Step 5: Commit** `joint_fit_spec.py validate_joint_library.py`. Message: "WS3 T3: reconstruct a spec from a script-built JointFit".

### Task 4: Content-based dataset match in the comparability key

**Files:**
- Modify: `joint_fit_stats.py` (`comparability_key` 582-601, `_first_difference` 608-641)
- Test: `validate_joint_library.py` (section K) and `validate_joint_stats.py` (K-series updated)

**Interfaces:**
- Produces: `comparability_key(snap)` keeps the same dict shape; `name` stays for messages. `_first_difference(ka, kb)` matches datasets on `(data_hash, window, index_hash, cov)` instead of `name`:
  - Count first.
  - Then, if the multiset of `data_hash` values is equal but the order differs: `'dataset order <a1,a2,..> vs <b1,b2,..>'` with short names.
  - Otherwise, per position, the existing window / mask / data / cov messages, tagged with short names. A data difference at a position reads `'dataset <i> (<short a>) data (x, y, yerr) differs'`.
  - Names never cause a refusal.

- [ ] **Step 1: Write the failing tests**

```python
def test_k1_names_ignored():                    # T-K1
    a = make_jf(4); fit(a); sa = a.last_snapshot
    b = make_jf(4); [o.__setitem__('name', '9<>elsewhere/D%d' % i) for i, o in enumerate(b.objectives)]
    fit(b); sb = b.last_snapshot
    check('K1 comparable across names', jfst._first_difference(
        jfst.comparability_key(sa), jfst.comparability_key(sb)) is None)
def test_k1b_refusals_kept():
    # reorder datasets -> 'dataset order'; change one y -> 'data (x, y, yerr) differs';
    # change a window -> 'window'; every existing K-series message in
    # validate_joint_stats.py still produced
```

- [ ] **Step 2: Run** both harnesses. Expected: K1 FAIL ("dataset 1 name ... vs ...").
- [ ] **Step 3: Implement.** Update any `validate_joint_stats.py` K check that asserted a *name* refusal into a content refusal with the same intent. List each changed check in the commit message.
- [ ] **Step 4: Run** `validate_joint_library.py`, `validate_joint_stats.py`, `validate_joint_diag.py`. Expected: all PASS.
- [ ] **Step 5: Commit** `joint_fit_stats.py validate_joint_stats.py validate_joint_library.py`. Message: "WS3 T4: comparability key matches datasets by content, not session name".

### Task 5: Snapshot to and from disk

**Files:**
- Create: `joint_fit_library.py` (serialisation part)
- Test: `validate_joint_library.py` (section S)

**Interfaces:**
- Produces:
  - `snapshot_to_files(snap: JointSnapshot) -> tuple[dict, dict[str, np.ndarray]]`: `(json_dict, arrays)`. Every ndarray field of `JointSnapshot` and each `SnapDataset` goes to `arrays` under `'<field>'` / `'ds<k>/<field>'`. `DatasetCovariance` goes to `'ds<k>/cov/x'`, `.../sigma_meas`, `.../y`, `.../replaces_y`, `.../t<j>/cov`, `.../t<j>/weights`, with the term's `name`, `kind`, `labels`, `scope` and `provenance` plus the cov's `source`, `loader` and `data_file` in JSON. `None` is recorded in JSON, never as an empty array. Tuples are recorded as JSON lists with a `"__tuple__"` marker only where the dataclass field is a tuple (`window`, `rows`, `var_names`, `param_map` values, `warnings`, `notes`, `datasets`). Floats are written with `repr`, via `json.dumps` of Python floats.
  - `snapshot_from_files(json_dict, arrays) -> JointSnapshot`: the exact inverse.
  - `write_npz(path, arrays)`, `read_npz(path) -> dict` (`savez_compressed`, `allow_pickle=False`, atomic).
  - `snapshots_equal(a, b) -> tuple[bool, str]`: field-by-field comparison with `np.array_equal` on arrays (bit-identical) and `==` on the rest, returning the first differing field. Used by the tests and by Task 7.

- [ ] **Step 1: Write the failing tests**

```python
CASES = {'linear_nocov': ..., 'linear_cov_data': ..., 'log_cov_model_dense': ...,
         'rescaled': ..., 'emcee_label': ..., 'aborted_label': ...}  # each builds and fits a jf
def test_s1_roundtrip():                        # T-S1
    for nm, build in CASES.items():
        snap = build().last_snapshot
        j, arr = jlib.snapshot_to_files(snap)
        jlib.write_npz(os.path.join(TMP, nm + '.npz'), arr)
        j2 = json.loads(json.dumps(j))
        back = jlib.snapshot_from_files(j2, jlib.read_npz(os.path.join(TMP, nm + '.npz')))
        ok, where = jlib.snapshots_equal(snap, back)
        check('S1 ' + nm, ok, where)
        check('S1 no numpy reprs ' + nm, 'np.' not in json.dumps(j))
def test_s2_renderers_identical():              # T-S2
    # for each case: format_comparison(compare_fits(s, s2)), per_dataset_objective,
    # information_criteria, format_diagnostics(diag-dict-from-snapshot parts that need
    # no live jf) -> identical text/values on original vs reloaded
```

The `log_cov_model_dense` case adds a `CovTerm('d', 'dense', 1e-4 * np.eye(40))` to one dataset. The `emcee_label` case runs `fit_method='emcee'` with `emcee_walkers=8, emcee_steps=20`. The `aborted_label` case sets `info['aborted']` the way `validate_joint_diag.py` W-tests do (reuse their helper).

- [ ] **Step 2: Run.** Expected: FAIL (ImportError).
- [ ] **Step 3: Implement** the four functions.
- [ ] **Step 4: Run.** Expected: S-section PASS.
- [ ] **Step 5: Commit** `joint_fit_library.py validate_joint_library.py`. Message: "WS3 T5: exact snapshot serialisation (json + npz)".

### Task 6: `FitLibrary` storage core

**Files:**
- Modify: `joint_fit_library.py`
- Test: `validate_joint_library.py` (section L-a, E)

**Interfaces:**
- Consumes: Task 2 `jpar_text`, Task 3 `spec_from_jointfit`, Task 5 serialisation, Task 1 `file_hash`.
- Produces:
  - `@dataclass DatasetRef: path: str | None; embedded: bool; file_hash: str; columns: dict | None; model_class: str; model_files: dict; display: str`.
  - `@dataclass FitRecord`: fields exactly as spec §4 (`id, name, kind, created, notes, parent, format, datasets, settings, key, params, param_state, local_map, result, terms, ic, diagnostics, var_names, covar`), plus `portable: bool` and `reopenable: tuple[bool, str]`. `to_json() -> dict` and `FitRecord.from_json(d)`.
  - `@dataclass FitSummary: id, name, kind, created, displays, refs, n_free, n_shared, chisqr, redchi, label, parent, stale: list[str], portable: bool, reopenable: bool`.
  - `class FitLibrary`, with `__init__(self, path=None, autosave_cap=50)` and the methods `add`, `autosave`, `promote`, `get`, `snapshot`, `list`, `update`, `remove`, `export`, `save_as`, with signatures as spec §5.1. `add(jf, name, notes='', kind='saved', parent=None, sources=None) -> str` builds the record from `jf.last_snapshot` (refusing with `ValueError('no snapshot: ...')` when it is `None`), with `spec_from_jointfit(jf, sources)` → `jpar_text(spec, settings, base_dir=self.path)`, `param_state` from `master_params` and `param_map` (`'expr'` if `expr`, `'shared(n)'` if more than one endpoint, `'free'` if `vary`, else `'fixed'`), `local_map[k] = {local: master}`, `terms = per_dataset_objective(snap)`, `ic = information_criteria(snap)`, and `diagnostics = getattr(jf, 'last_diagnostics', None)`. `JointFit._report` computes that dict at `Joint_Fit_Routines.py:1773` but does not keep it: this task adds `self.last_diagnostics = <dict>` there (initialised `None` in `__init__`, reset where `last_snapshot` is reset). That is the one `Joint_Fit_Routines.py` change in this task; add the file to the commit. Embedded arrays go into the `.npz` under `'emb/<k>/...'`. The write order and atomicity are as in Global Constraints. In memory (`path=None`) the files are held as `{id: (jpar_text, json, arrays)}` until `save_as(path)`.
  - `autosave(jf, parent=None) -> str`: `add(..., kind='autosaved', name='autosave ' + local time)`, then removes the oldest autosaved entries beyond `autosave_cap`.
  - `_scan()`: rebuilds `index.json` from `*.result.json`. Entries lacking `result.json` are listed in `self.problems` and ignored.

- [ ] **Step 1: Write the failing tests**

```python
def test_l2_store_reopen_library():            # T-L2
    lib = jlib.FitLibrary(os.path.join(TMP, 'a.jfits'))
    jf, paths = files_jf(4); fit(jf); i = lib.add(jf, 'first', notes='n')
    lib2 = jlib.FitLibrary(os.path.join(TMP, 'a.jfits'))
    check('L2 record identical', lib2.get(i).to_json() == lib.get(i).to_json())
    check('L2 snapshot identical', jlib.snapshots_equal(lib2.snapshot(i), jf.last_snapshot)[0])
    os.remove(os.path.join(TMP, 'a.jfits', 'index.json'))
    check('L2 index rebuilt', jlib.FitLibrary(os.path.join(TMP, 'a.jfits')).list() == lib.list())
def test_l2b_half_written():
    # delete <id>.result.json -> entry not listed, lib.problems names it
def test_l2c_update_remove_promote_export():
    # rename/notes persist; remove deletes the three files; promote flips kind;
    # export writes a standalone .jpar loadable by spec_from_jpar from another folder
def test_l2d_other_drive():                    # Review Focus 2
    # monkeypatch os.path.relpath to raise ValueError: path stored absolute,
    # summary.portable is False, no exception
def test_e1_embedded():                        # T-E1
    jf = make_jf(3); fit(jf); i = lib.add(jf, 'emb')
    # record.datasets[k].embedded True; export(i, p) -> the standalone .jpar's report says
    # it cannot reopen the embedded datasets
def test_a1b_cap():
    # cap 3: 5 autosaves + 1 saved -> 3 autosaved (newest) + the saved remain
```

- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run.** Expected: L-a and E PASS.
- [ ] **Step 5: Commit** `joint_fit_library.py Joint_Fit_Routines.py validate_joint_library.py`. Message: "WS3 T6: FitLibrary storage core".

### Task 7: Reopening as a live fit (incl. MCMC readiness), moved files

**Files:**
- Modify: `joint_fit_library.py` (`live`, `spec`, `relocate`)
- Modify: `Joint_Fit_Routines.py` (`__init__` ~182: `self.library = None`, `self.library_parent = None`, `self.library_record = None`; new method `restore_from_record` after `_take_snapshot` ~1673)
- Test: `validate_joint_library.py` (section L-b, St-b)

**Interfaces:**
- Consumes: Task 2 `spec_from_jpar`, Task 5 `snapshot_from_files`, Task 6 records.
- Produces:
  - `FitLibrary.spec(id, data=None, resolve=None, classes=None) -> tuple[JointFitSpec, JointSettings, dict, LoadReport]`.
  - `FitLibrary.live(id, data=None, resolve=None, classes=None, relocate_all=True) -> tuple[JointFit | None, LoadReport]`. (Ruling: spec §5.1 wrote `-> JointFit`; the report is returned alongside because the GUI and scripts need the reasons.) It follows spec §6.4 steps 1-6. Step 1 is `spec(...)` → `compile(data, masks=None)` → `_set_ranges(xmin, xmax, ranges=spec.fit_ranges())`. It returns `(None, report)` with the reason when the spec cannot compile, including a `ModelBuildError` (Review Focus 5). It sets `jf.library_parent = id`.
  - `JointFit.restore_from_record(record: FitRecord, snapshot: JointSnapshot, complete: bool) -> list[str]` performs steps 2-6 and returns warnings:
    - Push the params.
    - Set `covariance_mode`, `rescale_s` and `rescale_info` from `snapshot.rescale`, and `_fit_scale`/`_fit_method`/`_fit_args` from the record.
    - `_build_chol(scale, model=(mode == 'model'))` when the covariance is on.
    - Compare `quiet` `_assemble_residual` rows with `snapshot.z_fit` at `1e-10` relative.
    - When `complete` and the check passes, set `self.result` to a `lmfit.minimizer.MinimizerResult` with `params` (a `Parameters` copy of `master_params` with stored stderr, set via `p.stderr`), `chisqr`, `redchi`, `ndata`, `nvarys`, `nfev`, `method`, `success`, `message`, `var_names`, `covar` (ndarray or None), `nfree = ndata - nvarys`, `_cov_stamp = self._cov_data_stamp()` and `_from_library = record.id`.
    - Otherwise leave `result = None`, with the warning `'restored without a fit result (<reason>); refit before MCMC'`.
    - Always set `last_snapshot = snapshot` and `library_record = record`.
  - `FitLibrary.relocate(old_prefix: str, new_prefix: str) -> list[str]`: rewrites the matching paths in every entry's `.jpar` and record, and returns the ids changed. `live` calls `resolve(path)`; when it returns a new path, `live` offers `(old_dir, new_dir)` to `relocate` via `report.notes` and applies it when `relocate_all=True` (an extra keyword, default `True`).

- [ ] **Step 1: Write the failing tests**

```python
def test_l1_live_reproduces():                  # T-L1
    jf, paths = files_jf(4, cov=private_cov); fit(jf); i = lib.add(jf, 'x')
    jf2, rep = lib.live(i, classes=CLASSES)
    check('L1 masters', master_state(jf2) == master_state(jf))
    check('L1 result restored', jf2.result is not None and jf2.result._from_library == i)
    check('L1 spec', groups_of_jf(jf2) == groups_of_jf(jf))
    check('L1 residual', rel_err(quiet_rows(jf2), jf.last_snapshot.z_fit) <= 1e-10)
def test_l1d_model_missing():                   # Review Focus 5
    # classes={} and func 'Line' not under Functions/: (None, rep), rep names 'Line';
    # lib.list() unchanged
def test_l3_mcmc_after_reopen():                # T-L3
    jf, _ = files_jf(4, cov=shared_cov); fit(jf, covariance_mode='model')
    i = lib.add(jf, 'm'); jf2, _ = lib.live(i, classes=CLASSES)
    fit(jf2, fit_method='emcee', emcee_walkers=8, emcee_steps=10)
    check('L3 no fallback', not any('needs a prior' in str(w) for w in jf2.warnings))
    check('L3 frozen L', np.allclose(L_used_by_emcee(jf2), jf._L, rtol=1e-12))
    # one data file removed and resolve -> None: jf2.result is None, warning says
    # 'refit before MCMC', and emcee emits today's 'needs a prior fit' fallback
    # rescaled fit: jf2.rescale_s == jf.rescale_s
def test_st2_moved_and_zipped():                # T-St2
    # move the data folder: live() calls resolve once; relocate fixes every entry;
    # copy library + data together to a new folder (shutil.copytree): live() needs no resolve
    # move the PDB-like model file: covered by a model with a `fname` fixed param
    # (a tiny test class taking fname=) resolved the same way
```

`L_used_by_emcee(jf)` reads `jf._L` after `perform_fit` returns (emcee freezes it there; see `Joint_Fit_Routines.py:1525-1528`).

- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** this harness plus `validate_joint_stats.py`, `validate_joint_diag.py`, `validate_joint_gls.py`, `validate_joint_ws1.py`. Expected: all PASS, with no change in the existing ones.
- [ ] **Step 5: Commit** `joint_fit_library.py Joint_Fit_Routines.py validate_joint_library.py`. Message: "WS3 T7: reopen a stored fit live, ready for MCMC; moved files".

### Task 8: Staleness

**Files:**
- Modify: `joint_fit_library.py` (`check_stale`; summaries carry `stale`)
- Test: `validate_joint_library.py` (section St-a)

**Interfaces:**
- Produces: `FitLibrary.check_stale() -> dict[str, list[str]]`. It re-hashes a referenced file (data, cov, raw, model file) only when its `(mtime, size)` differs from the index's record. Reasons read `'<display> changed since this fit'` and `'<display> not found'`. Results are written to the summaries and `index.json`. `list()` calls it once per open (cached until a write). `live` of a stale entry adds the reason to `report.notes` before proceeding (spec §5.2).

- [ ] **Step 1: Write the failing tests**

```python
def test_st1_stale():                           # T-St1
    # three entries; two use D1.txt. Edit D1.txt's y in place.
    st = lib.check_stale()
    check('St1 flags exactly', set(st) == {i_a, i_b} and 'D1.txt changed' in st[i_a][0])
    # fresh fit on the edited data vs stored entry: check_comparable raises, message
    # names D1 ('data (x, y, yerr) differs')
    # two stale entries made on the same old data: check_comparable passes
    # a file whose mtime changed but content did not: not stale
```

- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run.** Expected: St-a PASS.
- [ ] **Step 5: Commit** `joint_fit_library.py validate_joint_library.py`. Message: "WS3 T8: staleness of stored fits".

### Task 9: Autosave hook in `JointFit`

**Files:**
- Modify: `Joint_Fit_Routines.py` (`_take_snapshot` ~1663: after a successful snapshot)
- Test: `validate_joint_library.py` (section A)

**Interfaces:**
- Consumes: Task 6 `autosave`.
- Produces: at the end of `_take_snapshot`, when `self.library is not None` and `self.last_snapshot is not None`: `self.library_autosave_id = self.library.autosave(self, parent=self.library_parent)`. Any exception becomes `self._add_run_warning('library autosave failed: %s' % e)`. With a library attached but no snapshot, the warning reads `'library autosave skipped: no snapshot'`.

- [ ] **Step 1: Write the failing tests**

```python
def test_a1_autosave():                         # T-A1
    lib = jlib.FitLibrary(None, autosave_cap=3)
    jf = make_jf(3); jf.library = lib; fit(jf)
    check('A1 stored', len(lib.list(kind='autosaved')) == 1)
    # bit-identity: same fit without a library -> identical result.params values,
    # chisqr, nfev
    class Boom: autosave = lambda *a, **k: (_ for _ in ()).throw(RuntimeError('x'))
    jf2 = make_jf(3); jf2.library = Boom(); fit(jf2)
    check('A1 failure is a warning', any('library autosave failed' in str(w) for w in jf2.warnings))
    # parent: jf3 = lib.live(id)[0]; jf3.library = lib; fit(jf3) -> new record.parent == id
    # promote(id, 'kept'): kind 'saved', survives further autosaves past the cap
```

- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** this harness and `validate_joint_stats.py`. Expected: PASS.
- [ ] **Step 5: Commit** `Joint_Fit_Routines.py validate_joint_library.py`. Message: "WS3 T9: autosave hook after the snapshot".

### Task 10: Comparisons and the per-dataset view

**Files:**
- Modify: `joint_fit_library.py`
- Test: `validate_joint_library.py` (sections C, D)

**Interfaces:**
- Consumes: WS2 `compare_fits`, `format_comparison`, `check_comparable`, `NotComparable`, `short_names`.
- Produces:
  - `FitLibrary.compatible_with(id_or_key) -> list[str]`; `FitLibrary.containing(dataset: str | DatasetRef) -> list[str]` (identity = normalised resolved path + `file_hash`; an embedded dataset matches by `file_hash` only).
  - `format_library_table(lib, ids=None, reference=None) -> str`. Columns: kind (`saved`/`auto`), name, date, n datasets, n free, n shared, chi2_red, objective label, stale, differences. Rows are ranked by calibrated `sum_d` against `reference` (default: the first id), using `compare_fits` on snapshots. Incomparable entries appear in a trailing `not comparable with <ref>:` list with the `NotComparable` message. The differences column reads off `param_state` keyed by `(dataset identity, local key)`: `+fixed: <local>`, `-shared: <local>`, `+expr: <local>`, at most 4 items plus `(+N more)`.
  - `format_param_diff(lib, id_a, id_b) -> str`: one line per `(dataset display, local key)`, with `value +- stderr [state]` for A and B side by side, and shared keys listed once under `shared`.
  - `@dataclass DatasetHistory: dataset: DatasetRef; ids: list; rows: list[str]; cells: dict[(row, id), (value, stderr, state)]; quality: dict[id, float | None]; comparable: dict[id, str | None]; correlations: dict[(row, shared_row, id), float] | None`.
  - `dataset_history(lib, dataset, ids=None, correlations=False, reference=None) -> DatasetHistory`. Rows are the union of the dataset's local keys over entries, in model order of the first entry. `quality[id]` = that dataset's `DatasetTerm.chi2_per_point` (marginal). `comparable[id]` is `None` or a reason, from comparing this dataset's key entry (`data_hash`, `window`, `index_hash`, `cov`) plus `fit_scale` and `rescale` against the reference column. A not-comparable column keeps its values and gets `quality = None`. With `correlations=True`, `corr = covar[i,j]/sqrt(covar[i,i]covar[j,j])` over `var_names`, for each free local row with each shared row of this dataset.
  - `format_dataset_history(h) -> str`: columns = entries (header: name, kind), rows = parameters, a `chi2/n` row last, a `not comparable here: <reason>` line per marked column. Correlations are printed only when present, flagged `*` above `|0.9|`.

- [ ] **Step 1: Write the failing tests**

```python
def test_c1_compare_from_snapshots():           # T-C1
    # the WS2 M-series fixture pair, stored and library reopened from disk;
    # monkeypatch Line.y to count calls; compare_fits(lib.snapshot(a), lib.snapshot(b))
    # gives the same sum_d, sd_d, z as the M-test's expected values; call count 0
def test_c2_table():                            # T-C2
    # 4 entries: ref, one with b fixed on D1, one with a unshared, one on different
    # windows -> ranked rows for 3, the windows one under 'not comparable', the
    # differences column reads '+fixed: b' / '-shared: a', kind column shows saved/auto
def test_d1_history():                          # T-D1
    # dataset D1.txt in: fit A (4 datasets, a shared), fit B (3 datasets incl. D1, a
    # per-dataset), fit C (D1 with a fixed), fit W (D1 on another window)
    h = jlib.dataset_history(lib, paths[1])
    check('D1 rows by local key', h.rows == ['a', 'b'])
    check('D1 states', [h.cells[('a', i)][2] for i in (iA, iB, iC)] == ['shared(4)', 'free', 'fixed'])
    check('D1 quality blank when window differs', h.quality[iW] is None and h.comparable[iW])
    check('D1 no correlations by default', h.correlations is None)
    hc = jlib.dataset_history(lib, paths[1], correlations=True)
    # hc.correlations[('b', 'a', iA)] equals covar-derived value from jfA.result
```

- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run.** Expected: C and D PASS; ASCII-only output (`text.encode('ascii')` succeeds) checked in C2 and D1.
- [ ] **Step 5: Commit** `joint_fit_library.py validate_joint_library.py`. Message: "WS3 T10: library comparisons and the per-dataset view".

### Task 11: Starting values from another fit (spec §6.5)

**Files:**
- Create: `joint_fit_values.py`
- Test: `validate_joint_library.py` (section V)

**Interfaces:**
- Consumes: Task 2 `parse_jpar`, `parse_par`, `build_model`; Task 6 `FitRecord` (`params`, `local_map`, `datasets`) and `FitLibrary.get`; Task 1 `file_hash`.
- Produces:
  - `@dataclass ParState: value: float; vary: bool; min: float; max: float; expr: str | None`.
  - `@dataclass ValueSource: datasets: list[tuple[tuple, str, str, dict[str, ParState]]]` (each entry is identity `(normpath | None, file_hash | None)`, display, model class, local values) and `shared: dict[str, ParState]`.
  - `values_from_entry(lib, id) -> ValueSource`, from the record's `params` and `local_map` (no model build). `values_from_jpar(path) -> ValueSource`, from the blocks' `sfit`/`mfit` lines, with identity from the resolved path and `file_hash` when the file exists. `values_from_par(path) -> ValueSource`: one dataset, identity `(None, None)`.
  - `@dataclass ApplyReport: copied: list; skipped: list; unmatched: list; clipped: list; notes: list`, and `format_apply_report(r) -> str` (ASCII).
  - `apply_values(source, target, *, settings=False, dataset_map=None) -> ApplyReport`.
    - `target` is a `JointFit`, a `JointFitSpec` or a model instance.
    - `dataset_map` is `{target_name: source identity | index}`. For a model-instance target it is a single source index. That index defaults to 0 when the source has one dataset; otherwise it is required, and its absence raises a `ValueError` naming the choices.
    - Matching follows spec §6.5: identity, then `dataset_map`, else unmatched; keys by local key.
    - Writes on a `JointFit`: `master_params[master]` resolved through `param_map`, then `push_params(master_params)`, then `result = None` and `last_snapshot = None`. On a spec: each entry's `model.params` and `model.__dict__`. On a model: `params` and `__dict__`.
    - `settings=True` also sets `vary`, `min` and `max`, and sets `expr` only when every name it references exists in the target.
    - Clipping is detected by comparing the stored value with the requested one.
  - `export_par(lib, id, dataset, path)`: a stock `.par` (`#Category:`, `#Function:`, `#Xrange=`, then the three sections from `dump_model` on the model `build_model` makes from the entry's `.jpar` block) that today's `loadParameters` reads.

- [ ] **Step 1: Write the failing tests**

```python
def test_v1_values_only():                      # T-V1
    src, paths = files_jf(3, share='a'); fit(src); i = lib.add(src, 'src')
    tgt, tpaths = files_jf(4, share=None)        # the same D0..D2 files plus a new D3
    fix_b_on(tgt, 1)                             # helper: b fixed on dataset 1
    before = master_state(tgt); groups_before = groups_of_jf(tgt)
    r = jval.apply_values(jval.values_from_entry(lib, i), tgt)
    check('V1 matched datasets copied', local_values(tgt, 0) == local_values(src, 0))
    check('V1 new dataset untouched', local_values(tgt, 3) == local_values_of(before, tgt, 3))
    check('V1 settings kept', settings_of(master_state(tgt)) == settings_of(before))
    check('V1 sharing kept', groups_of_jf(tgt) == groups_before)
    check('V1 unmatched listed', r.unmatched == [tgt.objectives[3]['name']])
    check('V1 result cleared', tgt.result is None)
    jval.apply_values(jval.values_from_entry(lib, i), tgt,
                      dataset_map={tgt.objectives[3]['name']: 0})
    check('V1 dataset_map', local_values(tgt, 3) == local_values(src, 0))
def test_v2_with_settings():                    # T-V2
    # source 'b' vary False, min -1, max 1 -> copied with settings=True, not without;
    # a source expr 'zz*2' is skipped with a reason naming 'zz'
def test_v3_individual():                       # T-V3
    m = Line(x=X); jval.apply_values(jval.values_from_entry(lib, i), m, dataset_map=1)
    p = os.path.join(TMP, 'd1.par'); jval.export_par(lib, i, paths[1], p)
    par = jio.parse_par(open(p).read()); m2 = Line(x=X)
    jio.apply_block(m2, par['fixed'], par['sfit'], par['mfit'])
    check('V3 same values both ways', m.params['b'].value == m2.params['b'].value)
def test_v4_edge_cases():                       # T-V4
    # target shares b over datasets whose source values differ: first value taken,
    # notes list both; a source value outside the target's bounds: r.clipped names it;
    # a source key the target lacks: r.skipped names it
```

`local_values(jf, k)` → `{local: value}` of dataset k read through `param_map`; `settings_of(state)` drops the values from `master_state`; `fix_b_on(jf, k)` sets `vary=False` on dataset k's `b` master. All three are harness helpers written in this task.

- [ ] **Step 2: Run.** Expected: FAIL (ImportError `joint_fit_values`).
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run.** Expected: V PASS; output ASCII.
- [ ] **Step 5: Commit** `joint_fit_values.py validate_joint_library.py`. Message: "WS3 T11: starting values from another fit (values only or with settings)".

### Task 12: GUI Save/Load Joint Fit on the shared code

**Files:**
- Modify: `xmodfit.py` (`saveJointFit` 7718-7774, `loadJointFit` 7776-7892, `_build_joint_model` 7664-7702, `_category_of_func` 7633, `_parse_fitrange` 7646)
- Test: `validate_jointfit_gui.py` (section IO5)

**Interfaces:**
- Consumes: Task 2 `JointSettings`, `jpar_text`, `spec_from_jpar`, `build_model`.
- Produces:
  - `XModFit._joint_settings() -> JointSettings`, filled from the widgets exactly as `saveJointFit` builds `settings` today, plus `rescale_errors` from `spec.rescale_errors` / `rescale_inflate_only`.
  - `saveJointFit` sets `e.columns` from `self.plotColIndex[e.name]` (index lists → column names via `self.dlg_data[e.name]['data'].columns`) and writes `jpar_text(spec, self._joint_settings(), base_dir=os.path.dirname(fname))`.
  - `loadJointFit` keeps its "load them from their stored paths?" question and, on Yes, loads those files with the existing `addData(fnames=...)` (relative paths resolved against the `.jpar` folder first), so they appear in the Data list. It then calls `spec_from_jpar(text, os.path.dirname(fname), data=self.data, resolve=<QFileDialog prompt>)`, which finds every loaded dataset in `self.data` and in the GUI path reads nothing from disk itself.
    - Then it applies settings to the widgets as today, applies `spec.rescale_errors`, compiles via `_compile_joint_guarded`, and builds the message box from `LoadReport`.
  - The three moved helpers stay as one-line wrappers calling `joint_fit_io`.

- [ ] **Step 1: Write the failing tests** (extend `validate_jointfit_gui.py`)

```python
# IO5: build a 2-dataset joint fit in the GUI (existing harness helpers), set a
# per-dataset window 0.0123456789, rescale on; saveJointFit(fname=p)
txt = open(p).read()
check('IO5 same text as jpar_text', txt == jio.jpar_text(win.jointFitPanel.spec,
                                       win._joint_settings(), base_dir=os.path.dirname(p)))
check('IO5 full-precision window', '0.0123456789' in txt)
check('IO5 rescale written', '#RescaleErrors: per_dataset' in txt)
check('IO5 columns written', '#Columns=x:' in txt)
# loadJointFit(fname=p) into a fresh window: spec.rescale_errors == 'per_dataset'
```

- [ ] **Step 2: Run** `validate_jointfit_gui.py`. Expected: the IO5 checks FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `validate_jointfit_gui.py`, `validate_column_limits.py`, `validate_covariance_gui.py`, `validate_perdataset_fit.py`. Expected: all PASS.
- [ ] **Step 5: Commit** `xmodfit.py validate_jointfit_gui.py`. Message: "WS3 T12: GUI Save/Load Joint Fit on the shared .jpar code".

### Task 13: GUI "Fit library" submenu and autosave of GUI fits

**Files:**
- Modify: `xmodfit.py` (`create_menus` ~627-636; `run_joint_fit` ~7491 right after `_compile_joint_guarded`; new methods grouped after `loadParIntoJoint`)
- Test: `validate_jointfit_gui.py` (section G1)

**Interfaces:**
- Consumes: Tasks 6-11.
- Produces:
  - `self.fitLibrary: FitLibrary | None` (initialised `None`).
  - A `Fit library` submenu of `fileMenu`, after "Load .par into Joint Fit", with these actions and methods:
    - New/Open library… → `openFitLibrary(path=None)`
    - Store current joint fit… → `storeJointFit(name=None, notes=None)`
    - Library contents… → `showFitLibrary()`
    - Reopen… → `reopenLibraryFit(id_or_name=None)`
    - Compare… → `compareLibraryFits(names=None)`
    - Dataset history… → `showDatasetHistory(dataset=None, correlations=None)`
    - Promote… / Rename… / Notes… / Remove… / Export… → `editLibraryEntry(action, id_or_name=None, value=None)`
    - Load values from library entry… → `loadValuesFromEntry(id_or_name=None, settings=None, dataset_map=None)`
    - Load values from file (.jpar / .par)… → `loadValuesFromFile(fname=None, settings=None, dataset_map=None)`
    - Export dataset as .par… → `exportEntryPar(id_or_name=None, dataset=None, fname=None)`
  - The two "Load values" actions target the joint fit when it is active (applied to the panel's spec, then recompiled as `loadParIntoJoint` does, so the panel shows the values), otherwise `self.fit.func`. A `QMessageBox.question` asks "values only" (default) or "values plus settings". For each unmatched target dataset, a `QInputDialog.getItem` offers the source datasets plus "leave untouched" (default). Afterwards the parameter tables are refreshed as `loadParameters` refreshes them, and `format_apply_report` is shown via `_showLibraryText`.
  - Every argument, when given, bypasses its dialog, which is how the harness drives them. Text results go to `self._showLibraryText(title, text)`: a `QDialog` with a read-only monospace `QPlainTextEdit`, plus a "show correlations" `QCheckBox` for the dataset history that re-renders on toggle. Entries can be named by id or by unique name; an ambiguous name shows a warning listing the matches.
  - The last library folder is remembered via `QSettings('XModFit', 'XModJointFit').setValue('fitLibrary/last', path)`, and offered as the dialog's start folder.
  - In `run_joint_fit`, right after `_jf = self._compile_joint_guarded(spec)` succeeds: `_jf.library = self.fitLibrary` and `_jf.library_parent = getattr(self, '_library_parent', None)`. `reopenLibraryFit` sets `self._library_parent = id`, installs the fit as `self.jointFit = self.fit`, and resyncs the panel as `loadJointFit` does (reuse the shared tail of `loadJointFit`, factored into `_install_loaded_joint(spec, jf, report)` in Task 12 if not already). The resolve prompt is `QFileDialog.getOpenFileName` titled `'Locate moved file: <basename>'`.

- [ ] **Step 1: Write the failing tests** (extend `validate_jointfit_gui.py`, dialogs monkeypatched as the file already does)

```python
# G1 (T-G1)
win.openFitLibrary(path=os.path.join(tmp, 'g.jfits'))
win.run_joint_fit()                                   # existing helper sets up 2 datasets
check('G1 autosaved', len(win.fitLibrary.list(kind='autosaved')) == 1)
win.storeJointFit(name='kept', notes='n')
check('G1 stored', any(s.name == 'kept' and s.kind == 'saved' for s in win.fitLibrary.list()))
win.reopenLibraryFit('kept')
check('G1 reopened installed', win.jointFit is win.fit and win.fit.result is not None)
win.run_joint_fit()
check('G1 lineage', win.fitLibrary.get(newest_auto(win)).parent == id_of(win, 'kept'))
txt = captured(win.compareLibraryFits, names=['kept', newest_auto_name(win)])
check('G1 compare text', 'Sum d' in txt or 'not comparable' in txt)
txt = captured(win.showDatasetHistory, dataset=first_path(win), correlations=False)
check('G1 history text', 'chi2/n' in txt)
txt = captured(win.loadValuesFromEntry, id_or_name='kept', settings=False, dataset_map={})
check('G1 load values', 'copied' in txt and win.fit.result is None)
```

`captured(fn, **kw)` monkeypatches `_showLibraryText` to return the text.

- [ ] **Step 2: Run** `validate_jointfit_gui.py`. Expected: G1 FAIL (`openFitLibrary` missing).
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `validate_jointfit_gui.py` and `tests/recovered/test_gui_construct.py`. Expected: PASS, and no Qt-slot traceback (the harness counts them).
- [ ] **Step 5: Commit** `xmodfit.py validate_jointfit_gui.py`. Message: "WS3 T13: Fit library submenu (incl. Load values from) and autosave of GUI joint fits".

### Task 14: Real-file harness, docs, full suite

**Files:**
- Create: `validate_joint_library_real.py`
- Modify: `tests/run_all.py` (`REGISTRY`), `handoff/24-spec-ws3-library.md` (new `## 13. Implementation record`), `handoff/14-roadmap.md` (WS3 status), `handoff/20-spec-ws2-reporting.md` §13.7 (`#RescaleErrors` GUI item closed by WS3), `handoff/README.md` (index docs 24, 25), `handoff/01-joint-fit.md` (library pointer)

- [ ] **Step 1: Write** `validate_joint_library_real.py`. It locates the bilayer bundle and the TIM3 `d6`/`i2` files by the paths the bilayer skill and `Data/` use, and calls `tests.harness.skip('real data not found')` when absent. For each file it runs IO3 (reader vs `Data_Dialog`). For the TIM3 set it then builds a 2-dataset XLayersPDB joint fit and runs L2 (store/reopen) and L1 (reproduction). It records the `.npz` size per entry in its output, which is the number the user wants for the "full snapshot vs numbers only" revisit (spec §2).
- [ ] **Step 2: Register** it in `REGISTRY` as `{'external': 'bilayer bundle and TIM3 files', 'slow': True}`.
- [ ] **Step 3: Run** `tests/run_all.py` (full, in the background, about 33 min). Expected: all PASS. Re-run any TIMEOUT alone on an idle machine before calling it a failure (2026-12-02 baseline: two MCMC harnesses time out under CPU contention and pass alone).
- [ ] **Step 4: Write** the implementation record in spec 24 §13: commits, test ids per section, rulings, deviations, full-suite table, `.npz` sizes measured. Mark WS3 done in roadmap §WS3 and list what is left to WS4 (panel/presentation of §8).
- [ ] **Step 5: Commit** `validate_joint_library_real.py tests/run_all.py handoff/24-spec-ws3-library.md handoff/25-plan-ws3-library.md handoff/14-roadmap.md handoff/20-spec-ws2-reporting.md handoff/README.md handoff/01-joint-fit.md`. Message: "WS3 T14: record the implementation; real-file harness".
