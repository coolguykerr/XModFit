# Spec: WS3, the joint-fit library

**Written 2026-12-02. Status: approved by the user, 2026-12-02 (builder-checked).
Implemented 2026-12-03** by `25-plan-ws3-library.md`; the implementation record is §13, and
the amendments it made are marked "(amended in implementation, 2026-12-03)" where they
apply.

`14-roadmap.md` §WS3 sketched this workstream: a `FitRecord`, a `FitLibrary`, a folder
layout, and the done-when tests. This document settles what the roadmap left open, from a
design conversation with the user on 2026-12-02, and revises the roadmap where that
conversation changed the picture. **Where this document and the roadmap differ, this
document wins.**

Changes against the roadmap, in one place:

- **One library per project, not per dataset list.** A library is a folder the user
  chooses. It holds joint fits over any datasets. The roadmap's default location "next to
  the first dataset" is dropped (§5.1).
- **A joint fit is the primary object; it points at its data, never the reverse.** Nothing
  is filed under a dataset or under an individual fit (§4).
- **New: the per-dataset view** — one dataset followed across every stored joint fit that
  includes it, parameter by parameter (§7.2).
- **New: autosave**, with saved and autosaved entries always distinguishable (§6).
- **New: relative paths**, so a library can be zipped and handed to a collaborator (§5.3).
- **`.jpar` writing and reading become GUI-independent** and shared by the GUI, the
  library and scripts (§3). The roadmap assumed the existing GUI path.
- **Roadmap Decision 1 settled:** a folder of plain files (Approach A, §2).

## 1. Intent

A user fitting many datasets together runs many joint fits that differ in which parameters
are fixed, freed, shared or constrained, and in which datasets are included. Today the
program keeps one joint fit (`self.jointFit`) and the next fit overwrites it. Nothing lets
the user go back, see what changed, or ask whether the change was an improvement.

WS3 makes joint fits durable objects. Each one can be stored, listed, compared with others
without a refit, and **reopened as a live fit** — exactly as loading an individual fit's
`.par` restores that fit today. A reopened fit is also a **starting point**: the user
changes what is fixed or shared, or adds and drops datasets, fits again, and gets a new
entry while the original stays as it was.

The user's diagnostic aim, in their words: since the parameters are correlated, asking how
an individual dataset's membrane thicknesses change when the protein orientation differs
across two joint fits is a diagnostic both of the influence of the datasets and of model
performance. The per-dataset view (§7.2) exists for that.

**Users will primarily use the GUI, but scripts must work too** (user, 2026-12-02). Every
function in this document runs without the main window; the GUI calls the same functions.

## 2. Approaches considered (roadmap Decision 1)

**A. A library folder of plain files (chosen by the user, 2026-12-02).**

```
MyLibrary.jfits/
  index.json             one summary line per entry
  <id>.jpar              the restorable definition (a normal .jpar)
  <id>.result.json       scalars: values, stderrs, states, terms, diagnostics, key
  <id>.snapshot.npz      the numeric arrays of the WS2 snapshot
```

Readable and diff-able; every entry is still an ordinary `.jpar` that Load Joint Fit opens
even outside the library; a write touches one entry, so a crash cannot damage the others;
no new dependency. Cost: many small files, and the `.npz` is not human-readable.

**B. One HDF5 file per library** (`h5py` is already required for MCMC). One file to share,
compact. Rejected: opaque without tools, one bad write can damage the whole library, and
entries are not loadable `.jpar` files without an export step.

**C. SQLite.** Queryable, but overkill at tens to hundreds of entries, and opaque like B.
Dropped.

**What is stored (decided by the user, 2026-12-02): the full WS2 snapshot**, rebuilt
exactly on load, so every `joint_fit_stats` function runs on a stored entry exactly as on a
fresh fit. The alternative — only the finished numbers — is smaller but needs a stored field
per new comparison, and old entries could not answer new questions. **The user may revisit
this after testing** ("the option to cut to just the numbers later depending on how it goes
with testing"). §5.4 keeps that door open: the finished numbers are stored as well, in
`result.json`, so a later switch can drop the `.npz` without losing listing or comparison.

## 3. GUI-independent `.jpar` writing and reading

"It should not be dependent on the GUI for executing correctly and consistently" (user,
2026-12-02). Today `xmodfit.saveJointFit` / `loadJointFit` (`xmodfit.py:7718`, `:7776`)
build the file from the Joint Fit panel's `JointFitSpec` plus GUI widgets, and resolve
datasets against the GUI's Data list. `joint_fit_io.py` already holds the grammar and is
Qt-free.

### 3.1 New functions (Qt-free, in `joint_fit_io.py` unless noted)

```
JointSettings  (dataclass): fit_range, column_limits, fit_method, fit_scale,
                            fit_iterations, cov_mode, rescale_errors
jpar_text(spec, settings, base_dir=None) -> str
    # the full .jpar for a JointFitSpec; per-dataset blocks via dump_model
spec_from_jpar(text, base_dir, data=None, resolve=None) -> (spec, settings, data, report)
    # parse, resolve paths, read data files, rebuild models, rebuild share groups
spec_from_jointfit(jf, settings=None) -> (spec, settings)       # joint_fit_spec.py
    # for a JointFit a script built directly (no JointFitSpec exists)
```

- `jpar_text` is what `saveJointFit` does today, minus the widgets: the GUI fills a
  `JointSettings` from its widgets and calls `jpar_text`. The library calls it with the
  settings the fit actually ran with (§3.4).
- `spec_from_jpar` is what `loadJointFit` does today, minus the dialogs. `data`, when
  given, is the host's already-loaded `data` dict (the GUI passes `self.data`, so a loaded
  dataset is not read twice); missing datasets are read from disk by the data reader (§3.3).
  `resolve` is the moved-file callback (§5.3). `report` lists datasets loaded from disk,
  not found, and skipped, with reasons — the GUI turns it into today's message box.
  *(Amended in implementation, 2026-12-03.)* The signature as built is
  `spec_from_jpar(text, base_dir, data=None, resolve=None, classes=None, embedded=None,
  read_unmatched=True)`. `classes` maps a `#Function:` name to a class (scripts and tests);
  `embedded` carries the arrays of `#Embedded*` blocks; `read_unmatched=False` is the GUI's
  switch, under which a block whose file is not in the host's Data list is skipped before
  its model is built and nothing is read from disk for it. **Matching a block to a loaded
  dataset:** the full resolved path first; the unique-basename fallback applies **only when
  the named file does not exist on disk**. An existing file is the file meant, so it is
  never bound to a loaded namesake in another folder. This is a GUI behaviour change users
  will notice: before WS3, `_loaded_key_for_path` fell back to the basename
  unconditionally, so a `.jpar` naming `sub3/D.txt` could bind an already loaded
  `sub1/D.txt`; now the named file is read from disk instead. The GUI delegates to the same
  rule (`xmodfit._loaded_key_for_path` -> `joint_fit_io.loaded_key_for_path`).
- Model construction moves with it: `_build_joint_model` (`xmodfit.py:7664`) becomes a
  Qt-free `build_model(block)` in `joint_fit_io.py`, and `_category_of_func` and
  `_parse_fitrange` move too. The GUI methods become thin wrappers so other call sites keep
  working.
- `spec_from_jointfit(jf, sources=None, settings=None)` reconstructs a spec from a live
  `JointFit`. This is how a script-built fit becomes reopenable, so **every** entry can
  reopen, however it was made (user, 2026-12-02: "we need to be able to reopen as a live
  fit"). A `JointFit` keeps less than a spec (checked 2026-12-02,
  `Joint_Fit_Routines.py:262-276`): per objective only `name`, the model, `x`/`y`/`yerr`,
  `imin`/`imax`, a boolean `mask`, the `cov` object and `legacy_y`. So, per item:
  - **Datasets.** One `DatasetEntry` per objective, with the model instance.
  - **Data source.** `sources={name: path}` (optional) names a dataset's file.
    *(Amended in implementation, 2026-12-03.)* Three forms are accepted:
    `{name: path}`, `{name: (path, limit_text)}`, and the GUI's dict form
    `{name: {'path': str, 'limits': str | None, 'columns': dict | None, 'xrange': str |
    None}}`, every key optional. `columns` (the `x`/`y`/`yerr` column names the data was
    read from) is used to read the file back and becomes the entry's `#Columns=`; without
    it, a fit on a non-default error column would not reproduce its data and would be
    embedded. `xrange` (the model's x expression) becomes `#Xrange=`. The GUI builds this
    mapping (`_library_sources`) and sets it as `jf.library_sources` for autosave;
    `FitLibrary.add`/`autosave` take `sources=` too. Without `sources`,
    the name's path part is tried: strip a GUI `"<n><>"` prefix, and accept the path if the
    file exists and its data read by §3.3 equals the objective's `x`/`y`/`yerr`. Otherwise
    the dataset is **embedded** (§3.2 item 5). A legacy covariance with `replaces_y` is
    reopened from its file pair, never from the already-corrected `y`, whenever that pair
    is reachable. *(Amended in implementation, 2026-12-03.)* When it is not (R7), the
    entry embeds the corrected `y` together with the covariance, with a note, instead of
    being stored as not reopenable: the reopened fit reproduces the stored one exactly,
    but it fits the corrected `y` without its file provenance.
  - **Windows.** `fit_xmin, fit_xmax = x[imin], x[imax]`, at full precision. The requested
    bounds are not kept by `_set_ranges`; for sorted `x` (which `_window_indices` assumes),
    `x[imin]`/`x[imax]` reproduces the same indices. *(Amended in implementation,
    2026-12-03.)* For unsorted `x` or duplicate x values it may not:
    `spec_from_jointfit` checks `_window_indices(x, x[imin], x[imax]) == (imin, imax)` and,
    when that fails, stores the window by index (`spec.window_override`, written as
    `#WindowIndex=`, §3.2 item 8) with a note.
  - **Column limits.** These survive only as `mask`. When `sources` gives a file and limit
    text, it is used. Otherwise the boolean mask is **embedded** (§3.2 item 7).
  - **Covariance.** A `cov` whose `source` is a readable file becomes `cov_path`
    (plus `raw_path` for a `*_c_factors.txt`). An in-memory one (`'<in memory>'`, `'<dict>'`)
    is **embedded** in full, every row, not the snapshot's used-row subset (§3.2 item 7).
  - **Share groups.** Read off `param_map`: each master key with more than one
    `(idx, local_key)` is a group; its `bare` flag and name come from the master key.
  - **Priors and master-level expressions** (`set_priors`, `set_shared_expr`). These are
    written by new grammar lines (§3.2 item 6).

  Anything still not representable is reported, the entry is stored as **not reopenable:
  <reason>**, and it stays listable and comparable. This is a fallback for future
  `JointFit` features, not an expected path.

### 3.2 Grammar changes (backward compatible)

The parser already skips unknown `#` lines, so old files load in new code and new files in
old code.

1. **Full-precision windows.** `#FitRange=` is written with `repr(float)` instead of `'%g'`
   (`xmodfit.py:7751`). The key's window is `x[imin]`, `x[imax]` taken from the data, so
   `'%g'` changes the key only when rounding moves a bound across a data point. That is rare
   but possible, and full precision removes it.
2. **`#Columns=x:<col>;y:<col>;yerr:<col>`** per dataset: which file columns were used.
   The GUI records the choice in `self.plotColIndex[data_key]` but the `.jpar` never stored
   it; without it a headless reload can only guess the default columns. Absent → the
   reader's default (§3.3).
3. **`#RescaleErrors:`** is written by the GUI too (today it is dropped: spec 20 §13.7).
   This closes that WS4 item as a side effect of §3.1.
4. **Relative paths.** `#Dataset:`, `#Cov:`, `#Raw:` and a PDB `fname` fixed parameter may
   be relative. **Rule: a relative path in a `.jpar` resolves against the folder the `.jpar`
   is in.** This holds for library entries and standalone files alike.
5. **`#Embedded: <name>`** for a dataset that has no file (a script passed arrays directly):
   the block's data is in the entry's `.npz` (§5.4). A standalone `.jpar` with an embedded
   dataset cannot reopen it and says so.
6. **`#Priors:`** section (`<master_key>\t<mu>\t<sigma>`, one per line) and
   **`#SharedExpr:`** section (`<master_key>\t<expr>`). Both are applied after
   `build_master_params`. The GUI writes them once WS4 makes priors editable (roadmap WS4,
   "priors ... stored in `.jpar` and in library records"); until then they come from
   scripts.
7. **`#EmbeddedCov: <name>`** and **`#EmbeddedMask: <name>`** per dataset: the full
   `DatasetCovariance` or the full-length boolean mask is in the entry's `.npz`. The same
   standalone caveat as item 5 applies.
8. **`#WindowIndex=<imin>:<imax>`** per dataset *(amended in implementation,
   2026-12-03)*: the fit window as indices, written only when `x[imin]`/`x[imax]` would
   not reproduce them (unsorted or duplicate x, §3.1 Windows), and parsed into
   `spec.window_override`. It is needed so that a `.jpar` alone reopens the fit; old
   parsers skip it like every other new line.

Ordering note *(found in implementation)*: `#Priors:` and `#SharedExpr:` must precede the
first `#group` line of `#Shared:`, or the pre-WS3 parser reads their lines as share-group
endpoints. `jpar_text` writes them in that order (test IO2b).

### 3.3 Reading data files without the Data dialog

The GUI reads every data file through `Data_Dialog` (`Data_Dialog.py:498`, a `QDialog`).
`Data_Dialog.py` is upstream-owned and is **not** modified. A new Qt-free reader,
`read_data_file(path, columns=None) -> (curves, frame, meta)` in a new root module
`joint_data_io.py`, mirrors `Data_Dialog.readData`: the `#key=value` meta header,
`col_names` when present, the same delimiter sniffing, `Col_<i>` names otherwise; it
returns XModFit's `{curve: {'x','y','yerr'}}` shape plus the `DataFrame`, which the
column limits need (the mask is built from non-x columns).

The default column choice (when `#Columns=` is absent) is the one `Data_Dialog` makes when
it is accepted without edits. The builder must read `Data_Dialog.addPlots` to pin this, and
a test (§10, T-IO3) checks that the reader and `Data_Dialog` (offscreen) produce identical
arrays on every fixture under `tests/fixtures` and on the bilayer and TIM3 files.

Data the user edited inside the Data dialog (added rows, computed columns via
`expressions`) is not reproducible from the file. That case is caught, not fixed: the
data hash differs and the entry is flagged stale with the reason (§5.2).

### 3.4 What settings a stored fit records

The settings a fit **ran with**, from the `JointFit` (`_fit_scale`, `_fit_method`,
`covariance_mode`, `rescale_errors`/`rescale_inflate_only`, the scalar window from
`_fit_args`, and per-dataset windows as `x[imin]`/`x[imax]`). Not the GUI widgets at the
moment of storing, which the user may have changed since. `fit_iterations` and other
`perform_fit` keywords come from `_fit_args` where recorded.

## 4. Data model

A joint fit is the primary object and **points at its data**; nothing is filed under a
dataset or under an individual fit (user, 2026-12-02: "The arrow should point from the
joint fit to the individual fits, not the other way around"). Individual fits stay
separate; the existing joint-vs-individual comparison (`format_joint_vs_individuals`) looks
one up by dataset identity when the caller supplies it.

```
FitRecord
  id            uuid4 hex
  name          user-editable; autosaved entries get "autosave <date time>"
  kind          'saved' | 'autosaved'
  created       ISO 8601 local time with offset
  notes         str
  parent        id of the entry this fit was started from, or None   (§6.3)
  format        1
  datasets      list of DatasetRef, in fit order
  settings      JointSettings as run (§3.4)
  key           comparability_key(snapshot)                     (WS2 §4)
  params        {master_key: {value, stderr, vary, min, max, expr}}
  param_state   {master_key: 'free' | 'fixed' | 'shared(n)' | 'expr'}
  local_map     per dataset: {local_key: master_key}            (from param_map)
  result        method, scale, success, message, nfev, chisqr, redchi, ndata, nvarys,
                label (WS2 objective label), warnings
  terms         per_dataset_objective(snapshot)                 (WS2 §3.3)
  ic            information_criteria(snapshot)
  diagnostics   the WS2 diagnostics dict, when the fit computed one
  var_names, covar      (covar also in the .npz; JSON copy for the no-npz option)

DatasetRef
  path          relative to the library folder when possible (§5.3), else absolute
  embedded      bool (no file; data in the .npz)
  file_hash     sha1 over the full x, y, yerr read from the file (all rows)
  columns       the #Columns choice
  model_class, model_files (e.g. the PDB path, relative like path)
  display       short name for tables (WS2 short_names)
```

`file_hash` identifies a dataset **across** fits; it covers every row, so two fits with
different windows on the same file still match. `key.datasets[i].data_hash` (WS2) covers
only the active rows and is what comparability uses. Datasets are identified by
`(normalised path, file_hash)`, never by the session name: the `"<n><>path"` prefix is
volatile (`joint_fit_io.py` module docstring).

### 4.1 Dataset identity in the WS2 comparability key (a change to WS2)

WS2's `comparability_key` and `_first_difference` (`joint_fit_stats.py:582`, `:608`)
compare `SnapDataset.name`, the objective name. That is the volatile session key in the
GUI (`"<n><>path"`) and an arbitrary string in a script. A fit reopened in a new session,
moved or unzipped elsewhere would therefore be refused against its own stored entry.

**Change:** the key keeps `name` for messages only. Datasets are matched, in order, on
their content: `data_hash`, window, `index_hash`, covariance. The first-difference message
still names the dataset by its short name. The order rule stays: the same datasets in a
different order are reported as an order difference, detected by content. Two datasets
with identical data are interchangeable, so the content match loses nothing.

This touches `joint_fit_stats.py` and WS2's K-series tests. Those are updated, not
weakened: a name-only difference becomes comparable (a new check), and every other
refusal keeps its message.

`param_state` and `local_map` are what make "which parameters were fixed in this one" and
"what was d6's thickness in this one" table lookups, not reconstructions from two `.jpar`
files.

## 5. Storage

### 5.1 The library

```
FitLibrary(path=None)              # None: in memory only until save_as(path)
  .add(jf, name, notes='', kind='saved', parent=None) -> id
  .autosave(jf, parent=None) -> id
  .promote(id, name=None)          # autosaved -> saved
  .live(id, data=None, resolve=None) -> JointFit
  .spec(id, ...) -> (JointFitSpec, JointSettings)    # a starting point (§6.3)
  .get(id) -> FitRecord            .snapshot(id) -> JointSnapshot   (lazy)
  .list(kind=None) -> list[FitSummary]
  .update(id, name=None, notes=None)   .remove(id)
  .export(id, path, with_results=True)
  .compatible_with(id_or_key) -> list[id]      # whole-fit comparable (WS2 §4)
  .containing(dataset) -> list[id]             # entries that include a dataset (§7.2)
  .check_stale() -> {id: [reasons]}
  .relocate(old_prefix, new_prefix)            # moved files, all entries at once (§5.3)
```

*(Amended in implementation, 2026-12-03.)* The signatures as built:

```
FitLibrary(path=None, autosave_cap=50)
  .add(jf, name, notes='', kind='saved', parent=None, sources=None) -> id
  .autosave(jf, parent=None, sources=None) -> id
  .live(id, data=None, resolve=None, classes=None, relocate_all=True, with_spec=False)
      -> (JointFit | None, LoadReport)
      # with_spec=True (the GUI): (JointFit | None, LoadReport, JointFitSpec, JointSettings),
      # the spec being the one the fit was compiled from (its models are the fit's models)
  .spec(id, data=None, resolve=None, classes=None, relocate_all=True)
      -> (JointFitSpec, JointSettings, data, LoadReport)
```

`live` returns the report alongside the fit, because a reopen that degrades (§6.4 step 6)
or cannot compile at all (fit `None`, a model class gone) must say why. `sources` is the
`spec_from_jointfit` mapping (§3.1). `relocate_all=False` reports a found move without
applying it to the other entries. A move found while reopening rewrites a stored path only
if the file is absent under the old prefix and present under the new one, so files that
never moved are not rewritten; `relocate()` called directly stays a textual prefix
rewrite.

A library is a folder the user chooses, conventionally named `<something>.jfits`. One
library per project; it holds fits over any datasets (user, 2026-12-02). No default
location is imposed by the library itself; where the GUI puts it is WS4.

`index.json` holds one `FitSummary` per entry: id, name, kind, created, dataset displays
and refs, n free / n shared, chisqr, redchi, objective label, parent, stale reasons, and
per data file the `(mtime, size)` last hashed. It is a cache: if missing, unreadable or
older than an entry file, it is rebuilt by scanning `*.result.json`. Opening a library reads
only `index.json`; `result.json` loads on `get`, the `.npz` on `snapshot`.

Writes are atomic: write `<file>.tmp`, then `os.replace`. An entry's three files are
written `.npz`, `.jpar`, then `.result.json` last, so a crash leaves at worst an entry
without `result.json`, which the scanner ignores and reports. The index is rewritten after
the entry. A single writer is assumed (one GUI or one script per library at a time); this
is stated, not enforced.

### 5.2 Staleness

An entry is **stale** when any of its data files (or covariance or PDB file) no longer
matches: missing, or `file_hash` differs. `check_stale` re-hashes only files whose
`(mtime, size)` changed since the index last saw them.

- Stale entries are listed, marked, with the reason ("d6.rrf changed since this fit",
  "d6.rrf not found").
- Stale entries **can be compared with each other**: each carries its own snapshot, and two
  entries made on the same old data still share a key.
- A stale entry is **never compared with a fit on the current data**: the keys differ
  (`data_hash`), so WS2's `check_comparable` refuses, and the message names the dataset.
- Reopening a stale entry warns first and names the file that changed; it then reopens on
  the current data (it is a starting point; its stored numbers stay with the entry).

### 5.3 Paths and moved files

Paths are stored **relative to the library folder** so a library can be shared (user,
2026-12-02). A path on another drive (no relative form on Windows) is stored absolute, and
`list` marks the entry "not portable". `export` rewrites paths relative to the export
location.

On reopening, a file that is not where the entry says triggers the `resolve` callback with
the missing path; the GUI asks the user, a script passes a function or a mapping. A
resolved location is offered to `relocate` so **every** entry with the same old prefix is
fixed at once. The PDB template (`model_files`, the `fname` fixed parameter) is covered too:
roadmap review focus "Restoring a library record whose PDB template file has moved".

### 5.4 The snapshot on disk

`snapshot_to_files(snap) -> (json_dict, arrays)` and `snapshot_from_files(json_dict,
arrays) -> JointSnapshot`, in `joint_fit_library.py`:

- Every `np.ndarray` field of `JointSnapshot` and `SnapDataset` goes to the `.npz` under a
  stable name (`ds3/r`, `z_fit`, `covar`, …); scalars, strings, tuples and dicts go to
  JSON. JSON floats are written with `repr` so they round-trip exactly.
- `DatasetCovariance` (`covariance_core.py:52`) is written term by term: `x`, `sigma_meas`,
  `y`, `replaces_y` and each term's `cov` and `weights` to the `.npz`; `name`, `kind`,
  `labels`, `scope`, `provenance`, `source`, `loader`, `data_file` to JSON. Dense N×N terms
  are stored as they are; size is measured during testing (§2, the cut-down option).
- An embedded dataset (§3.2 item 5) also stores its full `x`, `y`, `yerr` (all rows).
- The `.npz` is written with `np.savez_compressed` and read with `allow_pickle=False`.

**Exactness requirement:** `snapshot_from_files(snapshot_to_files(s))` equals `s` field by
field, arrays bit-identical (§10, T-S1). Every WS2 function then gives identical output on
a reloaded snapshot (T-S2).

## 6. Getting fits into the library

### 6.1 Saved and autosaved (user, 2026-12-02: "Both is fine")

- **Autosaved:** every finished joint fit, from the GUI or a script, when a library is
  attached. Named `autosave <date time>`. The library keeps the most recent
  `autosave_cap` (default 50) autosaved entries and deletes older ones.
- **Saved:** `add(jf, name)` (the GUI's Store). Never deleted automatically.
- `promote(id)` turns an autosaved entry into a saved one (and gives it a name).
- **The two must always be distinguishable** (user): `kind` is in every summary, every
  table renderer has a kind column (`saved` / `auto`), and `list(kind=...)` filters.

### 6.2 The hook

`JointFit.library` (default `None`). At the end of `perform_fit`, after `_take_snapshot`
succeeds, if `library` is set the fit calls `library.autosave(self, parent=...)`. Any
failure becomes a run warning (`library autosave failed: …`) and never touches the fit
(error policy: degrade and report). The §5a invariant is untouched: this is after the fit,
not in `residual`. A fit whose snapshot failed is not autosaved, and the warning says so.

Storing reads only the snapshot and the live models (for `dump_model`), so it costs one
`.jpar` write plus the snapshot serialisation, with no model evaluation.

### 6.3 Starting points and lineage

`spec(id)` returns the entry's `JointFitSpec` and settings, with models carrying the stored
parameter values, for the user to edit (fix, free, share, unshare, add or drop datasets)
and compile. `live(id)` sets `jf.library_parent = id`; a fit compiled from `spec(id)`
carries it too, and the next `add`/`autosave` records it as `parent`. The original entry
is never modified by refitting. `parent` is shown in the table and lets a renderer show
"started from <name>".

### 6.4 Reopening (`live`)

**A reopened fit is ready to continue, including straight into MCMC, provided every
dataset was located and loaded** (user, 2026-12-02: "it would be nice to immediately
perform MCMC on a loaded joint fit, provided the data sets could be successfully located
and loaded in as well").

`live(id)` performs these steps in order:

1. `spec_from_jpar` → `compile` → `_set_ranges` with the stored windows.
2. Push the stored parameter values (from `result.json`, exact).
3. Restore the fit-time state the fit ended with: `rescale_s` / `rescale_info` when
   rescaling was on, and `covariance_mode`. Then build the Cholesky factor at the stored
   point (`_build_chol(fit_scale, model=(mode == 'model'))`), as `perform_fit` does after its
   last outer round.
   *(Amended in implementation, 2026-12-03.)* In `model` mode the factor is then rebuilt
   from the snapshot's stored `fit_intensity` (`JointFit._refactor_as_fitted`), not from
   the model at the stored point. `perform_fit`'s L lags the reported parameters by one
   outer round: the last least-squares round is scored under C from the previous round's
   intensities, so only that C reproduces the stored `z_fit` exactly (step 4). MCMC is
   unaffected: emcee rebuilds C at `result.params`, the stored point, as after a fresh
   fit (test L3). Without stored intensities of the right length, C at the stored point is
   kept.
4. **Reproduction check:** the residual at the stored parameters must equal the stored
   `z_fit` to 1e-10 relative.
5. **If every dataset (and covariance, and PDB file) was located and the check passes,**
   *(amended in implementation, 2026-12-03: an embedded dataset, covariance or mask counts
   as located, since it is stored in the entry and there is nothing to locate; R14)*
   attach a **stand-in result**: an `lmfit.minimizer.MinimizerResult` filled from the record
   (`params` with value, stderr, vary, bounds, expr; `chisqr`, `redchi`, `ndata`, `nvarys`,
   `nfev`, `method`, `success`, `message`, `var_names`, `covar`), with
   `_cov_stamp = jf._cov_data_stamp()` taken after step 3 and `_from_library = id`. With it,
   a `model`-mode MCMC freezes C at the stored fit exactly as after a fresh least-squares fit
   (`perform_fit`, `Joint_Fit_Routines.py:1515-1528`), with no fallback warning. The WS2
   functions that need a live result (diagnostics, LOO, `snapshot`) also work.
6. **Otherwise** (a dataset not located, the reproduction check failed, or anything in
   step 3 failed): `jf.result` stays `None`, as a GUI `.jpar` load does today (`_is_fitted`
   flag, `xmodfit.py:7867`). A warning names the reason and says a refit is needed before
   MCMC. The reproduction warning names the largest per-dataset discrepancy. This is a
   degrade-and-report case, not a refusal.

In every case, the stored snapshot is attached as `jf.last_snapshot` and the record as
`jf.library_record`. The stand-in result is recognisable (`_from_library`), so a report
can say "result restored from library entry <name>".

### 6.5 Starting values from another fit (added 2026-12-03, user)

The user wants to keep a feature of today's program: initialising a fit from another fit's
parameters. Today **Load Parameters** puts any `.par` onto the current dataset's model, and
**Load .par into Joint Fit** puts one `.par` onto every dataset with the same model. Both
stay unchanged. What the library adds is the same thing with any stored fit as the source.

This is **a separate function from reopening** (§6.4). Reopening replaces the current fit
with the stored one: datasets, sharing and values. **Load values from…** keeps the target's
datasets and its sharing/expression structure, and copies parameter values onto it.

```
ValueSource: datasets: list of (identity, display, model_class, {local_key: ParState}),
             shared: {local_key: ParState}           # masters with >1 endpoint
ParState:    value, vary, min, max, expr
values_from_entry(lib, id) / values_from_jpar(path) / values_from_par(path) -> ValueSource
apply_values(source, target, *, settings=False, dataset_map=None) -> ApplyReport
export_par(lib, id, dataset, path)                   # one dataset of an entry as a stock .par
```

- **Target:** a `JointFit`, a `JointFitSpec`, or one model instance (an individual fit).
- **What is copied: the user's choice** (user, 2026-12-03). With `settings=False` (values
  only, the default), only values are copied, and the target keeps its fixed/free choices,
  bounds and expressions. With `settings=True` (values plus settings), `vary`, `min`, `max`
  and `expr` are copied too, as today's Load Parameters does. A copied `expr` that names a
  parameter the target does not have is skipped and reported. Values only is the default
  because a starting point should not silently undo the target's constraints; this default
  is my call.
- **Matching, per target dataset:**
  1. The same dataset (identity = normalised path + `file_hash`, §4) in the source → its
     own values.
  2. Otherwise, `dataset_map={target_name: source identity or index}` names the source
     dataset to copy from. The GUI asks, with "leave untouched" as the default.
  3. Otherwise, no change, and the dataset is listed as unmatched.
- **Within a dataset:** parameters are matched by local key. Keys missing on either side
  (a different model or layer count) are skipped and listed, as Load .par into Joint Fit
  does. A dataset whose model class differs is still matched key by key, and the report
  says the classes differ.
- **Shared parameters in the target** (one master, several endpoints) take the value of
  the first matched endpoint, in target order. When matched endpoints disagree, the report
  lists the values, as the WS1 share-group check does. A source master shared over several
  datasets supplies its value to each matched endpoint.
- **Bounds.** A value outside the target's bounds (values only) is clipped by lmfit. The
  report says so and names the parameter, the value and the bounds.
- **Effect on the fit:** after applying values, the target has no fit result (the values
  are a starting point). A `JointFit` target is updated through `master_params` and
  `push_params`. A `JointFitSpec` target is updated on its models before `compile`.
- `ApplyReport`: copied `[(target, key, old, new)]`, skipped `[(target, key, reason)]`,
  unmatched datasets, clipped values, notes. `format_apply_report` renders it as ASCII.
- An entry's dataset can also be written as a stock `.par` (`export_par`), so the existing
  Load Parameters works on it unchanged.

## 7. Comparing

Comparisons read only stored snapshots and records: no model evaluation, no refit
(roadmap §3.2). They reuse WS2 throughout.

### 7.1 Whole fit against whole fit (kept from the roadmap)

- Two entries → `compare_fits(snap_a, snap_b)` and `format_comparison` (WS2 §5), refused
  with the differing field when the keys differ.
- Three or more → `format_library_table(lib, ids, reference)`: one row per entry, ranked by
  the calibrated Δ against the reference, with kind, name, date, n datasets, n free,
  n shared, χ²_red, objective label, stale flag, and a **differences** column against the
  reference read off `param_state` (e.g. `+fixed: d_wat; -shared: protins`). Incomparable
  entries are listed under the table with the reason, never ranked.
- `format_param_diff(lib, id_a, id_b)` *(amended in implementation, 2026-12-03: it takes
  the library and two entry ids, because lining rows up by dataset identity and model
  order needs each entry's `.jpar`, not only the records)*: master key by master key,
  value ± stderr and state side by side. Rows line up by `(dataset identity, local key)` (§7.2), so a parameter
  shared in one fit and per-dataset in the other still lines up.

### 7.2 One dataset across many joint fits (new; user, 2026-12-02)

"The comparison of whole vs. whole obviously should still be there but with the option to
fine grain and look at the performance of individual data sets within different joint
fits" (user). The primary content is **how the dataset's parameters changed, both shared
and fit** (user).

```
dataset_history(lib, dataset, ids=None, correlations=False) -> DatasetHistory
format_dataset_history(h) -> str
```

- `dataset` is a path or a `DatasetRef`; entries are found by `containing` (identity =
  normalised path + `file_hash`).
- **One column per entry** that includes the dataset, **one row per parameter of that
  dataset's model**, by the dataset's **local** key: a shared `theta` appears in the row
  `theta`, whatever its master key (`__g0_theta`, …) is in that fit. Lookup is via
  `local_map`. When fits use different models for the dataset (e.g. different layer
  counts), rows are the union and missing cells are blank.
- Each cell: value ± stderr and the state in that fit (`free`, `fixed`, `shared(n)`,
  `expr`).
- A **quality row**: the dataset's own per-dataset term, χ²/n from the marginal split
  (`DatasetTerm.chi2_per_point`), which depends only on that dataset's rows and so is
  meaningful across fits with different dataset lists.
- **Comparability per dataset**, not per fit: an entry's column is comparable only if this
  dataset has the same `data_hash`, window, `index_hash`, covariance and fit scale and the
  same rescale setting as in the reference column. Columns that differ are shown but marked
  `not comparable here: <reason>`; their quality row is blanked. Parameter values are always
  shown (they are what the user is reading), with the mark.
- **Correlations are offered, never in the default view** (user, 2026-12-02).
  `correlations=True` adds, per entry, the correlation from that fit's `covar` between each
  of the dataset's free parameters and each shared parameter it participates in, flagged
  above |0.9|. This is what tells a parameter that moved because the data pulled it from one
  that slid along a soft direction.

## 8. What WS3 changes in the GUI, and what waits for WS4

**Rule (user, 2026-12-02):** "Any changes to the GUI required by the functionality being
introduced or modified in WS3 should be done in WS3", as minimally as possible. "WS4 is
meant to handle the organization of the GUI, the presentation, not the functionality."
So WS3 makes every library function reachable from the GUI, using the plainest existing
widgets. WS4 later decides where these controls live and how the results look.

WS3 GUI changes, all in `xmodfit.py` *(amended in implementation, 2026-12-03: the
library actions below live in `joint_fit_library_gui.py`, a mixin `XModFit` inherits,
so `xmodfit.py` carries only the hookup; R24)*:

- **Save / Load Joint Fit** become thin wrappers over `jpar_text` / `spec_from_jpar`, with
  their dialogs and messages unchanged. Behaviour visible to the user: windows saved at full
  precision; `#Columns=` written from `self.plotColIndex`; `#RescaleErrors:` written and,
  on load, applied to the spec (`jpar_rescale`, which `loadJointFit` never called); relative
  paths accepted. *(Amended in implementation, 2026-12-03.)* Also visible: a `.jpar`
  dataset is bound to a loaded namesake by basename only when the named file is missing
  (§3.1); the load message gains "Skipped" and "Notes" sections; after "Yes" to loading
  missing datasets, a file still missing (data, covariance or raw file) opens a file
  dialog; after "No", the unloaded datasets are dropped from the spec and their priors
  pruned, with a note.
- **A "Fit library" submenu**, added to the menu that holds Save/Load Joint Fit, with these
  actions:
  - **New / Open library…**: a folder dialog. The session holds one `FitLibrary`, and the
    last folder is remembered in the existing settings mechanism.
  - **Store current joint fit…**: a name and notes via `QInputDialog`; calls `add`.
  - **Library contents…**: a plain read-only text dialog showing `format_library_table`.
    The user selects entries by typing names or ids in a `QInputDialog` for the actions
    below.
  - **Reopen…**: calls `live` with the GUI's `self.data` and a `resolve` callback that asks
    for a moved file with `QFileDialog`. The result is installed as `self.jointFit`/`self.fit`
    and the Joint Fit panel is resynchronised, as `loadJointFit` does.
  - **Compare…**: two or more entries; the text of `format_comparison` or
    `format_library_table`, in the same text dialog.
  - **Dataset history…**: pick a dataset from the currently loaded ones; shows
    `format_dataset_history`, with a "show correlations" checkbox in the dialog.
  - **Promote / Rename / Notes / Remove / Export…** via `QInputDialog` / `QFileDialog`.
  - **Load values from library entry…** and **Load values from file (.jpar / .par)…** (§6.5),
    onto the current joint fit, or onto the current individual fit when no joint fit is
    active. Each asks "values only" or "values plus settings" (default values only) and, for
    target datasets the source does not contain, which source dataset to copy from
    (default: leave untouched). The `ApplyReport` text is shown in the same text dialog.
    The tables are refreshed as after today's Load Parameters.
  - **Export dataset as .par…**: `export_par` for one dataset of an entry.
- **Autosave of GUI fits:** `run_joint_fit` compiles a fresh `JointFit` every run, so it
  sets `jf.library = self.fitLibrary` (when one is open) and `jf.library_parent` (when the
  fit was reopened from an entry) right after compiling. Nothing else in `run_joint_fit`
  changes.
- **Panel resync after reopening** reuses `loadJointFit`'s existing code path.

Left to **WS4**: a library panel or table widget, column layout, sorting, multi-select,
colour for autosaved rows, structured (non-text) views of comparisons and of the dataset
history, and folding these menu actions into the redesigned panels. The GUI rescale
control and the comparison-panel swap stay WS4 items from WS2: neither is needed by WS3's
functionality.

## 9. Where the code goes

- `joint_fit_library.py` (new, root, Qt-free): `FitRecord`, `DatasetRef`, `FitLibrary`,
  snapshot serialisation.
- `joint_fit_compare.py` (new, root, Qt-free) *(amended in implementation, 2026-12-03:
  split out when `joint_fit_library.py` passed 1400 lines)*: `format_library_table`,
  `format_param_diff`, `DatasetHistory`, `dataset_history`, `format_dataset_history`.
  They are re-exported from `joint_fit_library`, so `jlib.format_library_table` works as
  the plan wrote it.
- `joint_data_io.py` (new, root, Qt-free): `read_data_file`, `file_hash`.
- `joint_fit_values.py` (new, root, Qt-free): `ValueSource`, `ParState`, `values_from_*`,
  `apply_values`, `ApplyReport`, `format_apply_report`, `export_par` (§6.5).
- `joint_fit_io.py`: `JointSettings`, `jpar_text`, `spec_from_jpar`, `build_model`,
  grammar items of §3.2.
- `joint_fit_spec.py`: `spec_from_jointfit`.
- `Joint_Fit_Routines.py`: the `library` attribute and the autosave hook (§6.2), the
  `library_parent` attribute, and applying `#Priors:` / `#SharedExpr:` through the existing
  `set_priors` / `set_shared_expr`, and the fit-state restore of §6.4 (a small
  `restore_from_record(record, snapshot)` method building the stand-in result).
- `joint_fit_stats.py`: the content-based dataset match in the key (§4.1) only.
- `xmodfit.py`: §8 only.
- `joint_fit_library_gui.py` (new, root, GUI) *(amended in implementation, 2026-12-03,
  final review M1)*: the File > Fit library slots and helpers of §8 as
  `FitLibraryGuiMixin`, which `XModFit` inherits; `xmodfit.py` keeps only the hookup
  (R24).
- Not touched: `Data_Dialog.py`, `Fit_Routines.py` (upstream-owned), anything in
  `Functions/<category>/` (rule 1), `julia/bakeoff/`.

**Forward compatibility (user, 2026-12-03):** XModFit will later move to current Python
and packages. Everything WS3 adds must run unchanged on today's environment (Python 3.9,
numpy 1.21, pandas 1.4, lmfit 1.0, PyQt5) and on current releases. The library's file
formats must not depend on the Python version. The concrete rules are in the plan's
Global Constraints ("Forward compatibility").

"Qt-free" here means no widgets and no dialogs. Models and `JointFit` are `QObject`s, so a
script still creates an offscreen `QApplication`, as every harness does today.

## 10. Testing

New harness `validate_joint_library.py` (auto-discovered by `tests/run_all.py`). Every test
must be shown to fail when its feature is reverted.

**Fixtures are generated, not found.** `tests/fixtures` today holds one data-like file and
no `.jpar`. The harness writes its own data files in each format `Data_Dialog.readData`
handles (meta header with and without `col_names`; tab, comma and space delimiters; 2 and
3 columns), its own `.jpar` files in each form the code has written (`'%g'` windows, no
`#Columns=`, absolute paths, with and without `#CovMode:`), and its own covariance
sidecars. These go to a temp folder. Checks against real files (the bilayer and TIM3 data)
live in a separate `validate_joint_library_real.py`, registered `external` in
`tests/run_all.py` so it SKIPs (exit 77) when the files are absent.

- **T-IO1** `.jpar` round trip: `spec_from_jpar(jpar_text(spec))` reproduces datasets,
  models' parameter values (bit-identical), windows (exact), column limits, share groups,
  covariance paths, settings including `#RescaleErrors:`.
- **T-IO2** old `.jpar` files (each fixture form in use today, incl. `'%g'` windows, no
  `#Columns=`, absolute paths) load in the new code; a new `.jpar` loads in the old parser
  with the new lines ignored.
- **T-IO3** `read_data_file` against `Data_Dialog` offscreen: identical `x`, `y`, `yerr`
  on every generated data file (and on the real files in the external harness).
- **T-IO4** `spec_from_jointfit` on a script-built fit with a subset share group, a bare
  group, a fixed parameter, a master-level `expr`, priors, a file covariance, an in-memory
  covariance and a mask-only column limit: the compiled spec reproduces `param_map`,
  `master_params` (incl. expr), `_priors`, masks and covariances.
- **T-K1** (WS2 key change, §4.1): the same fit under two different session names is
  comparable; every existing K-series refusal still refuses with its message.
- **T-IO5** the GUI wrappers (`validate_jointfit_gui.py` extended): save → load through
  the GUI gives the same `.jpar` text as `jpar_text`.
- **T-S1** snapshot round trip, arrays bit-identical, for: Linear no cov; Linear + cov
  `data`; Log + cov `model` (dense term); rescaled; emcee label; aborted label.
- **T-S2** every WS2 renderer (`format_comparison`, `per_dataset_objective`,
  `information_criteria`, the diagnostics text) gives identical output on the reloaded
  snapshot.
- **T-L1** `live(id)` reproduces `master_params` and the spec, and its residual at the
  stored parameters equals the stored `z_fit` (1e-10 relative).
- **T-L3** reopen a `model`-mode covariance fit and run a short emcee: no "needs a prior
  fit" fallback warning, and C is frozen at the stored point (the same L as after the
  original fit). Repeat with one dataset missing and `resolve` declining: `result` is
  None, the warning says a refit is needed, and MCMC falls back with today's warning.
  Repeat with rescaling on: `rescale_s` restored.
- **T-G1** (GUI, extending `validate_jointfit_gui.py`, offscreen with dialogs
  monkeypatched): open library → run a joint fit → it is autosaved → store → reopen →
  compare → dataset history. Each action produces its text and leaves `self.jointFit` as
  specified.
- **T-L2** store → close → reopen the library from disk → identical records and summaries;
  `index.json` deleted → rebuilt identically; a half-written entry (no `result.json`) is
  ignored and reported.
- **T-St1** edit a data file → `check_stale` flags exactly the entries using it, names the
  file; comparison against a fresh fit is refused naming the dataset; two stale entries still
  compare.
- **T-St2** move a data file and the PDB template → `live` calls `resolve`; `relocate` fixes
  all entries; a library zipped and unpacked elsewhere opens with no prompt (relative paths).
- **T-C1** a known `compare_fits` result (WS2 M-series fixture) reproduced from reloaded
  snapshots with the model evaluation counter at zero.
- **T-C2** `format_library_table` ranks, lists incomparable entries with reasons, shows
  the differences column and the kind column.
- **T-D1** `dataset_history`: three fits containing the same dataset with different
  dataset lists and sharing (shared `theta` in one, per-dataset in another, fixed in a
  third): rows line up by local key, states correct, quality row blank where the dataset's
  window differs, correlations absent unless asked and correct when asked.
- **T-A1** autosave: the hook stores every finished fit; the cap removes the oldest
  autosaved entries and never a saved one; a raising library turns into a run warning with
  the fit result unchanged; `promote` works; `parent` recorded through `live`/`spec`.
- **T-V1** values only: a 3-dataset entry → a 4-dataset joint fit with different sharing
  and one fixed parameter. Matched datasets get their values; the new dataset stays
  untouched unless `dataset_map` names a source; fixed/free, bounds and expressions are
  unchanged; the target's sharing is unchanged.
- **T-V2** values plus settings: `vary`/`min`/`max` copied; an `expr` naming a missing
  parameter is skipped and reported.
- **T-V3** onto an individual fit (one model instance) from an entry's dataset, and via
  `export_par` → today's Load Parameters gives the same values.
- **T-V4** a shared target master with disagreeing matched endpoints: first value taken,
  disagreement reported; a clipped value reported; a different layer count: missing keys
  listed.
- **T-E1** an embedded (no-file) dataset round-trips through the library; a standalone
  export of it says it cannot reopen that dataset.

The full `tests/run_all.py` stays green.

## 11. Left to the builder

- The exact `.npz` array names and JSON layout, provided the format carries `format: 1`.
- Table widths and column order in the renderers, within the content of §7.
- Whether `FitSummary` is a dataclass or a dict.
- How `check_stale` batches file reads.
- How the moved-file prompt text reads in the GUI.

## 12. Calls made in this document (for the user to check)

1. *(Superseded by the user's ruling, §8.)* The GUI gets the library functionality in
   WS3, through a menu and plain dialogs; the panel and presentation are WS4. The choice of
   menu and plain text dialogs is my call.
2. Relative paths in a `.jpar` resolve against the `.jpar`'s own folder, for standalone
   files too (§3.2.4).
3. `#Columns=` added to the grammar; without it, the reader's default column choice is used
   (§3.2.2, §3.3).
4. A dataset with no file is embedded in the entry's `.npz` (§3.2.5, §5.4).
5. Autosave cap 50, oldest-first deletion, saved entries never deleted (§6.1).
6. Reopening a stale entry warns and proceeds on the current data (§5.2).
7. `live` returns a fit with no `result` (as a GUI `.jpar` load does); diagnostics and LOO
   need a refit (§6.4).
8. `parent` lineage recorded (§6.3); not requested, but cheap and it answers "what did I
   start this from".
9. The per-dataset quality row uses the marginal χ²/n, the only per-dataset number that
   means the same thing across fits with different dataset lists (§7.2).
10. Single writer per library, stated not enforced (§5.1).
11. WS2's comparability key matches datasets by content, not by name (§4.1). Without this,
    a reopened or moved fit is refused against its own stored entry.
12. Script-only features (priors, master expressions, in-memory covariances, mask-only
    limits) are made reopenable by new grammar lines and embedding (§3.1, §3.2 items 6–7),
    rather than by marking such entries compare-only.
13. Test fixtures are generated by the harness; real-file checks are a separate
    harness that skips when the files are absent (§10).

14. The stand-in result is an `lmfit` `MinimizerResult` filled from the record, attached
    only when every file was located and the reproduction check passes (§6.4).
15. "Load values from…" defaults to values only; values plus settings is the option
    (§6.5). The user asked for the choice; the default is my call.
16. Unmatched target datasets are left untouched unless the user names a source dataset
    (§6.5).

Answered by the user after the builder check (2026-12-02): a reopened fit goes straight
into MCMC when its data are located (§6.4). WS3 makes every new function reachable from the
GUI, minimally; WS4 is presentation only (§8).

## 13. Implementation record

Implemented 2026-12-03 by `25-plan-ws3-library.md`, commits `720d2b0` to `4b20423` (the
Task 14 record), then the final-review fix wave `139486d` to `9ecafba` and its docs commit
(§13.9), on `develop` (nothing pushed). Each task had a review; nine needed one fix round,
and none needed a second. New modules (repo root, Qt-free): `joint_data_io.py`,
`joint_fit_library.py`, `joint_fit_compare.py`, `joint_fit_values.py`; and, since the fix
wave, `joint_fit_library_gui.py` (the GUI library actions, R24). Changed:
`joint_fit_io.py`, `joint_fit_spec.py`, `joint_fit_stats.py` (§4.1 only),
`Joint_Fit_Routines.py`, `xmodfit.py` (§8 only). Harnesses: `validate_joint_library.py`
(new), `validate_jointfit_gui.py` (sections IO5, G1), `validate_joint_library_real.py`
(new, real files), `tests/run_all.py` (registry entry). Not touched: `Data_Dialog.py`,
`Fit_Routines.py`, `Functions/<category>/*`, `julia/bakeoff/*`.

### 13.1 Commits

- `720d2b0` docs: this spec and plan 25.
- `3153bd6` T1: Qt-free data-file reader matching `Data_Dialog`.
- `cea2eaf` T2: GUI-independent `.jpar` writing and reading. `8c96dd6` fix 1: guarded
  shared expressions, models kept when saved values fail to apply, safer path matching.
- `20fec00` T3: reconstruct a spec from a script-built `JointFit`. `6da100d` fix 1: copy
  the fitted models, unique labels, `#WindowIndex=`.
- `f271b02` T4: the comparability key matches datasets by content, not session name.
- `6d7af0e` T5: exact snapshot serialisation (JSON + `.npz`).
- `b51523b` T6: `FitLibrary` storage core. `019d4a1` fix 1: `save_as` keeps state on
  failure, the index write degrades.
- `1338b98` T7: reopen a stored fit live, ready for MCMC; moved files. `c76f31e` fix 1:
  guarded relocation on reopen, nothing written on a failed reopen.
- `b5ca05a` T8: staleness. `38811a0` fix 1: stamps follow the record, reasons name the
  dataset display.
- `75123b4` T9: autosave hook after the report.
- `8797e53` T10: comparisons and the per-dataset view. `84f8e7f` fix 1: a fixed shared
  parameter is a difference; pairing by window.
- `9d0ba84` T11: starting values from another fit. `14ab66f` fix 1: expressions translated
  to the target's names; per-endpoint groups.
- `8add1f0` T12: GUI Save/Load Joint Fit on the shared `.jpar` code. `642445d` fix 1:
  declined files are not read; the save x expression is a stand-in; the covariance sidecar
  is asked for once.
- `040156b` T13: **File > Fit library** submenu (incl. Load values from) and autosave of GUI
  joint fits. `9c428e4` fix 1: reopen shares the fit's models; lineage per library; a
  failed reopen tidies up.
- `4b20423` T14: `validate_joint_library_real.py`, its registry entry, the docs.
- Final fix wave (§13.9): `139486d` I1, `1b75357` M1, `b728834` C1/I2/I4/M5, `14adf9a` I3,
  `9ecafba` the real-file harness on a partial bundle, then the docs commit with this
  record.

`93223a6` (spec 27, LSS_Reader2 status) is another session's docs commit interleaved on
`develop`; it is not WS3.

### 13.2 Tests

`validate_joint_library.py`, by section (the test ids of §10, with the extra cases each task
added):

| Section | Task | Tests |
|---|---|---|
| IO-a | T1 | IO3 (reader vs `Data_Dialog` on 5 generated formats), IO3b (columns, mask), IO3c (hash) |
| IO-b | T2 | IO1, IO1b (compile), IO1c (columns, embedded), IO1d (same basename, review focus 3), IO1e (`build_model`); IO2 (old files), IO2b (new file, old parser), IO2c (CRLF, review focus 4), IO2d (moved files), IO2e (reader column errors) |
| IO-c | T3 | IO4, IO4b (file-backed, `sources`, legacy covariance), IO4c (unsorted x, review focus 1), IO4d (`remove_dataset` prunes priors), IO4e (the same file twice) |
| K | T4 | K1 (names ignored), K1b (every refusal kept) |
| S | T5 | S0 (the six cases differ), S1 (round trip, bit-identical), S2 (renderers identical) |
| L-a, E | T6 | L2, L2b (half-written), L2c (update / remove / promote / export), L2d (other drive, review focus 2), L2e (failures degrade); E1 (embedded); A1b (cap) |
| L-b | T7 | L1 (live reproduces), L1d (model class gone, review focus 5), L3 (MCMC after reopen); St2 (moved and zipped) |
| St | T8 | St1, St1b (other files), St1c (relocate and names), St2b (partial move) |
| A | T9 | A1 (autosave hook, bit-identity with no library, lineage) |
| C, D | T10 | C1 (compare from snapshots, zero model evaluations), C2 (table), C3 (fix round 1); D1, D1b (same file twice) |
| V | T11 | V1 (values only), V2 (with settings), V3 (individual fit, `export_par`), V4 (edge cases), V5 (fix round 1) |
| F | final fix wave | F1 (moved project: a covariance refit comparable with its entry; I1), F2 (adding an unrefitted reopened fit; M5), F3 (`spec_from_jpar(host_columns=)`; C1) |

`validate_jointfit_gui.py`: IO5 (T12, GUI Save/Load on `jpar_text` / `spec_from_jpar`,
§10 T-IO5; since the fix wave it checks absolute paths and that a relative-path file still
loads, I3), G1 (T13, the submenu end to end, §10 T-G1) and G2 (the fix wave: a fit on a
non-default error column reopened in a fresh window, Store of an unrefitted reopen, MCMC
autosave, lineage, Load Joint Fit with `#Columns=`), plus a check that a GUI fit with no
library open has no library, parent or sources.

`validate_joint_library_real.py` (T14, registered `external`, `slow`): IO3 on the TIM3
files in `Data/` (2 tracked files plus 1 optional, `n1_tim3_1500_raw_test.txt`, which is
untracked and used only when present) and on the 17 corrected bilayer files (a partial
bundle skips the bilayer parts with a note, since the final fix wave); a 2-dataset XLayersPDB
TIM3 fit (shared pose, a 20-evaluation leastsq: the point is store/reopen/reproduce, not
convergence) stored without and with an embedded covariance, and the 17 bilayer files in
one XLayers fit, each through L2 (entry files, relative paths, reopen from disk identical,
not stale) and L1 (`live` reproduces `z_fit` to 1e-10 and restores the result). 169 checks,
about 12 s. Revert evidence: `JointFit.restore_from_record` stubbed out fails "L1 result
restored" and "L1 residual reproduces" (0.212); `.npz` arrays written as float32 fail "L2
snapshot identical after reopen" and the reproduction check (3.4e-8).

Check counts in the full-suite run of §13.7: `validate_joint_library.py` 780,
`validate_jointfit_gui.py` 142, `validate_joint_library_real.py` 169,
`validate_joint_stats.py` 304.

### 13.3 Rulings (made during implementation)

- **R0.** Work on `develop` directly with explicit-path commits, as WS0-WS2 did; another
  session commits docs in the same checkout.
- **R1.** (T1) A comma-delimited file with no `col_names`: `Data_Dialog` itself raises on it
  (an upstream bug; the dialog is untouched). The reader parses it; the test compares it with
  `genfromtxt`.
- **R2.** (T2) The pre-WS3 `parse_jpar` frozen in the harness is a format fixture, not
  duplicated logic.
- **R3.** (T2) The unique-basename fallback applies only when the named file does not exist
  (§3.1 amendment). The GUI adopted the same rule in T12.
- **R4.** (T2) `build_model` raises `ModelBuildError` when the class cannot be found,
  imported or constructed; when only the saved values fail to apply, the model is kept and a
  note goes to `LoadReport.notes`. The GUI wrapper catches the error and keeps today's
  message.
- **R5.** (T2) Shared expressions that are stale or invalid are dropped with a build-time
  `jf.warnings` entry (after a name pre-check allowing masters, numpy names and builtins),
  not printed.
- **R6.** (T3) Bare share-group rule: the master key equals the local key.
- **R7.** (T3) A legacy `replaces_y` covariance with no reachable file pair is embedded as
  `y_corr` + covariance with a note, rather than marking the entry not reopenable.
- **R8.** (T3) `#WindowIndex=` joins the grammar (§3.2 item 8).
- **R9.** (T3) The returned spec's models do not alias the caller's (params, `__mpar__` and
  scalars copied, heavy model data shared).
- **R10.** (T3) `JointFitSpec.remove_dataset` drops priors and shared expressions naming
  the removed dataset's masters, with a note.
- **R11.** (T5) Non-finite floats are written as bare `NaN`/`Infinity` (Python's `json`
  default); library files are read only by this code.
- **R12.** (T6, T9) The autosave call runs after `_report` at both `perform_fit` return
  points, not inside `_take_snapshot`, so records carry the diagnostics.
- **R13.** (T6, T13) `sources` gains the dict form (§3.1 amendment), so GUI fits with
  non-default columns reopen.
- **R14.** (T7) Embedded data and covariances count as "located" for `live`'s complete flag
  (§6.4 step 5): they are in the entry.
- **R15.** (T7) A move found while reopening rewrites a stored path only if the file is
  absent under the old prefix and present under the new one; `relocate()` stays textual.
- **R16.** (T7) Model-mode C is rebuilt from the snapshot's stored `fit_intensity` (§6.4
  step 3 amendment).
- **R17.** (T8) `joint_fit_library.py` passed 1400 lines; T10's comparisons went to
  `joint_fit_compare.py` (§9 amendment), re-exported.
- **R18.** (T10) Extra difference kinds (`~shared`, `+param`/`-param`), Delta and z columns
  in the library table, extra `DatasetHistory` fields: within §7.1/§7.2 content.
- **R19.** (T12) The 3-line `joint_fit_io.py` change in T12 (a moved file that is already
  loaded keeps its Data-list key) is in scope. `spec_from_jpar(read_unmatched=False)` is
  the GUI's switch: declined or unloaded blocks are skipped before `build_model`.
- **R20.** (T13) `joint_fit_values._match` uses `ValueSource.columns`, a consequence of
  R13: once `DatasetRef.columns` was filled, a dataset fitted on a non-default error column
  was no longer identity-matched. `fitLibrary` / `_library_parent` are class attributes on
  `XModFit` (immutable defaults), to avoid touching upstream's `__init__`. (Since the
  final fix wave they are class attributes of `FitLibraryGuiMixin`, R24.)
- **R21.** (T7, T9) `compile` does not copy `spec.library_parent` in T7; T9 does it
  (`spec.library_parent` -> `jf.library_parent`), because lineage is T9's test. `add()`
  defaulting `parent` to `jf.library_parent` is spec 6.3's "the next add/autosave records
  it".
- **R22.** (final review I3) GUI **Save Joint Fit** writes absolute paths again, as
  before WS3; relative paths are written only inside library entries and by `export`.
  Load still accepts relative paths. Reason: §3.2 and §8 say relative paths are
  "accepted", the plan requires backward compatibility both ways, and a pre-WS3 build
  cannot resolve a relative path; the user's relative-path requirement is for shared
  libraries. Cost if wrong: a standalone `.jpar` is not portable (`export` is).
- **R23.** (final review M5) Storing a reopened fit that has not been refitted does not
  duplicate the entry. The GUI's Store says "already stored as <name> (<id>)"; a script's
  `FitLibrary.add` returns the existing id and puts the same sentence in `problems`
  (chosen over raising, so autosave-style callers never fail). Detected by
  `FitLibrary.stored_as(jf)`: `jf.result._from_library` is an entry of this library and
  `jf.last_snapshot` equals that entry's snapshot (`snapshots_equal`).
- **R24.** (final review M1) The GUI library block moves out of `xmodfit.py` into the root
  module `joint_fit_library_gui.py`, as `FitLibraryGuiMixin`, which `XModFit` inherits
  (CLAUDE.md: minimal intrusion into an upstream-shared file). The mixin has no
  `__init__` and no class-level Qt objects; `QMessageBox` / `QFileDialog` are looked up on
  the `xmodfit` module at call time, so test stand-ins apply as before.
- **R25.** (final review I4) The lineage parent of a GUI fit is kept only while the Joint
  Fit panel holds the datasets the entry was reopened with (the same Data-list keys, in
  order); otherwise it is dropped from the window, the current joint fit and the panel
  spec (`_current_library_parent`). The smaller of the two changes offered.
- **R26.** (final review C1) A host dataset read on other columns than a block's
  `#Columns=` is never bound silently: `spec_from_jpar(host_columns=)` binds another copy
  of the same file on the stored columns, else skips the block with the reason
  (`read_unmatched=False`) or reads the file on the stored columns with a note. The GUI
  reopen loads a second copy on the stored columns when the file is in the Data list on
  other columns; Load Joint Fit skips such a dataset and says why.

### 13.4 Amendments to this spec and deviations from the plan

Written into the sections above, each marked "(amended in implementation, 2026-12-03)":

1. **§6.4 step 3:** model-mode C is rebuilt from the snapshot's stored `fit_intensity`,
   because `perform_fit`'s L lags the reported parameters by one outer round (R16).
2. **§7.1:** `format_param_diff(lib, id_a, id_b)`, not `(rec_a, rec_b)`.
3. **§3.2 item 8:** `#WindowIndex=<imin>:<imax>` in the grammar list (R8), plus the
   ordering note on `#Priors:` / `#SharedExpr:` before the first `#group`.
4. **§3.1:** the `sources` dict form (R13).
5. **§5.1:** `live(..., with_spec=False)` returns `(jf | None, report)`, and
   `(jf, report, spec, settings)` with `with_spec=True`; the other signatures as built.
6. **§9:** `joint_fit_compare.py` is a module (R17).
7. **§3.1, §8:** basename matching only when the named file is missing (R3). **Users will
   notice this:** a `.jpar` that names an existing file now loads that file, even when a
   file of the same name from another folder is already in the Data list.
8. **§3.1:** a legacy `replaces_y` covariance without a reachable file pair is embedded
   (R7), not "always reopened from its file pair".
9. **§6.4 step 5:** embedded data, covariances and masks count as located (R14).
10. **§8, §9:** the GUI library actions are in `joint_fit_library_gui.py` (R24).

Other deviations:

- `category_of_func` gained a module-folder fallback (T2; benign).
- `set_emcee_minimizer` falls back to `master_params` when there is no result (T7). This
  fixed a pre-existing `AttributeError` on the "needs a prior fit" path.
- An absolute PDB `fname` is stored library-relative (T7).
- L3 uses 3 datasets, because of emcee's walker floor (T7).
- The GUI load message gains "Skipped" and "Notes" sections; after "Yes", a still-missing
  data, covariance or raw file opens a file dialog; after "No", the declined datasets leave
  the spec, their priors pruned with a note (T12).
- `blank category` in a `.jpar` block no longer falls back to the GUI's current category
  (T12); `category_of_func` finds it.
- T13's text dialog is non-modal.
- T13's commit message says 54 new checks; the number is 49.

### 13.5 Reviews

Every task was reviewed against the plan, the spec and the review focus of the plan's global
constraints. T1, T4, T5 and T9 were clean. T2, T3, T6, T7, T8, T10, T11, T12 and T13 each
had one fix round, and each closed all its items; the re-reviews were clean. The five review
focus cases have tests: unsorted or duplicate x (IO4c), another drive (L2d), same basename in
two folders (IO1d), CRLF and trailing blank line (IO2c), a model class gone on reopen (L1d).

### 13.6 Sizes on real data (for the §2 "full snapshot vs numbers only" question)

Measured by `validate_joint_library_real.py`, 2026-12-03, on short leastsq fits in Log
scale. Bytes on disk per entry:

| entry | datasets | active points | `.snapshot.npz` | `.jpar` | `.result.json` | total |
|---|---|---|---|---|---|---|
| TIM3, XLayersPDB, no covariance | 2 | 152 | 13,578 | 3,616 | 35,025 | 52,219 |
| TIM3, XLayersPDB, embedded in-memory covariance (one stitching term per dataset) | 2 | 152 | 28,674 | 3,790 | 39,515 | 71,979 |
| bilayer bundle, XLayers, no covariance | 17 | 1,883 | 143,030 | 22,262 | 473,571 | 638,863 |

What the numbers say:

- **The `.npz` is the smaller part.** Without a covariance it costs 76 bytes per active
  point on the bilayer entry and 89 on TIM3: about nine float64 arrays per point (x, y,
  yerr, r, f, z, z_fit, logdiag, and the index), which `savez_compressed` barely shrinks,
  because measured data and residuals are noisy. An
  embedded covariance adds its full-length `x`, `y` and `sigma_meas` plus the snapshot's
  `fit_intensity` / `intensity` (+15 KB for the TIM3 pair). A covariance read from a file is
  not embedded; only the snapshot's used-row copy is stored.
- **`result.json` is the largest file.** For the 17-dataset entry, about 50 KB is the
  snapshot's JSON part and about 198 KB the record, of which the WS2 diagnostics are 125 KB
  and the parameters 27 KB. The rest, about 225 KB (47 % of the file), is the whitespace of
  `json.dumps(indent=1)`.
- "Numbers only" would drop the `.npz`: 22 % of the bilayer entry, and 26 % (no covariance)
  or 40 % (embedded covariance) of the TIM3 entries. Writing `result.json` without
  indentation would save more on the bilayer entry (35 %) and keep every snapshot function
  working.
- At the autosave cap of 50, a library of bilayer-sized fits is about 32 MB, plus its saved
  entries.

These are from short fits. Converged fits have the same array lengths, so the `.npz` size
does not change; the diagnostics may differ a little.

### 13.7 Full suite

`tests/run_all.py` (full, `QT_QPA_PLATFORM=offscreen`, cmc-py39 and cmcars as registered)
at `9c428e4` plus the Task 14 files, 2026-12-03, on an idle machine (no other `python.exe`
running at the start): **69 PASS, 0 FAIL, 0 SKIP, 0 TIMEOUT**, about 50 min of harness time
(14:03 to 14:53). The 2026-12-02 baseline's two MCMC timeouts under CPU contention
(`tests/recovered/test_joint_emcee.py`, `tests/recovered/validate_parallel_sampling.py`)
passed in the run (183 s and 172 s), so nothing needed a re-run. The new
`validate_joint_library_real.py` ran (its data present) and passed in 11.5 s. The longest
rows: `validate_xpr.py` 624 s, `tests/recovered/test_xpr_fitting.py` 532 s,
`tests/recovered/compare_models.py` 427 s, `tests/recovered/test_joint_abort.py` 394 s.
Per-harness logs: `tests/_logs/`.

### 13.8 Notes and open items

- **Open (user):** "full snapshot vs numbers only" (§2), with the sizes of §13.6.
- **Left to WS4** (§8): a library panel or table widget in place of the menu and text
  dialogs; column layout, sorting, multi-select, colour for autosaved rows; structured
  views of comparisons and of the dataset history; folding the menu actions into the
  redesigned panels. From WS2, still WS4: the GUI rescale control, the comparison-panel
  swap. Closed by WS3: the GUI `#RescaleErrors` pass-through (spec 20 §13.7, T12).
- `joint_fit_io.loaded_key_for_path`'s docstring still says `xmodfit._loaded_key_for_path`
  falls back unconditionally; since T12 the GUI method delegates to it (docstring only).
- **Upstream merge surface.** `CLAUDE.md` cites `handoff/10-merge-and-consolidation.md`,
  which does not exist in `handoff/` (the merge notes are in the user's memory file
  `merge-with-upstream-develop.md`). WS3's surface in files upstream also has: in
  `xmodfit.py`, after M1 (R24), the `FitLibraryGuiMixin` import and base class, the
  `_create_library_menu()` call in the File menu, `run_joint_fit`'s three attach lines
  (`library`, `library_parent` via `_current_library_parent()`, `library_sources`), and
  the T12 Save / Load Joint Fit bodies with their helpers (`_category_of_func`,
  `_parse_fitrange`, `_build_joint_model`, `_loaded_key_for_path`,
  `_format_column_limits`, `_parse_column_limits` as wrappers over `joint_fit_io`; `_joint_settings`, `_joint_columns_of`, `_joint_xexpr_of`,
  `_joint_main_limits`, `_ask_moved_file`, `_apply_joint_settings`,
  `_install_loaded_joint`, and the column and lineage lines of `loadJointFit`): 226
  lines added and 215 removed against `720d2b0`, in eight hunks;
  in `Joint_Fit_Routines.py` (fork-only, but the joint engine): the `library`,
  `library_parent`, `library_sources`, `library_record`, `library_autosave_id`
  attributes, `last_diagnostics`, `restore_from_record` / `_refactor_as_fitted`, the
  constructed stand-in result, the `set_emcee_minimizer` fallback, and
  `_autosave_to_library` at both `perform_fit` return points (237 lines added, 5
  removed).
- Deferred minors that remain, by task:
  - T1: the `loadtxt` fallback has a bare `except`; the missing-column `KeyError` message.
  - T2: malformed `#Priors:` lines are ignored without a note; a column literally named
    `None` cannot be told from "no yerr".
  - T3: `compile` hands the spec's own model instances to the new fit, so refitting it
    moves the spec's models (`spec(id)` / `live` build fresh specs, so they are unaffected);
    `remove_dataset` renumbers any `d<n>_` name, including a user group named like
    `d1_oxide`; a name with no path is probed against the cwd; a legacy `shared=` group
    with one endpoint is dropped with a note.
  - T4: the `comparability_key` docstring still lists `name` as compared; the order check
    uses `data_hash` only.
  - T5: no NaN round-trip case; no negative tests of the `_enc` / `write_npz` error paths;
    `-0.0 == 0.0`; `_dec` aliases the caller's arrays.
  - T6: the portable flag ignores an absolute PDB `fname` in the `.jpar` (T7's relocation
    covers it); `save_as` reads the `.npz` twice; the cap loop rewrites the index per
    removal; "index older than a result file" rebuild untested; the top-level `result.json`
    format is not checked.
  - T7: `_fit_args['fit_kws']` is restored as `{}`, so LOO from a reopened fit loses
    `fit_kws`; L3's "frozen L" `allclose` check is weak (the `atol=0` check is the one that
    counts).
  - T8: the `_scan` carry of previous stamps is effectively dead; "cannot check" is not
    repeated on reopen; `os.stat` errors other than "not found" read as missing; new content
    with the same `(mtime, size)` goes undetected (by design); a `live` "not found" stale
    reason can repeat a `LoadReport` note; `check_stale` reads each entry's `result.json`
    once per check (cached within the check, not across checks).
  - T9: RED-first evidence only, no revert check; the promote test sets `library_parent`
    to None without a comment.
  - T10: the reference `.jpar` is re-parsed per row; a `DatasetRef` from another library
    resolves against this one; the C2 count check is weak.
  - T11: values only on a `JointFit` does not sync local bounds (existing `push_params`
    clipping); `values_from_jpar` hashes with the block's columns (conservative);
    `by_path.setdefault` for twin files; `export_par` may write empty `#Fit Range` /
    `#Fit Iterations`; `values_from_jpar` ignores `#SharedExpr:`.
  - T12: the x-expression stand-in is assigned before the `try` in `saveJointFit`; the
    cancelled `Data_Dialog`-after-Yes path and the cancelled missing-file prompt are
    untested; `_install_loaded_joint` leaves the previous joint fit when the new one is
    None; `_install_loaded_joint` copies the loaded spec into the panel's with
    `vars(spec)` (every attribute but the two class hooks), so a future `JointFitSpec`
    attribute is copied too, wanted or not; older GUI-test stubs lack `StandardButton`.
  - T13: ~~an unrelated fit inherits the parent within one library~~ (fixed in the
    final fix wave, R25); Store uses the current panel limits, not the as-run ones; a raising `live()` leaves the added datasets in the
    Data list; the "not recompiled" wording assumes a message was shown; reopen adds the data
    files to the Data list before `live` runs; an embedded dataset is not plottable
    (untested).

### 13.9 Final review and fix wave (2026-12-03)

A whole-branch review of `720d2b0..4b20423` (excluding `93223a6`) found one critical and
four important issues and six minors. One fix agent closed them in one wave; every fix was
written test first (RED, then GREEN), and every new test was shown to fail with its fix
disabled (a scripted edit, run, restore, md5 check).

| finding | what was wrong | fix | tests | commit |
|---|---|---|---|---|
| **C1** (critical) | A GUI fit reopened in a fresh window ran on the Data dialog's default columns: `addData` loads with the defaults, and `spec_from_jpar` bound the host key without looking at `#Columns=`. The reviewer's probe: a dataset fitted on dR2 reopened on dR, the reproduction check failed (0.219 relative), a refit was not comparable with its parent. `loadJointFit` had the same gap. | `spec_from_jpar(host_columns=)` never binds a host dataset read on other columns (R26); the reopen and Load Joint Fit put each file they load on its stored columns (`_apply_stored_columns`, a re-read with `read_data_file` that also sets `plotColIndex`, `plotColors`, the x range and the plot); a reopen loads a second copy when the file is in the Data list on other columns. `live` passes `host_columns` / `read_unmatched`. | G2 (fresh window: dR2 used, result restored, Data list agrees, refit comparable; Load Joint Fit reads `#Columns=` and refuses a loaded copy on other columns; reopen loads a second copy), F3 | `b728834` |
| **I1** | The comparability key's covariance is `(cov_source, cov_hash, mode)` and the source is an absolute path, so a moved or shared library refused its own fits. | Covariances are compared on `(hash, mode)` (`joint_fit_stats._cov_difference`, used by `joint_fit_compare` too); the source stays in stored keys and in messages. The stale `comparability_key` docstring is fixed. | F1 (project moved, reopened and refitted: comparable, in `compatible_with` both ways, history column comparable; a changed file and a different mode still refused), K1 updated | `139486d` |
| **I2** | MCMC on a reopened GUI fit was not autosaved: `live` sets no library and `run_joint_emcee` reuses `self.fit`. | The reopen attaches the library and the sources (`_attach_library`); opening a library attaches it to the current joint fit as well. The other `self.fit`-reusing entry points (Load Joint Fit, Load .par into Joint Fit, Load values) leave a fit without a result, which MCMC refuses, and their next run goes through `run_joint_fit`. | G2 (a short emcee run on the reopened fit is autosaved, parent = the entry) | `b728834` |
| **I3** | GUI Save Joint Fit wrote relative paths, which a pre-WS3 build cannot resolve; the audit claim "in either direction" overstated IO2b. | Absolute paths again (R22); 01 claim 9 and 11-audit-plan say what IO2b checks (the old parser only). | IO5 (absolute, existing paths; a relative-path file still loads) | `14adf9a` |
| **I4** | After one reopen, every later GUI fit in that library recorded the reopened entry as parent. | `_current_library_parent()` keeps the parent only while the panel holds the reopened datasets (R25). | G2 (panel rebuilt with other datasets: no parent anywhere) | `b728834` |
| **M1** | ~600 lines of library GUI code in the upstream-shared `xmodfit.py`. | Moved verbatim to `joint_fit_library_gui.py` as `FitLibraryGuiMixin` (R24). | G1 unchanged, ALL PASS; `test_gui_construct` | `1b75357` |
| **M5** | Store on a reopened, unrefitted fit duplicated the entry. | `FitLibrary.stored_as`; the GUI says "already stored as <name> (<id>)", `add` returns the existing id with a note in `problems` (R23). | G2, F2 | `b728834` |
| triage | A partial bilayer bundle failed the real-file harness instead of skipping its part. | Anything but the 17 files skips the bilayer part with a note. | run on a 16-file copy: note, ALL PASS (50) | `9ecafba` |

The other triage items are in this document: §3.1 and §6.4 step 5 amended (R7, R14), the
missing ledger items added to §13.3 (R21) and §13.8 (T3 legacy `shared=`, T8
`result.json` reads, T12 `vars(spec)` copy), the TIM3 file count in §13.2, the upstream
merge surface in §13.8, and the commit range in this section, the roadmap and the README.
The review's other minors (M2-M4, M6) were outside this wave's brief and stay open
with the deferred minors of §13.8. After the wave (`9ecafba`): `validate_jointfit_gui.py`
157 checks, `validate_joint_library.py` 803, `validate_joint_library_real.py` 168 (the
"17 files" check became the skip), `validate_joint_stats.py` 305, `validate_joint_diag.py`
283, `validate_covariance_gui.py` 70, `validate_column_limits.py` 36, all passing; the quick
suite `tests/run_all.py --quick`: 61 PASS, 8 SKIP, 0 FAIL, 0 TIMEOUT. The fix report is
`.superpowers/sdd/25-plan-ws3-library/final-fix-report.md` (not tracked).
