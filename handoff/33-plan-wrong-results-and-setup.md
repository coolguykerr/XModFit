# Spec 32 Implementation Plan: crystal waters, XPR viewer depth, centring claim, setup

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Crystal waters stop counting as protein; the viewer draws XPR fits at the fitted
depth; the handoff stops claiming the disabled centring step matters; a collaborator can
build a working env from `SETUP.md`.

**Architecture:** One water rule lives in `Functions/pdb_cache.py` and works on PDB
*text*. `pdbread` parses the filtered text, and the viewer sends the same filtered text,
so model and picture see the same atoms. Viewer fit values go through one Qt-free
function that knows the XPR convention. Requirements collapse onto upstream's
`requirements.txt` plus small add-on files. A cmcars harness that selects models doubles
as the fresh-env smoke test.

**Tech Stack:** Python 3.9, Bio.PDB, numpy, PyQt5 (viewer), conda/pip.

**Spec:** `handoff/32-spec-wrong-results-and-setup.md` (approved 2026-12-04). Read it
first; where this plan and the spec differ, the spec wins.

## Global Constraints

- Interpreters: `C:/Users/kerr/.conda/envs/cmc-py39/python.exe` (default) and
  `C:/Users/kerr/AppData/Local/anaconda3/envs/cmcars/python.exe` (real `xraydb`, Julia).
- Headless: `QT_QPA_PLATFORM=offscreen`; in cmc-py39, stub `sys.modules['xraydb']` before
  importing `xmodfit`; `if __name__ == '__main__':` around anything reaching a spawn Pool.
- Harnesses use `from tests.harness import check, check_close, skip, finish`. Exit codes:
  0 pass, 1 fail, 77 skip. Root `validate_*.py` files are picked up by `tests/run_all.py`
  automatically; a cmcars-only one needs a `REGISTRY` entry `{'interp': 'cmcars'}`.
- No helper module goes in a `Functions/<category>/` folder.
- Do not edit `Functions/XRR/XLayersPDB.py`, `XLayersPDB_box.py`, upstream
  `requirements.txt` or `README.md` (beyond a one-line pointer in `README.md`).
- `pdbread`'s return value stays `(x, y, z, electrons, radius, mass)`. A file with no
  dropped waters must give byte-identical arrays to today.
- The water names, exactly: `{HOH, WAT, DOD, H2O, TIP, TIP3, TIP4, SOL, T3P, SPC}`,
  compared on the stripped residue name.
- Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
  Commit on `develop`; do not push.

## Review Focus

1. MD output carries waters as **ATOM** records (`TIP3`, `SOL`). They must still be
   dropped from a protein file, and they don't make a file count as "protein". Test in
   Task 1 (`W5`).
2. A water's `ANISOU`/`SIGATM`/`SIGUIJ` lines must go with it. Otherwise Bio.PDB attaches
   them to the previous kept atom. Test in Task 1 (`W6`).
3. The `.par` header is written as both `#Function:NAME` (`xmodfit.py:3329`) and
   `#Function: NAME` (`:5235`), and may have CRLF endings. Both must be recognised. Test
   in Task 3 (`V4`).
4. An XPR model with `use_protein` off has `maxh() == 0`, so the value sent equals
   `protins` and nothing raises. Test in Task 3 (`V3`).
5. Removing a water from the top of the protein changes where its top is. The viewer
   must move with the model, not with the raw file. Test in Task 1 (`W7`).

---

### Task 1: The water rule, in the model and in the viewer text

**Files:**
- Modify: `Functions/pdb_cache.py` (new functions; `pdbread` body)
- Modify: `Tools/StructureViewer/NGLViewerDialog.py:200-210` (`scene_cfg_from_func`)
- Create: `validate_pdb_template.py` (repo root)

**Interfaces:**
- Produces:
  - `pdb_cache.WATER_RESNAMES: frozenset[str]`
  - `pdb_cache.filter_waters(text: str) -> tuple[str, int]`: returns the kept PDB text
    and the number of dropped *atom* records. It drops `ATOM`/`HETATM`/`ANISOU`/
    `SIGATM`/`SIGUIJ` lines whose stripped residue name (columns 18-21, i.e.
    `line[17:21].strip()`) is in `WATER_RESNAMES`. It does this only when some `ATOM`
    line has a residue name outside that set. Otherwise it returns `(text, 0)`
    unchanged.
  - `pdb_cache.pdb_text(fname: str) -> tuple[str, int]`: reads the file and calls
    `filter_waters`, under `lru_cache(maxsize=32)`.
  - `pdbread(fname)`: unchanged signature. When `n_dropped == 0` it parses `fname` as
    today. Otherwise it parses `io.StringIO(kept)` and calls `warnings.warn(
    "%s: dropped %d water atom(s) from a protein structure (crystallographic solvent "
    "is not protein); ions and ligands are kept" % (fname, n))`.

- [ ] **Step 1: Write the failing harness** `validate_pdb_template.py`. It builds its
  fixtures in a `tempfile.mkdtemp()` from `Data/1ubq.pdb`, writing three HOH `HETATM`
  lines 10 Å above the protein's highest atom (`z_max + 10`), and runs these checks:
  - `W1`: the 1ubq+waters arrays are `np.array_equal` to `pdbread('Data/1ubq.pdb')`.
  - `W2`: reading it raises exactly one warning whose message contains `"dropped 3"`.
  - `W3`: `Data/Nd9.pdb` and `Data/Pr4.pdb` give 131 and 69 atoms, with no warning.
  - `W4`: 1ubq plus `HETATM ... CA    CA A 101` (element `CA`) gives 603 atoms, and the
    last electron count is 20.
  - `W5`: 1ubq plus two `ATOM` records with residue `TIP3` gives 602 atoms. A file of
    only `TIP3` `ATOM` records gives `filter_waters` dropping 0.
  - `W6`: 1ubq plus HOH `HETATM` and `ANISOU` lines: the kept text has no `HOH`, and
    602 atoms.
  - `W7`: `scene_cfg_from_func(stub)` on the 1ubq+waters file sends text with no `HOH`
    line, and its `ATOM`/`HETATM` count equals `len(pdbread(...)[0])`. The stub has
    `fname`, `theta=phi=protins=0`, `fslice=0.5`, and the layer attributes
    `stub_func_from_par` sets.

  Use the cmc-py39 import recipe: put `Functions` on `sys.path`, stub `xraydb`, and
  import the viewer module without WebEngine (it falls back Qt-free).
- [ ] **Step 2: Run it and check it fails.**
  `QT_QPA_PLATFORM=offscreen "C:/Users/kerr/.conda/envs/cmc-py39/python.exe" validate_pdb_template.py`.
  Expected: exit 1, with W1, W2, W5, W6 and W7 failing.
- [ ] **Step 3: Implement** the four `pdb_cache` names above, and have
  `scene_cfg_from_func` take `pdb` from `pdb_cache.pdb_text(fname)[0]` instead of
  `open(fname).read()`. Import it the way `Functions/xpr_backend.py:37-40` does
  (`from Functions.pdb_cache import ...`, falling back to `from pdb_cache import ...`).
  If both fail, insert the repo root (two directories above `NGLViewerDialog.py`) into
  `sys.path` and retry, so `python Tools/StructureViewer/NGLViewerDialog.py` works from
  any directory. Task 3 reuses this import for `pdb_geometry`.
- [ ] **Step 4: Run it and check it passes.** Same command; expected exit 0. Then run
  `"C:/Users/kerr/.conda/envs/cmc-py39/python.exe" tests/run_all.py --only pdb` and
  `--only perdataset`; expected all PASS.
- [ ] **Step 5: Records.** In `10-fix-list.md` A1.13 add
  `**DONE 2026-12-04 (spec 32)**` and a *Done:* line naming the rule and `W1-W7`. In
  `11-audit-plan.md` P1.8, write "CONFIRMED then FIXED".
- [ ] **Step 6: Commit** `"A1.13: drop crystallographic waters from protein PDBs, in the model and the viewer"`.

### Task 2: A1.14 — the centring claim refuted, as a regression check

**Files:**
- Modify: `validate_pdb_template.py` (add checks)
- Modify: `handoff/10-fix-list.md` (A1.14), `handoff/11-audit-plan.md`,
  `handoff/04-pdb-xrr-models.md` (wherever it says templates must be pre-centred, or
  that re-enabling the centring step changes `protins`)

**Interfaces:**
- Consumes: `pdb_cache.pdbread`; `XLayersPDB.ED_profrot.__wrapped__(None, x, y, z,
  radius, electrons, theta, phi, fslice, protvol)`;
  `XLayersPDB_box.ED_profrot.__wrapped__(None, x, y, z, radius, electrons, theta, phi,
  protins, d, fslice, protvol)`; `XLayersPDB.protvolcalc.__wrapped__(None, x, y, z,
  radius, fslice)`. None of these use `self`.

- [ ] **Step 1: Add the checks**, run on 1ubq shifted by `(37.0, -21.0, 55.0)` Å at
  poses `(0, 0)`, `(37, 112)` and `(140, -60)` with `fslice=0.5`:
  - `T1`: for `XLayersPDB`, equal lengths and max |Δ| ≤ 1e-10 on `protpos - protpos[0]`,
    `protrho` and `layarea`.
  - `T2`: for `XLayersPDB_box` with `protins=5.0` and `d=(20.0, 10.0, 0.0)`, equal
    lengths and max |Δ| ≤ 1e-10 on all three arrays. Measured on 2026-12-04: ≤ 2.2e-14.
- [ ] **Step 2: Run it and check it passes.** These pin today's behaviour, so expect exit
  0 at once. A failure means the measurement didn't reproduce: stop and report.
- [ ] **Step 3: Records.**
  - Fix-list A1.14: `**REFUTED 2026-12-04 (spec 32 §4): no code change.**` and a line
    with the measurement. Add that it holds for `XLayersPDB` and `_box`, that `_G`/`_H`
    were not checked (D1), and that the commented-out code is left as it is.
  - Correct the "templates must arrive pre-centred" and "needs refits" sentences in docs
    04 and 10.
  - In audit-plan P1, add a row or note naming `T1`/`T2`.
- [ ] **Step 4: Commit** `"A1.14: centring step is a no-op for XLayersPDB and _box; regression check, docs corrected"`.

### Task 3: A1.15 — the XPR convention in the viewer

**Files:**
- Modify: `Tools/StructureViewer/NGLViewerDialog.py` (`scene_cfg_from_func`, `_snapshot`,
  the status-bar text at `:441` and `:527`, `stub_func_from_par`)
- Create: `validate_viewer_values.py` (repo root, cmc-py39, Qt-free)
- Modify: `tests/run_all.py` only if Step 6's measurement script is registered (see
  there)

**Interfaces:**
- Consumes: `func.protins_top(protins=None, theta=None, phi=None) -> float` (an
  `XLayersPDB_XPR` method); `pdb_geometry.com_extent(fname, theta, phi) -> (maxh,
  mindepth, iatom)`.
- Produces: `NGLViewerDialog.fit_values(func) -> dict` with keys `theta`, `phi`,
  `protins` (the top-referenced value the page receives), `protins_fit` (the fitted
  value), and `convention` (`'top'` or `'centroid'`). `centroid` is used when `func`
  has a callable `protins_top`, or when the stub's `funcname == 'XLayersPDB_XPR'`.
  `scene_cfg_from_func` and `_snapshot` both take `theta`/`phi`/`protins` from it.
  `_snapshot` keeps its current attribute-then-param lookup order for the fitted values.

- [ ] **Step 1: Write the failing harness** `validate_viewer_values.py`:
  - `V1`: a plain XLayersPDB-like stub gives `protins == protins_fit` and
    `convention == 'top'`.
  - `V2`: a stub with `protins_top = lambda protins=None, theta=None, phi=None: 7.25 +
    (protins if protins is not None else 1.0)` and `protins=1.0` gives `protins ==
    8.25`, `protins_fit == 1.0` and `convention == 'centroid'`. `scene_cfg_from_func`
    sends `fit['protins'] == 8.25`.
  - `V3`: `protins_top` returning `protins` unchanged (the `use_protein` off case)
    gives `protins == protins_fit`, with no exception.
  - `V4`: `stub_func_from_par` on temp `.par` files headed `#Function:XLayersPDB_XPR`,
    `#Function: XLayersPDB_XPR` (CRLF) and no header, all with `theta=37`, `phi=112`,
    `protins=1.0` and `Data/1ubq.pdb`. The first two give `fit_values(...)['protins']`
    equal to `1.0 + pdb_geometry.com_extent('Data/1ubq.pdb', 37, 112)[0]` to 1e-12.
    The third gives `1.0` and `convention == 'top'`.
- [ ] **Step 2: Run it and check it fails.**
  `QT_QPA_PLATFORM=offscreen "C:/Users/kerr/.conda/envs/cmc-py39/python.exe" validate_viewer_values.py`.
  Expected: exit 1, `fit_values` not defined.
- [ ] **Step 3: Implement** `fit_values` and route both call sites through it.
  - `stub_func_from_par` records the `#Function` name as `s.funcname`. For
    `XLayersPDB_XPR` it gives the stub a `protins_top` built on `pdb_geometry.com_extent`.
  - The status bar shows `protins=<fit> A (centroid) -> top=<sent> A` for `centroid`,
    and the current text for `top`. With no header, `stub_func_from_par` assumes `top`,
    and the status bar says `protins convention unknown, assumed top-referenced`.
- [ ] **Step 4: Run it and check it passes.** Same command; expected exit 0.
- [ ] **Step 5: Re-run Task 1's harness** to confirm `W7` still passes. Expected exit 0.
- [ ] **Step 6: Measure the reference points** (closes audit claim 07 #5). Under cmcars,
  build an `XLayersPDB_XPR` on `Data/1ubq.pdb` at poses `(0, 0)` and `(37, 112)` with
  `fslice=0.5`, and evaluate `y()`.
  - **XPR's top:** the highest z at which `output_params['Model_EDP']` (or the mkey in
    use) departs from the protein-free profile at the same parameters with `cov=0`.
  - **The page's top:** what it would draw, computed in Python with the page's own
    formulas: `zref = maxr + fslice - zslice/2`, atom top `= -sum(d[:-1]) + protins_sent
    - (fslice - zslice/2)`.

  Report the offset in Å. Keep the script as `handoff/32-measure-viewer-top.py` (not a
  registered test). If the offset is ≤ one `fslice`, record it and change nothing. If
  it's larger, stop and report before changing the page.
- [ ] **Step 7: Records.**
  - Fix-list A1.15: DONE with `V1-V4`.
  - Doc 07: §4 item 5, and the claim 07 #5 verdict with the measured offset.
  - Audit plan: the claim 07 #5 row.
- [ ] **Step 8: Commit** `"A1.15: viewer sends top-referenced protins for XPR fits; reference points measured"`.

### Task 4: Requirements, `SETUP.md`, and a fresh-env proof

**Files:**
- Delete: `requirements_01062026_old.txt`, `requirements_working_Mar2026.txt`,
  `requirements_07022026.txt`, `requirements_xmodfit_viewer.txt`
- Create: `requirements_viewer.txt` (`PyQtWebEngine` pinned to the version in
  `requirements_xmodfit_viewer.txt`), `SETUP.md`, `validate_model_selection.py`
- Create, only if Step 3 shows it's needed: `requirements_fork.txt`
- Modify: `tests/run_all.py` `REGISTRY` (`'validate_model_selection.py': {'interp':
  'cmcars'}`), `README.md` (one pointer line), `handoff/09-validation-and-env.md` (§6.3
  and every reference to the deleted files), and the other handoff docs that name them
  (`07`, `10`, `11`, `12`)

**Interfaces:**
- Produces: `validate_model_selection.py`. It builds `XModFit` with **real** `xraydb`
  (no stub), then for each of `(XRR, XLayers)`, `(XRR, XLayersPDB)`,
  `(XFNTR, XFNTR_Plus)` and `(GIXOS, GIXOS)`, picks the category and function through
  `categoryListWidget` / `funcListWidget`. It checks that `self.fit.func` has that class
  name and that no modal dialog or traceback appeared. Use the category names exactly as
  `Functions/` folders spell them.

- [ ] **Step 1: Write `validate_model_selection.py`** and run it under cmcars. Expected:
  exit 0. That proves the harness against a known-good env before relying on it.
- [ ] **Step 2: Build a fresh env** from upstream's file alone:
  `conda create -n xmf-setup-test python=3.9 -y`, then the env's pip
  `install -r requirements.txt -r requirements_viewer.txt`. Record which `xraydb`
  installed.
- [ ] **Step 3: Run the smoke test in the fresh env.** Use the env's `python.exe` with
  `QT_QPA_PLATFORM=offscreen`; expected exit 0. On each `ModuleNotFoundError`, add that
  package (pinned to the cmc-py39 version) to `requirements_fork.txt`, reinstall, and
  rerun. If the pinned `xraydb` 4.5.4 fails, pin 4.4.7 in `requirements_fork.txt` and
  say why in `SETUP.md`.
- [ ] **Step 4: Run three developer harnesses in the fresh env**, directly with its
  python (not `run_all.py`, whose interpreters are hard-coded):
  `validate_pdb_template.py`, `validate_joint_gls.py`, `validate_joint_library.py`.
  Expected: exit 0 each. A failure caused by a missing package goes back to Step 3.
- [ ] **Step 5: Write `SETUP.md`:**
  - the conda recipe, exactly as it worked;
  - the base file plus `requirements_fork.txt` if it exists;
  - the optional `requirements_viewer.txt` (3-D viewer) and `requirements_xpr.txt`
    (Julia/XPR; its comments say how);
  - `xraydb` as required, with the version that worked;
  - the `cannot import name 'XrayDB' ... (unknown location)` symptom: a stray empty
    `xraydb/` folder shadowing the install;
  - "Running the tests": point to `handoff/09-validation-and-env.md` for the headless
    recipe and the cmc-py39/cmcars split.

  Add one line to `README.md`: `Setting up XModJointFit: see SETUP.md.`
- [ ] **Step 6: Delete the four snapshots and fix every reference** to them:
  `git grep -n "requirements_0\|requirements_working\|requirements_xmodfit_viewer"` must
  print nothing outside history records that are dated and marked superseded.
- [ ] **Step 7: Run the whole quick suite** in the developer envs:
  `"C:/Users/kerr/.conda/envs/cmc-py39/python.exe" tests/run_all.py --quick`. Expected:
  exit 0, with `validate_model_selection.py`, `validate_pdb_template.py` and
  `validate_viewer_values.py` among the PASS rows.
- [ ] **Step 8: Records.**
  - Fix-list A1.11: DONE.
  - Audit plan P5.1-P5.5: each with how `SETUP.md` covers it and the fresh-env result.
  - Doc 09 §6.3: the new layout.
  - Roadmap WS7: the setup-instructions bullet, done 2026-12-04, ahead of the
    reorganisation, because a collaborator needed it.
  - Remove the test env: `conda env remove -n xmf-setup-test -y`.
- [ ] **Step 9: Commit** `"A1.11 + audit P5: one requirements base, SETUP.md, model-selection smoke; tested in a fresh env"`.

### Task 5: Close out the spec

**Files:**
- Modify: `handoff/32-spec-wrong-results-and-setup.md` (status line, plus a §7
  "Implementation record" with commit hashes and the Task 3 offset),
  `handoff/README.md` (rows for docs 32 and 33)

- [ ] **Step 1:** Write the record and the README rows. Run the full suite in the
  background (`tests/run_all.py`, about 33 min) and record PASS/FAIL counts in §7.
- [ ] **Step 2: Commit** `"docs: spec 32 implemented; record and index rows"`.
