# Spec 32: crystal waters, the XPR viewer depth, the centring claim, and setup instructions

**Written 2026-12-04. Status: approved and implemented 2026-12-04** (plan 33; record in §7). Short design for the four items the
2026-12-04 roadmap review listed as "left out": fix-list A1.13, A1.15, A1.14, and A1.11
together with the setup instructions (audit P5.1-P5.5). They were planned for WS7, after
the GUI work. They come forward because the fork is public, a collaborator clones it, and
three of the four give wrong numbers or wrong pictures without any error.

## 1. Intent

- A structure downloaded from the RCSB gives the right electron density without
  hand-editing.
- The 3-D viewer draws an `XLayersPDB_XPR` fit at the depth that was fitted.
- The handoff stops claiming that turning the centring step back on would change
  results, because a measurement shows it doesn't.
- A new collaborator can build a working environment from the repo alone.

**Non-goals:** the wider WS7 reorganisation; GUI changes beyond the viewer; the other
Tier A items; the `julia/XPR/` licence (that needs the author's answer).

**Anti-goals:** changing the fitted result of any template already in use; touching
upstream-owned files (`XLayersPDB.py`, `XLayersPDB_box.py`, `requirements.txt`,
`README.md`) more than the fix needs.

## 2. A1.13: crystallographic waters are counted as protein

**Approaches considered.**

- **(a) Remove waters from protein files only.** Chosen by the user, 2026-12-04.
- **(b) Remove all HETATM by default, with an opt-out.** Rejected: `Data/Nd9.pdb` and
  `Data/Pr4.pdb` are made entirely of HETATM records (`UNL`), and `Nd9` includes two
  waters bound into the cluster. Calcium bound in the TIM proteins' pocket is often a
  HETATM in RCSB files. (b) would empty the clusters and remove the calcium, and the
  opt-out would need a new model parameter in upstream's `XLayersPDB.py`.

**Rule.** In `Functions/pdb_cache.pdbread`, a residue is dropped when both hold:

- it is a water: Bio.PDB hetfield `'W'`, or a residue name in
  `{HOH, WAT, DOD, H2O, TIP, TIP3, TIP4, SOL, T3P, SPC}`;
- the file has at least one residue that is neither a water nor a hetero group
  (hetfield `' '`), i.e. it is a protein file.

Everything else is kept unchanged, including ions, ligands and the `CAL` override. A
file with no protein residues (the clusters) is read exactly as today.

**Reporting** (the "degrade and report" policy). When waters are dropped, `pdbread`
issues one `warnings.warn` per file through the `lru_cache`, naming the file and the
number of water atoms removed. `pdbread`'s return signature does not change: every
caller (the XLayersPDB family, `pdb_geometry`, `xpr_backend`) unpacks six arrays.

**Effect on existing work, checked 2026-12-04.** None of the 16 structures in `Data/` or
the templates in `../xpr-seeding-study` contains a water in a protein file, so no
existing fit changes. Only a water-bearing RCSB file reads differently. For XPR that
also moves the mass centroid, which is the intended correction.

**The viewer must see the same atoms.** `NGLViewerDialog.scene_cfg_from_func` sends the
raw PDB text, and the page computes the protein's top from every atom in it. Apply the
same rule there: strip the dropped water records from the text before sending it, using
one shared predicate. If the page and the model disagree, a crystal water at the top
moves the drawn protein.

**Test.** A harness registered in `tests/run_all.py`:

- `1ubq.pdb` with appended HOH records gives arrays identical to `1ubq.pdb`, and warns
  once;
- `Nd9.pdb` and `Pr4.pdb` keep their atom counts (131 and 69), with no warning;
- a protein with a HETATM `CA` keeps the calcium;
- the viewer's stripped text has the same atom count as `pdbread`.

## 3. A1.15: the viewer draws XPR proteins about 14-31 Å too deep

**One sensible way:** send the top-referenced value the page already understands. In
`scene_cfg_from_func` and `_snapshot`, when `func` has `protins_top`, send
`func.protins_top()` as the page's `protins`. The read-only panel shows both values,
labelled. The page itself does not change.

**The standalone `.par` entry point** (`stub_func_from_par`) reads the `#Function:`
header. For `XLayersPDB_XPR` it converts with `maxh` from `pdb_geometry`. With no header
it assumes the old convention and says so in the panel.

**Check the reference points (closes audit claim 07 #5).** The page places the centre of
its top grid cell, `zref = maxr + fslice - zslice/2`, at `protins`. `XLayersPDB` does the
same through `protpos[0]`. `protins_top = protins + maxh` measures to the atom surface,
without the grid padding. On an `_XPR` model, measure the page's placement against XPR's
own profile. If the offset is more than rounding (about `fslice/2`, 0.25 Å at the
default), record it in doc 07. Correct it only if it exceeds one `fslice`. Builder's
call: report the number either way.

**Test.** A headless check builds the scene config from an `_XPR` model and asserts that
the `protins` sent equals `protins_top()`, and that the `.par` path does the same.

## 4. A1.14: the centring step: a claim refuted, no code change

**Measured 2026-12-04.** Shifting `1ubq.pdb` by (37, −21, 55) Å and recomputing at three
poses changed `XLayersPDB.ED_profrot` and `XLayersPDB_box.ED_profrot` by at most 2e-14
(position relative to the top, density, area). Both measure `protins` from the top of
the rotated protein, so the rotation origin cancels. The viewer works the same way.
`XLayersPDB_XPR` centres on the mass centroid itself.

**Decision (my call, for the user to overrule):** leave the code as it is, in the files
upstream owns. Correct fix-list A1.14, the audit plan and doc 04, which say that turning
it back on "changes what `protins` means" and needs refits. Also correct the folklore
that templates must arrive pre-centred. Turn the harness above into a regression check
in the same test file. `_G`/`_H` are not checked: D1 retires them.

## 5. A1.11 and the setup instructions (P5.1-P5.5)

**Requirements**, following doc 09 §6.3's fold-in recommendation:

- keep upstream `requirements.txt` (pinned, Python 3.9, has `h5py`) as the one base file;
- keep `requirements_xpr.txt` as the optional Julia add-on;
- replace the four snapshots (`_01062026_old`, `_working_Mar2026`, `_07022026`,
  `_xmodfit_viewer`) with `requirements_viewer.txt` (`PyQtWebEngine` only).

Dropping the snapshots fixes A1.11. If a fresh build shows the fork needs packages
upstream's file lacks, they go into a small additive `requirements_fork.txt`, keeping
upstream's file untouched. Builder's call, from the build.

**`SETUP.md`** (new, at the repo root; upstream `README.md` gets at most a one-line
pointer). It covers:

- one conda recipe;
- the base file plus the optional add-ons;
- `xraydb` as a hard requirement, with the version that was checked;
- the confusing `cannot import name 'XrayDB' ... (unknown location)` message and what
  causes it. The empty `xraydb/` folder is untracked and exists only on the original
  machine, so P5.3 is a note, not a deletion in the repo.

A short "running the tests" section points to doc 09 for the headless recipe and the
`cmc-py39` vs `cmcars` split, keeping the developer-only steps out of the user path
(P5.5).

**Done when** a freshly built env from `SETUP.md` alone:

- starts `xmodfit.py`;
- can select `XFNTR_Plus`, `GIXOS` and one XRR model;
- passes three developer harnesses run directly with the fresh env's python. *Amended
  in planning, 2026-12-04:* `tests/run_all.py` hard-codes its interpreters, so it cannot
  run in the fresh env. The full `--quick` suite runs in the developer envs instead
  (plan 33, Task 4).

The results are recorded in doc 09 and the audit plan's P5 rows. Builder's call: the
env name and whether to test the pinned `xraydb` 4.5.4 or the 4.4.7 that has been
exercised. If 4.5.4 fails, pin what works.

## 6. Records to update

- `10-fix-list.md`: A1.11, A1.13, A1.14, A1.15.
- `11-audit-plan.md`: P1.8, P5, claim 07 #5.
- Docs 04 and 07, and doc 09 §6.3 and its requirements references.
- The README index row for this doc.

## 7. Implementation record (2026-12-04)

Executed inline from plan 33 on `develop` (not pushed). Commits:

| commit | what |
|---|---|
| `e8b1dd3` | this spec and plan 33 |
| `bfb9268` | A1.13: `pdb_cache.filter_waters` / `pdb_text`; `pdbread` warns; the viewer sends the same text; `validate_pdb_template.py` W1-W7 |
| `98f8c58` | A1.14 refuted: T0 (control), T1, T2; fix list, audit P1.8b, roadmap |
| `e1c9ca3` | A1.15: `NGLViewerDialog.fit_values` / `status_text`; `.par` `#Function:`; `validate_viewer_values.py` V1-V4; `32-measure-viewer-top.py` |
| `354eb19` | the new harnesses exit with their verdict; models imported under the app's names |
| `efdd062` | A1.11 + P5: requirements layout, `SETUP.md`, `validate_model_selection.py`, fresh env |

**Measured.** The viewer's XPR top sits +0.17 A (pose 0, 0) and -0.09 A (pose 37, 112)
from XPR's own EDP top, inside XPR's 0.5 A z-step: no page change (§3). The centring
step changes the profiles by at most 2.1e-14 (§4).

**Found on the way, and where they went:**

- **A1.19** (new, fix list): Bio.PDB collapses same-named atoms inside one residue, so
  `Data/Nd9.pdb` and `Data/Pr4.pdb` read as 5 and 2 atoms instead of 131 and 69. Not
  fixed here; W3b pinned today's counts. **Fixed 2026-12-07** (fix list A1.19); W3b
  now expects 131 and 69.
- **Upstream `requirements.txt` was not installable:** `xraydb==4.5.4` needs
  `SQLAlchemy>=2.0.1`, the file pins 1.4.32. An add-on file cannot override a pin, so the
  one line became `xraydb==4.4.7` (contrary to §1's "do not touch upstream files" and §5's
  "keep upstream's file untouched": that was not possible). Recorded in fix-list B12 to
  offer upstream. Unpinned `greenlet` has no cp39 Windows wheel, hence
  `requirements_fork.txt`.
- **numba on-disk caches are shared across envs and keyed by module name.** Importing
  `XLayersPDB` as a top-level module (as the first drafts of the T-checks and the
  measurement did) rewrites its `cache=True` entries under that name, and the app's
  `Functions.XRR.XLayersPDB` then fails with `ModuleNotFoundError` on selection.
  `validate_model_selection.py` caught it on its first run; the scripts now import under
  the app's names and the stale cache files were deleted. Any harness importing a model
  must use `Functions.<category>.<name>`.
- **`tests.harness.finish()` returns the exit code** and must be wrapped in `sys.exit`.

**Not verified:** the live viewer dialog (WebEngine) under `offscreen` segfaults at
construction in cmcars, identically before this change, so its status bar and `setFit`
push were not exercised. That needs a GUI click-through (audit P4).
`fit_values` / `status_text` and the scene config are covered Qt-free.

**Suites.** Quick suite: 64 PASS, 8 SKIP, exit 0. Full suite (`tests/run_all.py`, at `efdd062`): **72 PASS**, exit 0.

**Final review** (fresh reviewer on the whole range): no Critical or Important findings, five
Minors. Three were re-graded by effect and fixed in the closing commit:

- `validate_viewer_values.py` V5/V6 now use a real (Julia-free) `XLayersPDB_XPR`, as §3
  asked; V5 fails on a mutant that ignores `protins_top`.
- `SETUP.md` §4 says that `tests/run_all.py` hard-codes this machine's interpreter paths.
- Doc 07 no longer claims the viewer add-on was tested in the fresh env.

Deferred:

- MD water names missing from `WATER_RESNAMES` (`TP3`, `TIP5`, `SPCE`, `OPC`, `TP3M`);
- `pdb_text` keeps whole file texts in its cache;
- `pdbread` / `pdb_text` are keyed on the file name only (pre-existing staleness);
- the water warning repeats once per spawn worker.

