# Spec 32: crystal waters, the XPR viewer depth, the centring claim, and setup instructions

**Written 2026-12-04. Status: awaiting approval.** Short design for the four items the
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
