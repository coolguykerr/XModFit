# XModJointFit change record — index

This directory documents everything this fork adds to XModFit, for the fold-in back
into `chemmatcars/XModFit` and for the Claude instances that will work there. Written
2026-09-03. One document per change category; each follows `_TEMPLATE.md`.

Read this file, then the category document you need. Do not assume a feature works
because it is documented: see **Verification status** below.

> **December 2026: the goal changed** (user decision, 2026-12-14; full statement in
> `../CLAUDE.md`, "Project direction"). This fork is now where XModFit gets reinvented,
> not a change set kept small for a fold-in to `chemmatcars/XModFit`. Phase 1 builds and
> tests every feature on the current code, fixing bugs where they live, shared files
> included. Phase 2, last, refactors and reorganises the whole codebase. The merge-risk
> notes in these documents are still worth keeping as a record of what changed. They no
> longer limit what may change.

> **September 2026: the seeding study has been moved out.** A separate investigation into
> global-optimum seeding for XLayersPDB-class fits was carried out in this tree, because
> the XPR backend lives here. **It is not part of XModFit and must not reach
> `chemmatcars/XModFit`.** On 2026-09-04 it was extracted to its own repository,
> `../xpr-seeding-study` (177 files, including the 107 `endpoints_*.npz` run archives that
> are ~30 h of compute and the regression targets for anything built on it). Its four
> workstream handoffs, its write-ups and the original exclusion manifest went with it.
>
> Two things remain to be done here, tracked as **A0.6** in `10-fix-list.md`: commit
> `7942458` still holds the tracked half of the study (114 files, ~3 MB, mostly binary) in
> local history, and one genuine XModFit feature — the fast-scan described in that
> repository's `PLAN_XMODFIT_FASTSCAN.md` — still needs implementing here. Nothing has
> been pushed. `.githooks/pre-push` refuses any push carrying study paths; enable it with
> `git config core.hooksPath .githooks`.

---

## 1. Baseline — what "stock XModFit" means here

| | |
|---|---|
| upstream remote | `origin` = https://github.com/chemmatcars/XModFit (NOT a personal fork) |
| upstream baseline | `origin/develop`, tip `81e53c8` |
| local branch | `develop`, 19 commits ahead, 0 behind |
| upstream already merged in | yes — merge commit `f3335f9` (2026-08-05) |
| safety branches | `pre-merge-backup-b3e1ab5` (pre-commit tip, *pre-rewrite* hashes), `pre-h5-rewrite-bdb44ef` |

Local commits not in upstream, newest first. **Hashes below `013eabe` differ from those
recorded elsewhere in these documents**: `filter-branch` rewrote all of them on 2026-09-03
to drop a 26.8 MB `.h5` blob (fix-list A0.4), so `d3e353e` is now `7b37f15`, `c5f697d` is
`765754e`, `a4fd04e` is `f3335f9`, `babe1aa` is `5662813`.

```
486d936  Clear saved .par files out of Data/; add the 1UBQ generator and a PDB-prep to-do
f72ec90  Fix list: record the 1UBQ default, and two new PDB-handling defects
812991e  Remove d6test.h5 and the unpublished tim3 structure; ship 1UBQ as the default
63f075e  Note in the handoff index that the untracked work is now committed
8876db8  Add handoff documentation: one change record per category, plus a fix list
c556762  Add requirements snapshots for the viewer and the working environments
e53926a  Add regression harnesses for the fit-mask, column-limit and joint-PDB paths
c5dc957  Per-column fit limits, multimodal MCMC seeding, parallel joint sampling, plotting
786fa5e  Add picklable MCMC objectives and parallel seed-scan workers
7942458  Add XPR global-seeding bake-off harness, saved endpoints and study write-ups  <-- MUST NOT be pushed, see A0.6
a1a2a62  Add XLayersPDB_XPR: vendored Julia differentiable reflectivity model + bridge
dad9f9d  Add GID2D: 2D grazing-incidence map fitting, 2D Map tab and packing tools
013eabe  Add .gitignore for caches, MCMC backends and saved fit output
5662813  Fix MCMC confidence-interval workflow when run without a prior least-squares fit
f3335f9  Merge upstream chemmatcars/XModFit develop into joint-fit work
765754e  Joint-fit system: global/subgroup parameter sharing + covariance (GLS) fitting
1293395  MCMC Additions for Angles for XLayersPDB
c1815bb  MCMC Additions for Angles for XLayersPDB
7b37f15  MCMC Additions for Angles for XLayersPDB
```

Nothing has been pushed. The collaborators are working from `origin/develop`, i.e.
from the state *before* all of the above.

## 2. The change set has three buckets

> **Superseded 2026-09-03, later the same day.** Everything that was uncommitted or
> untracked has since been committed to `develop` in eight themed commits, `013eabe`
> through `63f075e` (hashes as rewritten; see section 1). The bucket statements
> throughout this directory — including every
> category document's section 2, and the many "untracked working-tree only" notes —
> describe the state at the time of writing, i.e. at `babe1aa`. They are still the right
> guide to *what was ours versus upstream's*, which is what the merge cares about; they
> are no longer a statement about risk of loss. Deliberately left out of those commits:
> the personal PDB structures and test outputs in `Data/`, `xmodfit_old.py`, the
> in-flight `Bnarrow` bake-off arm, and the two modified `.idea/` files.

Every category document records which bucket each of its files is in, because the
merge treats them very differently.

| bucket | how to see it | size |
|---|---|---|
| **committed** locally, not upstream | `git diff origin/develop...HEAD -- <path>` | +9,702 / -151 over 33 files |
| **uncommitted** edits to tracked files | `git diff -- <path>` | +4,002 / -357 over 13 files |
| **untracked** new files (never committed) | whole file is new | ~15,700 lines over ~50 source/doc files |

Reconciling the "+60k lines" figure: ~29,400 lines of that is Python/Julia/HTML source
and documentation. The rest is artefacts — `xmodfit_old.py` (a 4,428-line backup copy),
92 `julia/bakeoff/endpoints_*.npz` result arrays, 31 untracked `Data/` files (PDB
structures, `.h5` MCMC backends, datasets, `.xpar`/`.par` fit files), and `__pycache__`
trees. There was **no `.gitignore`** at the time, which is why they all showed up; one was
added in `013eabe`. See `09-validation-and-env.md` section 8 for the keep/ignore/drop
recommendation.

## 3. Category documents

| # | Document | Covers | Bulk of it lives in |
|---|---|---|---|
| 01 | `01-joint-fit.md` | joint/global multi-dataset fitting: parameter sharing, subgroups, covariance/GLS, per-dataset ranges, Joint Fit panel, `.jpar` | `Joint_Fit_Routines.py`, `joint_fit_*.py`, `joint_covariance.py` |
| 02 | `02-mcmc-stack.md` | emcee integration: vendored `lmfit/`, picklable parallel objectives, `.h5` backend + fingerprint, autocorrelation, corner plots, the two MCMC windows | `lmfit/*`, `pdb_logprob.py`, `pdb_joint_logprob.py`, `xmodfit.py` |
| 03 | `03-orientation-seeding.md` | (theta,phi) walker seeding for XLayersPDB MCMC: grid scan, temperature, basin detection, angle wrapping, parallel seed workers, joint seeding | `lmfit/minimizer.py`, `pdb_*seed_worker.py`, `Joint_Fit_Routines.py` |
| 04 | `04-pdb-xrr-models.md` | the XLayersPDB model family and its variants, beam-footprint layer model, shared PDB cache | `Functions/XRR/*`, `Functions/pdb_cache.py` |
| 05 | `05-xpr-julia.md` | the XPR Julia differentiable model, its Python bridge, and the Sobol/Ipopt/homometry global-seeding study | `julia/`, `Functions/xpr_backend.py`, `Functions/XRR/XLayersPDB_XPR.py` |
| 06 | `06-gid2d.md` | 2D (q_xy,q_z) GID map fitting, the 2D Map plot tab, map packing tools | `Functions/GISAXS/GID2D.py`, `Functions/gid2d_core.py`, `Image2DWidget.py`, `Tools/GrazingIncidence/` |
| 07 | `07-structure-viewer.md` | the NGL protein-in-layers 3-D viewer driven by fit parameters | `Tools/StructureViewer/` |
| 08 | `08-core-app.md` | per-column fit limits and the mask engine, per-dataset fit memory, plotting/legend/overlay work, fit-engine miscellany | `xmodfit.py`, `Fit_Routines.py`, `PlotWidget.py` |
| 09 | `09-validation-and-env.md` | the `validate_*.py` harnesses, conda environments and headless recipe, requirements snapshots, repo hygiene | repo root |
| 10 | `10-fix-list.md` | what to fix before consolidating, and the involved to-dos where a feature is unfinished | — |
| 11 | `11-audit-plan.md` | the deferred audit: the registry of unverified claims and how to test each | — |
| 12 | `12-work-package-preaudit.md` | the pre-audit fix package handed to an implementation session: phases, guardrails, progress log | — |
| 13 | `13-global-search.md` | the per-dataset fast scan / Global Search tool | `fastscan/`, `Tools/GlobalSearch/` |
| 14 | `14-roadmap.md` | prioritised plan (2026-11-02): open issues, the joint-fit reporting contract, the joint-fit library | — |
| 16 | `16-plan-ws1-joint-correctness.md` | task-by-task plan for roadmap WS1: joint-path wrong results and crashes, `JointFit.warnings` | `Joint_Fit_Routines.py`, `joint_covariance.py`, seed workers |
| 17 | `17-spec-general-covariance.md` | design spec (awaiting approval): covariance on any dataset and any function, single and joint, plus the LSS_Reader output contract; precedes WS2 | `covariance_core.py` (new), `Fit_Routines.py`, `Joint_Fit_Routines.py`, `joint_covariance.py`, LSS_Reader |
| 18 | `18-plan-general-covariance.md` | task-by-task plan for the general covariance spec (doc 17): XModFit side, 8 tasks; task 1 = `covariance_core.py` data model and v1 JSON loader | `covariance_core.py` (new), `validate_covariance.py`, `tests/fixtures/cov_v1/` |
| 19 | `19-lss-reader-covariance-contract.md` | handoff to the LSS_Reader rework agent: the `*.cov.json` output contract, the arithmetic, a trap map of `mainwindow.py` at `a861d79`, acceptance tests; supersedes 17 §8 | LSS_Reader `mainwindow.py` |
| 20 | `20-spec-ws2-reporting.md` | design spec (approved 2026-11-11, amended the same day for the exact likelihood) for roadmap WS2: the per-dataset χ² and −2 ln L split under covariance (sequential vs marginal), the exact model-mode likelihood, calibrated comparison, end-of-fit diagnostics, LOO; implemented (4347d9d..02abcf5) | `joint_fit_stats.py` (new), `Joint_Fit_Routines.py` |
| 21 | `21-plan-ws2-reporting.md` | task-by-task implementation plan for doc 20 (10 tasks, tests Q/P/K/M/R/D/I/F/L); implemented (4347d9d..02abcf5) | `joint_fit_stats.py` (new), `Joint_Fit_Routines.py`, `joint_fit_io.py`, `joint_fit_spec.py` |
| 22 | `22-gixos.md` | the upstream GIXOS model (`origin/main` `681f84c`) brought in: why a file checkout, the one-line `filepaths` fix, joint/cov/mask validation, gotchas | `Functions/GIXOS/GIXOS.py`, `validate_gixos.py` |
| 23 | `23-spec-lss-reader2-error-audit.md` | audit (2026-12-02) of LSS_Reader2 `04b4a1d`'s reflectivity error propagation against the covariance contract (doc 19): Monte Carlo verification, the issues filed there (Dave-J-W/LSS_Reader2#372–#380), and the XModJointFit-side work | `handoff/23-lss-reader2-audit/` (scripts, read-only against an LSS_Reader2 clone) |
| 24 | `24-spec-ws3-library.md` | design spec (approved 2026-12-02, amended in implementation 2026-12-03) for roadmap WS3, the joint-fit library: GUI-independent `.jpar` I/O, a `.jfits` folder of exact snapshots, autosave, reopening as a live fit ready for MCMC, staleness and moved files, comparisons, the per-dataset view, starting values from another fit, the **File > Fit library** menu; implemented (`720d2b0` to `4b20423`, final-review fix wave `139486d` to `9ecafba` plus its docs commit, §13.9), record and real-data entry sizes in §13 | `joint_data_io.py`, `joint_fit_library.py`, `joint_fit_compare.py`, `joint_fit_values.py`, `joint_fit_library_gui.py` (new), `joint_fit_io.py`, `joint_fit_spec.py`, `Joint_Fit_Routines.py`, `xmodfit.py` |
| 25 | `25-plan-ws3-library.md` | task-by-task implementation plan for doc 24 (14 tasks; tests IO/K/S/L/E/St/A/C/D/V, GUI IO5/G1, real-file harness); executed 2026-12-03 | as doc 24, plus `validate_joint_library.py`, `validate_joint_library_real.py`, `validate_jointfit_gui.py` |
| 26 | `26-lss-patching-original-vs-lss2.md` | the reflectivity patch and its error propagation, stage by stage, in the original chemmatcars/LSS_Reader (`7d2467f`) against LSS_Reader2 (`04b4a1d`, updated 2026-12-03 for `20205f78`: the stitched default of #379 and the other answered issues; §5 explains the original's spline merge): frame sums, monitor, repeats, join factor, merge, folded error vs the covariance sidecar, normalisation, export; read from the code, not run | companion to doc 23 |
| 27 | `27-spec-optional-covariance-terms.md` | implementation spec (2026-12-03): read the v1 sidecar's `optional_terms` in `covariance_core` (LSS_Reader2 #375's `between_scan`); an entry the producer applied is on by default, before this it was silently dropped; loader policy, reporting, `.xpar`/`.jpar` persistence, the GUI "Optional terms" control, tests; implemented (`2659fd9`..`fbb86e2` plus the T3 commit), record in §8 | `covariance_core.py`, `joint_fit_spec.py`, `joint_fit_io.py`, `xmodfit.py`; reference sidecars in `handoff/23-lss-reader2-audit/375/` |
| 28 | `28-plan-optional-covariance-terms.md` | task-by-task implementation plan for doc 27 (3 tasks: loader and core tests C9; fit-time reporting, persistence and the library round trip C10/G7/O1; the GUI control G8 and the record); executed 2026-12-03 | as doc 27, plus `validate_covariance.py`, `validate_covariance_gui.py`, `validate_joint_library.py` |
| 30 | `30-data-needs.md` | the measurements our checks are waiting for, in one table (started 2026-12-04): for the reflectivity error excess (doc 29, on branch `claude/counting-excess-source`, not yet merged into develop), the still-against-moved frames, back-to-back repeats, alternating counting times, short-frame stills, a reverse-order scan, other samples, the private-run refit and the PILATUS3 dispersion test, cross-referenced to LSS_Reader2's `DATA_NEEDS` | — |
| 31 | `31-spec-point-scatter-term.md` | **SHELVED** spec (2026-12-04; shelved 2026-12-08, as LSS_Reader2 now carries X itself and reduction stays there): a user-set per-point scatter u·R per dataset, off by default and never fitted, as a sensitivity test against LSS_Reader2's constant counting scale; producer-exported terms (spec 27) preferred; §7 lists what makes it obsolete (LSS_Reader2 #456, #457) | `covariance_core.py`, `Fit_Routines.py`, `Joint_Fit_Routines.py`, `joint_fit_stats.py`, `joint_fit_spec.py`, `joint_fit_io.py`, `xmodfit.py` (when implemented) |
| 32 | `32-spec-wrong-results-and-setup.md` | short spec (approved and implemented 2026-12-04): crystallographic waters dropped from protein PDBs, in the model and the viewer (A1.13); the viewer's XPR depth (A1.15), with the reference points measured by `32-measure-viewer-top.py`; the centring step refuted by measurement (A1.14); one requirements base, `SETUP.md` and a fresh-env proof (A1.11, audit P5); implementation record in §7, including A1.19 and the upstream `requirements.txt` conflict found on the way | `Functions/pdb_cache.py`, `Tools/StructureViewer/NGLViewerDialog.py`, `validate_pdb_template.py`, `validate_viewer_values.py`, `validate_model_selection.py`, `SETUP.md`, `requirements*.txt` |
| 33 | `33-plan-wrong-results-and-setup.md` | task-by-task plan for doc 32 (5 tasks); executed 2026-12-04 inline | as doc 32 |
| 36 | `36-guide-covariance-statistics.md` | study guide (2026-12-08), not a spec: the statistics of the covariance work, from χ² to the generative model, GLS, Cholesky whitening, data vs model mode (Peelle), Log scale, log det and the exact likelihood (§8: what ln det C does, the Neyman/Pearson worked example, which modes see it), absolute error bars, the WS2 split and diagnostics; glossary and reading list. Written from specs 17, 20, 27, 34 §3; the specs win on any disagreement | — |
| 36 | `36-walkthrough/` | executed notebook (2026-12-09) companion to the guide, on real data: the NX-school DPPC monolayer (LSS_Reader2 sample data, scans 6–9) reduced by the legacy and the new chain, fitted three ways (old file + independent errors, new file + independent errors, new file + covariance); builds Σ, W, C, L and the whitened residual by hand and checks them against XModFit; finds case 2 drifting to an unphysical thin-head minimum and an S8 tension of −2.4σ. `covariance_walkthrough.ipynb` (+ `.html`), `data/`, `reduce_nx_school.py`. **Part 2** (`covariance_walkthrough_part2.ipynb` + `.html`, scripts and cached results in `part2/`) answers the follow-ups. It covers the homometric pipeline under the three error treatments (family A vs B, the head ρ·d valley), case 1's agreement being start-dependent, σ_meas + per-scan prior scale factors as the exact independent-error form of the covariance fit, low q and fixed yscale (yscale 1.06 is a real 6 % discrepancy), no resolvable third box, and both S1-opened joins in tension ([LSS_Reader2#557](https://github.com/Dave-J-W/LSS_Reader2/issues/557)). `part2/resolution/` (2026-12-10) tests a resolution-smeared `XLayers` model (the beam kernel measured by LSS_Reader2) on the full curve: resolution is not what breaks the low-q fit. A 5 % plateau-vs-above-edge level step is (subphase density, normalisation or footprint). The experiments needed are in LSS_Reader2's `docs/DATA_NEEDS_ADDENDUM_XMODJOINTFIT.md`. **`summary/legacy_vs_covariance.pdf`** (2026-12-10) is the short, human-readable version: legacy reduction + independent-error fit against new reduction + covariance fit only. It covers what changes in the data and in the error estimate, how to read a covariance fit, and what changes downstream. Five pages, no code; `make_figures.py` rebuilds it | runs on the `cmc-py39` kernel; `part2/compute.py` needs `XRR_PIPELINE_DIR` (the pipeline's `xrr.py`) |
| 37 | `37-model-independent-edp.md` | the model-independent EDP enumerator (2026-12-10): one individual dataset in, the resolution-limited-grid EDPs consistent with it out (convex kinematic autocorrelation fit, exact zero-flip family, Parratt polish, full-Hessian certification, Sobol completeness audit), then a z-space fit of the current model to each EDP, a reflectivity check/refine, and a push into the tables with layer-table resizing; coherent vs incoherent lateral mixtures; measured Phase-0 numbers in §6 | `edpscan/` (new), `Tools/ModelIndependent/`, `validate_edpscan.py`, `validate_edpscan_gui.py` |
| 38 | `38-gui-checklist.md` | hand-run GUI checklist (2026-12-22): the WS6 joint-MCMC features (parallel covariance sampling, report block, frozen-C check, resume, LOO, library), audit P4 items, fixes A1.21–A1.23, and a fresh-machine install from `SETUP.md`; a results table for outcomes | — |
| 15 | `15-plan-ws0-test-safety-net.md` | task-by-task plan for roadmap WS0: shared `check()`, runner, synthetic GLS regression, baseline | `tests/` |

Two research write-ups that `05-xpr-julia.md` summarises — `STAGE2_SEEDING_PLAN.md` and
`SEEDING_STUDY_TIM1.md` — **moved to `../xpr-seeding-study` on 2026-09-04** along with the
rest of the study, so its references to them as "at the repo root" now point there. It
says which of their sections are superseded.

## 4. Verification status — read this before trusting anything

These documents were written by reading the code and the development notes. They were
**not** produced by running the code. An audit pass is deliberately deferred and will
work from section 7 ("Claims to verify") of each document, consolidated in
`11-audit-plan.md`.

Rough confidence by category, as recorded by the chats that built each one:

- **Validated headless, and exercised live by the user:** joint least-squares fitting,
  individual XLayersPDB MCMC including the new seeding, the plotting/overlay work.
- **Validated headless, never clicked through live:** several joint-MCMC GUI paths, the
  per-dataset fit ranges in a real 2-dataset joint fit.
- **Research-grade, not a user-facing feature:** everything under `julia/` and the
  bake-off harness.
- **Known incomplete:** GID2D's fit-and-interpret step; every one of the six catalogued
  structure-viewer improvements. (Covariance/GLS joint MCMC runs in parallel since WS6,
  spec 34; its exact model-mode likelihood is deferred.)

## 5. Conventions that will bite you

Three hard-won rules that are not visible from the code, repeated here because breaking
any of them fails silently:

1. **Every `.py` in a `Functions/<category>/` folder is treated as a fittable model
   class named after the file.** Never put a helper module there — it will be listed as
   a model and crash the function list. Shared helpers go in `Functions/` root
   (`pdb_cache.py`, `gid2d_core.py`, `pdb_geometry.py`, `xpr_backend.py` are all there
   for this reason).
2. **Fixed-parameter cell text is `eval()`ed.** A `choices` value that happens to be a
   valid Python name comes back as that object, not the string — this is why the GID2D
   mode is `'map2d'` and not `'map'`.
3. **Headless testing needs the `cmc-py39` interpreter**, `QT_QPA_PLATFORM=offscreen`,
   an injected `xraydb` stub, and an `if __name__ == '__main__':` guard in any script
   that reaches a spawn multiprocessing Pool. Details in `09-validation-and-env.md`.
