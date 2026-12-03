# Optional Covariance Terms Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** XModFit reads the `optional_terms` list of LSS_Reader2 v1 sidecars. A term the producer applied (`applied: true`) is included by default. A term only offered is reported, not used. The policy is selectable per dataset and is saved with the fit.

**Architecture:** `covariance_core` promotes entries into `terms` according to a policy and records what was offered on `DatasetCovariance`. Reporting reads those two new fields. `.xpar`/`.jpar` carry the policy only when it is not the default. The GUI gets one combo per dataset.

**Tech Stack:** Python 3.9 (`C:/Users/kerr/.conda/envs/cmc-py39/python.exe`), numpy, PyQt5 (offscreen for tests).

**Spec:** `handoff/27-spec-optional-covariance-terms.md` (written 2026-12-03; the user asked for it to be implemented the same day). Section numbers below refer to it. Background: doc 23 §4.1 and §5 item 1; doc 17 §6.5–§7.1; doc 19 §2.6.

## Global Constraints

- Interpreter `C:/Users/kerr/.conda/envs/cmc-py39/python.exe`; headless `QT_QPA_PLATFORM=offscreen`; GUI harnesses stub `xraydb` as `validate_jointfit_gui.py` does.
- The policy values are exactly `'applied'` (default), `'all'`, `'none'`, or a list/tuple of names. A boolean or `None` raises `TypeError`. An unknown string raises `ValueError`. An unknown name raises `CovarianceError` naming the available entries (§3.1.2).
- A sidecar without `optional_terms`, and every non-v1 loader, behaves exactly as today. The `GOOD` fixture and every existing `validate_covariance*.py`, `validate_joint_*.py` and `validate_jointfit_gui.py` check pass unchanged (§5.9).
- The `.xpar` line `Covariance Optional=<policy>` and the `.jpar` per-dataset `cov_optional` are written only when the policy is not `'applied'`, so default saves stay byte-identical (§3.3).
- Third-party two-argument loaders registered with `register_loader` keep working (§3.1.1).
- Every positional `DatasetCovariance(...)` construction passes `optional_offered` and `optional_policy` through (§3.1.5).
- Degrade and report: an applied term excluded by the user is a fit warning; an offered term not included is an informational report line (§3.2).
- Forward compatibility (doc 25 Global Constraints, "Forward compatibility"): Python-3.9 syntax, `from __future__ import annotations` is already in `covariance_core`, no deprecated numpy/pandas APIs, and scoped Qt enums in new GUI code.
- Not touched: `Fit_Routines.py`, `Data_Dialog.py`, `Functions/<category>/*`.
- Commits: explicit `git add <paths>`; never push; another session commits docs on develop, so never stage its files; messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. **An `optional_terms` entry whose `weights` differ from `stitch`'s** (§2: "must not be assumed equal"): it is promoted with its own W. Test C9.7.
2. **A sidecar re-attached after its file was edited to drop `optional_terms`:** `_cov_file` must report it as changed, not as equal. Test P3 in Task 2.
3. **A reopened WS3 library entry whose embedded covariance carries a promoted term:** the round trip reproduces the fit (`snapshots_equal`, and the `live` reproduction check). Test P5 in Task 2.
4. **A saved `.xpar` from before this change on an applied sidecar:** reload includes the term and reports the one-time note of §3.4. Test P4 in Task 2.
5. **`subset()` on a covariance with promoted terms** (the GUI's column-mask path): the promoted terms are subset like the others, and the two new fields survive. Test C9.6.

---

### Task 1: Loader, data model and core tests (§3.1, §5.1–5.6)

**Files:** Modify `covariance_core.py` (`DatasetCovariance` ~52-112, `register_loader`/`load_covariance` ~119-139, `_v1_load` ~256-278, `from_legacy_meta` ~562, `_npz_load`/`_cf_load`/`load_bundle` ~579-615, `report_block` ~463). Test: `validate_covariance.py` (new `section_c9`, called from `main`).

**Interfaces (produces):**
- `DatasetCovariance` gains `optional_offered: List[dict] = field(default_factory=list)` and `optional_policy: object = 'applied'`, at the end. Each offered dict is `{'name': str, 'applied_by_producer': bool, 'included': bool}`. `subset` and `without_terms` pass both through.
- `load_covariance(path, raw_path=None, optional='applied')`. The registry calls a loader with `optional=` only if its signature accepts it (`inspect.signature`, cached); two-argument loaders are called as before.
- `normalize_optional(policy) -> str | tuple`: validates and canonicalises the policy (lists become tuples). It is used by `load_covariance` and by the persistence code.
- `_v1_load(path, raw_path=None, optional='applied')`: validates every entry (§3.1.6, plus `_v1_term` on each, promoted or not), then promotes according to the policy. A promoted term gets `provenance['optional'] = {'applied_by_producer', 'included_by'}` and is appended after the file's terms. `_refuse_duplicate_names` runs on the combined list. The two new fields are set.
- `report_block` adds `optional, applied by the producer` or `optional, included at your request` to a promoted term's line, and one line `optional term <name> is available (not applied by the producer)` per offered entry that is not included.

- [ ] **Step 1: Write the failing tests** in `section_c9(cc)`:
  - C9.1 is spec §5.1 on `handoff/23-lss-reader2-audit/375/on_ref.cov.json` and `off_ref.cov.json`:
    - the default gives terms `['stitch','between_scan']`;
    - the on file's promoted pair equals the off file's `stitch` plus its offered entry exactly;
    - the on file's `stitch` equals the off file's within 1e-12 relative;
    - the assembled Σ is `W(stitch.cov + between_scan.cov)Wᵀ`.
  - C9.2–C9.6 follow §5.2–§5.6.
  - C9.7 is Review Focus 1: a fixture built in the test from `on_ref` with the entry's `weights` scaled by 2 is promoted with those weights.
  - C9.8: `optional=True`, `None` and `'yes'` raise the specified errors.
  - C9.9: a two-argument third-party loader still loads.
- [ ] **Step 2: Run** `validate_covariance.py`. Expected: the C9 checks FAIL.
- [ ] **Step 3: Implement** the interfaces above.
- [ ] **Step 4: Run** `validate_covariance.py`, `validate_cov_stitching.py`, `validate_covariance_gui.py`, `validate_joint_gls.py`, `validate_joint_stats.py` and `validate_joint_library.py`. Expected: all PASS, and the existing counts are unchanged apart from the new C9 checks.
- [ ] **Step 5: Commit** `covariance_core.py validate_covariance.py`, message "Optional covariance terms T1: loader promotes applied entries; offered ones recorded".

### Task 2: Reporting at fit time, persistence, saved-fit note, library round trip (§3.2–§3.4, §5.3, §5.7–5.8)

**Files:** Modify:
- `Joint_Fit_Routines.py`: where the covariance downgrades and notes are added, and `_report`;
- `xmodfit.py`: `_covariance_header_lines` ~5229, `_apply_loaded_covariance` ~5245, the `#Covariance Mode=` parse ~5345, `attach_covariance_to` ~4379, `_cov_status` ~4372, and the single-fit covariance report path;
- `joint_fit_io.py`: the block write ~772 and parse ~987 for `#CovOptional:`;
- `joint_fit_spec.py`: `DatasetEntry.cov_optional`, `add_dataset`, `load_or_note` ~539, `_cov_file` ~591, `spec_from_jointfit` ~765;
- `joint_fit_orchestration.py`: `build_jointfit_from_selection`.

Test: `validate_covariance.py` (new `section_c10`), `validate_covariance_gui.py`, `validate_joint_library.py`.

**Interfaces (consumes Task 1; produces):**
- `DatasetEntry.cov_optional: object = 'applied'`. `compile` passes it to `load_or_note(name, path, raw_path, optional=...)` and then to `load_covariance`. `.jpar` per-dataset line `#CovOptional: <policy>` (a list is written comma-separated), written only when the policy is not `'applied'`; `parse_jpar` returns `block['cov_optional']`.
- `.xpar` header line `Covariance Optional=<policy>`, written only when the policy is not `'applied'`. `_apply_loaded_covariance` reads it and passes it to `attach_covariance_to(..., optional=...)`. `self.covariance_optional[data_key]` holds the GUI's per-dataset policy (default `'applied'`).
- `_cov_file(cov, data_path)` reloads with `optional=cov.optional_policy`.
- Fit-time warning, exact text (§3.2): `"dataset %s: optional covariance term %s was applied by the producer (%s) and is left out of this fit at your request"`. The producer is `cov.provenance`-derived when known, else `LSS_Reader2`. It appears on `jf.warnings` (joint) and in the single-fit report.
- One-time saved-fit note (§3.4): `"optional term %s now included (applied by the producer; earlier XModFit versions ignored it)"`. It is emitted when a `.xpar`/`.jpar` without the policy line attaches a sidecar that has an applied entry. It is reported once with the next fit's report and then cleared.

- [ ] **Step 1: Write the failing tests:**
  - P1: an `.xpar` with the default policy writes no new line. With `'none'` it writes the line and reloads to `[stitch]`, and the next fit carries the §3.2 warning.
  - P2: the same for `.jpar` (`jpar_text` → `spec_from_jpar` → `compile`).
  - P3: `_cov_file` reports equality for a promoted covariance, and reports a change when the sidecar is rewritten without `optional_terms` (Review Focus 2).
  - P4 (Review Focus 4): a pre-change `.xpar` on `on_ref` reloads with both terms, and the note appears once.
  - P5 (Review Focus 3): a 2-dataset joint fit on `on_ref` stored in a `FitLibrary`, both file-backed and with the covariance embedded, reopens via `live` with a passing reproduction check. The embedded record keeps `optional_offered` and `optional_policy`.
  - F1 (§5.8): a single fit and a 2-dataset joint fit on `on_ref` give χ² equal, to 1e-10, to fits on a hand-built `DatasetCovariance` holding the same two terms.
- [ ] **Step 2: Run** the three harnesses. Expected: the new checks FAIL.
- [ ] **Step 3: Implement** the interfaces above.
- [ ] **Step 4: Run** `validate_covariance.py`, `validate_covariance_gui.py`, `validate_joint_library.py`, `validate_jointfit_gui.py`, `validate_joint_ws1.py` and `validate_column_limits.py`. Expected: all PASS.
- [ ] **Step 5: Commit** the changed files. Message: "Optional covariance terms T2: policy saved with fits, warnings and notes at fit time".

### Task 3: GUI control, docs, quick suite (§3.5)

**Files:** Modify `xmodfit.py` (`_cov_sync_mode_combo` ~4515, the covariance-mode row ~1019), and the joint panel `covTable` in `joint_fit_panel.py` only if cheap. Docs: `handoff/27-spec-optional-covariance-terms.md` (a new `## 8. Implementation record`), `handoff/23-spec-lss-reader2-error-audit.md` (§4.1 #375 row and §5 item 1: implemented), `handoff/README.md` (index 28), `handoff/09-validation-and-env.md` if it lists harness sections.

**Interfaces:** a combo `covOptionalComboBox` with items `as produced` / `all` / `none` (mapping to `'applied'` / `'all'` / `'none'`). It is visible and enabled only when the selected dataset's attached covariance has `optional_offered`. Changing it calls `attach_covariance_to(data_key, cov.source, raw_path, optional=...)`, which reruns the x/y match, stores `self.covariance_optional[data_key]`, and updates `_cov_status`, which names the promoted terms. A named-subset policy shows as `custom (<names>)`, disabled for editing (script/.jpar only).

- [ ] **Step 1: Write the failing tests** in `validate_covariance_gui.py`:
  - attaching `on_ref` shows the combo at `as produced`, with a status line naming `between_scan`;
  - choosing `none` reloads with `[stitch]`, and the next fit warns;
  - attaching the `GOOD` fixture hides the combo.
  - If `covTable` gets the control, add a joint-panel check too; otherwise record "left for WS4" in the report.
- [ ] **Step 2: Run** it. Expected: FAIL.
- [ ] **Step 3: Implement**, using scoped Qt enums in the new code.
- [ ] **Step 4: Run** `validate_covariance_gui.py` and `validate_jointfit_gui.py`. Then run `tests/run_all.py --quick` in the background, re-running any TIMEOUT alone on an idle machine before calling it a failure. Expected: 0 FAIL.
- [ ] **Step 5: Write** the implementation record (commits, tests, rulings, deviations, quick-suite table) and the doc 23 updates. **Commit** the code and docs with explicit paths. Message: "Optional covariance terms T3: GUI policy control; record".
