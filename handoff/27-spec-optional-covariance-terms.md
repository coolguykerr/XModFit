# 27 — Optional covariance terms: read `optional_terms` from v1 sidecars

**Status:** implemented 2026-12-03 (plan doc 28; record in §8). Written 2026-12-03. **Origin:** LSS_Reader2 #375 and
the check recorded in doc 23 §4.1. **Scope:** XModFit only. LSS_Reader2 needs no change.

## 1. The defect

Since LSS_Reader2 b2a49456 / 7b460697 (#375), every patch sidecar carries a top-level
`optional_terms` list. Today it holds one entry, `between_scan`: the step error between
scans, which applies only to joins where the sample moved. The user switches it on in the
reader with Preferences › Reduction options › "Between-scan error", or with
`Experiment.reflectivity(between_scans=True)`. It is off by default.

- **Off:** `applied: false`. The reader's Σ has no between-scan term, `terms[stitch]` is
  that Σ, and the entry is only offered.
- **On:** `applied: true`. The reader's Σ includes the term, but the sidecar keeps it **out
  of** `terms[stitch]`, as XModFit asked in #375 ("never folded into `stitch`"), and stores
  it only under `optional_terms`.
- So `stitch` is the same in both files (checked on the reference pair: equal to 6e-16, and
  the optional `cov` identical). Only `applied` differs, and with it what the reader meant
  the fit to use.

`covariance_core._v1_load` ignores unknown top-level keys (contract doc 19 §2.6), so it
never reads `optional_terms`. **With the term switched on, XModFit fits without it, and
reports nothing.** On the reference sidecar (§6), the `stitch` that XModFit loads differs
from the reader's Σ by 82 % of Σ's largest element, and the dropped term's trace is 0.80 of
Σ's.

The #375 issue body promised: "XModFit will add an opt-in switch, so that fits can be
compared with and without the term." This spec is that switch. One thing the promise did
not foresee: a term the producer has already applied must be **on by default**.

## 2. The format, as LSS_Reader2 writes it (c194232b)

```json
"terms": [ {"name": "stitch", "kind": "multiplicative", "scope": "dataset",
            "labels": [...K], "weights": [...N x K], "cov": [...K x K], "provenance": {...}} ],
"optional_terms": [
  {"name": "between_scan", "kind": "multiplicative", "scope": "dataset",
   "applied": true,
   "labels": [...same K labels as stitch], "weights": [...same N x K as stitch],
   "cov": [...K x K], "provenance": {"source": ..., "applied": true, "steps": ..., "steps_95": ...,
   "joins": ..., "minutes": ..., "sample_moved": ..., "slope_changed": ..., "table": ...,
   "tails": ..., "note": ...}}
]
```

- An entry is a v1 term object (doc 17 §7.1) plus a boolean `applied`, and it is validated
  by the same rules. `labels` and `weights` equal `stitch`'s, but must not be assumed equal.
- `optional_terms` is absent when there is no term to offer (for example, a low-Qz-only
  patch). The other sidecar producers (npz, `_c_factors.txt`, bundles) never write it.
- The reader's own mirror of our loader, `lss_core.gls.load(source, optional=())`, takes a
  tuple of names, or `True` for all. **It ignores `applied`, so it has the same blind spot.**
  Do not copy its default.

## 3. Required behaviour

### 3.1 Loader (`covariance_core.py`)

1. `load_covariance(path, raw_path=None, optional='applied')`. Pass `optional` through the
   registry to the v1 loader only; the other loaders accept the argument and ignore it. Do
   not change the `register_loader` signature for third-party loaders without keeping old
   two-argument loaders working.
2. The values of `optional`:
   - `'applied'` (default): promote the entries with `applied` true; offer the rest.
   - `'all'`: promote every entry.
   - `'none'`: promote nothing. This is the old behaviour, kept for comparisons.
   - A list or tuple of names: promote exactly those. A name the file does not have raises
     `CovarianceError` naming the file's available entries, because the user is present at
     load time (doc 17 §6.5).
   - Anything else raises `TypeError`/`ValueError`.
   - Use strings, not `True`/`False`/`None`. A boolean `optional` invites the wrong default.
3. A **promoted** entry is parsed by `_v1_term` (all of doc 17 §7.1's checks). It is
   appended to `terms` after the file's own terms, in file order. Its
   `provenance['optional'] = {'applied_by_producer': <bool>, 'included_by': <policy>}`.
   `_refuse_duplicate_names` then runs over the combined list, so a name clash with `stitch`
   is refused.
4. An entry that is **not promoted** is still validated: a malformed one refuses the file,
   as a malformed term does. It is recorded, not dropped silently.
5. `DatasetCovariance` gains two fields at the end, with defaults:
   - `optional_offered: List[dict]`, one per entry: `{'name', 'applied_by_producer',
     'included'}`;
   - `optional_policy: str`, the policy used, or the list as a tuple.

   **Every positional constructor must pass them on:** `subset`, `without_terms`, `_v1_load`
   and the legacy/npz loaders. A forgotten pass-through silently resets them.
6. `optional_terms` that is not a list, or an entry without `name` or without a boolean
   `applied`, refuses the file with a message naming the rule.

### 3.2 Reporting (doc 17 §6.5, memory `error-policy-degrade-and-report`)

Promoted terms are ordinary terms, so the existing report lists them (doc 17 §6.6). In
addition:

- **Applied, but excluded by the user's policy** (`'none'`, or a list that omits it): a
  warning on the fit's `warnings` and in the report. For example: "dataset X: optional
  covariance term between_scan was applied by the producer (LSS_Reader2) and is left out
  of this fit at your request".
- **Offered, not applied, not included:** one informational report line, not a warning.
  For example: "optional term between_scan is available (not applied by the producer)".
- **Included:** the term's report line says "optional, applied by the producer" or
  "optional, included at your request".
- The GUI status line after `attach_covariance_to` names the promoted terms when there are
  any (`xmodfit.py` `_cov_status`).

### 3.3 Persistence

- **`.xpar` / fit-result header** (`xmodfit.py` `_covariance_header_lines` and
  `_apply_loaded_covariance`):
  - Write `Covariance Optional=<policy>` **only when it is not `'applied'`**. A list is
    written comma-separated.
    *(Amended in implementation, 2026-12-03, ruling R3 of §8.3:)* the line is also written,
    as `applied`, whenever the attached covariance offers optional terms. Its absence
    together with an applied entry then marks a file saved before this change, so the
    note of §3.4 does not fire on every reload. A sidecar without `optional_terms` still
    writes no line.
  - Without the line, reload uses `'applied'`. That keeps every file written so far
    byte-identical on save.
- **`.jpar`** (`joint_fit_io.py` blocks, `joint_fit_spec.add_dataset`):
  - Add a per-dataset `cov_optional` field, written only when it is not `'applied'`
    (amended in implementation, 2026-12-03: or when the sidecar offers optional terms, as
    for `.xpar`; the line is `#CovOptional: <policy>`).
  - `JointFitSpec` entries carry it. `compile` → `load_or_note` and
    `build_jointfit_from_selection` pass it to `load_covariance`.
- **Reload equality:** `joint_fit_spec._cov_file` reloads the sidecar and checks
  `_cov_equal` against the attached object. **It must reload with the attached object's
  `optional_policy`.** Otherwise every covariance with a promoted term is reported as "no
  longer holds the attached covariance".
- **Embedded covariances** (WS3 library, `embedded_cov`): check that the serialiser writes
  the effective term list (including the promoted terms) together with `optional_offered`
  and `optional_policy`, so that a round trip reproduces the fit. Doc 24 is the WS3 spec.

### 3.4 Behaviour change for saved fits

A `.xpar`/`.jpar` saved before this change, whose sidecar has an applied `between_scan`,
will now fit **with** the term on reload. That is the correction, not a regression. The
first fit after reload should report the change once, for example: "optional term
between_scan now included (applied by the producer; earlier XModFit versions ignored it)".
Base the note on the absence of the `Covariance Optional` line together with the presence
of an applied entry. Do not add a version field for this.

### 3.5 GUI (minimal; the full UI is WS4)

- When the attached covariance offers optional terms, show a per-dataset control beside
  the covariance mode (`_cov_sync_mode_combo`): "Optional terms: as produced / all / none".
  A named subset is script and `.jpar` only, for now.
- Changing it reloads the attached covariance with the new policy, through
  `attach_covariance_to`, so the x/y match runs again.
- Also add it to the joint panel's `covTable`, if that is cheap; otherwise leave it for WS4
  and say so in the report.
- *(Amended in implementation, 2026-12-03; §8.4, T3 choices 1 to 3.)* The control is
  `covOptionalComboBox`, labelled "Optional terms", on its own row under the covariance
  mode; label and combo are hidden unless the selected dataset's covariance offers
  optional terms. A named-subset policy shows as an extra item `custom (<names>)`, and the
  combo is disabled while it is selected. A choice made in the control drops a pending
  §3.4 note. A refused reload (the sidecar moved or changed) keeps the attached covariance
  and puts the combo back. The joint panel's `covTable` is left for WS4: an inherited entry
  already carries the attached policy.

## 4. Not in scope

- LSS_Reader2 changes. Optionally, the reader could also write an applied term as its own
  named entry in `terms`, so that old loaders include it. That would be a fail-safe for
  collaborators on older XModFit. It is not needed once this spec lands; raise it on #375
  only if the owner wants it.
- Robust (Student-t) step tails (doc 23 §5 item 7).
- The other new top-level keys, `normalisation`, `qoff` and `sqz` (#378): ignored as
  today. Using them as priors is doc 23 §5 item 6.

## 5. Tests (strict; add to `validate_covariance.py` and the quick runner)

New section `section_c9(cc)` (or the next free letter and number), using JSON fixtures
built in the test from `GOOD` (`Data/` fixtures; see doc 09), plus the two reference files
in §6:

1. **Default promotes applied:** `on_ref.cov.json` → terms `[stitch, between_scan]`. Σ
   assembled from the loaded terms (W Σ_K Wᵀ summed) is the reader's switched-on Σ, `stitch.cov + between_scan.cov` (K × K, shared W).
   The reader's own test (`test_between_scan_sidecar.py`) holds this to 1e-9 relative.
   With the fixtures alone: the on file's promoted pair must equal the off file's
   `stitch` + its offered entry exactly, and the on file's `stitch` must equal the off
   file's (6e-16 measured).
2. **Default does not promote offered:** `off_ref.cov.json` → `[stitch]`;
   `optional_offered == [{'name': 'between_scan', 'applied_by_producer': False, 'included': False}]`.
3. **`'all'`** on the off file → two terms; **`'none'`** on the on file → `[stitch]`, plus
   the warning of §3.2 at fit time.
4. **Names:** `('between_scan',)` promotes it; `('nonesuch',)` raises `CovarianceError`
   naming `between_scan`.
5. **Refusals:** a malformed unpromoted entry (bad cov shape, not PSD, missing `applied`)
   refuses the file. An entry named `stitch` is refused as a duplicate.
6. **Pass-through:** `subset(index)` and `without_terms()` keep `optional_offered` and
   `optional_policy`.
7. **Persistence round trips:**
   - `.xpar` and `.jpar` with the default write no new line (amended 2026-12-03: on a
     sidecar with `optional_terms` they write the `applied` line, §3.3);
   - with `'none'` they write it and reload to the same terms;
   - `_cov_file` reports equality for a promoted covariance.
8. **Fit-level:** a single fit and a 2-dataset joint fit on the on file give χ² equal to a
   fit with a hand-built `DatasetCovariance` holding the same two terms (1e-10).
9. **No change elsewhere:** every existing `validate_covariance*.py` and
   `validate_joint_library.py` check passes unchanged; the `GOOD` fixture has no
   `optional_terms`.

Run `tests/run_all.py --quick` before and after (doc 09).

## 6. Reference material

- `handoff/23-lss-reader2-audit/375/on_ref.cov.json` and `on_ref.txt`: between_scans on
  (`applied: true`).
- `handoff/23-lss-reader2-audit/375/off_ref.cov.json` and `off_ref.txt`: the same patch,
  with the term offered.
- Both were written by LSS_Reader2 c194232b from its synthetic bare-water three-scan chain
  (`xs.chain_plan`, seed 5, `errors='budget'`, qoff 3e-4, norm_factor 2.5); 75 points,
  K = 3. Synthetic, so safe to commit. Both carry the #378 keys too.
- `handoff/23-lss-reader2-audit/375/check375.py`: regenerates them and prints what XModFit
  loads against the reader's Σ. It needs an LSS_Reader2 clone (run from it) and the scratch
  deps of doc 23 §4.1. It is **not** needed for the tests above.
- The reader's code: `lss_core/covariance_export.py` (`sidecar_dict`, `optional_terms`),
  `lss_core/gls.py` `load(optional=)`, `tests/test_between_scan_sidecar.py`.
- XModFit specs: doc 17 §6.5 (error policy), §6.6 (persistence, report) and §7.1 (v1
  rules); doc 19 §2.6 (extending the file); doc 23 §4.1 and §5 item 1.

## 7. Unverified

- Whether the reader will add more optional terms (#380 suggested a frame-level term). The
  design takes any number, by name.
- Whether `scope: 'shared'` optional terms will appear. If one does, it must follow the
  existing shared-term rules (conflicting cov → private, with a warning) once promoted.
  This is not tested, because no producer writes one.

## 8. Implementation record

Implemented 2026-12-03 by `28-plan-optional-covariance-terms.md`, commits `58ef4ad` (the
plan) to `e83ab34` (T3, which added this record), on `develop` (nothing pushed); the final
review's fix wave (§8.8) followed in `40432b0`. Each task had a
review; T1 and T2 needed one fix round each, and their re-reviews were clean. `2b89c39`
("doc 26 updated for LSS_Reader2 20205f78") is another session's docs commit interleaved on
`develop`; it is not part of this work. Changed: `covariance_core.py`, `joint_fit_spec.py`,
`joint_fit_io.py`, `joint_fit_orchestration.py`, `joint_fit_panel.py` (the mode-note
filter only), `Joint_Fit_Routines.py` (4 lines: the §3.2 warnings), `xmodfit.py`.
Harnesses: `validate_covariance.py` (C9, C10), `validate_covariance_gui.py` (G7, G8),
`validate_joint_library.py` (O1). Not touched: `Fit_Routines.py`, `Data_Dialog.py`,
`Functions/<category>/*`, LSS_Reader2.

### 8.1 Commits

- `58ef4ad` docs: plan doc 28.
- `2659fd9` T1: the loader promotes applied entries and records the offered ones
  (`normalize_optional`, the `optional_offered` / `optional_policy` fields, the
  `optional=` keyword with the two-argument-loader fallback, the `report_block` lines).
  `d4e105a` fix 1: a JSON `null` `optional_terms` is absent (R2); `subset` copies
  provenance one level deeper; the optional label is keyed on `optional_offered`, not on
  the term's provenance.
- `67e7396` T2: the policy saved with fits (`.xpar` `Covariance Optional=`, `.jpar`
  `#CovOptional:`), the §3.2 warning on every fit (single and joint), the §3.4 note,
  `_cov_file` reloading with the attached policy, the WS3 library round trip.
  `fbb86e2` fix 1: the line is written as `applied` when the sidecar offers optional
  terms (R3); the joint panel's mode change keeps the §3.4 notes.
- `e83ab34` T3: the single-fit GUI control
  `covOptionalComboBox` (§3.5), test section G8, this record, doc 23 §4.1 / §5 item 1, the
  README index line for doc 28.

### 8.2 Tests

| Harness, section | Task | What it covers (spec §5 item) |
|---|---|---|
| `validate_covariance.py` C9 (63 checks) | T1 | C9.1 default promotes applied; Σ equals the reader's switched-on Σ (4.4e-16; `stitch` on vs off 6.06e-16) (§5.1). C9.2 the off file gives `[stitch]` and the exact `optional_offered` (§5.2). C9.3 `all` / `none` (§5.3). C9.4 names, and `('nonesuch',)` refused naming `between_scan` (§5.4). C9.5 refusals, including `null` / `{}` / `""` / `0` and a `stitch`-named entry (§5.5). C9.6 `subset` / `without_terms` pass-through, no aliasing (§5.6, review focus 5). C9.7 a promoted entry keeps its own W (review focus 1). C9.8 bad policy types and words. C9.9 a two-argument third-party loader. C9.10 `GOOD` unchanged (§5.9). C9.11 the library `_enc` / `_dec` round trip |
| `validate_covariance.py` C10 (38 checks) | T2 | the policy text round trip; P2 `.jpar` lines, parse, restore, `compile`, the §3.2 warning on every fit (not DEGRADED, in the WS2 snapshot), the pre-change `.jpar` §3.4 note once per dataset; P3 `_cov_file` equal / changed for `applied`, `none`, a tuple (review focus 2); `spec_from_jointfit`, `build_jointfit_from_selection`; F1 χ² of a single and a 2-dataset joint fit equals a hand-built two-term covariance, model and data mode, relative difference 0.0 (§5.8) |
| `validate_covariance_gui.py` G7 (16 checks) | T2 | P1 the `.xpar` line (`applied` on an offering sidecar; `none` and `all` round trips), the §3.2 warning in every report, the status line; P4 a pre-change `.xpar` (line stripped) reloads both terms and gives the §3.4 note once (review focus 4); `GOOD` writes no line; the joint panel's mode change keeps the §3.4 note |
| `validate_covariance_gui.py` G8 (15 checks) | T3 | the control: hidden without a covariance and for `GOOD`; shown at `as produced` for `on_ref`, the status line naming `between_scan`; `none` reattaches `[stitch]` and the next fit warns; `all`, and back; a named subset shows `custom (between_scan)`, disabled, and the item goes away on reattach; a choice after a pre-change `.xpar` drops the §3.4 note; a removed sidecar is refused with a message, keeping the covariance and the combo; reselecting the dataset shows its policy; removing the covariance hides the control |
| `validate_joint_library.py` O1 (23 checks) | T2 | P5: file-backed `applied`, embedded `applied` and file-backed `none` reopen via `live` with the result restored, a 1e-10 residual and `snapshots_equal`; the embedded record keeps both fields and both terms; the `#CovOptional:` lines; a pre-change stored `.jpar` reopens with one note per dataset (review focus 3) |

Check counts at the T3 commit: `validate_covariance.py` 307, `validate_covariance_gui.py`
101, `validate_joint_library.py` 826, `validate_jointfit_gui.py` 157,
`validate_joint_ws1.py` 89. Every pre-existing check passes unchanged (§5.9).

Revert evidence (scripted swap and restore, md5 checked each time). T1: the pre-T1
`covariance_core.py` fails C9; dropping the `subset` pass-through fails C9.6; reusing
`stitch`'s W fails C9.7; skipping validation of unpromoted entries fails C9.1. T2: the
pre-T2 files fail 11 of 289 checks in `validate_covariance` (C10), G7, and O1 "file-backed
none"; the pre-fix-round files fail 5 + 3 + 3 checks (the `applied` line, the reload
without a note). T3: without the control G8 fails at "the window has
covOptionalComboBox"; with the §3.4-note drop disabled, G8 "choosing none after an old
.xpar" fails (the stale note is reported).

### 8.3 Rulings (made during implementation)

- **R1.** Execute on `develop` with explicit-path commits, as WS3 did: another session
  commits docs in the same checkout. Cost if wrong: interleaved history (it happened:
  `2b89c39`).
- **R2.** (T1) A JSON `null` `optional_terms` is treated as absent, not refused (doc 19
  §2.6 extension tolerance: a producer writing `null` means "nothing offered"). `{}`, `""`
  and `0` are still refused as "not a list". Cost if wrong: a malformed file loads without
  its optional terms (no offered entries recorded).
- **R3.** (T2) The policy line is also written, as `applied`, whenever the attached
  covariance has `optional_offered` entries, so the absence of the line together with an
  applied entry identifies a pre-change save; saves on sidecars without `optional_terms`
  stay byte-identical. Reason: the §3.4 note must not fire on every reload of a default
  save. Cost if wrong: new `.xpar` / `.jpar` files on LSS sidecars carry one extra line.
  (§3.3 and §5.7 amended.)

### 8.4 Amendments to this spec and deviations from the plan

Written into the sections above, each marked "amended in implementation, 2026-12-03":
§3.3 (`.xpar` and `.jpar`, R3), §3.5 (the control as built), §5.7 (the `applied` line).

T1 choices, accepted at review:

- An entry named `stitch`, or the same entry twice, is refused whatever the policy, so a
  file never loads under one policy and fails under another (§5.5 names only the promoted
  case).
- The informational "available" report line is written only for an entry that is neither
  applied nor included; an applied but excluded entry gets the §3.2 warning instead.
- `optional_policy` is stored normalised but not canonicalised: `()` stays `()`, not
  `'none'`. Legacy loaders always report `'applied'`.

T2 choices, accepted at review:

- The §3.2 warnings are plain run warnings: not `_Downgrade` (no `DEGRADED FIT:` on a fit
  that runs as asked) and not `cov_notes` (which would make `FitLibrary.live` treat the
  entry as incomplete).
- The joint §3.4 note is prefixed `dataset <name>: `, since two datasets would otherwise
  give identical lines; the single-fit note is the verbatim text.
- `DatasetEntry.cov_offers_optional` caches whether a `.jpar` entry's sidecar offers
  terms, so `jpar_text` does not reload sidecars (it probes once, only when unknown).
- `_cov_equal` also compares `optional_offered` (review focus 2: a `none` covariance would
  otherwise still compare equal after its sidecar dropped `optional_terms`).

T3 choices (implementer's, for the record):

1. The control is its own row, "Optional terms", under "Covariance Mode". Label and combo
   are hidden, not only disabled, unless the covariance offers optional terms, so the dock
   is unchanged for every other covariance.
2. A named subset adds an item `custom (<names>)` and disables the combo; selecting
   another dataset or reattaching removes the item.
3. A choice made in the control drops a pending §3.4 note ("now included"), which no
   longer describes what the user chose; a pending downgrade or mode note is kept. A
   refused reload (the sidecar moved, or was edited out of match) keeps the attached
   covariance, says why in a message, and puts the combo back.
4. The joint panel's `covTable` control is **left for WS4**. A covTable entry inherited
   from the attached covariance already carries its policy (`inherit_covariances`); an
   explicit `cov_path` takes `cov_optional` from a script or a `.jpar`.

### 8.5 Reviews

Every task was reviewed against the plan, this spec and the plan's review focus. T1 (one
Important: `null` refused, against R2) and T2 (two Importants: R3 not implemented, and
three tests asserting the opposite) each had one fix round, which closed every item. The
five review-focus cases have tests: C9.7 (own W), C10 P3 (edited sidecar), O1 (library
round trip), G7 P4 (pre-change `.xpar`), C9.6 (`subset`).

### 8.6 Quick suite

`tests/run_all.py --quick` (`QT_QPA_PLATFORM=offscreen`, cmc-py39 and cmcars as
registered) on the working tree of the T3 commit, 2026-12-03, started on an idle machine
(no other `python.exe` running): **61 PASS, 0 FAIL, 8 SKIP, 0 TIMEOUT**, 563 s of harness
time. No re-run was needed.

| Result | Harnesses |
|---|---|
| PASS (61) | every quick harness, including `validate_covariance.py`, `validate_covariance_gui.py`, `validate_cov_stitching.py`, `validate_joint_library.py`, `validate_jointfit_gui.py`, `validate_joint_ws1.py`, `validate_joint_gls.py`, `validate_joint_stats.py`, `validate_joint_diag.py` |
| SKIP, slow (3) | `tests/recovered/compare_models.py`, `tests/recovered/test_joint_abort.py`, `validate_fastscan.py` |
| SKIP, external data (5) | `tests/recovered/check_aproj.py`, `tests/recovered/test_xpr_fitting.py`, `tests/recovered/test_xpr_stage1.py`, `validate_xpr.py` (XPR-main test data), `validate_joint_library_real.py` (bilayer bundle and TIM3 files; also slow) |

Longest rows: `tests/recovered/validate_parallel_sampling.py` 119 s,
`tests/recovered/test_joint_emcee.py` 99 s, `tests/recovered/test_joint_parallel.py` 45 s.
The full suite was not run for this work.

### 8.7 Notes and open items

- **Left to WS4:** the optional-terms control in the joint panel's `covTable` (T3 choice
  4); an editor for a named subset (script and `.jpar` only, §3.5).
- **Deferred to WS4** (final review, finding 5): a §3.4 note pending on the host side
  (from a `.xpar` loaded in the single-fit GUI, `_cov_pending_notes`) is consumed only by
  the next single fit. A joint fit that inherits that covariance (`inherit_covariances`)
  never reports it, so a user who goes straight from the old `.xpar` to a joint fit is not
  told that `between_scan` is now included. The joint fit does include the term; only the
  one-time note is lost.
- **Deferred minors** (ledger, T2 review): the sidecar is loaded twice for the §3.4 note;
  the joint §3.2 warning named the full `<n><>path` data key rather than the basename
  (fixed in the final review's wave, §8.8); the v1 loader does not keep the file's top-level `producer` key, so the warning names
  `LSS_Reader2` from the fallback; re-picking the same sidecar path in the joint panel
  keeps the inherited policy (undocumented); a term name containing a comma would not
  round-trip through the policy line (no producer writes one).
- **Upstream merge surface** (`xmodfit.py` is shared with upstream): against `58ef4ad`,
  100 lines added and 12 removed in 11 hunks: `self.covariance_optional` in `__init__`; the `optional=` argument and the
  status suffix in `attach_covariance_to`; `_cov_forget`; the `Covariance Optional=` line
  in `_covariance_header_lines`, `loadParameters` and `_apply_loaded_covariance`; the §3.2
  warnings in `_cov_set_x`; and T3's row in the fit dock with `_cov_sync_optional_combo` /
  `_cov_optional_changed` (one call added to `_cov_sync_mode_combo`).

### 8.8 Final review fix wave

The whole-branch review (after `e83ab34`) found one Important and five Minors. The
reviewer's probes were a library entry fitted with `'none'` and stored without its
`#CovOptional:` lines (a real pre-change entry: XModFit then ignored the term), and a GUI
session loading an old `.xpar` and then a new one. Code and tests: `40432b0`; this record
and the doc 23 wording: the docs commit that adds this subsection.

| # | Finding | Change | Test (RED before, GREEN after) |
|---|---|---|---|
| 1 | (Important) A stale §3.4 note was reported for a file saved after this change. `attach_covariance_to` drops only the `_CovDowngrade` pending notes, and `_apply_loaded_covariance` wrote `_cov_pending_notes[key]` only when there were notes. Loading an old `.xpar` and then a new one with no fit between, or loading the old one, saving and reloading, left the note pending, and the next fit said "earlier XModFit versions ignored it". The pre-mode note ("saved before covariance modes existed") had the same latent pattern. | `_apply_loaded_covariance` replaces the dataset's pending reload notes with this load's, and pops the key when there are none: a parameter-file load supersedes an earlier one's reload notes (downgrades are already dropped by the attach). Covers both notes. | G7: "old .xpar then a new one, no fit between", "old .xpar resaved … and reloaded", "pre-mode .xpar then a new one" (no `remove_covariance_from` between the loads) |
| 2 | (Minor) O1 did not test a real pre-change entry. Such an entry reopens without a result ("reproduction check failed … refit before MCMC"), with the §3.4 note in `jf.warnings`, and nothing linked the two. | `JointFit._optional_reload_hint`: when the reproduction check fails and a dataset's §3.4 note is on `warnings`, the warning ends "The entry was saved before XModFit read optional covariance terms, and between_scan is now included (applied by the producer), which explains the mismatch". | O1 "real pre-change entry": no result, one note per dataset, both terms in; the warning carries the sentence once, and is in the report's notes |
| 3 | (Minor) The joint §3.2 warning and the joint §3.4 note printed the full `<n><>C:\…\D0.txt` key. | `covariance_core.dataset_label(key)` (the basename, as `xmodfit.py` names datasets) used by `Joint_Fit_Routines.perform_fit` and `joint_fit_io` (`.jpar` load). Two datasets on the same data file now give identical lines (accepted: the reviewer's choice of the GUI's naming). | C10.2: the warning names `D0.txt`; the old-`.jpar` notes are exactly `dataset D0.txt: <note>`, `dataset D1.txt: <note>`; the one-dataset note |
| 4 | (Minor) An unrecognised policy word in a saved file (`Applied`) parsed as a one-name tuple and failed with "optional term 'Applied' is not in …". | `load_covariance`: a one-name tuple that matches no entry but matches a policy word case-insensitively is refused as "unknown optional-terms policy 'Applied' … the policy values are 'applied', 'all', 'none' (lower case)". Not accepted case-insensitively: the words stay exact, as `normalize_optional` requires. A future word that is not a case variant still gets the entries message (it is indistinguishable from a term name). | C9.8: `Applied`, `ALL`, `None` refused with the policy message; `('nonesuch',)` keeps the entries message |
| 5 | (Minor) A host-side §3.4 note never reaches a joint fit that inherits the covariance. | Recorded, deferred to WS4 (§8.7). | — |
| 6 | (Minor docs) Doc 23 §5 item 1 still said "Until this lands, report it whenever such an entry is dropped"; this record named "the T3 commit". | Sentence removed and the range given as `2659fd9`..`e83ab34` in doc 23 (only that hunk committed; another session's #440 row is left unstaged); `e83ab34` named here. | — |

Revert evidence (scripted swap and restore, md5 checked after each): without the pop,
G7 fails 3 of 104; without the hint, O1 fails 1 of 828; with the raw names, C10.2 fails 5
of 312; without the policy-word branch, C9.8 fails 3 of 312.

Check counts after the wave: `validate_covariance.py` 312, `validate_covariance_gui.py`
104, `validate_joint_library.py` 828, `validate_jointfit_gui.py` 157,
`validate_joint_ws1.py` 89, all passing.

Quick suite (`tests/run_all.py --quick`, `QT_QPA_PLATFORM=offscreen`) on `40432b0`:
**61 PASS, 0 FAIL, 8 SKIP, 0 TIMEOUT** (the same 8 skips as §8.6); no re-run needed. One
other `python.exe` was running when it started, so the machine was not fully idle.

Not changed: reopening the same pre-change entry again reports the §3.4 note again,
because `live` does not rewrite the stored `.jpar` (an entry is immutable until updated).
