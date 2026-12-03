# 27 — Optional covariance terms: read `optional_terms` from v1 sidecars

**Status:** spec, ready to implement (written 2026-12-03). **Origin:** LSS_Reader2 #375 and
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
  - Without the line, reload uses `'applied'`. That keeps every file written so far
    byte-identical on save.
- **`.jpar`** (`joint_fit_io.py` blocks, `joint_fit_spec.add_dataset`):
  - Add a per-dataset `cov_optional` field, written only when it is not `'applied'`.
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
   - `.xpar` and `.jpar` with the default write no new line;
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
