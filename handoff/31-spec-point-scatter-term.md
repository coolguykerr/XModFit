# 31 — A user-set per-point scatter term, for sensitivity tests (SHELVED)

**Status: SHELVED 2026-12-08 by the user. Do not implement.** The paradigm is that all
reduction, error model included, happens in LSS_Reader2, and XModFit fits the data and
covariance it is given. LSS_Reader2 now carries the excess itself (× 1.08 plus X = 0.135 %
folded into σ_meas, #457, 9df4d333), so this term is not needed. A beamtime's own X is set
in LSS_Reader2's Errors pane ("Excess fraction (%)") at reduction, not here. In linear
model mode X stays at the data's intensity, as the counting σ does; the difference from
recomputing it at the model is far below what a fit can see. The text below is kept as
the record of the design, not as a plan.

**Earlier status: TENTATIVE.** Written 2026-12-04 at the user's request, as
the alternative to LSS_Reader2's constant counting scale (s = 1.12).
**Updated 2026-12-07** for LSS_Reader2 #457 (C112) and #456 (C113), both closed; §1.1 has
their results. Neither made the spec obsolete, and both support its form (§7). It stays
tentative: the owner has not decided whether the producer exports a term (§2), and the
still-against-moved test (A1) and repeats (A2) are open. Re-read §7 before starting.
**Updated 2026-12-08: the producer now carries X itself.** The owner changed LSS_Reader2's
default (#457, 9df4d333): the counting part × 1.08 plus X = 0.135 % of each point's net,
folded into each point's σ (`TwoDDetector.netROI`), not exported as an `optional_terms`
entry. So for LSS_Reader2 files reduced from 2026-12-08 on, this term must stay at u = 0:
adding it counts X twice (§2, §7). The spec keeps its use for older files, other
producers and sweeps, which is narrower than before. #462 is closed and refuted (§1.1).

**Origin:** doc 29, on branch `claude/counting-excess-source` and not yet in develop; doc
23 §4.1; doc 30. **Scope:** XModFit only. It is meant as a sensitivity test ("does any
conclusion depend on the excess?"), not as the correction of record. The correction of
record should come from the producer of the data (§2).

## 1. What it is for

The NX DPPC scans scatter beyond counting statistics in a way a constant scale on σ does
not describe. The two-term fit gives s 1.07 with a per-point excess X = 0.31 % of R
[0.23, 0.37]. In counts bins, s is 1.16 below 10⁵ counts and 1.84 above, against replays
of 1.19 and 0.95. C63's private runs give X 0.10 % with s 1.05–1.14 instead. The excess is
not seen at a fixed position (S13). Its source is unknown (doc 29 §5–§6).

### 1.1 The private data (LSS_Reader2 #457, #456; their measurements)

- **#457** (C112, `docs/studies/excess_scatter/per_run/summary.md`). C63's 18 runs: 26 182
  windows, 17 beamtimes, each read against 20 counting-only replays.
  - **Both forms are present.** The counting scale is 1.116 pooled, where replays read
    1.03–1.05 (about 1.07–1.08 over pure counting). On top of it, X is 0.10 % (0.14 % with
    s held at 1). About 1.6 % of windows are wild, which the outlier part takes.
  - **s over replay rises with counts:** 1.04 / 1.09 / 1.24 / 1.60 from < 10⁴ to ≥ 10⁶
    counts per point, in 11 of 17 runs.
  - **X is 0–0.31 % by run** (median 0.13 %). The NX value (0.31 %) is at the top.
  - **Per point it is neither uniform nor tied to conditions.** In 8 of 18 runs X varies
    between scans by τ 0.10–0.30 % beyond one X per run. Points since the scan start, rate,
    Qz, counting time and background share all give the same bright X (0.11–0.14 %). What
    carries it is the scan and the beamtime.
- **#456** (C113, `docs/studies/time_stability/summary.md`). 15 still 1 s series of one
  beamtime.
  - **No 2–10 s part:** it is ≤ 0.029 % at 2 s.
  - **At a fixed position the excess is fast,** sub-second, from the beam or the sample:
    0.106 % at 2 s. It predicts 36 % (10⁵–10⁶ counts) to 52–66 % (≥ 10⁶) of the scans'
    excess in other beamtimes. The rest is motion or noisier beamtimes.
- **#462 (closed 2026-12-08, e936e6a2): refuted.** The reader's box σ is exactly Poisson.
  The apparent 11–18 % excess was the budget's monitor term (0.04 % per frame); the
  brightest series had unflagged full counters, now flagged and left out. No part of the
  scale sits in the stated σ.
- **#504 (C130) and #507 (C131), closed 2026-12-07/08.** X differs between beamtimes,
  0–0.47 %, and is not carried by the run cycle (a cycle's beamtimes differ, Δln L 51 for
  13), the sample height, the time since alignment, the slits or the footprint. So one u
  per dataset (one beamtime) is the right granularity; one u for all data is not.
- **The calibrated counting scale** (#457 comments, C130): 1.082 (slab truth) or 1.067
  (spline truth), as a ratio; C63's 1.12 was never read against replays.

**What this means here.**
- **The form of §3 fits.** An excess that is fast, independent from point to point and
  proportional to R is what a diagonal multiplicative term models.
- **One u per dataset is a simplification.** X varies by scan and beamtime, so the sweep
  should bracket it (§3.5: 0, 0.1, 0.13 and 0.3 %).
- **A per-scan u** is a possible extension (§4). The stitch term's W rows already say which
  scan each point belongs to.

Until the producer exports a measured term, a user needs a way to ask how a fit changes
if every point carries an extra independent error u·R:

σᵢ² → σᵢ² + (u·Dᵢ)²

Here D is the intensity the covariance mode uses (the data, or the model). The user sets
u per dataset. It is off (u = 0) by default and never fitted: the user's decision of
2026-12-04 was not to fit an excess term whose source is unknown.

## 2. Relation to the producer's term (read first)

- **What the producer did (2026-12-08).** Not the route below: X is folded into each
  point's σ by default (s = 1.08, X = 0.135 %, the median of 17 beamtimes). It reaches
  XModFit inside the error column and the covariance diagonal, with nothing to switch.
  By a grep of LSS_Reader2 `2f828eda`, the sidecar does not record the counting scale or
  X, so XModFit cannot tell from a file whether X is in it (unverified, §8). Record the
  reader version and its error settings with the data.
- **The route first suggested, not taken.** #457 suggests that LSS_Reader2, if the
  owner adopts a per-point term, export it as its own `optional_terms` entry (for example
  `point_scatter`: multiplicative, W = I, cov = X² I). XModFit reads that today (spec 27):
  an applied entry is on by default, and leaving it out is reported.
- **This spec is the fallback.** It covers data from other producers, data exported before
  such a term exists, and a sweep over u for a sensitivity test.
- **Never count the excess twice.** LSS_Reader2's default error column carries the scale,
  and since 2026-12-08 X as well (× 1.12 alone before that). XModFit cannot remove it: the sidecar records neither the counting scale nor the
  split of `sigma_meas` (checked on a c9361761 sidecar: `error_column` names only √diag C).
  Until the sidecar records the scale, the report states the risk (§3.3).
- **Which counting scale to export with** (revised 2026-12-07 for #457):
  - #457 measures the counting scale itself at about 1.07–1.08 over pure counting, so
    exporting at scale 1 would understate the faint points. At 1.12 the scale is about
    4 % above that measurement.
  - **The cleanest sensitivity test:** export at the measured scale, if the reader offers
    it, plus u.
  - **Otherwise,** export at 1.12 and treat u as on top of it. The X values of #457 model
    (c) were fitted with s free, so they are already "on top of a scale".
  - What not to do: fit at scale 1 with the X of #457 model (b) (0.14 %) as if the two were
    the same.
  - ~~**#462** may lower the measured scale for bright PILATUS data.~~ Refuted
    (2026-12-08). Record which reader version made the file all the same.
  - **Since 2026-12-08** the reader's default is already the measured scale (1.08) plus
    X. Use u only on files reduced with X = 0 (before 12-08, or with the pane's "Excess
    fraction (%)" at 0), or to test a beamtime's own X against the median: then reduce
    with X = 0 and set u to that beamtime's X.

## 3. Required behaviour

### 3.1 The term

- **The function.** `covariance_core.with_point_scatter(cov, u, x=None, y=None, yerr=None)`
  returns a new `DatasetCovariance` with one extra term:
  `CovTerm('point_scatter', 'multiplicative', cov=u²·I_N, weights=I_N, scope='dataset',
  provenance={'user_set': True, 'u': u})`.
- **With no covariance attached** (`cov` None), it builds one from the data:
  `sigma_meas = yerr`, `terms = []`, then adds the term.
- **u = 0** returns `cov` unchanged, and None stays None, so a fit with the option off is
  bit-for-bit today's.
- **It already flows through `assemble`.** A multiplicative term with W = I gives
  diag((u·D)²) on the Linear scale and u² on the Log scale (`_loading`). `subset` keeps the
  W rows. Being private (`scope='dataset'`), it never couples datasets. Nothing in
  `assemble` changes.
- **Validation:** 0 ≤ u < 0.2, finite, or `CovarianceError`. 0.2 is a guard against a
  percent typed as a fraction.
- **Where it is applied.** The term is added at fit time, not at load time, so changing u
  needs no reload. Apply it where the fit's blocks are built:
  - the single fit's covariance path: `Fit_Routines.py`, where `cc.Block(cs, …)` is made
    for `assemble` (about line 763 at `34da94f`);
  - the joint fit's block builders in `Joint_Fit_Routines.py` (about lines 792, 826, 1574
    and 1899) and in `joint_fit_stats.py` (about lines 359 and 1081).

  Line numbers are as of `34da94f`; find the `cc.Block(` calls again before editing.
- **A dataset with no covariance attached** goes through the covariance path while u > 0.
  The mode is `data` by default, so that a diagonal C reproduces weighted least squares
  with inflated errors. `model` mode is allowed and recorded.
  - *Open:* is `data` the right default for an unattached dataset? It is the user's call
    at implementation.

### 3.2 Guards

- **Duplicate term.** If the attached covariance already has a term named `point_scatter`
  (an optional entry included by policy, or a regular term), refuse to add another. Warn,
  naming the dataset: "point_scatter already supplied by <producer>; the user-set u is not
  applied".
- **No fitting of u.** u is not a fit parameter and never appears in the parameter table.

### 3.3 Reporting (doc 17 §6.5; memory `error-policy-degrade-and-report`)

- **In `report_block`'s term list:** `term point_scatter: user-set, u = 0.30 % of R
  (sensitivity test, not a measured term)`.
- **Once per fit, for an LSS_Reader2 sidecar** (`producer.name` 'LSS_Reader'): "the error
  column may already include LSS_Reader2's counting scale (default 1.12); with a user-set
  point scatter the excess may be counted twice. Export with counting scale 1 for this
  test." If a later sidecar records the counting scale, use it: warn only when the scale
  is above 1.
- **Fit summary:** the χ²_red band (doc 20) is unchanged. The report states that χ²
  depends on u.

### 3.4 Persistence

Written only when u > 0, so every existing file stays byte-identical:

- **`.xpar`:** a line `Point Scatter=<u>`, a fraction, with the covariance lines or alone
  when no covariance is attached. On reload, set u and reattach the synthetic covariance
  if needed.
- **`.jpar`:** a per-block line `#PointScatter: <u>` in `joint_fit_io` and a field
  `point_scatter` (default 0.0) in the `joint_fit_spec` entry. Carried by `subset`-style
  copies and by `joint_fit_library` snapshots (WS3 full snapshot).
- **Missing line** = 0.0. Old files reload unchanged.

### 3.5 GUI (minimal)

- **Single fit:** a per-dataset spin box, "Point scatter (% of R)", on its own row under
  `covOptionalComboBox`. It shows for every dataset, attached or not. Default 0, step
  0.05 %, maximum 20 %. Changing it marks the fit stale, like a mode change.
- **Joint panel:** a column in `covTable` if cheap; otherwise script and `.jpar` only, and
  say so in the record.
- **Optional, phase 2:** a "Point-scatter sensitivity" action that refits at u ∈ {0, 0.1,
  0.13, 0.3} % (editable; #457's run median 0.13 %, its range 0–0.31 %) and tabulates each parameter's shift in units of its u = 0 error, with
  χ²_red. Through WS3's comparison (`joint_fit_compare`) if that fits; otherwise a plain
  table.

## 4. Not in scope

- Fitting u, or any automatic estimate of it. The estimate belongs to the producer, with
  replay calibration (#457).
- A time-correlated drift term (S13: about 0.5 %, τ ≳ 80 s). It needs point timestamps in
  the sidecar and a measured τ (#456, `DATA_NEEDS` 34). A separate spec, if ever.
- Removing a counting scale from `sigma_meas`. That is impossible without the producer
  recording it.
- Changing LSS_Reader2.
- **A per-scan u** (#457: X varies between scans by τ 0.10–0.30 % in 8 of 18 runs). It is
  possible later: the stitch term's W gives each point's scan, and u_scan could weight the
  diagonal by scan. Leave it out until a producer measures X per scan. A user cannot set
  it sensibly by hand.
- **Wild points** (#457: 1.6 % of windows, some beyond 100 σ). That is a robust likelihood,
  not a variance term (doc 23 §5 item 7).

## 5. Tests (strict; `validate_covariance.py`, plus the GUI validator for §3.5)

1. **Construction.** For u = 0.003 on a 12-point sidecar, `assemble` adds exactly
   diag((u·D)²) in Linear and u²·I in Log, in data and in model mode. Check against a
   direct computation to 1e-12.
2. **Off is identical.** u = 0 gives C, L and the fit result identical to today's, bit for
   bit, with a covariance and without one.
3. **No covariance attached.** With u > 0 in data mode, the whitened χ² equals the weighted
   least-squares χ² with σ² = yerr² + (u·y)², to 1e-10.
4. **Subset and masks.** The term survives `subset` and the frozen fit mask (CLAUDE.md
   rule 4: one mask per `perform_fit`).
5. **Duplicate guard.** A sidecar with an applied `point_scatter` optional term plus a
   user-set u: the user term is refused, with the warning.
6. **LSS warning.** It appears once per fit for an LSS_Reader2 sidecar with u > 0, and not
   for other producers or at u = 0.
7. **Persistence round trip.** `.xpar` and `.jpar` with u > 0 reload to the same u and the
   same C. Files with u = 0 are byte-identical to today's. The fit library snapshot keeps u.
8. **Recovery on synthetic data.** Inject u_true = 0.3 % into synthetic reflectivity with
   counting noise, and fit at u = 0, 0.3 % and 0.6 %. χ²_red is ≈ 1 only at the true u, and
   the parameter pulls have SD ≈ 1 there.
9. **Joint fit.** Different u on two datasets: block-diagonal, with no coupling through
   the term.

## 6. Reference material

- Doc 29 (branch `claude/counting-excess-source`): §4.1 s by counts, §4.2 mechanism
  replays, §4.4 the still series, §4.5 curve shape, §4.6 counting time, §5 mechanisms.
- Doc 30: data needs E1–E8. LSS_Reader2 `docs/DATA_NEEDS_ADDENDUM_XMODJOINTFIT.md` A1–A8;
  #456, #457.
- Spec 27: the optional-terms machinery this term must not duplicate.
- `covariance_core.assemble` and `_loading`: the multiplicative-term algebra used here.

## 7. When this spec becomes obsolete or must change

- ~~**#457 finds a scale on σ, not a fraction of R**: drop this spec.~~ **Did not happen
  (2026-12-04, C112).** Both are present: a scale of about 1.07–1.08 and X of 0–0.31 % by
  run. s over replay rises with counts in 11 of 17 runs.
- **LSS_Reader2 carries a measured X: happened 2026-12-08, in a different form.** It is
  folded into σ by default, not exported as a term (see the status note). The spec stays
  for older files, other producers, sweeps and per-beamtime tests; the duplicate guard now
  has nothing to detect, so the report's warning (§3.3) must say that LSS_Reader2 files
  from 2026-12-08 on already carry X.
- **LSS_Reader2 exports a measured `point_scatter` term:** spec 27 already covers it. Keep
  this spec only if the sweep (§3.5 phase 2) or non-LSS data still need it, and keep the
  duplicate guard.
- **#456 or the repeat scans find the excess is correlated in time** (a component with τ
  comparable to the point spacing): a diagonal term is the wrong form. A correlated kernel
  on point timestamps would be needed, and that is a different spec.
  - **#456 (2026-12-05, C113): not in 2–10 s.** That part is ≤ 0.029 % at 2 s. The
    fixed-position excess is sub-second, so it is independent between points; the diagonal
    form fits.
  - **Still open:** the repeats (A2, `DATA_NEEDS` 34), for a slow drift shared by
    neighbours (S13: about 0.5 %, τ ≳ 80 s).
- **A1 (still against moved frames) finds the excess is tied to motion:** the form here
  still fits, since every scan point moves. Its size may then depend on the move (motor,
  distance), which would argue for the producer's term over a user-set u.

## 8. Unverified

- **The block-builder line numbers** are from `grep` at `34da94f`, not traced through each
  call path. The implementer must confirm that every fit-time `cc.Block(` gets the term,
  including the WS2 statistics (`joint_fit_stats.py`) and LOO.
- **Data mode as the right default for an unattached dataset:** the user's call.
- **Whether `report_block` can carry a per-term note** without a format change was not
  checked.
- **§1.1 is LSS_Reader2's agent's measurements, read from its summaries;** not re-run here.
  The 1.12 against 1.07–1.08 question it flagged is resolved: the default is now 1.08
  (#457, 2026-12-08).
- **Whether the sidecar records the error model** (counting scale, X): a grep of
  LSS_Reader2 `2f828eda` found no `excess_fraction` in the export code; not traced through
  a saved sidecar.
