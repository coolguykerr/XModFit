# Reflectivity patching and its errors: the original LSS_Reader against LSS_Reader2

**Written 2026-12-02** from the code of both programs. Neither was run for this document.
**Updated 2026-12-03** for LSS_Reader2 `20205f78`, after the issues filed from doc 23 were
answered. The largest change is #379 (9ff6024f): the default output no longer uses the
original merge (§5, §8).

- **The original:** [chemmatcars/LSS_Reader](https://github.com/chemmatcars/LSS_Reader) at
  `7d2467f` (2026-11-04), the parent of the fork. Its reflectivity patch is
  `mainwindow.pilRefPatchData` → `pilRefPatchNext` → `oneDjoin`. Frame sums are in
  `TwoDDetector.peakLocate` and `TwoDDetector.sumROI`.
- **The fork:** [Dave-J-W/LSS_Reader2](https://github.com/Dave-J-W/LSS_Reader2), first read
  at `04b4a1d` and re-read at `20205f78`. Its patch is in `lss_core/reflectivity.py`,
  `patching.py`, `stitching.py`, `covariance_export.py` and `experiment.py`
  (`output_curve`). The error models are in `lss_core/errors.py`.

Companion to `23-spec-lss-reader2-error-audit.md`, which holds the measurements and the
issue list. Issue numbers below are LSS_Reader2's.

## 1. One frame becomes one point

Both versions do the same box sum. The signal box S is centred on the reflected beam
(`peakLocate` refines the centre). Two background boxes, B1 and B2, sit either side of it,
offset by the background angle along H or V.

- net = S − (B1 + B2)/2
- σ² = σ_S² + (σ_B1² + σ_B2²)/4
- Each pixel's error is √(pixel value) (`TwoDDetector.openFile`: `errorData = sqrt(imageData)`).
  The Pilatus applies a flat-field correction (after its rate correction), so pixel values
  are not exactly raw photon counts.
  - The owner measured that this changes the dispersion by only about ±1 % (#380).
  - Repeated frames from NX school 2025dec agree: each pixel is Poisson.
  - The box sum is not Poisson: neighbouring pixels co-fluctuate (doc 23 §3.2).

**The only change in LSS_Reader2:** the counting part of σ is multiplied by s = 1.12
(`counting_scale`, the measured within-scan excess, C63). Since #380 (C107), the reader
treats 1.12 as a **lower bound** on the within-scan scatter. Its 6-point test filters out
any error shared by neighbouring points, so only repeat scans can measure that part
(`DATA_NEEDS` 34).

## 2. Monitor normalisation

**Original** (`TwoDDetector.peakLocate`):
- It divides by the monitor count M **pixel by pixel**, giving each pixel
  σ² = σ_I²/M² + I²/M³. The second term treats the monitor as Poisson counts.
- `sumROI` then adds the pixels' errors in quadrature. That treats the monitor's fluctuation
  as independent in every pixel, when one reading moves the whole frame together.
- So the monitor term is Σ rᵢ²/M instead of (Σ rᵢ)²/M, which is understated whenever the
  signal is spread over many pixels. `lss_core/errors.py` (the `'legacy'` model) documents
  this.

**LSS_Reader2, the `'budget'` model** (the default since 2026-11-28):
- The counting part is Σσᵢ²/M².
- The monitor part is one amplitude per frame, (N/M)·u_M, with u_M = 0.04 %. Within a frame
  the amplitudes add linearly; separate frames add in quadrature.
- For a background-subtracted box this gives
  var = s²[σ_S² + (σ_B1² + σ_B2²)/4]/M² + (N/M)²u_M².
- A dark point, with σ = 0, gets one count's error, not zero (#376, e1e1d2e).

## 3. Repeated scans at the same Qz

**Original** (`pilRefSSMerge`): a plain mean of the y values, with error √(Σσ²)/n. That is
right only when the scans had equal monitors.

**LSS_Reader2** (`merge_identical`): ΣN/ΣM, point by point. That weights each scan by its
monitor, which is correct.

## 4. The factor at each join

Scans are sorted by Qz and joined in that order.

**Original** (`oneDjoin(mtype='merge')`). Scan b's factor is fitted against **the merged
curve so far** (scan a below):
- Scan b goes through a cubic spline in linear intensity (`interp1d(kind='cubic')`). The
  spline is evaluated at scan a's Qz points from the start of scan b onward.
- The ratio y_a / spline_b is fitted with a constant: `curve_fit(polynomial, x, y, p0=[1],
  sigma=yerr)`. yerr combines scan a's error with scan b's error column, also put through a
  spline.
- `curve_fit`'s default `absolute_sigma=False` rescales the factor's error by √(χ²/dof). That
  can make the error larger **or smaller** than the counting error.
- The factor drawn in the patch dialog (`mtype='fac'`) comes from a different estimator, a
  ratio of sums. It is not the factor applied on "Next".

**LSS_Reader2, `patching.joint_factor`** (the fit in every LSS_Reader2 path except legacy):
- One smooth curve, a polynomial in ln(R/R_F), is fitted through both scans' points by
  Poisson Gauss–Newton. The factor δ = ln f is a parameter of that fit. No spline is
  involved.
- The guard walks a ladder of (order, window) rungs and keeps the first with χ² p ≥ 0.7,
  else the best p (#374, still open; doc 23 §3.1).
- The error can only be inflated, ×max(1, √(χ²/dof)), never shrunk.
- Optionally, the absorbers' calibrated foil ratio is a prior (`chain(prior=known_steps)`).
  Joins that switch the same foil now get correlated foil errors (#373, 20401aa).

**What scan b is fitted against depends on the output** (#379):
- **`stitched` (default since 9ff6024f) and `points`:** `patching.chain` fits each scan
  against **the previous scan's own measured points**. Consecutive joins share no points, so
  their counting noise is independent (#373 part 2, measured).
- **`averaged` (an option) and every fallback:** `reflectivity.patch` fits scan b against
  the merged curve so far, which contains the spline values of §5. One curve reused across
  joins is why the averaged path had a 1.5× level-variance excess on the reaching-back plan
  (#373).

## 5. The merge

### 5.1 What the original does (`oneDjoin`, `mtype='merge'`)

Take scan a (the merged curve so far, Qz up to a_max) and scan b (starting at b_min < a_max).

1. Scan b is multiplied by its fitted factor f. Its error column becomes
   √(f²σ_b² + y_b²(σ_f/f)²), the folded error of §6.
2. Two cubic splines are built through **all** of scan b's points: one of the scaled
   intensity, `f2 = interp1d(x_b, y_b, kind='cubic')`, and one of its error column, `f2err`.
3. Below b_min, the output is scan a, unchanged.
4. **In the overlap** (scan a's points with Qz ≥ b_min), each output point sits at **scan
   a's Qz** and has
   - y = ½ (y_a + f2(Qz)),
   - σ = ½ √(σ_a² + f2err(Qz)²).
5. Scan b's own measured points in the overlap (Qz ≤ a_max) **are discarded**. They enter the
   output only through the spline.
6. Above a_max, the output is the rest of whichever scan reaches higher Qz, normally scan b
   (its measured, scaled points).

### 5.2 Why a spline

The two scans are measured on **different Qz grids**. Each scan has its own step, and the
grids are usually staggered, so a point of scan a has no partner in scan b at the same Qz.
To average two measurements at one Qz, one scan has to be estimated where it was not
measured. The original interpolates scan b onto scan a's grid with a cubic spline, in linear
intensity. The same spline gives the ratio y_a / f(Qz) in the factor fit (§4).

Averaging the overlap at all is a choice that comes from presenting a single curve with one
point per Qz. An overlap with two interleaved sets of points was evidently not wanted.

### 5.3 What the spline does to the values and the errors

- **The overlap points are part-interpolated.** Half of every overlap value is a spline
  estimate of scan b, not a measurement. Scan b's real points there are gone.
- **Where the grids coincide, the spline is exact:** at a node, `f2` returns scan b's point.
  The output is then the plain ½/½ mean of two measurements. It is not weighted by inverse
  variance, so it is not the best combination when the two errors differ. Its σ is still the
  correct σ of that mean.
- **The error column is interpolated, not propagated.** An interpolated value is a weighted
  sum Σ wᵢ y_bᵢ of scan b's points. Its variance is Σ wᵢ² σᵢ², not (spline of σ)². For a
  uniform grid and equal σ (computed here with the same `interp1d` cubic):
  - √Σwᵢ² is 0.93 a quarter of the way between nodes and 0.87 midway;
  - so the spline of σ **overstates** the interpolated value's own error by up to 15 %.
- **Neighbouring overlap points become correlated.** Consecutive interpolated values share
  scan b's points, and their errors correlate by about 0.12–0.26 in the same calculation. The
  output's σ column cannot carry this. The covariance sidecar of the averaged chain does not
  model it either (#379).
- **The net effect, measured:** #379's Monte Carlo found the averaged overlap points'
  variance understated by 10–32 %, with an unmodelled neighbour correlation. The spline's
  overstatement above is one ingredient. The ½/½ weighting, the dropped scan b points and
  the reuse of these points as the next join's reference are the others. This document does
  not split the net figure between them.
- **Interpolation bias.** A cubic spline in linear intensity through a steeply falling curve,
  or near a fringe minimum, can miss the true curve between nodes. *This is INFERRED and was
  not measured.* It matters most where the step is coarse compared with the fringe spacing.
- **The bias propagates.** The next join's factor is fitted against these averaged values,
  so any interpolation error in one overlap moves every later scan's level.

### 5.4 Does the final output contain the spline values?

| output | spline values in the file? |
|---|---|
| original LSS_Reader, every export | **yes**: every overlap point is ½ (measured a + spline of b) |
| LSS_Reader2 before 9ff6024f (2026-12-03), window default | **yes**: `stitching.join` is `oneDjoin` copied (plus a one-point-overlap guard and an optional known factor) |
| LSS_Reader2 now, default `stitched` | **no** |
| LSS_Reader2 now, `points` | **no** |
| LSS_Reader2 now, `averaged`, and its fallbacks (the legacy fit, the window's "Known ratio", joins too short for the joint fit, drops of merged-curve points) | **yes**, with a note in the output |
| LSS_Reader2 `_legacy` files (script path) | **yes**: they are the averaged chain |

The default **`stitched`** output (`experiment.output_curve` → `covariance_export.joint_covdata`
→ `PatchResult.stitch(merge='coincident')`):
- every measured point is kept, scaled by its scan's factor, and sorted by Qz;
- points whose Qz agree within 1e-6 are averaged by inverse variance, with W rows split by
  the same weights;
- nothing is interpolated.

On staggered grids almost nothing coincides, so the overlap keeps both scans' points,
interleaved. **`points`** (#341) never averages.

The patch window still steps through the averaged chain while you work. After Finish, the
curve on show, Export, the workbook and the sidecars all describe the selected output
(Preferences › Reduction options › "Reflectivity output"). On NX scans 6–9 the change moves R
by up to 1.3 % in the overlaps and by ≤ 2.8e-4 outside them. The error column in the
overlaps changes by −32 % to +95 % (OUTPUT_DECISIONS, C106).

## 6. How the factor's error reaches the points

**Original: the error is folded into the points.** Every point of scan b gets
σ² = f²σ_b² + y²(σ_f/f)². That leaves two problems:

1. **Correlations are lost.** All of scan b's points share the same factor error, but in the
   file it looks like independent noise on every point. A fitter treats one shared offset of
   the whole scan as many independent wiggles, which it can average away.
2. **Earlier factors are probably not carried forward.**
   - The next factor is fitted against the merged curve, with weights that include the folded
     error.
   - But the √(χ²/dof) rescaling sets the size of the error from the actual scatter of the
     ratios, and an error shared by all points produces no scatter.
   - So the two largely cancel, and the uncertainty in earlier factors probably does not
     reach later scans. *This is a reading of the code, not measured.*

The audit's Monte Carlo (doc 23 §3) is consistent with this. On the staggered plan, χ²/N with
the original's error column is 1.99, against 0.99 with the full covariance.

**LSS_Reader2: a covariance sidecar** (`_ref.cov.json` / `_rrf.cov.json`, contract v1, doc 19)
describes the curve actually exported. It carries:
- **σ_meas:** each point's counting and monitor error only.
- **W (N × K):** which scan each point belongs to.
  - For `stitched` / `points`, each row is one-hot, except at coincident Qz, where the
    inverse-variance weights split it.
  - For `averaged`, the overlap points are split ½/½ between the scans.
- **Σ (K × K, log units):** the covariance of the scans' log scale factors, built join by
  join.
  - For the stitched path, it is a random walk of independent steps (`patching.chain`), plus
    the foil correlations of #373.
  - For the averaged chain (`tracked_chain`), Σ[m, j] = a_m·Σ[:, j] and
    Σ[m, m] = a_m Σ a_mᵀ + δ_m², where a_m says which earlier scans the merged-curve points
    came from.
- **Optionally, the between-scan step term** (#375) under `optional_terms`, for joins where
  the sample moved. When the user switches it on in the reader, it is kept out of `stitch`.
  XModFit does not read it yet, so today it is silently left out (doc 23 §4.1; the fix is
  spec 27).

XModFit builds C_log = diag((σ_meas/y)²) + W Σ Wᵀ (`covariance_core`). That restores the
common-mode structure the folded column throws away. On synthetic data it is verified:
χ²/N = 0.99–1.03 (doc 23 §3).

## 7. Normalisation and R/R_F

**Original** (`updateRefPlotData`, `saveRefData`):
- It divides by the highest intensity below Qc (or a typed value), with the normalisation
  error set to 0.
- R/R_F divides by the Fresnel reflectivity, with no error added.

**LSS_Reader2** (`covariance_export.finish`):
- The same normalisation.
- Since #378 (50aac6d), the sidecar carries top-level `normalisation` (norm, its relative
  error, the user's factor), `qoff` (value, error, how it was set) and `sqz` (the edge-fitted
  Qz resolution) keys. XModFit ignores them today; using them as priors is doc 23 §5 item 6.
- The normalisation error is deliberately left out of C, because XModFit fits the overall
  scale anyway (doc 23 §5, item 5).
- A Qoff can be applied before dividing by R/R_F.

## 8. What gets exported

**Original:** three columns (Qz, R, folded σ), as `_ref.txt` and `_rrf.txt`, of the averaged,
spline-merged curve.

**LSS_Reader2 now (window and script alike):**
- the `stitched` output by default, with error column √diag C;
- the sidecars ("+ covariance", on by default since #340).

The averaged chain is an option (Preferences, or
`Experiment.reflectivity(output='averaged')`), and it is what the fallbacks give.

Still open on #372:
- The window's Export does not yet write the `_ref_legacy.txt` / `_rrf_legacy.txt` files
  (the folded column of the averaged chain). Only the script path does, through
  `Experiment.save(covariance='contract')`.
- χ²/N of the new default's error column has not been re-measured on the four plans.

## 9. Side by side

| stage | original LSS_Reader | LSS_Reader2 default (`20205f78`) | issue |
|---|---|---|---|
| counting error | √(pixel value) per pixel | the same × 1.12 (a lower bound, C107) | #380 closed; repeats wanted (`DATA_NEEDS` 34) |
| monitor | Poisson, per pixel, added in quadrature (understated) | 0.04 % per frame, applied linearly | — |
| repeated scans | plain mean | ΣN/ΣM | — |
| join factor | spline ratio, constant fit, against the merged curve; error rescaled up or down | joint fit + guard, against the previous scan; error only inflated | #374 open |
| merge | spline of scan b at scan a's Qz, ½/½ average; scan b's overlap points dropped | none; every point kept, inverse-variance average only at coincident Qz | #379 closed |
| error column | folded per point, correlations lost | √diag C | #372 open (legacy files from the window) |
| correlated error | none | sidecar: σ_meas, W, Σ, with foil-correlated steps | #373 closed |
| between-scan steps | none | optional term, moved joins only, off by default | #375 closed; XModFit side in spec 27 |
| normalisation, Qoff, sQz | none | sidecar keys; normalisation deliberately not in C | #378 closed |

## 10. What has really changed

The original's error bars describe each point's counting noise reasonably well. They give no
usable account of the stitching:
- the factor error is folded in as if independent per point;
- its size is set by the overlap's scatter;
- earlier factors probably do not carry forward;
- the overlap points are half spline estimates, with an interpolated error column.

With #379, LSS_Reader2's default output no longer inherits the original's merge. Every
exported point is a measurement, the error column is √diag C, and the sidecar's correlated
term describes the same curve. The original merge survives as the `averaged` option, for
comparison with past analyses.

What is still open:
- the step error's selection effect (#374);
- the window's legacy files and a re-measurement of the new default (#372);
- any error shared by neighbouring points within a scan, which needs repeat scans (C107);
- on the XModFit side, reading the optional between-scan term (spec 27).

## 11. Unverified here

- Section 6, item 2 (earlier factors not carried forward in the original) is a reading of the
  code. Testing it means replaying `oneDjoin` in a Monte Carlo and comparing the late scans'
  folded error with their empirical spread.
- §5.3's interpolation bias of the cubic spline is inferred, not measured. The 0.87–0.93 and
  0.12–0.26 figures are for a uniform grid with equal errors. Real staggered grids, with
  errors that change across the overlap, will differ.
- How #379's net 10–32 % divides among the spline, the ½/½ weighting and the reuse of
  averaged points was not measured.
- The size of the original's monitor understatement depends on how the signal spreads over
  the box. It was not measured.
- LSS_Reader2's §5.4 and §8 behaviour was read from the code at `20205f78` (#379's own
  tests pass there, according to the owner's CI), not run here.
- The original was read at `7d2467f`; any version a user runs may differ.
