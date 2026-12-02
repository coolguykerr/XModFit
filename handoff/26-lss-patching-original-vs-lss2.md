# Reflectivity patching and its errors: the original LSS_Reader against LSS_Reader2

**Written 2026-12-02**, from the code of both programs. Neither was run for this document.

- **The original:** [chemmatcars/LSS_Reader](https://github.com/chemmatcars/LSS_Reader) at
  `7d2467f` (2026-11-04), the parent of the fork. Its reflectivity patch is
  `mainwindow.pilRefPatchData` → `pilRefPatchNext` → `oneDjoin`; frame sums are in
  `TwoDDetector.peakLocate` and `TwoDDetector.sumROI`.
- **The fork:** [Dave-J-W/LSS_Reader2](https://github.com/Dave-J-W/LSS_Reader2) at `04b4a1d`.
  Its patch is in `lss_core/reflectivity.py`, `patching.py`, `stitching.py` and
  `covariance_export.py`; the error models are in `lss_core/errors.py`.

Companion to `23-spec-lss-reader2-error-audit.md`, which holds the measurements and the issue
list. The issue numbers below are LSS_Reader2's.

## 1. One frame becomes one point

Both versions do the same box sum. The signal box S is centred on the reflected beam
(`peakLocate` refines the centre). Two background boxes, B1 and B2, sit either side of it,
offset by the background angle along H or V.

- net = S − (B1 + B2)/2
- σ² = σ_S² + (σ_B1² + σ_B2²)/4
- Each pixel's error is √(pixel value) (`TwoDDetector.openFile`: `errorData = sqrt(imageData)`).
  The Pilatus applies a flat-field correction, so pixel values are not raw photon counts.
  That affects both versions equally; #380 follows it up.

**The only change in LSS_Reader2:** the counting part of σ is multiplied by s = 1.12
(`counting_scale`, the measured within-scan excess, C63).

## 2. Monitor normalisation

**Original** (`TwoDDetector.peakLocate`):
- It divides by the monitor count M **pixel by pixel**, giving each pixel
  σ² = σ_I²/M² + I²/M³. The second term treats the monitor as Poisson counts.
- `sumROI` then adds the pixels' errors in quadrature. That treats the monitor's fluctuation
  as independent in every pixel, when one reading moves the whole frame together.
- So the monitor term is Σ rᵢ²/M instead of (Σ rᵢ)²/M, which is understated whenever the
  signal is spread over many pixels. `lss_core/errors.py` (the `'legacy'` model) documents this.

**LSS_Reader2, the `'budget'` model** (the default since 2026-11-28):
- The counting part is Σσᵢ²/M².
- The monitor part is one amplitude per frame, (N/M)·u_M, with u_M = 0.04 %. Within a frame
  the amplitudes add linearly; separate frames add in quadrature.
- For a background-subtracted box this gives
  var = s²[σ_S² + (σ_B1² + σ_B2²)/4]/M² + (N/M)²u_M².

## 3. Repeated scans at the same Qz

**Original** (`pilRefSSMerge`): a plain mean of the y values, with error √(Σσ²)/n. That is
right only when the scans had equal monitors.

**LSS_Reader2** (`merge_identical`): ΣN/ΣM, point by point. That weights each scan by its
monitor, which is correct.

## 4. The factor at each join

Scans are sorted by Qz and joined in that order. At each join, scan b's factor is fitted
against **the merged curve so far**, not against the previous scan on its own.

**Original** (`oneDjoin(mtype='merge')`):
- Scan b goes through a cubic spline in linear intensity (`interp1d(kind='cubic')`). The
  spline is evaluated at scan a's Qz points from the start of scan b onward.
- The ratio y_a / spline_b is fitted with a constant: `curve_fit(polynomial, x, y, p0=[1],
  sigma=yerr)`. yerr combines scan a's error with scan b's error column, also put through a
  spline.
- `curve_fit`'s default `absolute_sigma=False` rescales the factor's error by √(χ²/dof). That
  can make the error larger **or smaller** than the counting error.
- The factor drawn in the patch dialog (`mtype='fac'`) comes from a different estimator, a
  ratio of sums. It is not the factor applied on "Next".

**LSS_Reader2 default (`'joint'`, `patching.joint_factor`):**
- One smooth curve, a polynomial in ln(R/R_F), is fitted through both scans' points by
  Poisson Gauss–Newton. The factor δ = ln f is a parameter of that fit.
- The guard walks a ladder of (order, window) rungs and keeps the first with χ² p ≥ 0.7,
  else the best p (see #374 and doc 23 §3.1).
- The error can only be inflated, ×max(1, √(χ²/dof)), never shrunk.
- Optionally, the absorbers' calibrated foil ratio is a prior (`chain(prior=known_steps)`).
  The window's "Known ratio" uses it in place of a fit.

## 5. The merge (the same in both window paths)

The window's export still uses the original merge. LSS_Reader2's `stitching.join` is
`oneDjoin` copied; its only additions are a guard for a one-point overlap and an optional
known factor.

1. Scan b is scaled by its factor.
2. In the overlap, the output point at each of scan a's Qz is ½(y_a + spline_b(Qz)), with
   error √(σ_a² + σ̃_b²)/2, where σ̃_b is scan b's error column put through a spline.
3. Scan b's own overlap points are dropped and replaced by those spline values.
4. Above the overlap, the points come from whichever scan reaches higher Qz.

The next join is then fitted against this averaged curve. #379 records what this costs:
averaged points' variance is understated by 10–32 %, with an unmodelled neighbour correlation.

## 6. How the factor's error reaches the points

**Original: the error is folded into the points.** Every point of scan b gets
σ² = f²σ_b² + y²(σ_f/f)². That leaves two problems:

1. **Correlations are lost.** All of scan b's points share the same factor error, but in the
   file it looks like independent noise on every point. A fitter treats one shared offset of
   the whole scan as many independent wiggles, which it can average away.
2. **Earlier factors are probably not carried forward.** The next factor is fitted against
   the merged curve, with weights that include the folded error. But the √(χ²/dof) rescaling
   sets the size of the error from the actual scatter of the ratios, and an error shared by
   all points produces no scatter. So the two largely cancel, and the uncertainty in earlier
   factors probably does not reach later scans. *This is a reading of the code, not
   measured.*

The audit's Monte Carlo (doc 23 §3) is consistent with this. On the staggered plan, χ²/N with
the original's error column is 1.99, against 0.99 with the full covariance.

**LSS_Reader2: the folded column is kept, and a covariance sidecar is added.** The sidecar
(`_ref.cov.json` / `_rrf.cov.json`, contract v1, doc 19) is written by
`covariance_export.tracked_chain`, which replays the patch. It carries:
- **σ_meas:** each point's counting and monitor error only;
- **W (N × K):** which scan or scans each point belongs to. Averaged overlap points are split
  between scans by fractions;
- **Σ (K × K, log units):** the covariance of the scans' log scale factors. It is built join
  by join: Σ[m, j] = a_m·Σ[:, j] and Σ[m, m] = a_m Σ a_mᵀ + δ_m². The weights a_m say which
  earlier scans the overlap points came from, and δ_m is the join's step error.

XModFit builds C_log = diag((σ_meas/y)²) + W Σ Wᵀ (`covariance_core`). That restores the
common-mode structure the folded column throws away. On synthetic data it is verified:
χ²/N = 0.99–1.03 (doc 23 §3).

## 7. Normalisation and R/R_F

**Original** (`updateRefPlotData`, `saveRefData`):
- It divides by the highest intensity below Qc (or a typed value), with the normalisation
  error set to 0.
- R/R_F divides by the Fresnel reflectivity, with no error added.

**LSS_Reader2** (`covariance_export.finish`):
- The same normalisation. The normalising point and its relative error are recorded in the
  sidecar's provenance (a top-level key is proposed in #378).
- That error is deliberately left out of C, because XModFit fits the overall scale anyway
  (doc 23 §5, item 5).
- A Qoff can be applied before dividing by R/R_F.

## 8. What gets exported

**Original:** three columns (Qz, R, folded σ), as `_ref.txt` and `_rrf.txt`.

**LSS_Reader2, from the window:** the same files, from the joint-factor patch with the
original merge, plus the sidecars ("+ covariance", on by default since #340).

**LSS_Reader2, from scripts only:** the stitched export (`covariance_export.joint_covdata`,
`Experiment.save(covariance='contract', method='stitched')`).
- It fits every factor first, then scales every measured point.
- Points are merged only where Qz coincides, by inverse variance.
- It does no interpolation, and its error column is √diag C. #379 proposes it as the default.

## 9. Side by side

| stage | original LSS_Reader | LSS_Reader2, window default | open issue |
|---|---|---|---|
| counting error | √(pixel value) per pixel | the same × 1.12 | #380 (flat field) |
| monitor | Poisson, per pixel, added in quadrature (understated) | 0.04 % per frame, applied linearly | — |
| repeated scans | plain mean | ΣN/ΣM | — |
| join factor | spline ratio, constant fit; error rescaled up or down | joint fit + guard; error only inflated | #374 |
| merge | spline, ½/½ averaging, chain against the merged curve | unchanged | #379 |
| factor error in the file | folded per point, correlations lost | folded column kept | #372 |
| correlated error | none | sidecar: σ_meas, W, Σ | #373 (foils, shared noise) |
| between-scan steps | none | optional term, off by default | #375 |
| normalisation error | none | recorded, deliberately not in C | #378 |

## 10. What has really changed

The original's error bars describe each point's counting noise reasonably well. They give no
usable account of the stitching: the factor error is folded in as if independent per point,
its size is set by the overlap's scatter, and earlier factors probably do not carry forward.

LSS_Reader2 keeps the original's merge and file format for continuity. The real advance is
the sidecar's correlated term, which is right on synthetic data. The open issues are where its
parts still fall short:
- the merge's averaged points (#379);
- the file's error column (#372);
- the step error's selection effect (#374);
- correlations between joins that share a foil, or share a scan's counting noise (#373);
- real between-scan changes (#375).

## 11. Unverified here

- Section 6, item 2 (earlier factors not carried forward in the original) is a reading of the
  code. Testing it means replaying `oneDjoin` in a Monte Carlo and comparing the late scans'
  folded error with their empirical spread.
- The size of the original's monitor understatement depends on how the signal spreads over
  the box. It was not measured.
- The original was read at `7d2467f`; any version a user runs may differ.
