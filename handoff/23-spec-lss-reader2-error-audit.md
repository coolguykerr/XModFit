# LSS_Reader2: an audit of the reflectivity error propagation, and what XModJointFit needs

**Written 2026-12-02.** It audits [Dave-J-W/LSS_Reader2](https://github.com/Dave-J-W/LSS_Reader2)
at `04b4a1d` against what XModJointFit expects: the covariance contract
(`19-lss-reader-covariance-contract.md`), and its rationale in spec 17 §4.3, §7.1 and §8.
LSS_Reader2's code was not changed. It was cloned to a scratch directory and imported
read-only. The scripts and raw numbers are in `handoff/23-lss-reader2-audit/` (§7).

**Everything LSS_Reader2 has to change is filed as an issue there (§4).** This document keeps
only what does not fit an issue: the verification record (§3), the XModJointFit-side work
(§5), and the limits of the audit (§6).

## 1. Verdict

- **With the sidecar attached, XModJointFit can trust the error bars on synthetic data.**
  - The structure is right: counting and monitor noise per point, plus a chained,
    correlated scale-factor covariance Σ.
  - The sidecars load in XModFit's `covariance_core`.
  - The full covariance gives χ²/N = 0.99–1.03 against the truth, for every method and
    scan plan tested (§3).
- **The text files' error column is too small** (χ²/N 1.3–1.8). It should be √diag C
  ([#372](https://github.com/Dave-J-W/LSS_Reader2/issues/372)).
- **The stitched export should be the default** (fit every factor first, then merge points
  at a shared Qz). It is already built, and it is the only export whose diagonal and
  correlations are both right
  ([#379](https://github.com/Dave-J-W/LSS_Reader2/issues/379)). It still uses the
  joint-fit factors, so it inherits #374.
- **The largest real-data effect is between-scan level steps** (about 3× the stated join
  error). The user has confirmed that the sample was translated between the scans in
  question. So the steps are probably real spot-to-spot differences, which the overlap fit
  measures. The remaining risk is a change of curve shape between spots
  ([#375](https://github.com/Dave-J-W/LSS_Reader2/issues/375)).
- **The 1.12 counting scale is not the flat field (refuted 2026-12-02).** The owner showed
  on #380 that the flat field and the rate correction change the dispersion by ±1 %, not
  +25 %. On repeated fixed-position frames from NX school 2025dec, each pixel is Poisson
  (own variance/mean 0.87–1.02), but the box sum is not: neighbouring pixels co-fluctuate
  (§3.2). The follow-up stays on
  [#380](https://github.com/Dave-J-W/LSS_Reader2/issues/380).

## 2. What LSS_Reader2 does, in brief (for orientation)

| stage | code | error treatment |
|---|---|---|
| per frame | `reflectivity.frame_row`, `TwoDDetector.sumROI/netROI` | net = S − (B1+B2)/2. The default error model since 2026-11-28 is "budget": Var = s²·[σ_S² + (σ_B1²+σ_B2²)/4]/M² + (net·u_M)², with s = 1.12 and u_M = 0.04 %. The monitor term is applied once per frame, linearly. |
| repeats | `merge_identical` (with monitors) | ΣN/ΣM point by point. Correct. |
| patch (default `'joint'`) | `patching.joint_factor` via `reflectivity.join_factor` | A new factor estimator (one smooth ln(R/R_F) polynomial through both scans, guard ladder, inflate-only error), merged with the **legacy** `stitching.join`: cubic interpolation, ½/½ averaging join by join, and the factor error folded into the column. |
| covariance | `covariance_export.tracked_chain` / `_joint_counting` | Replays the patch, carrying σ_meas and W. Step error = the sandwich counting spread of the factor used. Σ from the §3.4 recursion. |
| alternatives (scripts) | `corrected_chain` (contract §3.2), `joint_covdata` (stitched), `chain(prior=known_steps)` | The same contract. |
| export | window "+ covariance" (default on, decided in #340); `Experiment.save(covariance='sidecar'/'contract')` | The window writes the sidecars beside unchanged text files. Only scripts write the contract's two outputs. |

## 3. Verification record

Synthetic scans came from LSS_Reader2's own generator (`tests/synthetic/xrr_scans.measure`;
a 25 Å film on water; `REAL_MONITOR`; `errors='counting+monitor'`), with 400 noise draws per
case. Residuals are ln y − ln y_true on the anchor's scale, before normalisation, so no
parameter is fitted.

| plan / method | N | χ²/N, full C | χ²/N, file column | χ²/N, √diag C | χ²/N, σ_meas only | factor pull SD |
|---|---|---|---|---|---|---|
| standard4 / joint | 50 | 0.995 | 1.31 | 1.05 | 2.56 | 0.98, 1.02, 0.99 |
| standard4 / stitched | 50 | 0.989 | 1.00 | 1.00 | 6.36 | 0.98, 1.03, 0.99 |
| staggered4 / joint | 52 | 0.998 | 1.36 | 1.05 | 3.99 | 1.02, 1.01, 1.02 |
| staggered4 / legacy | 52 | 0.989 | 1.99 | 0.95 | 4.73 | 0.93, 0.92, 0.90 |
| nx_like / joint | 87 | 1.010 | 1.82 | 1.12 | 4.98 | 1.12, 1.07, 1.07 |
| nx_like / corrected | 87 | 1.003 | 0.95 | 0.95 | 4.08 | 1.01, 0.91, 0.91 |
| nx_like / stitched | 87 | 1.007 | 1.11 | 1.11 | 8.35 | 1.12, 1.08, 1.10 |
| reach_back / joint | 39 | 1.025 | 1.76 | 1.13 | 3.92 | 1.05, 1.15 |

The full table, with all 16 combinations, is `23-lss-reader2-audit/mc_cov_out.json`.

Confirmed:
- The full covariance describes the stitched curve's error (χ²/N 0.985–1.025 in all 16
  cases; bias ≤ 0.17σ).
- **Contract test 6:** 32 sidecar pairs (4 plans × 4 methods × with and without a
  normalisation factor) load in `covariance_core` with no refusal and no x/y mismatch.
- **Contract test 5:** `corrected_chain` equals `tests/lss_reference.py` to ≤ 4e-16 on
  coincident grids, and differs only by the cubic-versus-linear error interpolation
  otherwise. LSS_Reader2 had run neither test ([#377](https://github.com/Dave-J-W/LSS_Reader2/issues/377)).
- The monitor is handled once per frame, repeats are merged as ΣN/ΣM, and the transforms
  (sort, drops, normalisation, Qoff, Fresnel) are carried row for row.

### 3.1 #374 tested (2026-12-02)

The remedies were written as `fitter`s for `patching.chain`, which takes any function, so
LSS_Reader2 was not modified. The scripts are in `23-lss-reader2-audit/374/`. The real series
is NX school 2025dec, `20251211` scans 15–21 (DPPC on water, seven scans), from a local copy.

**The cause is confirmed.** On nx_like (400 draws), every fixed rung has a step pull SD of
0.90–1.00, while the guard gives 1.06–1.12. With p ≥ 0.7, a correct fit fails the guard 70 % of
the time, so the rung follows the noise: (4,2) is kept in only half the draws of a smooth
truth.

**Factor pull SD**, 1000 draws per cell; acceptance [0.95, 1.05], ±0.022 at this draw count:

| plan | guard (today) | `ma` | `boot2` | `boot2n` |
|---|---|---|---|---|
| nx_like | 1.07–1.08 | 1.02–1.03 | 0.96–0.97 | 1.01–1.02 |
| standard4 | 0.97–0.99 | 0.94–0.97 | 0.91–0.93 | 0.95–0.97 |
| standard5 | 0.96–0.99 | 0.93–0.97 | 0.90–0.93 | 0.94–0.98 |
| staggered4 | 0.98–1.00 | 0.96–0.98 | 0.91–0.93 | 0.95–0.98 |
| reach_back | 1.02 | 0.98 | 0.92 | 0.95 |
| real DPPC layout (semi-synthetic) | **1.04–1.11** | 1.00–1.05 | 0.94–1.03 | 0.98–1.08 |

The methods:
- `ma`: an AIC average over orders within one window, the largest where some order reaches
  p 0.7. AIC cannot compare rungs of different windows, because they fit different points.
- `boot2`: today's δ. Its error is the SD of δ over 100 parametric-bootstrap reruns of the
  whole guard, times the chosen fit's inflate-only factor. The bootstrap draws from the
  guard's own rule at the largest window.
- `boot2n`: the same without the inflation.

Generating from the highest-order fit instead overshot by a further 1–2 %. That variant
(`boot`) and the model-averaged one bootstrapped (`ma_boot`) are kept in `mc374_out.json`.
The full-covariance χ²/N is 0.98–1.01 for every method.

The "real DPPC layout" row uses this series' own Qz grids and per-point errors, with a smooth
truth fitted to its stitched curve (a smoothing spline in ln R/R_F). That truth misses the
sharp low-Q structure of scans 15–18 (χ²/N 2–22 there), so it is smoother than the real
curve. The test is self-consistent, but not a test of the real curve's shape.

**On the measured series**, no join reaches p 0.7 at any window. Every join takes the guard's
fallback, the best p over the whole ladder, which is the most selection-prone path. The
consequences:
- `ma` never engages there: it is identical to the guard.
- A variant that averages anyway (`ma2`) under-covers, at 0.92–0.96, and biases the last factor
  by +0.35σ. It is rejected.
- `boot2` raises the step errors by 10–56 % at five of six joins, and lowers join 1's from
  0.35 % to 0.31 %. √Σ for the last scan goes from 4.7 % to 5.5 %.
- At join 6 (χ²/dof 2.1), `boot2n` drops the inflation that the real data need and gives
  3.7 % against today's 4.6 %.

**Recommendation for #374: `boot2`.**
- It is the only candidate calibrated on the real layout (0.94–1.03). On the synthetic plans
  it errs on the safe side, at 0.90–0.97.
- It leaves δ unchanged, so #374's third acceptance item (C48 bias) holds by construction.
- It costs about 100–400 small fits per join: about 1 s per 100 draws for the six-join real
  series, on one core. Today's patch takes 15 ms.

**Follow-up, posted to #374 the same day.**
- **Adaptive draws (recommended).** The precision of a bootstrap SD is √((κ−1)/(4B)), with κ
  the kurtosis of the δ* values. It depends on their shape, not on the noise level. On the six
  real joins, κ is 2.9–5.1, so 190–409 draws are needed for 5 % precision. The rule: 100
  draws, then top up to ⌈(κ−1)/(4·0.05²)⌉, capped at 1000. On the real series this gave
  151–359 draws per join.
- **A floor at today's error, max(err, SD·inflation): tested, too conservative as a blanket
  rule.** It is meant for joins like real join 1. There the real data rejected the
  generator's window, and the bootstrap (0.29–0.31 %) came out below today's error (0.35 %).
  But the maximum of two noisy estimates is biased upward everywhere: factor pulls fall to
  0.90–0.94 on the synthetic plans and to 0.90–0.99 on the real layout (`boot3`). Two
  narrower variants are untested: floor only where the chosen window is smaller than the
  largest, or generate from the rung the real data chose.

The inflate-only factor makes it 3–8 % conservative on clean synthetic data. Replacing that
factor (for example, scaling the bootstrap noise by the observed χ²/dof) is the open
refinement. On the measured series the factor matters, because the observed χ²/dof reaches
1.5–2.1.

Part of the remaining factor-pull deficit on the later scans is not #374. Consecutive joins
share the middle scan's counting noise, so their steps are anti-correlated, and the chain
treats them as independent (#373, second item). The step pulls sit 0.02–0.05 closer to 1
than the factor pulls.

### 3.2 #380: where the counting excess comes from (2026-12-02)

The data are the fixed-position series in NX school 2025dec `20251211`, 41–61 frames of
10 s each:
- scan 13: the macro's `ref_burn`, the specular beam at Qz 0.5 with absorber 8;
- scans 23–31, 39 and 43: grazing-incidence series.

The variance is the successive-difference variance, which removes slow drift. It is taken
over the LSS default 21 × 11 box and split exactly into the pixels' own variance, the
covariance of neighbouring pixels (including diagonal neighbours), and the covariance of
distant pixels. Each part is divided by the box mean, so Poisson gives 1, 0 and 0.
Scripts: `23-lss-reader2-audit/380/`.

| scan | box mean | own | near | far | g_box | u (from far) | near − u-part |
|---|---|---|---|---|---|---|---|
| 13 | 84 150 | 1.003 | 0.542 | 2.172 | 3.72 | 0.52 % | +0.47 |
| 23 | 1 018 | 0.950 | 0.249 | 0.192 | 1.39 | 1.42 % | +0.24 |
| 25 | 460 | 1.020 | 0.131 | −0.041 | 1.11 | 0 | +0.13 |
| 27 | 477 | 0.967 | 0.145 | 0.580 | 1.69 | 3.60 % | +0.11 |
| 29 | 199 | 0.980 | 0.011 | −0.162 | 0.83 | 0 | +0.01 |
| 31 | 458 | 0.992 | 0.148 | 0.099 | 1.24 | 1.52 % | +0.14 |
| 39 | 462 | 0.962 | 0.105 | −0.031 | 1.04 | 0 | +0.10 |
| 43 | 725 | 0.870 | 0.141 | 0.212 | 1.22 | 1.91 % | +0.11 |

- **Pixels are Poisson** (own 0.87–1.02), as the owner found. A per-pixel test, #393 as
  worded, cannot see the excess.
- **Neighbouring pixels co-fluctuate:** +0.10 to +0.14 of the Poisson variance in six of eight
  series, after removing a common-mode part. That term scales like counts, so it would give a
  count-independent s, as C63 found, but its size (g ≈ 1.12, s ≈ 1.06) is about half of
  C63's. Scan 13's +0.47 is larger. Candidates (INFERRED): charge sharing, where one photon
  is counted in two pixels, or a fluctuating spot shape.
- **A frame-level common fluctuation that the monitor does not see:** normalising by Monc
  changes nothing. Its size is 0–3.6 % per frame and differs between series. It is
  multiplicative, so its share grows with counts; in scan 13 it triples the variance. C63's
  flat s at >10⁵ counts bounds it at ≲ 0.2 % in reflectivity scans, so scan 13, a burn at
  high flux, is probably not representative. Candidates (INFERRED): surface motion of the
  liquid, or beam pointing through slits after the monitor.
- **Not reflectivity scans.** These are burn and grazing-incidence series. Each series' g is
  uncertain by about ±0.2. Beam motion is excluded in scan 13 (centroid SD ≤ 0.04 px).

## 4. Filed on LSS_Reader2 (2026-12-02)

| issue | topic | priority for XMF |
|---|---|---|
| [#372](https://github.com/Dave-J-W/LSS_Reader2/issues/372) | Error column → √diag C; folded column only in `_legacy` files | high |
| [#379](https://github.com/Dave-J-W/LSS_Reader2/issues/379) | **Stitched export as the default**: averaged overlap points' variance understated by 10–32 %, with an unmodelled neighbour correlation | high |
| [#375](https://github.com/Dave-J-W/LSS_Reader2/issues/375) | Between-scan step: the sample moved; add Sample_X/H/Tilt covariates; export the term under `optional_terms` | high |
| [#373](https://github.com/Dave-J-W/LSS_Reader2/issues/373) | Known-ratio joins toggling the same foil are correlated (fix prototyped, it matches a Monte Carlo); shared counting noise between consecutive joins | medium |
| [#374](https://github.com/Dave-J-W/LSS_Reader2/issues/374) | Joint-fit step error about 10 % low on the NX-like plan: cause (the guard's selection) confirmed, and a bootstrap of the guard tested as the fix (§3.1) | medium |
| [#380](https://github.com/Dave-J-W/LSS_Reader2/issues/380) | After the flat-field fix: re-measure the 1.12 and test for correlated within-scan error | medium |
| [#376](https://github.com/Dave-J-W/LSS_Reader2/issues/376) | Joint fit: water Qc baseline, whole-variance Poisson scaling, zero-count points | low |
| [#377](https://github.com/Dave-J-W/LSS_Reader2/issues/377) | Vendor the oracle and XModFit's loader; contract tests 5 and 6 in the suite | low |
| [#378](https://github.com/Dave-J-W/LSS_Reader2/issues/378) | Optional sidecar keys: Qoff ±, Qz resolution, normalisation | low |

Already open there and related: [#340](https://github.com/Dave-J-W/LSS_Reader2/issues/340)
("+ covariance" on by default; the owner accepted the joint sidecar being about 10 % small)
and [#341](https://github.com/Dave-J-W/LSS_Reader2/issues/341) (the joint-fit export with
every point as measured).

### 4.1 Status at LSS_Reader2 c194232b (checked 2026-12-03)

The owner's tests for the closed issues were run here (`test_xmodfit_contract`,
`test_covariance_export`, `test_sidecar_parameters`, `test_between_scan_sidecar`,
`test_between_scans`, `test_joinchecks` and the three GUI files): 175 pass. Running them needs
pytest, openpyxl and matplotlib ≥ 3.6 on top of cmc-py39.

| issue | state | what landed, and what was checked here |
|---|---|---|
| #373 | closed | Part 1 in 20401aa: foil-correlated known steps, Σ in the sidecar's provenance. Part 2 measured, with no code change: consecutive fitted steps share no points. Tests pass. |
| #375 | closed | Covariates, the "sample moved" join flag, `optional_terms` / `between_scan` in the sidecar, and a window preference (off by default). The owner chose to apply the term to moved joins only (7b460697). **XModFit side, checked here:** when the term is *on* (`applied: true`), the sidecar's `stitch` block is Σ without it, and the term is only under `optional_terms`. `covariance_core.load_covariance` ignores that key, so XModFit silently fits without the term. On the test's bare-water chain, `stitch` differs from the reader's Σ by 81 % of its largest element. The opt-in in `covariance_core` is ours to add (§5; spec in doc 27). **Implemented 2026-12-03** (`2659fd9`..`fbb86e2` and the T3 commit; record in doc 27 §8): an applied entry is now included by default, and leaving it out is a fit warning. **Re-checked 2026-12-04** (develop `34da94f`, LSS_Reader2 `c9361761`, `375/check375b.py`, on `check375.py`'s chain): with `between_scans` on, the default policy loads `stitch` + `between_scan`. stitch + between_scan equals the reader's Σ exactly. The assembled C matches one built independently from the JSON to 2e-9, the rounding of the `.txt`. `'none'` drops the term with the warning. With the term off, `'all'` or a name list adds it. On this chain the term is 0.80 % per point (median; 5.7 % largest), against stitch 1.11 % and counting 1.04 %. `validate_covariance.py`: ALL PASS (312, 54 of them optional-term checks). The GUI path was not driven. |
| #376 | closed | Dark points get one count's error (e1e1d2e). Water's Qc and the whole-variance scaling were measured and left unchanged. |
| #377 | closed | Contract tests 5 and 6 vendored (bf021b9). The vendored `covariance_core.py`, `joint_covariance.py` and `lss_reference.py` are byte-identical to develop HEAD (720d2b0). |
| #378 | closed | `normalisation`, `qoff` and `sqz` top-level keys (50aac6d). They load in `covariance_core` with `match_problems` empty (checked here); XModFit does not read them yet (§5). |
| #379 | closed | 9ff6024f: Ref Patch's default output is now `stitched` (factors fitted, points merged only where Qz coincide, error column √diag C); `Experiment.reflectivity(output='stitched'\|'points'\|'averaged')`, with `.chain` keeping the averaged chain. Known ratios, the legacy fit and too-short joins fall back to the chain with a note. NX 6–9: R moves up to 1.3 % in the overlaps, the error column −32 % to +95 %. The #375 gap above was re-checked on this default: unchanged (82 %). |
| #372 | open | Met for the default by #379. Still to do on their side: re-measure χ²/N on the new default, confirm the sidecar's `error_column` key, and write `_legacy` files from the window's Export (today only the script path writes them). |
| #374 | open, no reply | Three comments from us (§3.1); no response or commit yet. |
| #380 | closed | The owner refuted the flat-field premise; our box-level measurements were posted in reply (§3.2). Ask 2 was answered in 17b393e0 (C107): C63's 6-point differences filter out an error shared by neighbouring points, so 1.12 is a *lower bound* on the within-scan scatter, and no within-scan test can measure a shared part; back-to-back repeat scans can (`DATA_NEEDS` 34). `DATA_NEEDS` 33 (the dispersion test) is still worded per pixel; our suggestion to add the box sum and the neighbour covariance was not taken up. |
| [#440](https://github.com/Dave-J-W/LSS_Reader2/issues/440) | open (filed 2026-12-03) | Since #379 the patch window shows each join fitted against the merged curve so far, while the stitched output refits it against the previous scan's own points at Finish. On 40 draws per synthetic plan, the factors differ by a median of 0.01–0.15 % (≤ 0.13σ) and at most 0.71 % (0.84σ). The workbook's join table keeps the window's factors. Script: `23-lss-reader2-audit/440/winfac.py`. |
| [#456](https://github.com/Dave-J-W/LSS_Reader2/issues/456) | closed 2026-12-05 (8f27e784, C113): **2–10 s bounded**, ≤ 0.029 % at 2 s (95 %, 15 still 1 s series of one beamtime, Qz 0.20–0.22). The fixed-position excess is mostly fast (0.106 % at 2 s; slope −0.55; beam or sample, not the detector). Closure on C63's runs: it predicts 10–17 / 36 / 52–66 % of the excess at 10⁴–10⁵ / 10⁵–10⁶ / ≥ 10⁶ counts; the rest is motion (A1) or noisier beamtimes. Spawned #461, #462 | The 2–10 s time-stability test that the NX data cannot do (10 s frames only): frame-sum (Allan/Hadamard) analysis of the private burns and fixed series, with curve-free controls, and a closure test predicting C63's s₆ in real scans from the fitted noise model. Doc 29 §4.6; addendum A4, doc 30 E4. |
| [#457](https://github.com/Dave-J-W/LSS_Reader2/issues/457) | **parked 2026-12-08 by the owner** ("457 can wait, that's a boondoggle"). Our configuration-table request (a pre-filled template exists in their private repo) is on hold, and the new default stays on main. We then narrowed the request to one column per beamtime, `anorad` yes / no / unknown, and the steering mirror where known ([comment](https://github.com/Dave-J-W/LSS_Reader2/issues/457#issuecomment-7528965365)). It confirms C131's U3 (`sh` moves `an_Sam_H`), and it marks the beamtimes steered by a harmonic-rejection mirror (#536). **Answered 2026-12-09** (`docs/notes/2026-12-09-anorad-flag.md`, corrected in `2026-12-09-anorad-by-position-grid.md`, #554): `anorad` is yes in 2 of 18 beamtimes, B095e and Bbe45, exactly C131's U3, so nothing needs rerunning. The rule is the position grid of the motor the height scans drive (Anorad 1/25600 against the EPICS stage's 1e-4 mm), whatever its name; in B095e that motor is named `Sample_H`. The steering mirror is not recorded. #457 stays parked. **The archive (2026-12-10, `studies/c131_archive` in LSS_Reader2-private):** at the owner's request, 72 older 10 keV runs were added (87 beamtimes). **The upgrade:** X at 10⁵–10⁶ counts fell from 0.182 % before to 0.131 % after, unchanged at 10⁴–10⁵. X still does not track the height (held ρ 0.015, 78 beamtimes). **The Anorad lead weakens:** one more Anorad beamtime, B7177 (2021-3), reads an ordinary 1.07 at 10³–10⁴. The three Anorad beamtimes rank 3, 4 and 50 (p 0.094); folding in B7177's 43 windows below 10³ (0.86) gives p 0.010, but the 2026 pair has no windows there. We replied ([comment](https://github.com/Dave-J-W/LSS_Reader2/issues/457#issuecomment-7630512156)): use 10³–10⁴ like for like, test below 10³ as its own stratum, and check the SPEC headers for HHRM and crystal motors (listed, moved) on the Anorad and reference beamtimes, since the user doesn't know if the HHRM was used in 2021-3. Earlier: **reopened 2026-12-08; the default changed** (9df4d333). The owner: "the new numbers should be used by default to replace the 1.12", then "use the median R error for now"; "it's not resolved". The default is now the counting part × 1.08 plus X = 0.135 % of each point's net (the median of 17 beamtimes' X), independent between points, reflectivity only, folded into each point's σ in `TwoDDetector.netROI` (not an `optional_terms` entry). Held-out pull SDs by counts (< 10⁴ / 10⁴–10⁵ / 10⁵–10⁶ / ≥ 10⁶): 0.98 / 0.99 / 0.93 / 0.80, against 0.95 / 0.99 / 1.08 / 1.32 for × 1.12 alone, so it errs high at the bright end, the side the owner prefers. Their answers to our three points: the calibrated scale is 1.082 (slab truth) or 1.067 (spline), as a ratio; C63's 1.12 was never read against replays; #462 puts no scale in the stated σ, so nothing is counted twice. Still open there: X differs by beamtime, gross against net, Qz < 0.04 Å⁻¹ untested; the owner wants per-beamtime figures before they are posted. **For XModFit:** spec 31's term must stay at 0 on files reduced from 12-08 on. By a grep of `2f828eda` the sidecar does not record s or X (unverified). Earlier: closed 2026-12-04 (e27508f6, C112): on C63's 18 runs, **both forms**. The calibrated counting scale is about 1.07–1.08 over replay (pooled s 1.116 against replays 1.03–1.05), plus X 0.102 % and 1.6 % wild windows. s over replay rises with counts in 11 of 17 runs (1.04 → 1.60). X is 0–0.31 % by run (median 0.13 %). Per point: neither (a) nor (b) pure. It is carried by scan and beamtime (τ 0.10–0.30 % between scans in 8 of 18 runs), not by within-scan conditions (bright X 0.11–0.14 % in every cell). Recipe given for one new run | Is the excess a scale on σ or a fraction of R, and how big per run? Per-run `estimate_scale` with replays on each layout, s by counts, the curve-shape check, predictors of X, and whether one size suffices. If a term is adopted (the owner's call), it is suggested as a separate `optional_terms` entry with the counting scale reset, which XModFit already reads (spec 27). Doc 29; addendum A7, doc 30 E7. A comment of 2026-12-04 adds a per-point description: (a) every point carries X, against (b) only some points, scans or conditions. Tests: the z shape of bright windows (kurtosis, mixture share π), the spread of X between scans (hierarchical τ), the inflation predicted for faint points, all within predictor cells, and the repeats' point-by-point differences. |
| [#462](https://github.com/Dave-J-W/LSS_Reader2/issues/462) | closed 2026-12-08 (e936e6a2): **refuted as a σ defect.** The reader's box σ is exactly Poisson; the 1.23–1.40 in variance at 1.5–2.5 × 10⁶ counts per frame was the budget's monitor term (u_M 0.04 % per frame, relative variance 1/N + u_M²). The 2 × 10⁷ series held full counters pinned at Count_cutoff that were never flagged, because that detector has no record; `pilatus3.saturated_by_cutoff` now finds them from the header, and 2 of 19 private series lose all their points. Public data unchanged | Spawned by #456: the reader's σ seemed 11–18 % above Poisson for bright PILATUS frames. |
| [#507](https://github.com/Dave-J-W/LSS_Reader2/issues/507) | closed 2026-12-08 (89f5427b, C131, `docs/studies/excess_scatter/setup_height/summary.md`). The SPEC headers do record Sample_H, Sample_X, tilt and the S1 and S4 gaps per scan (on the unlabelled line after each `#P`), and the height scans give each alignment. **X tracks none of them:** none of 20 tests holding counts and Qz fixed reaches p 0.05 (time since alignment: raw ρ 0.219, held 0.027; S1 gap: raw 0.202, held −0.018); the footprint plateau does not track X (ρ 0.028). **One lead for the faint scale:** the setups separable from the headers are U1 (Sample_H, 14 beamtimes), U2 (lens motors listed, 1) and U3 (an_Sam_H, 2); the faint s over replay is lower in U2 and U3 (0.81–0.91 against U1's median 1.04), p 0.021 pooled but 0.100 within cycles, chosen after looking; X by setup p 0.300. The trough or cell type is not recorded | Our hypothesis of 2026-12-07 on #504: extraneous scatter or the illuminated geometry (footprint, liquid level, meniscus), by setup and sample position. |
| [#504](https://github.com/Dave-J-W/LSS_Reader2/issues/504) | closed 2026-12-08 (31e138b2, C130, `docs/studies/excess_scatter/by_cycle/summary.md`). X (c) by cycle 0.312 / 0.184 / 0.082 / 0.070 % (2025-3 / 2026-1 / 2026-2 / 2026-3a), 0–0.465 % per beamtime. **A cycle's beamtimes do not share one X** (Δln L 51.0 for 13 more; null 95 % 13.85); the cycles beat shuffled whole-beamtime labels only at p 0.02–0.03, carried by three of the first four beamtimes (seen after looking); no drift in time (Spearman −0.038). So the data support **X per beamtime, not per cycle**. Calibrated counting scale 1.082 pooled (1.067 under the spline), 0.946 / 1.095 / 1.097 / 1.071 by cycle. C113's closure explains less in the early cycles (0.10 / 0.09 against 0.43 / 0.29 at 10⁵–10⁶). `run_cycle` is now beside each hash in C112's and C113's tables; the owner also allowed each beamtime's order within its cycle. **First findings 2026-12-07, before the analysis.** The owner allows each private beamtime's run cycle (YYYY-N), its sub-label and its X-ray energy beside its hash; months only up to 2026-08; never a day. Every beamtime lies wholly in one cycle (spans from the public APS schedules): 2025-3: 1 beamtime (Bc17f), 1 C112 run; 2026-1: 3, 3 runs, 2 C113 series; 2026-2: 5, 6 runs, 10 series; 2026-3a: 8, 8 runs, 18 series; 2026-3b: 1 (B079d), 0 runs, 22 series. **No private beamtime is before the upgrade**: the earliest is in 2025-12. So C63's 1.12, C112 and C113 all describe the upgraded beam, as do the NX runs (2025-12, 2026-09); a before/after split cannot be made from any data on hand. **B079d** (C113's quiet reference, about 10× below NX S13 at 10 s) differs in setup from every other beamtime: another energy, another detector arm, the monitor at 50–200 nA/V against 5 µA/V. Its quiet cannot be separated from its setup, which weakens C113's closure test (its noise model was fitted on B079d alone). Also: Bc17f alone has compound-lens motors configured (use unknown); 2026-1 lists no energy motor (configuration only); the detectors are the same in all 18; the headers record no mirror positions. Next from them: per-beamtime rows in cycle order in `docs/studies/excess_scatter/by_cycle/`, with Δln L for an X per cycle against one X and against one per beamtime | Date the beamtimes of C112 / C113 and split at the December 2025 upgrade; revised the same day to ask for the run cycle (a period of continuous operation in one set of settings) with sub-labels where the settings changed, in place of a date. Addendum A9, doc 30 E9. |
| [#536](https://github.com/Dave-J-W/LSS_Reader2/issues/536) | open, filed 2026-12-08 by us; **parked 2026-12-09** by the owner, beside #457. No tests run | Does harmonic content in the beam carry part of X? A fixed harmonic share is cancelled by the six-point estimator, so only a fluctuating one counts. Three things make it plausible: the absorbers amplify the share at the bright points; the detector and the monitor weigh 3E differently; and second-crystal pitch jitter moves the narrow higher-order rocking curve. Against it: C113's 0.106 % fixed-position excess is from B079d (30 keV, where the third order is at 90 keV), and U3's X is not lower. For it: the absorber-join step rises +0.24 % ± 0.09 % per unit (`docs/handoff_out/02-answer-report.md`). Tests on data held: X against absorber units at matched counts; the scatter of the overlap steps against the absorber difference; X by energy and by `anorad`; and foil-attenuation bending. Future beamtime: the PILATUS threshold set above the fundamental, to read the harmonic share directly. Doc 30 E11. |

## 5. XModJointFit-side work

1. **The `optional_terms` switch** (for #375, #380): a per-dataset option, "include optional
   terms: <names>". `covariance_core._v1_load` promotes the named entries of a top-level
   `optional_terms` list into `terms`. The option is saved in `.xpar` / `.jpar`. A sidecar
   without the key behaves as today. Test: a sidecar with an optional `between_scan` term
   gives C = stitch + between_scan when the option is on, and today's C when it is off.
   **Revised 2026-12-03 (§4.1):** an entry with `applied: true` must be promoted by default.
   The reader took it out of `stitch` on the user's instruction, so leaving it out
   understates C. **Implementation spec: doc 27.**
   **Implemented 2026-12-03** (`2659fd9`..`e83ab34`, plan doc 28;
   record in doc 27 §8). The policy is `'applied'` (default), `'all'`, `'none'` or a
   tuple of names; it is saved in `.xpar` (`Covariance Optional=`) and `.jpar`
   (`#CovOptional:`), and the single-fit GUI has an "Optional terms" control. Leaving
   out an applied entry is a fit warning on every fit.
2. **Prefer the stitched export.** *Moot since 9ff6024f (#379): stitched is the reader's default.* Before that, document in `handoff/09` (and in the
   GUI's load hint) that `Experiment.save(covariance='contract', method='stitched')` is the
   fit-grade LSS output.
3. **Warn when an LSS patch is loaded without its sidecar.** Its error column
   underestimates late-scan errors until #372 lands (`error-policy-degrade-and-report`).
4. **The combined-file loader** (contract §2.6). `Data_Dialog.readData` has no `.json`
   branch yet, although LSS_Reader2 already writes the file (`combined=True`).
5. **Normalisation.** It is not a covariance term, by design, which is correct only while
   the overall scale is fitted. A workflow that fixes the scale at 1 on LSS data must add a
   one-component multiplicative term of variance `norm_rel_err²` (a top-level key once #378
   lands).
6. **Priors from #378.** Use Qoff ± and the edge sQz as priors on XModFit's own Qoff and
   resolution parameters, never as covariance terms.
7. **Robust step tails** (later). The between-scan steps have heavy tails (the 95 % level
   needs 2–10× the 68 % value). A Gaussian Σ does not describe them. A Student-t nuisance per
   step is the candidate.

## 6. Limits of this audit

- The data were synthetic only. The truth has no excess scatter, drift or between-scan
  change, so §3 validates the arithmetic, not the real-data error budget (#375, #380).
- Read but not run: the window code (`mainwindow.saveRefCovariance`), the per-frame image
  reduction, drops, known-ratio joins in a patch, `between_scans`, and the Pilatus 1M
  path. #373's numbers come from a prototype of the fix, checked against a foil
  Monte Carlo, not from LSS_Reader2's code.
- The cause given in #374 was confirmed on 2026-12-02 (§3.1): the guard's rung selection.
  The remedy was tested on synthetic plans and on one real series' layout, not against a
  real truth. A real calibration needs repeat series, or joins with a known factor where the
  sample did not move (#375).
- 400 draws give pull SDs to about ±0.035, and χ²/N to about ±0.01.

## 7. Reproducing

`handoff/23-lss-reader2-audit/` holds the scripts. Clone LSS_Reader2 anywhere (checked here
at `04b4a1d`), pass its path as the first argument, and use the `cmc-py39` interpreter with
`-I`:

```powershell
& "C:/Users/kerr/.conda/envs/cmc-py39/python.exe" -I handoff/23-lss-reader2-audit/mc_cov.py <LSS_Reader2 path> 400
```

```powershell
& "C:/Users/kerr/.conda/envs/cmc-py39/python.exe" -I handoff/23-lss-reader2-audit/diag.py <LSS_Reader2 path>
```

```powershell
& "C:/Users/kerr/.conda/envs/cmc-py39/python.exe" -I handoff/23-lss-reader2-audit/xmodfit_load.py <LSS_Reader2 path> C:/Users/kerr/Documents/GitHub/XModJointFit <output dir>
```

```powershell
& "C:/Users/kerr/.conda/envs/cmc-py39/python.exe" -I handoff/23-lss-reader2-audit/foilfix.py <LSS_Reader2 path>
```

- `mc_cov.py`: §3's table. It takes about 25 min and overwrites `mc_cov_out.json` next to
  itself.
- `diag.py`: #379's table (about 10 min).
- `xmodfit_load.py`: contract tests 5 and 6.
- `foilfix.py`: #373's prototype and its foil Monte Carlo (about 1 min).
- `374/`: §3.1, in four scripts. All take the LSS_Reader2 path first. They use every core but
  one; on a 32-core machine each 1000-draw case takes 1–4 min.
  - `diag374.py <path> 400 nx_like`: the rung diagnosis.
  - `mc374.py <path> 1000 <plans> <fitters> 100`: the synthetic table. It appends to
    `mc374_out.json`.
  - `load_real.py <path> <2025dec folder>`: writes `real_perscan.npz`. The derived data are
    not kept in the repository.
  - `real374.py <path> real_perscan.npz A|B 1000 100`: the measured joins (A) and the
    semi-synthetic test (B).
