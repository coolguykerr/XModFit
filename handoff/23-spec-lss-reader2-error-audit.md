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
- **The Pilatus images are flat-field corrected, and that is a likely cause of the 1.12
  counting scale.** The scale is constant across count bins, which fits a per-pixel gain
  left out of the variance, but this is not yet tested. The fix is under way in
  LSS_Reader2. Its follow-up is
  [#380](https://github.com/Dave-J-W/LSS_Reader2/issues/380); come back to it when the
  flat-field work lands.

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

## 4. Filed on LSS_Reader2 (2026-12-02)

| issue | topic | priority for XMF |
|---|---|---|
| [#372](https://github.com/Dave-J-W/LSS_Reader2/issues/372) | Error column → √diag C; folded column only in `_legacy` files | high |
| [#379](https://github.com/Dave-J-W/LSS_Reader2/issues/379) | **Stitched export as the default**: averaged overlap points' variance understated by 10–32 %, with an unmodelled neighbour correlation | high |
| [#375](https://github.com/Dave-J-W/LSS_Reader2/issues/375) | Between-scan step: the sample moved; add Sample_X/H/Tilt covariates; export the term under `optional_terms` | high |
| [#373](https://github.com/Dave-J-W/LSS_Reader2/issues/373) | Known-ratio joins toggling the same foil are correlated (fix prototyped, it matches a Monte Carlo); shared counting noise between consecutive joins | medium |
| [#374](https://github.com/Dave-J-W/LSS_Reader2/issues/374) | Joint-fit step error about 10 % low on the NX-like plan: model-averaged or bootstrapped selection variance | medium |
| [#380](https://github.com/Dave-J-W/LSS_Reader2/issues/380) | After the flat-field fix: re-measure the 1.12 and test for correlated within-scan error | medium |
| [#376](https://github.com/Dave-J-W/LSS_Reader2/issues/376) | Joint fit: water Qc baseline, whole-variance Poisson scaling, zero-count points | low |
| [#377](https://github.com/Dave-J-W/LSS_Reader2/issues/377) | Vendor the oracle and XModFit's loader; contract tests 5 and 6 in the suite | low |
| [#378](https://github.com/Dave-J-W/LSS_Reader2/issues/378) | Optional sidecar keys: Qoff ±, Qz resolution, normalisation | low |

Already open there and related: [#340](https://github.com/Dave-J-W/LSS_Reader2/issues/340)
("+ covariance" on by default; the owner accepted the joint sidecar being about 10 % small)
and [#341](https://github.com/Dave-J-W/LSS_Reader2/issues/341) (the joint-fit export with
every point as measured).

## 5. XModJointFit-side work

1. **The `optional_terms` switch** (for #375, #380): a per-dataset option, "include optional
   terms: <names>". `covariance_core._v1_load` promotes the named entries of a top-level
   `optional_terms` list into `terms`. The option is saved in `.xpar` / `.jpar`. A sidecar
   without the key behaves as today. Test: a sidecar with an optional `between_scan` term
   gives C = stitch + between_scan when the option is on, and today's C when it is off.
2. **Prefer the stitched export.** Until #379 lands, document in `handoff/09` (and in the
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
- The cause given in #374 is a hypothesis. The measured fact is a pull SD of 1.07–1.12 on
  the NX-like plan.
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
