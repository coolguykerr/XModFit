# Model-independent EDP enumeration (the grid route) — XModJointFit change record

**Category:** model-independent analysis of one reflectivity curve; seeding of model fits from EDPs
**Status:** Working, validated headless and in the real GUI; not yet used on a research question
**Owner chat(s):** session of 2026-12-04..10 (plan `C:\Users\kerr\.claude\plans\if-you-check-our-rosy-possum.md`)
**Last touched:** 2026-12-10

## 1. Why this exists

The homometric pipeline (skill `xrr-homometric-pipeline`, vendored as `fastscan/_xrr_vendor.py`)
and the XPR seeding study enumerate EDPs consistent with a reflectivity curve, but every family
starts from a fitted **N-box** model snapped onto the Nyquist grid, so N must be chosen and
`fastscan/homometry._family_seeds` keeps only members whose step count equals N. This tool removes
the box count. It takes the **selected individual dataset** (never a joint fit), enumerates the
resolution-limited-grid EDPs consistent with it, keeps only **curvature-certified minima of a
smooth Parratt objective**, shows them, and then fits the user's current model (XLayers,
Biphasic/Triphasic coherent, XLayersPDB_XPR; others uncertified) to the EDPs in z-space, checks and
optionally refines each against the reflectivity, and pushes one into the main window, resizing
the layer table if the EDP wants a different box count.

Prior art read for the design: MI_XRFit (`nayanbera/MI_XRFit`: greedy random slab walk, moving-
average smoothing, sharp-slab Parratt, one profile) and StochFit (`diehard2/stochfit`: ~1 A erf
boxes, STUN/annealing, one profile, then `RhoCalc` box fit to the profile). Neither enumerates
non-unique EDPs; both over-parameterise and lean on stochastic smoothing. Borrowed: erf boxes
resampled onto a fine Parratt grid, the z-offset nuisance in the EDP->box fit.

## 2. Files

| File | Lines | State | Role |
|---|---|---|---|
| `edpscan/__init__.py` | ~40 | new-untracked | package map |
| `edpscan/parratt.py` | ~75 | new-untracked | numba Parratt (identical to `XLayers.parratt_numba`), amplitude, Fresnel, q_c |
| `edpscan/grid.py` | ~225 | new-untracked | fixed lattice + fixed slicing (`Grid`), kinematic a-fit + QP, (sigma,qoff) profile, Patterson span |
| `edpscan/family.py` | ~80 | new-untracked | factorisation (vendored `spectral_members`), physical filter, translation-aligned identity |
| `edpscan/certify.py` | ~190 | new-untracked | profiled objective, polish, full-Hessian certificate, saddle descent, Hessian bands |
| `edpscan/scan.py` | ~650 | new-untracked | orchestration: `run_scan` (v2: Parratt model order, enumeration, audit, exact families) |
| `edpscan/exact.py` | ~250 | new-untracked | v2: continued Parratt amplitude (numba transfer matrix), zero tracking, normalised flips, inversion, `family` |
| `edpscan/results.py` | ~215 | new-untracked | `Settings`, `Minimum`, `ScanResult`, `.edpscan` JSON, text export |
| `edpscan/data.py` | ~135 | new-untracked | dataset preparation from the host, guards, raw R -> R/R_F |
| `edpscan/adapters.py` | ~175 | new-untracked | model EDP evaluation (analytic layer / mixture / XPR / generic) |
| `edpscan/edpfit.py` | ~365 | new-untracked | z-space fit, plateau layer proposal, resized layer function, R check + refine, batch |
| `Tools/ModelIndependent/EDPEnumerator.py` | ~940 | new-untracked | the dialog (Tools > ModelIndependent > EDPEnumerator) |
| `validate_edpscan.py` | ~380 | new-untracked | headless harness, parts A-J, 47 checks, ~75 s |
| `validate_edpscan_gui.py` | ~215 | new-untracked | real-widget harness, ~75 s |

## 3. How it works

**The a-fit (the one new idea).** Kinematic R/R_F on a K-cell lattice is linear in the
autocorrelation of the step vector (`edpscan/grid.py` module docstring):
`data(q) = yscale * e^{-q'^2 s^2} A(q') / drho^2 * R_F(q')/R_F(q)`, `A(q) = a0 + 2 sum a_k cos(q k dz)`.
At fixed (K, sigma, qoff) the data fix `c = yscale*a` by weighted least squares; realisability
`A >= 0` on `omega in [0, pi]` (Fejer-Riesz) is a set of linear inequalities, so the constrained
problem is a convex constrained least squares (`afit`; solved exactly by `grid._lsi`, Lawson-Hanson
LSI -> LDP -> NNLS -- SLSQP until 2026-12-14, when it was found to fail on most constrained fits, §6).
yscale is what is left after imposing `A(0) = drho^2`. `afit_basins` profiles the chi2 over
(sigma, qoff) on a 29 x 5 grid, polishes the 2-D local minima and the sigma minima of the
qoff-profiled curve (plus the previous K's solutions: the grids are nested), and dedups by
(sigma, qoff) (at fixed sigma and qoff the a-fit has one optimum, and homometric members share `a`,
so this IS the Axis-2 identity).
No seeds, no N; the open `scan_basin` seeding defect does not apply.

**Grid size.** dz = pi/(oversample * q_max). The plain Nyquist grid (oversample 1) cannot
represent interfaces whose separations are not multiples of dz (measured below), so the default
is **1.25**. K starts at round(span/dz)-1 (span = outermost Patterson peak, the vendored rule) and
grows while another cell buys > 2 in chi2, i.e. while AIC improves (`scan.run_scan`), capped at
K0+8 (`K max` in the dialog overrides).

**Model order across K: AIC.** Every shortlist and acceptance ranks by `chi2 + 2(K+3)`
(`ScanResult.aic`); ranking by raw chi2 let the most over-resolved grid define "best" on the DPPC
fixture. Accepted = certified minima with AIC <= best + T * max(1, chi2_best/nu), T = 10 by default
(a convention, printed with every result).

**Factorisation and the physical filter.** Each kept a is factored (`spectral_members`, family
2^m, m capped at 14). Members inside the rho window are polished. **When a kinematic solution has
no physical member at all**, every member is polished from a start clipped into the window and
flagged `clipped start` (`scan.py`, the `if not phys` branch): with generous errors (NX DPPC,
chi2/N < 1) the best a factors only into members with Gibbs-like negative cells, while physical
minima sit nearby.

**Smoothness and certification** (`edpscan/certify.py`). The objective is smooth by construction:
fixed cell positions; fixed 0.5 A slicing over a z-range set by K*dz and the sigma UPPER bound; no
clip; yscale profiled analytically; qoff applied as R(q+qoff)/R_F(q) (the 2026-12-09 convention).
Every endpoint gets the **full** central-difference Hessian in the unit-cube metric (never J^T J,
which cannot see a saddle), classified by `fastscan.modes.classify` on the non-railed coordinates
(MIN / MIN-BOUND / SADDLE / DEGENERATE). Convergence is the Newton decrement 0.5 g^T H^-1 g <= 1e-3
chi2. The FD step is **1e-5 of each bound span**: 1e-3 put cubic error into the gradient (the cell
curvature is ~4e7 in unit-cube units on real data) and made converged points look unconverged.
A SADDLE is stepped down its negative eigenvector and re-polished (`polish_and_certify`).

**Audit.** A seeded, scrambled Sobol multistart (default 64 starts per K) on the same objective;
every endpoint certified; any accepted minimum found only by the audit is flagged `audit-only` and
reported as a COMPLETENESS warning. Stochastic search is the auditor, never the enumerator.

**Identity.** Translation-aligned max |drho| <= 0.01 e/A^3 (`family.aligned_deviation`) on a grid
of dz/8 with whole-cell shifts (grid solutions share dz, so translates are whole cells apart). The
padding of that grid exceeds the largest shift, otherwise a shifted film slides out of the
compared overlap. The count is reported with a tolerance sweep (x0.5, x1, x2, x4) because it
depends strongly on it (lipid benchmark: 26 / 22 / 13 / 4).

**EDP -> model fit** (`edpscan/edpfit.py`, `edpscan/adapters.py`). Adapters evaluate the model's
EDP on a fixed z grid: XLayers / Biphasic / Triphasic as the analytic erf sum of the table without
the clip (their own `calcProfile` re-grids with d and sigma, which would make the objective
piecewise); XPR through `xb.edp` (cubic spline); anything else through `Model_EDP` after `y()`
(uncertified). Fit: residual `(rho_model(z - z0) - rho_target(z)) * w`, free z0, TRF with
`x_scale='jac'`, parameters with no EDP dependence frozen by a probe, infinite table bounds replaced
by physical defaults for the EDP fit (reported). For XLayers the layer count is proposed per EDP
from its plateaus (`plateaus`, tol 0.05, edge 0.2*contrast) and fitted on a resized copy
(`resized_layer_function`). **Uniform weighting is the default**: 1/band weighting and whitening
in the certified-Hessian metric were measured worse. Each endpoint is evaluated against the
reflectivity with the model's own forward model (yscale profiled) and, optionally, refined against
R on a copy (`refine_R`; uncertified, since XLayers' own forward model is piecewise).

**Push** (`EDPEnumerator._push`). Values only (R-refined by default). If the layer count changes,
the host's own `add_mpar`/`remove_mpar` are driven with a programmatic row selection, the table
widget **re-fetched on every step** (the host rebuilds it; a stale reference segfaulted), and the
roughness ties re-imposed afterwards (the host's row removal copies the row below's `expr`, leaving
`sig_001` tied to itself). Then `fit_params`, `fit.params['__mpar__']`, `mfitParamData` and every
table cell are written with `cellChanged` disconnected, and one `update_plot`. **Layer-table cells
must be written**: `update_plot` reads every layer cell back into `fit_params`. Undo Fit is armed
only when the row count is unchanged (`undoFit` assumes a fixed shape); otherwise "Revert push"
restores rows and the full parameter state (value, vary, bounds, expr).

**Lateral heterogeneity** (`Settings.lateral`, pre-set from Biphasic/Triphasic `coherrent`).
Coherent: a = autocorr(g_bar), the result is the area-averaged EDP; the split into phases is not
determined. Incoherent: a = sum c_i autocorr(g_i) = autocorr(g_bar) + sum c_i autocorr(g_i - g_bar);
it always factors (Fejer-Riesz), so the tool returns EFFECTIVE profiles; they are labelled so and
the z-space fit is disabled. The component-subtraction mode in the plan (phase 5) is **not built**.

## 4. How to use it

Select one dataset in the individual list and a model (XLayers is the main target; for raw-R data
the model's `rrf=False` tells the tool to divide by R_F). **Tools > ModelIndependent >
EDPEnumerator**. Check the bulks (read from the layer table), set q min if the critical edge is
inside the window (default 1.15 q_c), Run. The table lists one row per distinct EDP (tick "show
every endpoint" for saddles/uncertified/outside-window); the plot shows the selected EDP with its
Hessian band over the envelope of all distinct EDPs; the Report tab states the count with its
tolerance sweep, q range, dz, K, chi2 spread and audit. In the lower panel, "Fit all distinct
EDPs", pick a row (sorted by refined reflectivity chi2), "Push to main window" or "Push + fit in
main window". Save/Load keep a `.edpscan` JSON next to the data; "Export EDPs" writes a text table.

Headless: `from edpscan import scan, results; res = scan.run_scan(q, r_over_rf, err,
results.Settings(rho_top=0, rho_bottom=0.334))`.

## 5. Contact surface with stock XModFit

No upstream file is modified. The tool reads/drives these host internals, so renaming any of them
upstream breaks it (not the app):

| Upstream file | Function / region | Change | Additive? |
|---|---|---|---|
| `xmodfit.py` | `sfnames`, `fit`, `xmin`/`xmax`, `jointFitEnabled`/`jointFitPanel`, `curDir`, `format` | read | yes (no edit) |
| `xmodfit.py` | `sfitParamTableWidget`, `mfitParamTabWidget`, `mfitParamTableWidget`, `mfitParamData`, `sfitParamChanged`, `mfitParamChanged_new` | written as `FastGlobalSearch._install` does, plus layer cells | yes (no edit) |
| `xmodfit.py` | `add_mpar`, `remove_mpar`, `update_plot`, `doFit`, `oldParams`/`oldmpar` | called / set | yes (no edit) |
| `Fit_Routines.py` | `_window_indices` via `fastscan.core.active_arrays` | read | yes (no edit) |
| `fastscan/_xrr_vendor.py`, `fastscan/modes.py` | `spectral_members`, `precondition`, `patterson*`, `classify` | imported | yes (no edit) |

## 6. Known limitations, gotchas and TODOs

- The R-refine of XLayers endpoints is uncertified (XLayers' own forward model re-grids). Only XPR
  has a smooth model-native objective.
- XPR EDP fits run on the GUI thread without `processEvents` (one process-wide Julia slot); no
  in-tool R refine for XPR.
- Classic XLayersPDB (fslice grid-snap) EDP fits are UNCERTIFIED; use XPR or `XLayersPDB_dev_smooth`.
- The K cap (K0+8) is reached when a faint outer layer makes the Patterson span too small (the
  heterogeneity arm hit it); the report says so and `K max` overrides.
- Polishing is the cost: ~2 s per member (Hessian 2n^2 evaluations). The benchmark takes ~2.5 min
  with a 48-start audit; large families are capped by `max_polish` (reported).
- A box model fitted to an EDP is a SEED: on the lipid benchmark the EDP-fit params give
  reflectivity chi2/N 4-2500 against 1.74 for the grid minimum; after the in-tool R refine they land
  at 1.85-2.03 (N = 3-5), matching the vendored N=3 box minimum (1.854). The data are that sensitive:
  0.001 e/A^3 in one cell costs chi2 ~ 50.
- Undo Fit cannot undo a push that resized the layer table; use "Revert push".
- FIXED 2026-12-11: "Push + fit" used to push values only, so on a fresh all-fixed XLayers
  table `doFit` had nothing free (found by the export session). Now:
  - an all-fixed XLayers table gets its box d, rho and sigma freed for the EDP fit
    (`edpfit.free_box_parameters`, reported in the fit's notes);
  - the push writes the EDP fit's free set into the host, flags and checkboxes;
  - a parameter the push newly frees also gets the EDP fit's bounds. Left at the table's
    [0, inf), the main fit's leastsq drove sigma to 0 and XLayers' erf returned NaN. A sigma
    minimum <= 0 now counts as unset;
  - the pushed yscale is profiled over the MAIN window's points (`_host_yscale`, critical edge
    included, same error model). Profiled only above 1.15 q_c it was 1.155 on NX DPPC, the
    edge points sat ~16 % off and the main fit barely moved (chi2 35510 -> 35505); over the
    main window it is 1.047, the start is chi2 13331 and the fit ends at 12189 (stock-export
    session's observation, verified here);
  - "Revert push" restores the host's minimum row count, which a main-window fit resets to
    the current table, before shrinking it.
  Covered by GUI harness G5/G5b. The stock-XModFit export does not have this fix yet.
- The vendored `_spectral_members_at` references an undefined `return_info` in its M == 0 branch
  (a one-step profile); unreachable at K >= 1 but a latent NameError (found by the export session).
- **Covariance sidecar (added 2026-12-11).** `data.from_host` reads the dataset's attached
  covariance from `host.covariances[key]` (where Load covariance puts it; the `Fit` only gets it
  at fit/plot time, cut to the window), aligns it to the fitted points (`aligned_covariance`) and
  assembles C on them with `covariance_core.assemble`, Linear scale, **data mode** (multiplicative
  terms loaded by the data; the host's default for fits is model mode). `grid.Noise` whitens every
  residual by C's Cholesky factor: the a-fit stays a convex GLS, the Parratt objective stays
  smooth, certification is unchanged; the R check and refine of the EDP fit use the same C in the
  model's units. A checkbox in the dialog turns it off. Without a sidecar the error column is used
  as before. Validator part K and the GUI harness (attach through `attach_covariance_to`) cover it.
  The stock-XModFit export (branch `edpscan-export`, worktree `XModFit-edpscan`) is the version
  without it, by choice.
- **Seams without metadata, and the K cap (added 2026-12-11).** Legacy files (and every file in
  stock XModFit) carry no record of which points came from which scan. `edpscan/seams.py` finds
  the seams from the error column: within a scan sigma/R follows the count rate (~1/sqrt(R_raw)),
  and it drops abruptly where the next scan starts with fewer absorbers; a point is a seam when
  its sigma/R ratio to the previous point is < 0.8 x the counting prediction. On the legacy NX
  file it finds the three true joins (from the LSS_Reader2 sidecar of the same scans) plus the
  ends of two averaged overlaps; on Lipid1_Data1 the five seams found by eye plus one at 0.221.
  The seams become a stitch covariance (one-hot W, random-walk Sigma, prior step 2 % per seam;
  estimated from the data since 2026-12-14)
  through the existing GLS path -- the free-segment-scale experiment with a prior, nothing new
  fitted. The dialog fills the seams in (editable, Detect button, plotted as dotted lines) and
  uses them only when there is no sidecar at all (`data.seam_policy`): not when one is used,
  and not when one is attached but unticked or merely lies beside the data file
  (`<stem>.cov.json`). The sidecar's stitch term is the patching's own account of the seams, an
  LSS_Reader2 error column (sqrt diag C) already carries each point's share of the stitch
  variance, so detected seams on top would count it twice, and on those files the detector
  over-flags (9 "seams" for 3 joins on the NX file). Seams the user types in are still honoured. Validator part L: on a Lipid1-like synthetic the
  steps move the AIC choice of K from 6 to 13; with the detected seams modelled it is 6 again.
  The adaptive K stop is replaced (default `K_cap`): every K up to ceil(span/dz) + 3 is scanned,
  then K = cap+1..cap+3 (cap+8 since 2026-12-14, with a Parratt check) is probed kinematically and a
  warning names the AIC a larger grid would still buy. Both answer the defect below.
  Measured on real data (default settings, 2 % step):

  | data | seams | best chi2/N | K probe: AIC a larger grid would buy | distinct EDPs |
  |---|---|---|---|---|
  | Lipid1_Data1 | none | 1.773 (K 7) | 36.1 | 22 |
  | Lipid1_Data1 | 6 detected | **1.051** (K 9, sigma railed at 1.0) | **15.9** | 28 |
  | NX legacy (`old_rrf.txt`) | none | 0.743 (K 8) | none (-0.1) | 1 |
  | NX legacy | 5 detected | 0.661 (K 8) | none (-0.6) | 4 |

  On Lipid1 the seams do most of the work, as the free-scale experiment found; ~16 AIC remains
  (the q >= 0.45 segment). On the legacy NX file they change little. Its best profile is
  0.037 e/A^3 from the LSS_Reader2 + sidecar answer for the same scans without seams, and
  0.052 with them, so the seams did not bring the legacy reduction closer to the new one. The two
  reductions also differ in factor estimation, normalisation and errors (doc 36 part 2), so this is
  not a truth test. Open: estimate the step size from the data (marginal likelihood) instead of
  2 %; the sigma rail on Lipid1 with seams.
- **Real-data campaign and fixes (2026-12-11 / 2026-12-14).** A separate session ran the stock export
  on 23 real scans (TIM1/TIM3/TIM4 lipid-only and protein-loaded films, 4 DOPC-bilayer bundle sets;
  report and repro scripts in the stock worktree, `XModFit-edpscan/edpscan_tests/REPORT.md`, untracked).
  Smoothed profiles agreed with the recorded fits; seven tool problems were found and fixed in both
  repos (validator part M covers each):
  - **P6 kinematic a-fit unreliable (root cause of P1 and P4 too).** SLSQP failed on most constrained
    a-fits: on hTIM3_A2 (K 16) sigma = 5 +- 1e-8 gave chi2 60.7 once and 4280-15124 otherwise, so the
    shortlist, the basins and the K probe depended on rounding and on the BLAS thread count (best
    chi2/N 0.561 / 0.627 / 0.560 at 1 / 2 / 8 threads). Replaced by an exact LSI solve (`grid._lsi`,
    Lawson-Hanson LSI -> LDP -> NNLS, SVD with column scaling); the outer (sigma, qoff) polish runs in
    unit-scaled coordinates from a 29 x 5 grid, also from the sigma minima of the qoff-profiled curve
    and from the previous K's solutions (nested grids: the best chi2 can no longer rise with K).
    Now 0.561 at 1 and 8 threads; secondary basins can still differ by thread count.
  - **P1 empty results, audit skipped.** The audit ran only at K values that already had a certified
    minimum. Now: if nothing certifies, up to 4 further kinematic basins are polished (AIC order),
    and the audit runs on every K tried. Two more causes surfaced while re-running: (a) the polish
    budget was spent in basin order -- one basin's 1024 clipped starts used all 300 polishes and 510
    physical members of the next basins on the Si/DOPC bilayer were never polished; it is now shared
    round-robin, physical members first; (b) convergence (Newton decrement <= 1e-3, absolute chi2
    units) was unreachable at chi2/N ~100, so every K >= 10 polish on that bilayer was "unconverged";
    the tolerance is now 1e-3 x max(1, chi2/nu).
  - **P2 accepted minima with cells on the density window.** Not a bound to add: a sigma cap at
    0.75-1 dz was measured (p1o2) and the cells still alternate, because with sigma > dz an
    alternation between neighbours is erased by the smoothing (a near-null direction of the profile
    itself). Flags `interior rail xN` (cells on rho_hi, or on rho_lo below the top vacuum run) and
    `cells unresolved (sigma > dz)`, plus a warning when the best has them. The plateau proposal now
    reads the profile averaged per cell when sigma > dz/2, merges boxes thinner than 1.5 sigma and
    keeps layers within tol/2 of the bulk (it used to drop protein layers at 0.35-0.38): p1o2's
    representatives went from 8-11 proposed boxes to 2-4 (tail, head, protein).
  - **P3 the seam prior hid misfits.** The fixed 2 % step inflated the errors 2.3-6.4x. The step is
    now estimated by maximum likelihood on the kinematic best's residual (`seams.estimate_step`,
    two passes, bounds 0.1-10 %), and every accepted minimum carries `chi2_diag` (the same model on
    the error column alone), shown in the dialog with a warning when it exceeds twice the GLS value.
    Estimated steps: 0.2-0.3 % (Tim4_F2, p1o1, hTIM3_A2), 0.5-0.8 % (p1d1, f7, i2 at K 17), 1.2-1.7 %
    (p1o2, p3r1, i2 at the cap). The estimate absorbs model misfit: i2 gives 1.66 % at K 9 and 0.70 %
    at K 17, where the fit is adequate (chi2/N 1.04 GLS, 1.40 on the error column).
  - **P4 nothing bounded K.** The probe looked 3 cells past the cap. Now 8, seeded through the nested
    grids, and when it pays, 12 Parratt polishes at its best K measure the real gain: i2 (cap 9)
    kinematic +3.2 at K 13, Parratt +123.6 (chi2/N 1.05, no railed cell); p3r1 +112 at K 14; the
    warning quotes both. The cap stays the default -- beyond the span the extra cells can be
    systematics, which the data alone do not separate -- and K max explores it.
  - **P5 distinct counts follow the settings.** rho_hi defaults to max(0.62, densest bulk + 0.15)
    (0.85 on Si, 0.95 on quartz; the fixed 0.62 sat below SiO2 and Si); the report gives the
    distinct count per K, since larger grids carry more freedom.
  - **P7 false seams at duplicate q.** A drop must persist to the next point. Bilayer bundle (truth
    from the sidecars' attenuator index): false seams 13 -> 6, all true joins kept; the remaining
    false ones are count-time changes inside one attenuator segment, which the error column cannot
    tell from a join. The TIM/hTIM seam lists are unchanged.
  - Also: the push moves a FREE value that sits exactly on a bound 1e-4 of its range inside (lmfit's
    bound transform has zero slope there; the main fit stalled at 22 evaluations from a pushed sigma
    of 1.0 and a density of 0.62, NX DPPC; nudged, it ran).
  Results, latest code, same settings as the campaign (audit 24, max polish 300, OMP 2):

  | scan | seams | before | after |
  |---|---|---|---|
  | i2_tim3_1000 | none | EMPTY | 9 accepted (shortlist widened to K 8), audit ran |
  | d6_tim3_1000 | none | EMPTY | K 9, chi2/N 3.26 (recorded XLayersPDB 2.44) |
  | hTIM4_F2 | none | EMPTY | K 10, 2.32 (recorded 4.21) |
  | hTIM3_A2 | none / detected | EMPTY / 0.78 | 1.26 / 1.13 (step 0.22 %) |
  | i2_tim3_1000 | detected | K 9, 2.63 (21.8 on the error column) | K 9, 2.74 (18.9), probe: Parratt +124 at K 13 |
  | p1o2_tim1 | detected | K 12, 1.36 (5.5) | K 12, 1.41 (4.6) |
  | Si1_DOPC (bilayer) | none | EMPTY at rho_hi 0.85, 122 at 0.62 | K 11, 106.8 at auto 0.85; probe +1633 kinematic at K 19 |

  Decided (user, 2026-12-14): keep the K cap and warn -- the scan does NOT extend K on its own when
  the Parratt probe gain is large; the warning quantifies it and K max explores it. Beyond the cap:
  p3r1 (lipid only, K max 16) picks K 16 at chi2/N 1.01 with a clean, unflagged minimum (sigma 2.15),
  i.e. the extra cells fit cleanly but K follows K max; Si1_DOPC at K max 19 reaches K 18, chi2/N 102,
  still railed, 254 distinct; Qz_DOPC (cap) K 15, 7.27, yscale 0.43 (the known TGP_Qz anomaly).
  Open: the ML seam step is inflated by model misfit at the cap (see above); bilayers on Si need
  K ~ 19, far past the Patterson cap, and their best minima still rail.
- **(superseded) the adaptive-K stop was greedy.** It stops after two consecutive cells each buy
  < 2 in chi2, but the gain is not monotone in K. On Lipid1_Data1 the kinematic best chi2/N by K is
  1.775 / 1.759 / 1.737 (K = 7-9), then **1.266 at K = 10**, 1.01 (13), 0.92 (15), 0.875 (17), so the
  run stopped at K = 9 and never saw a better model order (forced K = 15-17: Parratt chi2/N
  0.91-1.0, ~ dAIC -45). In those larger-K minima the CELL values alternate, but after the sigma
  smoothing the profiles carry only damped ripples (about 0.01-0.04 e/A^3) out to ~50-60 A, plus a
  reshaped head region (figure: scratchpad `oscillatory_profiles.png`, script `spike/plot_osc.py`).
  Their raw step spectrum |G(q)|^2 above q_max is 12-15x its in-band maximum (0.24x for the K = 7
  best), so most of the added structure lives where there are no data; inside the measured range
  the three spectra are indistinguishable, and the chi2 gain comes from flattening runs in the K = 7
  residuals (q 0.1-0.2, 0.28-0.31, 0.43-0.55). Their families are huge (4939 physical members at
  K <= 17; only 600 polished). Whether they are structure or the grid fitting
  systematics is not settled. Not changed in the code pending a decision (scan the full K range by
  AIC vs cap K at the Patterson span and warn when the kinematic scan shows chi2 still falling).
- Found in passing and since fixed in a separate session (uncommitted): `FastGlobalSearch._install`
  did not write layer-table cells, so `update_plot` reverted pushed membrane values (doc 13 §6).
- **Found in passing, not fixed here (upstream file):** `Functions/XRR/XLayers_Triphasic.py:262-263`
  averages the THIRD phase with `rho[mkeys[1]]` (should be `mkeys[2]`), and `tmu` uses `rho`, in the
  `aveed` branch.
- The component-subtraction mode for incoherent mixtures (plan phase 5) and the coherence-
  diagnostics panel are not built; the heterogeneity measurements below show the diagnostics do
  not fire on incoherent data.

**Measured in Phase 0 (scratch harness, 2026-12-10):**

| Test | Result |
|---|---|
| on-lattice kinematic 2-box, noise-free | a-fit chi2 4e-24; family 8 (m=3), complete, contains the truth |
| off-lattice 2-box, Parratt, 1 % noise, oversample 1.0 / 1.1 / 1.25 / 1.4 / 1.5 / 2.0 | best chi2/N 7.55 / 0.69 / **0.66** / 0.64 / 0.64 / none (truth 0.81); sigma rails at 1.0, 1.4, 1.5; best-to-truth 0.044 / 0.041 / **0.015** / 0.034 / 0.064 e/A^3; a-fit cond 6e1 / 4e1 / 5e2 / 7e3 / 3e4 |
| FD Hessian vs exact (kinematic toy) | rel. error 4e-8 at step 1e-5 |
| Lipid1_Data1, q >= 0.026, oversample 1.25 | 22 distinct certified EDPs (tol 0.01), chi2/N 1.736-1.773 (dchi2 2.9); N=3/N=4 box fits on the same data 1.854/1.77 |
| audit, Lipid1_Data1, 128 Sobol starts (K = 7, 8) | 102 competitive certified MIN, **all** matched the deterministic set, 0 unmatched |
| vendored N=2 and N=3 box minima projected onto the grid and polished | all land on deterministic minima (deviation <= 0.003 e/A^3) |
| incoherent sum of two on-lattice films (kinematic) | fitted exactly (chi2 1e-24) by one family; nearest member 0.050 from the average, 0.087-0.098 from either phase |
| synthetic Biphasic (lipid / lipid + 35 A protein layer), 1 % noise | see table below |

Synthetic Biphasic: phase 1 = lipid (15 A tail 0.30, 8.5 A head 0.46), phase 2 = the same + a
35 A layer at 0.40; sigma 3.2; 1 % noise; oversample 1.25; polish capped at 150 members; no audit.
Distances are translation-aligned max |drho| (e/A^3) of the NEAREST accepted EDP.

| regime | c | best chi2/N | accepted / distinct | to average | to phase 1 | to phase 2 | low-q / high-q resid |
|---|---|---|---|---|---|---|---|
| averaged EDP (`aveed`) | 0.2 | 0.574 | 135 / 65 | 0.016 | 0.016 | 0.057 | 0.39 / 0.60 |
| coherent amplitude sum | 0.5 | 0.925 | 150 / 114 | **0.007** | 0.032 | 0.036 | **1.92** / 0.80 |
| incoherent | 0.2 | 0.873 | 150 / 87 | 0.006 | 0.013 | 0.055 | 0.98 / 0.86 |
| incoherent | 0.5 | 0.593 | 86 / 55 | 0.017 | 0.034 | 0.037 | 0.28 / 0.63 |
| incoherent | 0.8 | 0.847 | 96 / 72 | 0.028 | 0.062 | 0.026 | 0.47 / 0.89 |

What it says:
- **Incoherent data are fitted exactly as well as coherent data** (chi2/N at the noise level in
  every case), so nothing in the fit quality flags the regime.
- The effective profiles are **close to the area average at low c and drift away from it as c
  grows** (0.006 -> 0.028); at c = 0.8 the nearest EDP is as far from the average as from the
  majority phase. With a strongly heterogeneous on-lattice pair (part J) the gap is 0.05.
- **The proposed necessary-condition diagnostics do not fire.** Physical fractions are the same
  (14-20 % incoherent vs 15-26 % coherent) and there is no low-q excess for the incoherent cases;
  the only low-q excess is the COHERENT amplitude-sum model (1.92), whose Parratt differs from the
  averaged-EDP Parratt near q_c. So the diagnostics panel was not built, and the regime must come
  from outside the curve (domain size vs coherence length, a coverage series, a reference phase).
- Both films with the protein layer hit the K cap or reported a faint outer peak: the span from
  the Patterson underestimates a film whose outer layer has low contrast.

**Coarse-to-fine experiment (2026-12-10):** enumerate at Nyquist (oversample 1.0), carry each
member onto the 1.25x lattice (fine cell = mean of the sharp coarse profile; K_f = ceil(K_c*1.25)
and +1; two half-cell registrations), polish + certify there, vs the direct 1.25x route with a
32-start audit per K; one acceptance window (AIC) and identity (tol 0.01) over the union.
Polishing capped at 300 per route.

| dataset | direct: accepted / distinct, best chi2/N, time | coarse-to-fine: accepted / distinct, best chi2/N, time | overlap |
|---|---|---|---|
| synthetic 2-box | 53 / 27, 0.66, 69 s (incl. audit) | **0 / 0** (best 0.58 at a large K, outside the AIC window), 2916 s | none |
| Lipid1_Data1 | 97 / 22, 1.74 (K <= 9), 252 s | 124 / 84, **0.91 at K = 16**, 2171 s | none: the direct set is outside the c2f-led window |
| NX DPPC | 66 / 16, 0.38, 196 s | 92 / 50, 0.34, 662 s | 10 shared; 6 direct-only (dAIC 0.4-3.5); 40 c2f-only, **all at K = 10-13**, a range the direct run never reached |

Conclusions: coarse-to-fine is **not** a better default -- 3-40x slower, it found nothing on the
synthetic case, and at the K the direct route examined it adds nothing (the direct audit was clean
there). Its Nyquist kinematic stage cannot represent the profile, so chi2 keeps falling with K and
it lands on oversized grids, with large all-unphysical families (synthetic and DPPC: 0 physical
members, every start clipped). What it did do is expose the greedy adaptive-K stop above.

**Patching, truncation and seams (2026-12-11).** Asked: is the large-K "improvement" on Lipid1 an
artefact of the patching? Scripts in the session scratchpad `spike/` (`exp_patch.py`,
`exp_trunc.py`, `segscale.py`, `stepcheck.py`, `kcurve.py`, `blcheck.py`).

1. *How different K = 15/17 really are inside the data range* (correcting an earlier "on top of
   each other"): kinematic R/R_F differs from K = 7 by up to 30-35 % (largest near q_max); the
   Parratt models differ by up to 1.9 sigma, rms 0.9 sigma per point.
2. *Band-limit penalty* (`Settings.bandlimit`, default 0; in `certify.Objective` only -- the
   kinematic version made SLSQP return infeasible points and was removed): re-polished with it,
   the large-K minima shed their out-of-band power at almost no data cost (K = 17: chi2/N 0.911 ->
   0.932 at lambda = 3, still dAIC ~ -43 vs K = 7). **Their gain is in-band, so the penalty does not
   separate them.** It also biases: at low truncation it penalises real signal in (q_t, pi/dz]
   (synthetic, q_t = 0.30, lambda = 1: the chosen profile 0.42 e/A^3 off). Leave it off.
3. *Synthetic through LSS_Reader2's patching* (2-box film on the NX scan-6..9 plan: real q grids,
   overlaps, absorber factors, counting levels; 4 seeds; true stitch vs `patching.chain` +
   `stitch('coincident')` vs the legacy averaged spline merge `reflectivity.patch(method='legacy')`):
   LSS_Reader2's factors were off by up to 1.6 %, yet **no variant shows the large-K cliff** -- the
   kinematic chi2-by-K curve flattens at K ~ 7 and full-range AIC picks 7 (once 5); profiles 0.02-
   0.055 e/A^3 from the truth for every variant. Same with counting-only errors on the stitched
   output (AIC K 7-9). So on THIS plan the patching does not manufacture structure.
4. *Seams in Lipid1_Data1* (located from the relative-error drops at attenuator changes: new
   segments at q = 0.0288, 0.0408, 0.0908, 0.1508, 0.4508): one free scale per segment (+-5 %, the
   0.15-0.44 segment as anchor) takes K = 7 from chi2/N 1.773 to 1.197 (AIC 158 -> 123), with the
   SAME steps at every K (-1.6, -2.1, -1.0, -1.3, +1.9 %); the large-K gap shrinks from dAIC 47 to
   ~16. Injecting those steps into a clean synthetic on Lipid1's grid **reproduces the cliffs**
   (AIC-best K 6 -> 13-15; half-size steps already move one seed to 13). So the high-K structure on
   Lipid1 is mostly the cells fitting 1-2 % level steps at the seams.
5. *q-truncation* (Lipid1, DPPC, clean synthetic on Lipid1's grid; q_t = 0.30 ... full; per K a
   Parratt-level polish; rules: greedy stop, full AIC, span cap K <= span/dz + 3):
   - clean synthetic: full AIC = span cap at every q_t (K 3-6), truncated profiles within
     0.008-0.05 e/A^3 of the full one; the greedy stop over-picks (K 6-8).
   - Lipid1 as is: full AIC always runs to K 9-13 and disagrees with the span cap (K 7-8); neither
     predicts the full-range profile or the held-out high-q data reliably (held-out chi2/N 18-5600).
   - **Lipid1 with the segment scales: full AIC = span cap at every truncated q_t (K 6-8), the curve
     goes flat after K ~ 6-8 like the synthetic, and held-out prediction improves 10-100x** (q_t
     0.35 / 0.40: 11 / 9 vs 850-5600 / 30-815). At full range a smaller step remains at K 9 -> 10
     (chi2/N 1.09 -> 0.83), i.e. in the last segment (q >= 0.45, background-dominated, relative
     errors 1-18 %) -- the next suspect.
   - DPPC (LSS_Reader2, generous errors): full AIC = span cap from q_t = 0.40 up.

**What predicts the less-truncated model:** handling the seams. With the steps modelled, full AIC
and the span cap agree and are stable under truncation; without them nothing is. Consequences for
the tool: (i) use the covariance sidecar's stitch term when present (the tool currently reads only
the diagonal error column, see §6); (ii) for files without one, offer per-segment scale nuisances
(seams typed in or detected from the error-bar jumps); (iii) cap K at the Patterson span + 3 and
warn when a larger K keeps paying, rather than a full AIC scan; (iv) keep the band-limit penalty
off.

**The NX sidecar on real data (2026-12-11).** NX DPPC, scans 6-9, LSS_Reader2 `new_rrf.txt` with
`new_rrf.cov.json` (terms: stitch; 87 points; C condition number 6.8e3, correlations up to 0.96):

| errors | best chi2/N | K | yscale | accepted / distinct | distinct vs tolerance (x0.5/1/2/4) |
|---|---|---|---|---|---|
| **full covariance (GLS)** | **0.81** | 9 | 1.020 | 16 / **4** | **4 / 4 / 4 / 4** |
| exported error column (sqrt diag C) | 0.41 | 8 | 1.032 | 47 / 15 | 16 / 15 / 13 / 6 |
| counting only (sigma_meas) | 3.30 | 8 | 1.110 | 32 / 7 | 8 / 7 / 4 / 4 |

- Only the GLS fit has a calibrated chi2/N: the error column puts the stitch variance on every
  point independently (chi2/N 0.41), counting-only ignores it (3.3, and yscale 1.11 absorbs the
  levels).
- The covariance concentrates the answer: 4 distinct EDPs, the same count at every identity
  tolerance, against 15 with a strongly tolerance-dependent count.
- The best profiles agree to 0.016 (GLS vs counting-only) and 0.038 e/A^3 (GLS vs the column).
- No large-K drop in any treatment (kinematic chi2/N flattens after K = 7), consistent with the
  NX-plan synthetic. The GLS best rails at rho_hi = 0.62 (MIN-BOUND); worth a rerun with a higher
  ceiling for the dense DPPC head.

- **v2 workflow (adopted by the user 2026-12-15; replaces "keep cap and warn").** Evidence, scripts and
  logs: stock `edpscan_tests/WORKFLOW_V2.md` and `DWBA_PARRATT_HOMOMETRY.md`.
  - **Why.** The Patterson 5 %-peak span measures the distance between the strongest steps (24-44 A
    on protein films), not the film (55-66 A). It does so even on the recorded model's own noise-free
    curve. The Born model of the right profile misfits by chi2/N 7-26, so kinematic model order is
    blind to the tail. The tail signal sits at q < 0.1. A free scale hid part of the misfit:
    Parratt at the old cap needed yscale 1.24 / 1.15.
  - **Model order.** The Patterson span is now only a floor. Parratt AIC with the scale bounded to
    [0.95, 1.10], nested seeds (K-1 best padded) plus kinematic seeds (clipped when no member is
    physical). Stop after 3 K without dAIC >= 2; hard cap 3x the floor. Keep K\* and K\*+-1 when
    within dAIC 2.
    - Measured on 7 scans: picks 12-18, within -3..+1 cells of the grid that holds the recorded
      XLayersPDB EDP. The v1 cap was 9-14.
    - v1 returned NOTHING on Tim4_F2 (K 16) and hTIM4_F2 (K 17): dense films have no physical
      kinematic member at small K. v2 finds chi2/N 0.96 / 0.92 there.
  - **Exact families** (`edpscan/exact.py`). For the best distinct parents (default 3):
    1. Track the zeros of the continued Parratt amplitude from the weak-scattering limit.
    2. Flip them, with every factor normalised so that B(0) = 1 (r(0) = -1 must be preserved).
    3. Invert each flipped amplitude onto the same grid by a complex fit.
    4. Polish 'near' partners (residual < 1/pt); the acceptance window decides.

    Notes:
    - The amplitude is a numba transfer matrix on the grid's slicing. Pure-bulk slices are dropped,
      otherwise round-off loses deep zeros.
    - Measured on 4 scans at K_rec (2^8 patterns each): every tracked pattern inverts. The kinematic
      family overstates the physical partner count (d6 27 vs 18, f7 54 vs 41).
    - On coarse grids an exact partner is often not a one-sigma grid profile: K 6 gives 4/16 exact,
      K 10 21/64, K 12 64/64.
  - **Ruled out (measured):**
    - fixing the scale at 1 for the kinematic K test (the gains were a coarse-grid artefact);
    - first-order DWBA as a ranking of homometric partners (rank correlation 0.38 vs Parratt);
    - the certified convex DWBA relaxation (cvxpy + Clarabel, now pinned in cmc-py39) as a K
      decider: valid and tight at K_rec, but too loose at the cap (i2 104.3 vs 104.8 needed).
  - **Different bulks** (math session, `math_bulk/REPORT.md`, 2026-12-15). Exact flip homometry
    survives the substrate. Every partner on the same support is a set of flips: (b) at the zero level,
    with the factorisation step a sketch. Realisability is numerical (c). The thickness and the
    interface jumps are invariant. The literature appears to leave this open.
    - Partners also differ in the evanescent transmission below q_c, a phase-breaking lever (TRXF /
      standing waves) that equal media lack.
    - The tool still verifies each partner numerically, so it never relies on the proof.
- **Certificate fix: railed minima (2026-12-15).** `certify.certify` took the gradient, the decrement
  and the whole Hessian at a copy of the point with every railed coordinate (a cell on the density
  window, room < 4 stencil steps) shifted 2 steps inward. The unit-cube curvature is ~1e7, so that
  shift alone put a gradient of ~1e2 into the free coordinates and a fake decrement of 2e-3..7e-3
  (tol ~1.5e-3) into every railed endpoint. At the true point the decrement is ~1e-7, and taking the
  Newton step lowers chi2 by the same amount. Railed endpoints were therefore never certified.
  - Found by the v2 example runs: f7's 40 physical exact partners fit as well as the best EDP
    (chi2/N 1.195-1.198 vs 1.198) and none was accepted.
  - Fix: the free-free Hessian block, the free gradient and f0 are evaluated at u. Only stencils
    along a railed coordinate use the shifted copy (`fd_hessian_railed`).
  - New KKT test on railed coordinates. A railed coordinate whose inward one-sided slope descends
    joins the active set, and the Newton decrement is taken over that set with the full Hessian;
    coordinates whose step points outward are dropped again. A per-coordinate slope test misses
    descent along a stiff coupled valley (toy: 1e-6 vs the true 1).
  - The certificate dict gains `kkt` and `kkt_active`.
  - Re-certifying every saved endpoint of the 6 example runs (no re-polish):

    | run | certified old -> new | accepted old -> new | KKT failures |
    |---|---|---|---|
    | DPPC | 183 -> 233 | 93 -> 112 | 0 |
    | i2 | 338 -> 429 | 289 -> 371 | 0 |
    | p3r2 | 368 -> 424 | 329 -> 373 | 0 |
    | f7 | 71 -> 403 | 30 -> 353 | 0 |
    | Tim4_F2 | 27 -> 370 | 22 -> 344 | 0 |
    | hTIM4_F2 | 65 -> 474 | 27 -> 396 | 0 |

    No endpoint lost its certificate, and the best EDP changes on 4 of the 6 runs, because the lowest-AIC
    endpoints were the railed ones.
  - v1/v2 results before this fix undercount accepted EDPs and exact partners wherever cells rail,
    which on dense protein films is nearly all of them. The "nothing certified" fallbacks (widening,
    extra basins) also fired more often than they should have. Validator part H gains 4 toy checks
    (railed stiff minimum; KKT failure along a coupled valley; inward slope; outward slope).
- **Seam-mode example runs (2026-12-15).** The 6 example runs were repeated with the fixed
  certificate, once without seams and once with detected seams (`edpscan_tests/run_v2.py NAME seam`,
  stock worktree; seams detected on the full file, kept inside the fitted q range, ML step, GLS).
  These are the runs `docs/edp-framework/make_examples.py` plots. User's reasoning: for the
  model-independent tool the seams are the right freedom when no covariance exists, whereas in a
  rigid model (XLayersPDB/XPR) they are extra freedom that can absorb model misfit.

  | run | step/join | K* no seam -> seam | chi2/N seam (error column) | best vs recorded EDP, beyond the rise |
  |---|---|---|---|---|
  | DPPC | 0.10 % (lower bound) | 8 -> 8 | - | unchanged |
  | i2 | 1.66 % | 13 -> 13 | 1.02 (2.99) | 0.036 -> 0.035 |
  | f7 | 0.76 % | 14 -> 13 | 1.08 (2.02) | 0.051 -> 0.050 |
  | p3r2 | 0.80 % | 13 -> 11 | 0.98 (2.39) | 0.064 -> 0.047 |
  | Tim4_F2 | 0.24 % | 16 -> 16 | 0.95 (1.00) | 0.039 -> 0.021 |
  | hTIM4_F2 | 0.66 % | 18 -> 15 | 0.87 (1.69) | 0.028 -> 0.009 |

  - Seams bring the best EDP closer to the recorded fit on the TIM4 films and p3r2, and narrow the
    accepted set (hTIM4: 400 accepted / 118 distinct, spread 0.142 -> 372 / 55, spread 0.082).
  - p3r2 still zigzags (sigma 1.78 A); Tim4_F2's scale sits on its 0.95 bound.
  - The XPR side of the same question is in `xpr-seeding-study/XPR_SEAMS_REPORT.md` (not part of
    this repo): seams move XPR's best pose only on near-ties, and XPR's own ML step (0.6-3.8 %)
    absorbs rigid-model misfit, so take the step from this tool or from stitching metadata.
- **Hang at large K, Cancel, progress, live plots (2026-12-16).** The user's first test in stock
  XModFit sat at 3 % on "model order: K=37" and Cancel did nothing.
  - Cause: `members_of` called `spectral_members`, which built all 2^m members and de-duplicated
    them pairwise, BEFORE the `m_cap` (14) test. At K=37 on Tim4_F2 the kinematic basins have
    m = 17-18, i.e. 1.3e5-2.6e5 members and ~1e10 comparisons. The a-fit itself took 5 s.
  - Fix: `spectral_members(..., max_units=)` (both `edpscan/_vendor.py` and the fork's
    `fastscan/_xrr_vendor.py`, kept identical) counts m first; over the cap it builds only the
    unflipped and the fully flipped member, so a large K still has polish starts. Without them
    the scan stopped with "no Parratt endpoint" at K=33-37. The run warns once, listing the
    K whose families were not enumerated. The de-duplication now uses a sorted index on the
    first coefficient (same greedy result, no O(n^2)).
  - Cancel was polled only at progress ticks. Now `Objective.resid`/`chi2_data` and every
    kinematic a-fit call a checkpoint, so Cancel stops within one Parratt evaluation (measured
    0.00 s mid-polish at K=37, where one polish + certificate takes ~70 s).
  - Progress never decreases. The model-order bar measures against the expected end
    (K* + K_stall, or K_hard) and moves inside each K (kinematic scan, basins, families,
    starts). The audit/family ranges no longer overlap (0.62-0.8, 0.8-0.98).
  - `run_scan(snapshot=)` sends data, Patterson and polished endpoints (new best AIC, else
    one per 0.5 s). The dialog draws them live (EDP: latest 30 grey, best so far red; R/R_F:
    data + best model; Patterson once) and shows "running m:ss -- last update m:ss ago".
  - Validator part P (10 checks) and dialog checks (stock G3 live view + G3c Cancel; fork G3
    live view). Open: why the user's file had a 37-cell floor (Patterson span); check its
    Patterson tab, which now draws at the start of the run.
  - Seams per dataset (same day): the dialog auto-detected seams only when the field was empty,
    so after switching datasets the previous file's seams stayed and were modelled at the wrong
    q. The field is now kept per dataset path (detected or typed) and re-detected for a file
    seen for the first time; Detect restores the detected list after an edit. GUI checks in
    both validators.
  - Pre-run preview (same day): on loading a dataset the Reflectivity tab shows the R/R_F the
    scan will fit (window in black, the rest grey, modelled seams dotted) and the Patterson tab
    the span with the starting K = ceil(span/dz). It redraws on seam, q min, bulk, energy and
    oversample edits; a result for the selected dataset is never overwritten, and returning to
    that dataset brings its result views back. A run's live view replaces the preview.
  - Clipped plots (same day, seen on the user's screen): pyqtgraph will not shrink a PlotItem
    below its title's width, so the long descriptive titles made the plot items 860-880 px wide
    inside ~500 px tabs; each tab showed the left part of its plot (x axis and data cut off,
    the view range itself was right). The descriptions now go in a word-wrapped caption under
    the tabs (`_title`/`caption_of`); plots carry no title. Also a "log R/R_F axis" switch,
    data points light on pyqtgraph's black background (excluded points dim), brighter
    Patterson curve, and `data.from_host` keeps R/R_F data as R/R_F when the model is set to
    raw R (it used to divide by R_F a second time, silently).
  - K min, band-limit control, incoherent default (same day). A user's thick multilayer film
    (a K floor near 37 at q_max 0.8) gave zigzag EDPs. A "truncation-ringing" span rule was
    TESTED AND REJECTED: keeping only Patterson peaks that persist when q_max is cut to
    0.8-0.9x left that film's outer peak in place (it is stable, so not ringing) and on
    Tim4_F2 dropped the 42 A peak for 26 A, the wrong way for a 55-66 A film. Added instead:
    a K min control (`scan.k_range`: a user K min replaces the floor and keeps 6 sizes above
    it), the band-limit penalty lambda in the dialog (default off; the default itself is still
    the user's open decision), and `data.lateral_default` -> incoherent for models with
    `averaging == 'incoherent'` (XLayers_Periodic_Dist). The film's contents are not recorded
    here at the user's request.
  - Penalties restructured, curvature regulator (same day). `ScanResult.aic` is now the DATA
    chi2 + 2p only; model order and acceptance use it. `ScanResult.score` = aic + penalties is the
    preferred order (table order, cluster representatives, family parents, `best_minimum`);
    `best_fit` (lowest data AIC) defines the window; `prior_weight` = exp(-(penalty - smallest
    accepted)/2) is a new table column, with `roughness`. Before this, the band-limit penalty sat
    in the acceptance AIC, so a regulator could have removed data-equivalent solutions.
  - Curvature penalty `Settings.curvature` (lambda * N * roughness; roughness = int rho''^2 dz
    over one interface blurred at 1/q_max, so 1 = a single resolution-limited interface, sigma^-3
    scaling) in `certify.Objective`: analytic rho'' of the erf profile, linear in the steps, so
    the objective stays smooth and certifiable. `curvature_auto`: after the (unregularised) model
    order, the largest lambda of 0.003..100 whose polish of the K* best keeps dchi2 <= sqrt(2 nu)
    max(1, chi2/nu); every endpoint's penalty and roughness is then recomputed under the final
    lambdas. DPPC K=8: auto picked 10 (dchi2 4.5 vs tolerance 11.8), prior weights 0.005-1 across
    15 accepted, none removed.
  - Both penalties depend on the profile only through |F(k)|^2 (curvature = int k^2 |F|^2
    exp(-k^2 sigma^2) dk), so exact homometric partners score the same (measured: spread 6e-16
    across 64 members; a cell second-difference version differed by 4 %, hence the integral
    form). They separate families with more or fewer wiggles (different |F|^2), never phase
    partners. Caveat: curvature also penalises sharp interfaces, not only oscillation.
  - Validator part Q (7 checks), GUI checks for the controls and columns.
  - Curvature mode (2026-12-17, user request). `Settings.curvature_mode`: `'fit'` (default, the
    behaviour above) puts the term in every polish, so it moves minima and can merge shallow wiggly
    basins into smoother ones; `'rank'` polishes on the data (and band-limit) alone and uses the
    term only to score, so the endpoints are exactly the lambda-0 ones (checked: 52 of 52 data chi2
    identical on DPPC). Fixes an inconsistency of `auto`: the model-order endpoints had been polished
    before lambda was chosen and only re-scored, so the table compared unlike fits and an
    unpenalised endpoint could set the acceptance window. In `'fit'` mode they are now polished again
    from where they stopped under the chosen lambda (`audit.curvature.repolished`); K stays as chosen
    without the term. `'rank'` + auto picks the same lambda (same discrepancy rule) and re-polishes
    nothing. Dialog: "curvature acts" (in the fit / rank only). Part Q +4 checks. The band-limit
    term is always in the fit (no mode); a mode for it was not asked for.
  - Exact-family parents (2026-12-17, user request). Why partners turn up "unknowingly": the
    search seeds from KINEMATIC families (a few members per basin, capped, then Parratt-polished,
    plus audit and nested starts), so after the search nothing records which minima are EXACT
    partners; only the zero-flip stage establishes it. Parents are now taken in the preferred
    order and a candidate is SKIPPED when it is already in a family (tagged, or its profile
    matches any partner found so far -- a cluster mate may be the one a flip matched); zero-flip
    families are closed, so its own flips would give the same set. `family_parents` 0 = auto:
    the candidates are the distinct ACCEPTED EDPs, picked by running acceptance (cheap) before
    the stage and again after it -- one run, no second search. `scan.add_exact_families(res,
    parents)` runs the same stage on a finished or loaded result (objective rebuilt from the
    result's data, covariance, settings, curvature lambda and mode; returns a new result with
    acceptance recomputed; a second pass only extends coverage). Refactor: `_machinery`,
    `_identity`, `_exact_families`, `_acceptance` are module level and shared by both paths.
    Dialog: the parent count shows "auto" at 0; "Exact families on this result" button. Part R
    (10 checks; DPPC: in-scan auto and the saved-result pass give the same parents [23, 6, 5],
    endpoints and clusters; no candidate there is a partner of another, so the profile skip is
    tested by marking a cluster mate). Before this, fixed-N parents were picked before any family
    was known, so a parent could be a partner of an earlier one and its family was redone.
  - Polish stall stop (2026-12-17, user request after a film17 run sat at 43 % for 3 h). Measured
    on DPPC, one random start at K=36 (n=38): each evaluation 1.9 ms (Parratt 1.66, profile
    0.34, Fresnel ~0); the polish ran 139k evaluations / 267-361 s to its 4000-iteration cap,
    ~97 % of them in the 2-point Jacobian; it was within 0.006 of its final chi2 after 30 % of
    the time; the certificate (6 s) is not the cost. `certify.polish` now passes scipy's own
    2-point Jacobian as a callable (same call, same steps: trajectory bit-identical, checked at
    K 24 and 36) and watches chi2 per iteration; after `Settings.polish_stall` (100) iterations
    with a drop below the decrement tolerance it runs the certificate and stops if that already
    says converged (status 5, the certificate reused by `polish_and_certify`), else continues and
    re-checks after another 100. K=36: first stall at 33 % of the time, certified (decrement
    5e-7), chi2 +0.0045 over the capped endpoint, same label. K=24 converged on its own (no
    stop). A Gauss-Newton decrement was tried first and REJECTED: it stayed at 0.03..2 to the
    end (saddle endpoints near the bounds), where the full-Hessian decrement was 1e-6.
    `polish_stall=0` restores the old behaviour exactly. Part S (9 checks; the DPPC scan at its
    own K*=8 is unchanged on vs off: same K*, best AIC, 25 distinct, 58 accepted). Not yet
    measured on a large-K real scan end to end. Other speed levers measured but NOT done:
    none left on the list. The faster kernel, the analytic Jacobian, the exact-gradient
    certificate and the process pool are now done (bullets below).
  - Fast Parratt kernel (2026-12-17, user request). `parratt.parratt_fast` + `slab_profile`, used
    by `Grid.parratt_rrf` (every model evaluation); the verbatim XLayers copy `parratt_numba`
    stays (part G) and `Grid.parratt_rrf_ref` is the model through it. Changes: each layer's k is
    carried to the next interface (half the complex sqrt), exp(ikd) is one complex exp, layers
    with EXACTLY equal (rho, beta) are merged (their Fresnel coefficient is exactly 0; on the
    scan grids this is the saturated bulk padding: 44 of 565 slabs at sigma 3.5), and the slab
    profile skips erf where |x| >= 6 (exactly +-1 in double) with math.erf elsewhere. Measured:
    x1.5..1.8 per evaluation for K 2..60 (K=36: 1.65 -> 1.07 ms). Agreement: the recursion alone
    1e-14 relative; through the profile up to 1e-10 relative, all of it at deep minima where
    R ~ 1e-12 and a 1-ulp density change is amplified -- the reference's own rounding is the same
    size there (second differences along a 1e-7 path: identical for both kernels, 6e-13..1e-9),
    so finite-difference Hessians see no extra noise. Part T (7 checks).
  - **Validator fixture path (2026-12-18).** Parts P, Q, R and the scan comparison of S were
    written in the stock export and ported with its fixture path (`edpscan/testdata/`), which
    the fork does not have; in the fork they printed "fixture missing" and skipped from the day
    each was added. The NX DPPC fixture is the same file in both trees (fork:
    `handoff/36-walkthrough/data/`). Every part now reads it through one `FIXTURES` constant
    (the only line that differs between the two validators), and a skip prints the path it
    looked for. With the fix all of them run in the fork: ALL PASS (144 checks, previously 115).
    The stock count (145) is unchanged; the one-check difference is the stock-only and fork-only
    parts (0, the host checks, the sidecar checks of K), as before.
  - Analytic Jacobian (2026-12-18, user request). `Objective.jac` gives exact derivatives of
    every residual, and the polish uses it (`Settings.polish_jacobian`, default 'analytic';
    'fd' brings back scipy's 2-point differences and the old certificate with them).
    `parratt.parratt_grad` runs the `parratt_fast` recursion forward, then an adjoint pass. The
    recursion is holomorphic in the k_i, so complex adjoints give dR/dqc_i, and dR/dq =
    -2q sum_i dR/dqc_i. It merges only layers that are both equal and frozen (no density
    derivative: every erf saturated). `Grid.parratt_rrf_jac` chains through the slab densities:
    d rho/d cell_j = 0.5 (erf_j - erf_j+1), plus a closed form for sigma, with the same |x| >= 6
    saturation. `Objective.jac` adds the profiled scale (quotient rule; zero when clipped) and
    both penalties in closed form. Agreement with Richardson-extrapolated central differences:
    about 1e-9 relative per column in every configuration (penalties, correlated noise, clipped
    scale). The 1e-7 that plain central differences show on qoff is their own truncation.
    Measured on DPPC: one K=36 Jacobian 2.9 ms against 37 ms (39 residuals); polish K=36 55 s
    -> 5.5 s, K=24 13-22 s -> 2-3 s, K=12 x3-5. Endpoints are identical at K=12. At K=24/36 they
    sit on the flat valleys with chi2 1e-4 lower, and the analytic polishes converged by xtol
    where the 2-point ones needed the stall stop. DPPC scan at its K*=8: identical (K*, kept K,
    best AIC, 25 distinct, 58 accepted), 56 s -> 31 s. Part U (18 checks).
  - Certificate from the exact gradient (2026-12-18, user choice of "option A" over a fully
    analytic Hessian, which would cost about the same and give accuracy the labels cannot use).
    With an exact Jacobian, `certify` builds its Hessian from differences of the exact gradient
    2 J^T r (`_hessian_from_gradient`), not from second differences of chi2. Free columns use
    central differences, railed columns the second-order one-sided inward difference at u
    itself. Each step size gives an estimate; the two are Richardson-combined and symmetrised,
    and `agree` now compares them over the whole matrix. The decrement's gradient and the railed
    KKT slopes are exact. The cost is 4n+1 gradients instead of ~2n^2 chi2 values. chi2-only
    objectives (the part H toys) and jacobian='fd' keep the old path. Measured on DPPC endpoints
    (K 8-36): same labels and convergence as the old certificate on all 9, and step agreement
    1e-9 where the old one gave 1e-6 (smooth points). Certificate time K=8 0.11 -> 0.05 s, K=36
    6.2 -> 1.1 s. K=36 polish_and_certify, same process: 66 s (old certificate) -> 33 s; the
    polishes dominate again. DPPC scan identical, labels included. Part V (15 checks).
  - **Finding (2026-12-18): saddle labels at large K come from the scale-bound kink.** At K=24
    and 36 the DPPC polishes end with the profiled scale clipped at ys_hi = 1.1 (raw value
    1.1 + 8e-6 / 3e-6). There chi2 is C1 but not C2: on the clipped side the Hessian has ys
    fixed; on the free side it is the profiled one, which is lower by a rank-1 term. A stencil
    longer than the distance to the kink mixes the two. The certificate's label then depends on
    the step: SADDLE-BOUND at rel 1e-5..1e-4, MIN-BOUND / DEGENERATE-BOUND at rel 1e-6 (where
    agreement drops to 1e-8), for the old and new certificate alike. `agree` ~ 1e-2 is the
    symptom. In the joint (u, ys) space the point is a strict constrained minimum, but only
    within a neighbourhood ~1e-5 wide, because the scale's multiplier is proportional to the
    8e-6 overshoot. Saddle descent does find lower chi2 from it (K=36: 20.7802 -> 20.7647), so
    SADDLE is the practically useful verdict, but it comes from the step size, not by design.
    FIXED 2026-12-21 (next bullet), in u-space rather than the (u, ys) formulation first
    proposed here: that one does not reproduce the minimised objective when the band-limit
    penalty is on, because its sqrt(ys) factor is not part of the scale's profiling.
  - Scale-bound certificate fix (2026-12-21, user request). `certify.scale_branch` takes each
    Hessian on ONE smooth branch: `Objective.scale_branch` is None (clipped, what is minimised),
    'free' (unclipped profiled scale) or a number (scale held). Each branch is smooth, so its
    exact gradient differences cleanly.
    - **The rule:** scale inside its bounds -> free branch (state 'free', unchanged). Clipped,
      but clipping changes chi2 by at most the decrement tolerance -> the point is on the kink
      to within what the certificate resolves (state 'on bound'). There it is a minimum only if
      chi2 rises on both sides. A quadratic form is even, so each branch's Hessian must have no
      negative direction anywhere. Held = free + a rank-1 PSD term (checked numerically), so the
      FREE branch decides. Clipped by more -> the held-scale branch (state 'clipped'), the bound
      acting as a hard constraint.
    - **The gradient** in the decrement is still the true (clipped) one. The certificate
      records the state as `cert['scale']`.
    - **Measured on the DPPC endpoints:** one label at rel 1e-4, 1e-5 and 1e-6 everywhere,
      step agreement ~1e-9 (was 1e-2 at the kink). K=24: SADDLE-BOUND, eigmin -2 (free branch,
      a real negative direction). K=36: DEGENERATE-BOUND, eigmin -0.15 (flat); before, its
      SADDLE came from the stencil mixing (eigmin -9e3). So no saddle descent runs there now.
      The descent had found chi2 0.016 lower along that flat direction 2 % of the bounds away,
      and the point is not certified either way (acceptance unchanged).
    - **Validators:** part X (7 checks). Part V's gradient budget is now 4n+2 (one extra exact
      gradient for the true slope).
  - Process pool (2026-12-18, user request). New `edpscan/workers.py`; `Settings.workers` (0 =
    auto = cores - 1, at most 16; 1 = serial), with a "worker processes" control in the dialog.
    The scan's `_Machinery` (formerly the `_machinery` closures) sends batches of independent
    starts to `Polisher`, which runs them in a spawn `ProcessPoolExecutor` and returns raw
    `polish_and_certify` results in TASK order. Everything downstream (Minimum building, matching,
    acceptance) is the serial code on the same inputs. The batches are: the model-order starts at
    each K, the auto-curvature re-polishes, the enumeration (and widening) members, the audit
    (every kept K in one batch), the members of each exact family, and the exact-family pattern
    inversions (`exact.family(invert_many=...)`, up to 2^units per parent; this was the slowest
    stage). Still serial: the K loop (nested starts and the stall rule need the previous K), the
    curvature lambda scan, the kinematic a-fits, the per-parent family loop (skip logic). Workers
    rebuild objectives from a picklable spec through `make_objective`, the one constructor shared
    with the scan. Their BLAS is single-threaded (thread env vars set for the spawn).
    - **Results:** bit-identical to serial (every minimum's g, chi2, label, origin and family,
      the accepted set and the reps; part W).
    - **Startup:** ~2.6 s per pool, workers in parallel (imports 0.7 s, numba compile 1.6 s).
      In the GUI the children also re-import the main module (xmodfit.py), as the fork's
      seeding pools already do.
    - **Cancel:** the main process polls every 0.2 s; a shared event is checked on every
      objective and inversion residual, and the pool shuts down cleanly. Measured 0.0-0.3 s,
      no worker left. An earlier version terminated the workers instead, which tripped a
      Python 3.9 executor race (InvalidStateError traceback); not used.
    - **Measured on DPPC:**
      - Defaults without audit/families: 42.6 s serial -> 11.4 s with 8 workers (enumeration
        17.6 -> 2.1 s, model order 24.5 -> 8.5 s).
      - With audit 16/K and exact families (3 parents): 139 s -> 34 s with 16 workers
        (families 76 -> 8.5 s, audit 19.5 -> 9.5 s).
      - Family stage on a saved result, auto parents (25): 683 s -> 104 s with 8 workers.
    - **Remaining limit:** model order (per-K batches wait for their slowest start, plus 2.2 s
      of serial kinematic fits).
    - **Validators:** part W (9 checks; timings informational only). Part P's progress-text
      match was loosened ("polish + certify" instead of "... start"). The dialog validator
      checks the control, and its runs go through the pool from the worker thread.
  - **film17 diagnosis (2026-12-21, blind scripts in `edpscan_tests/runs/film17/`, nothing from the
    data printed).** A dialog-default run took 54.5 min with 16 workers; the model order chose
    K* = 55, whereas earlier runs had K fixed at 38.
    - 22 of the 23 accepted EDPs drop 1.2-4.3 decades between two neighbouring data points in a
      trough, where chi2 cannot see it. The K = 38 runs drop at most 0.8, and only the EDP the
      user picked out by eye dips less than 1 decade.
    - The film length is 0.28 of the sampling limit pi/dq, so the dips are zeros of the
      amplitude placed between the samples, not under-sampling.
    - The curvature penalty was off in that run (dialog default); half of the dipping EDPs are
      smooth in z, so it would not have helped.
    - q resolution of 3.8e-4 (sigma, 0.08 of the point spacing): chi2 changes by +7 to +69 %
      without re-polishing, but the dips stay (to 2.0-2.5 decades). Resolution is not the cure;
      the user decided to defer it as a feature for all of XModFit.
  - Dip filter (2026-12-21, user request). `scan.dip_of` returns the deepest drop of the model
    between neighbouring points, in decades. It is a lower bound: 24 samples per interval, so a
    sharp zero reads 2.7 of 6.1 decades. Every endpoint stores it (`Minimum.dip`).
    - `Settings.dip_max` (default 1 decade, 0 = off) leaves dipping endpoints out of acceptance
      (and of `best_fit`, `best_minimum`, via `results.admissible`) and out of the model order:
      a K whose fits all dip is not an improvement, and K* is chosen among admissible K.
    - film17 saved result: 1 of 23 accepted survives, the one the user chose by eye.
    - DPPC: no endpoint dips (max 0.01), so nothing changes.
  - Result-only settings (2026-12-21, user request). `scan.reapply(res, ...)` changes accept_T,
    dedup_tol, dip_max, lateral, and a rank-only curvature on a saved result, recomputing
    acceptance, clusters and the ranking from the saved endpoints.
    - A curvature change is refused when the result was polished with it ("in the fit", lambda
      > 0). Any search setting is refused.
    - Results saved before the dip score get their dips computed.
    - Dialog: a "Result" group (accept window, identity tol, dip limit, rank-only curvature,
      lateral regime, "Apply to this result", "Exact families on this result"), apart from
      "Search settings (a change needs a new run)". Loading a result runs reapply once (dips).
  - Box screen (2026-12-21, user choice "refit, N by AIC"), new `edpscan/boxes.py`.
    - **Why:** the first rule (fewest boxes inside the EDP's own 1-sigma band) failed on
      film17: 22 optimally split boxes stayed ~10x outside the band, and unrefitted box
      profiles missed the data chi2 by thousands of acceptance windows at every N.
    - **What it does:** for N = 1..n_max (default K/2.5) the N-box XLayers-style model (erf at
      every interface; one sigma or one per interface) is REFITTED to R on the fast kernel
      with an exact Jacobian (`BoxObjective`, checked to 1e-7), scored by AIC = chi2 + 2p.
    - **Starts per N:** the optimal split of the EDP's cells and of its finely sampled profile
      (`seed_fine`); nested splits of the best BEAM = 3 fits of N-1; a backward pass merging
      neighbours of the N+1 fit; and a final pass from unperturbed splits wherever chi2 rose
      with N.
    - **Measured on synthetic 3-box data:** without the merge pass the 3-box truth basin was
      missed (chi2/N 89 vs 0.74); with it, recovered exactly and AIC picks N = 3.
    - **film17, one roughness for all:** AIC keeps falling to the cap (~22) on every EDP; box
      models need ~20 boxes to come within a few windows of the grid EDP (8 boxes: 130-180
      windows behind).
    - **film17, a roughness per interface:** 1.5-6x closer at 12-14 boxes, still ~14+. The
      default in the dialog is per interface, and XLayers then gets fix_sig off.
    - **Screens:** run in the worker pool, several EDPs per batch (`screen_many`); all 23
      film17 EDPs to N 22 took 432 s (single start; more starts now).
    - `edpfit.propose_boxes` hands the refitted boxes to `fit_family(boxes=..., per_sigma=...)`;
      `resized_layer_function` seeds one sigma per interface. `fit_family(boxes='plateaus')`
      keeps the old rule.
  - Why the dialog's box fit "hung" (2026-12-21): it didn't. The plateau rule gave film17 EDPs
    6-51 boxes. Row 1 got 44 boxes, about 90 free parameters, and XLayers' own forward model
    took 0.23 s per call: about 2 h projected for its R refinement. Row 2 (7 boxes) took 21 s.
  - Dialog box panel (2026-12-21, user requests).
    - Model selector: XLayers, plus the main window's own model if it is anything else, so the
      fork's XPR and any generic-adapter model stay available. No function is needed in the
      main window: `data.from_host` reads the host's data store then.
    - "roughness per interface"; "max boxes"; "Screen selected EDPs".
    - The AIC-against-N curve of the EDP shown, and a per-EDP box count (default the lowest AIC).
    - "Fit selected EDPs", which screens first where needed. The EDP table is multi-select
      (ctrl/shift-click) and shows dip and box-count columns.
    - Push selects the model's class in the main window when it differs, then sets its fixed
      parameters through the host's own table: fix_sig, and for a newly selected function rrf
      (from the data convention) and E. `_host_yscale` uses the host's rrf.
    - Revert after a switching push restores values within the new function (the switch itself
      is not undone).
  - Analytic Jacobian for the exact-family inversions (2026-12-21, user request).
    `exact._amp_grad` is an adjoint pass through the transfer matrix, with complex adjoints and
    dM/dk2 in closed form. `amplitude_jac` chains it through the slab densities, sigma and the
    shift; `invert(analytic=None -> exact.ANALYTIC)`.
    - Agreement with Richardson-extrapolated differences: 2.5e-7. K=55: 7.3 ms against ~111 ms
      for the 2-point Jacobian.
    - DPPC families: identical partners (ok and near flags) and residuals to 1e-8, 13 s ->
      4 s per parent at K 8-9.
    - Pooled inversions now match serial only to rounding (cells 4e-7 along flat directions,
      residuals 5e-13, verdicts identical): the Jacobian's matrix products go through BLAS,
      threaded here but single-threaded in the workers (bit for bit with one thread). Part W's
      check now asks for the same verdicts.
  - Dialog speed with ~200 distinct EDPs (2026-12-21, the user's film17 result).
    - **Switching EDPs: ~1.7 s -> 0.05 s.** Every switch re-aligned every profile and added
      ~200 plot items one at a time; pyqtgraph recomputes the view range on each add. Two
      selection signals each redrew. Now the aligned profiles, envelope and bands are cached
      per result, the grey curves are one NaN-separated item, and a repeated signal for the
      same EDP is skipped.
    - **Loading or re-applying a result: 22 s -> 2.2 s,** identical acceptance and clusters.
      Identity clustering (five passes: one at the tolerance plus four for the tolerance sweep)
      called `aligned_deviation` ~80 000 times. It is now compiled (numba), and the threshold
      callers use `family.within`, which abandons a shift at its first sample beyond the
      tolerance and stops at the first shift within it. It equals the plain loop on 2 000
      random cases; part Y checks 400.
  - Box hand-off: qoff and yscale (2026-12-21, user report). The XLayers fit kept the model's own
    qoff (0): neither qoff nor the scale enters the z-space fit, and the R refine leaves qoff
    fixed. The scale then absorbed the offset. DPPC: EDP qoff -0.00043, XLayers qoff 0 with
    yscale 1.16, refined chi2/N 1.38 against 0.34 for the screened boxes.
    - `fit_family` now seeds qoff and yscale from the refitted boxes (`propose_boxes` returns
      them), or from the EDP when there is no screen.
    - The R refine starts from whichever is better against R, the screened boxes or the
      z-space fit. The z-space fit pulls the boxes back toward the EDP's shape (R chi2/N 0.34
      -> 65).
    - Now the refined XLayers fit equals the box fit (0.344, same qoff and scale). Part Z checks
      it.
    - Also fixed: the skipped repeat redraw left the preview showing when coming back to the
      result's dataset (dialog G3 check); the "last drawn" key is reset there.
  - film17 scale diagnostic (2026-12-21, blind). The user's saved run had all 198 distinct EDPs
    with the scale on its upper bound (1.10), interior rails in 189, and cells on ρ max 0.62 in
    154.
    - Same settings with the scale bounds widened to 0.8-1.6 at K 38: 24 distinct, every scale
      again on the upper bound (1.6), interior rails in 18, best chi2 -18 %.
    - The user trusts the normalisation at low q. The default fit window starts at 1.15 q_c,
      so the plateau that pins the scale is not fitted, and the scale trades against density
      contrast.
    - Next diagnostic to try: the scale fixed near 1, or q min lowered into the critical edge.
    - 2026-12-22 follow-up (blind, K 38, audit 16, no families):
      - Scale 0.99-1.01: chi2 +15 % against the saved run and +40 % against the wide run.
        Interior rails in all 23 distinct EDPs.
      - The same with the density ceiling raised to 1.0 or 1.5: the ρ-max rails go away
        (20 → 1 → 0), but chi2 hardly moves (+13 %). Every EDP still has cells on the floor
        (-0.02, just below vacuum) inside the film. The ceiling was not the binding limit.
      - Under the user's seam covariance (seams on, step estimated from the data), every best
        fit lies below the data at about 99 % of points (1-3 σ). This held at every scale bound.
        With seams off the residual signs are balanced (about half above per q fifth). The
        covariance had been absorbing a uniform offset.
      - With seams off the scale still rails: chi2/N 9.5 with the scale up to 1.6, 13.0 with
        it held at 1. The pull is in the data, not the covariance.
      - The run used the default bulks (0 / 0.334, 10 keV). A different R_F in the file would
        show up as exactly this scale pull. Ruled out by the re-reduction below.
      - Re-reduced film17 (LSS_Reader2 R/R_F + sidecar, 2026-12-22, blind). The plateau below
        0.95 q_c sits 1.06 % below 1 (±0.07 %), so the normalisation is right. The R/R_F file
        is R / R_F(0, 0.9954 × 0.334) to 1e-5. K 38, audit 16, scale 0.8-1.6:
        - window from 1.15 q_c, independent errors: χ²/N 3.5, residuals balanced, scale > 1.3;
        - the same with the sidecar (GLS, data mode): diag χ²/N 26.6, model below the data at
          105 of 110 points, scale > 1.3;
        - plateau included (q min = first point), independent errors: χ²/N 7.1, residuals
          balanced, scale back in 0.95-1.10, every distinct EDP railed on both ρ limits;
        - plateau included, GLS data mode: χ²/N 369, model below the data at 111 of 120
          points, scale < 0.95.
        Data-mode loading of the multiplicative stitch term is Peelle's Pertinent Puzzle
        (spec 17 §185). edpscan had no model mode then; the main fit's `outer_iterate` was the
        remedy, and the next bullet adds the equivalent. Separately, at a scale of 1 no coherent box profile within the bounds fits
        the film well: the window-only fits used the scale to buy contrast.
      - **Model-loaded covariance (2026-12-22, `Settings.cov_mode`, default 'model').** This is
        the scan-level analogue of the main fit's `covariance_core.outer_iterate`
        (`scan._run_model_mode`):
        - A pilot runs first: a reduced scan with independent errors (no audit, no families).
        - Then a full scan with C loaded by the pilot's best fit.
        - C is rebuilt at the new best fit, and another full scan follows until that fit's χ²
          moves by < 1 (`COV_DCHI2`), at most `cov_rounds` (3) full scans.
        - It covers both multiplicative sources: the tool's own modelled seams (the step is
          estimated with model loading, `seams.estimate_step(load=)`) and a sidecar. For the
          sidecar, `run_scan(cov_model=)` takes the builder from `data.covariance_model_for`
          (fork); the dialog converts units with R_F when R was divided here.
        - The result keeps the C of its last scan and `cov_info` (rounds, converged, Δχ²,
          pilot K). The dialog's reflectivity check and refine use the same model-loaded C
          (`_native_cov`). Files saved before this load as 'data'.
        - Run time: the pilot plus 1-3 full scans, against one scan in data mode.
        - Dialog: "stitch term loaded by" (the model / the data) in the seam box.
        - Synthetic checks (validator part Z +5 checks, fork +2):
          - textbook Peelle: two segments with a 10 % scale uncertainty each, the upper one 10 %
            high. Data mode puts the fit below both segments (data/model 1.044 and 1.149);
            model mode puts it between them (0.952 and 1.047);
          - the tool's seams anchor segment 0, so a 4 % step at a seam is attributed to the
            stitch in both modes, and 83 % of points stay above the fit. That is correct, not
            bias;
          - an estimated step needed 3 rounds to converge, a fixed one 2.
        - **On film17 model loading changes little: its one-sided misfit is NOT Peelle**
          (correcting the diagnosis above, blind, quick scans, scale 0.8-1.6):
          - window from 1.15 q_c: 97/110 points above the fit, against 105 in data mode; diag
            χ²/N 16.9 against 26.6; converged in 3 rounds;
          - plateau included: 109/120 above; GLS χ²/N 372 against 369; not converged.
          - With the plateau in, 95 % of the GLS χ² comes from the lowest q fifth, the plateau
            and the critical edge (53 % with independent errors).
          - There σ_meas equals the error column: the first scan is the stitch reference and
            carries no stitch share. Further out, σ_meas is 0.3-0.65 of it.
          - So the fit follows the edge points, which have the smallest errors and no slack,
            and the later scans float above it through the stitch term.
          - The unsmeared forward model at the critical edge was suspected. Tested 2026-12-23,
            blind, by refitting the best plateau-included EDP (cells, σ, qoff; scale profiled)
            with a Gaussian q average (`smear_edge.py`, `smear_sweep.py`, `qoff_zero.py` in
            the stock `edpscan_tests/runs/film17/`):
            - **Resolution is not the fix.** With independent errors, σ_q up to 2e-4 changes
              nothing (χ²/N 6.4), and 3.8e-4 doubles it (14.4, lowest-fifth share
              0.59 → 0.84). The measured edge is at least as sharp as the unsmeared model.
            - **The GLS χ²/N 368 was a q-offset cusp.** The model is R(q + qoff)/R_F(q), so a
              nonzero qoff puts the model's critical edge away from R_F's, and R/R_F spikes in
              between. Any smear (σ_q 5e-5 already) or qoff fixed at 0 brings it to 30-33.
              LSS_Reader2 had already corrected q, so qoff = 0 is right for these files.
            - Fixing qoff at 0 under independent errors costs χ²/N 6.4 → 10.9: the fit used a
              small offset for the edge.
            - With the window from 1.15 q_c, qoff is on its bound (±1e-3) in every distinct EDP
              (17/17, 16/16); with the plateau in, in none. The window-only fits trade qoff, the
              scale (> 1.3) and contrast.
            - The model-loaded GLS fit still sits below the data at about 100 of 121 points
              (χ²/N about 33, against 6-11 with independent errors). No profile at scale 1 fits
              to the noise level. The strong low-rank stitch term then lets GLS absorb the shape
              misfit as segment offsets. That is a symptom of the misfit, not its cause.
            - Scans with qoff fixed at 0 (`qoff_max=0`; the polish then holds it to ±1e-12)
              and the plateau in, K auto, audit 16, no families, scale 0.8-1.6:
              - independent errors: 137 s. Best K 39, χ²/N 11.5, scale 0.95-1.10. Residuals
                balanced except the top q fifth (19/24 above). 27 distinct EDPs, every one with
                cells on the density window inside the film; 1 of 42 dips too far;
              - model-loaded sidecar: 1577 s (pilot 250 s, then 3 full scans). Not converged
                (Δχ² 2.65). Best K 46, GLS χ²/N 19.0 (diag 23.2). The fit is below the data at
                92 of 96 points beyond the lowest fifth. 5 distinct; 61 of 103 dip too far.
              - Model mode costs about 10× the run time here, because K moves between rounds.
                Its convergence test does not cope with K changing from round to round.
      - Bug found and fixed in passing (`scan.members_of`): over the cap (m 18-19 > 14) the
        factor built neither extreme member (degree check, lost roots). That K then had no
        start, and the scan raised 'no Parratt endpoint'. Such a solution now seeds a polish
        from the linear ramp between the bulks, with a warning. Validator part Z +1 check.
  - **Validators (2026-12-21):** parts Y (13) and Z (8); part U +2 (inversion Jacobian, family
    with it = with differences). Dialog: G6a (Result box, dip column, multi-select) and G7
    (screen, chosen N, fit with the tool's own XLayers while the main window has Gaussian, then
    a push that selects XLayers with fix_sig off, rrf and E set, the chosen box count, the
    values, no ties).

## 7. Claims to verify (audit hooks)

| # | Claim | Asserted by | Suggested check |
|---|---|---|---|
| 37.1 | The a-fit route is complete for Axis 1 + the (K, sigma, qoff) profile: the audit never finds a missed accepted minimum | measured on 2 synthetic + 2 real datasets only | run the audit with 256+ starts on TIM3 lipid references and a bilayer |
| 37.2 | Oversample 1.25 is a good default | measured on one synthetic and two real lipid datasets | sweep on a bilayer (span ~60 A) and a protein-loaded curve |
| 37.3 | Inverting an incoherent mixture yields effective profiles that are neither the average nor a phase | our derivation (Fejer-Riesz) + part J; no published statement found (literature search 2026-12-05) | a citation-verification pass on Majkrzak 2014 / Kirby 2012 / Helm 1991 |
| 37.4 | Uniform z-weighting beats band and metric weighting for seeding box fits | one dataset (Lipid1_Data1) | repeat on DPPC and a bilayer |
| 37.5 | FastGlobalSearch's layer values are reverted by update_plot | CONFIRMED and fixed 2026-12-10 (check F6b in `validate_fastscan_gui.py`, separate session) | -- |
| 37.6 | The large-K solutions on Lipid1_Data1 (chi2/N 0.9 at K 15-17) are fitting systematics, not structure | MOSTLY CONFIRMED 2026-12-11: 1-2 % seam steps explain ~35 of the 47 AIC points and reproduce the cliffs on synthetic data; ~16 AIC left, apparently in the q >= 0.45 segment | test the last segment (background subtraction) on raw frames; a second scan of the same film |
| 37.7 | The SLSQP failures (P6) also affected every result recorded before 2026-12-14 (Phase-0 numbers, the coarse-to-fine and truncation studies, the NX tables) | inferred: constrained a-fits were common wherever the unconstrained fit was infeasible | re-run validator parts B/I and the NX sidecar table with the LSI solver; compare counts |
| 37.8 | The ML seam step reflects the stitching, not model misfit | refuted in part 2026-12-14: i2 gives 1.66 % at K 9 and 0.70 % at K 17 | estimate on the Parratt best or with free per-segment scales; check against a sidecar's stitch term on LSS_Reader2 data |
| 37.9 | Flipping the zeros of the continued amplitude gives ALL profiles with the same reflectivity for a film between two DIFFERENT bulks | `math_bulk/REPORT.md` (2026-12-15):
<br>- literature: apparently open;
<br>- flips are exact (b): Blaschke pairs in k, unimodular on the whole real axis, including the window;
<br>- necessity at the level of zeros (b), with the factorisation only sketched (d);
<br>- realisability on the same support (c): least squares + GLM, partners to 1e-7;
<br>- thickness and interface jumps invariant (b/c).
<br>Rules: continue across q > q_c; never flip a zero reached through the window; include the imaginary-axis zeros (flip alone, F(0) = 1; `exact.py` does). | prove sufficiency (Cohen-Kappeler / Egorova et al. characterisation); write out the Hadamard step |
| 37.10 | The v2 stopping rule (3 K without dAIC >= 2, scale in [0.95, 1.10]) picks the right model order | 7 TIM protein scans only, against the grid of the recorded XLayersPDB EDP | lipid-only references, bilayers, and a synthetic with known extent |

## 8. Consolidation candidates

- `fastscan/homometry.py` and `edpscan` both wrap the vendored pipeline; `fastscan`'s N-box seeds
  could come from `edpscan` (an XPR membrane seed = an EDP fit of the XPR box table). Keep both
  until the XPR seeding is re-measured with grid seeds.
- `edpscan/parratt.parratt_numba` duplicates `Functions/XRR/XLayers.parratt_numba` on purpose
  (import side effects); part G pins them equal.
