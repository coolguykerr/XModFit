# Spec 34: WS6 — parallel covariance joint MCMC, seeding completeness, MCMC reporting

**Written 2026-12-07. Status: approved 2026-12-08 under the two scope conditions in §1
("Scope"); implemented 2026-12-08 on branch `claude/ws6-joint-mcmc-bfc163`, commits
`56e0283` (Task 1) to the docs commit of plan 35 Task 12, not yet merged into `develop`.**
The design as built is in `02-mcmc-stack.md` §3.9 and `03-orientation-seeding.md` §3.4a;
the decisions the build made where this spec was silent are the "Ruling" lines of the
plan-35 ledger, reported with the branch. Design for roadmap §WS6
(`handoff/14-roadmap.md`). The plan will be `handoff/35-plan-ws6-joint-mcmc.md`.
The measurement behind §3 is `handoff/34-measure-scale-choice.py`.

## 1. Intent

Joint fitting will be the main way the group analyses protein-orientation reflectivity,
for many proteins not yet measured, not only the TIMs. The DOPC bilayer analyses will
be rerun through this version. Both depend on joint MCMC under the cross-dataset
covariance (scale factors and beam footprint). Today that MCMC has three problems:

- It runs on one core. The no-covariance joint MCMC runs in parallel, but the
  covariance path is gated off (`_attach_joint_parallel`, `perform_fit`'s `_workers`),
  and so is the parallel joint orientation scan.
- Nobody can tell whether a run converged. `Minimizer.emcee` stores `result.acor` and
  `result.acceptance_fraction`, and prints emcee's own "chain is shorter than 50 τ"
  error when it fires (`lmfit/minimizer.py` ~2312-2321). But none of it reaches the
  joint report, and library records keep nothing about an MCMC run. Of the three ways to distrust an MCMC (wrong target, not
  converged, narrow and wrong), "not converged" is the one the user can point to.
- "Narrow and wrong" can't be checked, because the leave-one-out spread is never shown
  next to the posterior width. Whether it matters will be diagnosed after the LSS_Reader
  re-reduction; WS6 only has to make the comparison visible.

**Goals.**
1. Covariance joint MCMC samples in parallel across `emcee_cores` processes, giving the
   same log-probability as the serial path, with orientation seeding and angle wrapping
   working as they do without the covariance.
2. Every joint MCMC run reports whether it converged, and that report reaches the
   library record.
3. The leave-one-out spread appears next to the posterior width when one exists.
4. B7: basin detection in mixed sharing, the two dead seeding knobs reach a caller, one
   pool per run.
5. The covariance likelihood has one seam where the exact model-mode likelihood can be
   added later, without touching workers, pools or seeding (§5.11).

**Non-goals.** The exact model-mode likelihood itself (§3). GUI controls for the new
keywords. Per-basin convergence reporting. Running leave-one-out automatically. The
sampler-move tuning B7 mentions. Changes to the single-model (`Fit`) MCMC.

**Anti-goals.**
- Changing any no-covariance result. The no-covariance `JointLogProb` stays
  bit-identical, and so does every least-squares fit.
- A parallel path that silently samples something other than the serial path.
- Edits to upstream files (`lmfit/minimizer.py`, `xmodfit.py`) beyond the list in §6.
- Changing what an emcee run returns: `result.params`, stderr and chain stay as today.
  The summary is computed beside them (§5.7).

**Scope (the user's conditions for approval, 2026-12-08).**
- **Every model.** Joint MCMC applies to every model XModFit can put in a joint fit, not
  only XLayers and XLayersPDB. That covers parallel sampling, sampling under the
  covariance, the convergence summary, the LOO pairing, the frozen-C check and library
  records. Nothing in §5.1-5.3, §5.5 or §5.7-5.10 may branch on the model's class or on
  parameter names.
- **Orientation handling is for the protein models only.** That means orientation seeding
  (both landscape scans and the per-walker refits), basin detection, the two seeding knobs
  and angle wrapping. It applies only to models in `lmfit.minimizer.PDB_FUNCNAMES`. A
  non-protein model never gets any of it, whatever its parameters are called. Today the
  joint engine breaks this (§2, fix list A1.20), and WS6 fixes it (§5.6).
- A model that cannot be pickled into a spawn worker runs serial, with the §6 warning.
  This is the same fallback as any other parallel-setup failure.

## 2. Where things stand

- **Building C.** `_build_chol` assembles C from masked `cc.Block`s (`_last_blocks`) and
  caches its Cholesky factor `_L` (`_factor_blocks`). `_assemble_residual` whitens
  `cc.whiten(self._L, r)` over the rows kept by the frozen `_cov_mask`, then appends the
  prior rows.
- **What MCMC uses.** emcee freezes C before sampling (`perform_fit` ~1571-1590): at
  `self.result.params` in `model` mode, otherwise from the data. Error rescaling is
  refused for MCMC, and the `w/o error` scales take the no-covariance path. So a
  covariance MCMC never has `__lnsigma` and never has row rescaling.
- **The parallel no-covariance path.** `pdb_joint_logprob.JointLogProb` plus
  `init_worker(models, datas)` reproduce the no-covariance residual. Models travel once,
  in the pool initializer; the objective object itself pickles small. `Minimizer.emcee`
  builds a spawn pool from `fitter._ext_obj_init` and uses `fitter._ext_objective`.
  Orientation-seeded runs go through `CustomSampler.custom_run_mcmc`, which wraps the
  angles in the main process.
- **Seeding.**
  - The both-shared `joint` landscape scan profiles every other parameter per cell over
    the joint residual: `pdb_joint_seed_worker`, parallel without the covariance.
  - The per-dataset and mixed layouts scan each dataset's own model with diagonal
    errors (`_build_orientation_seed` → `pdb_seed_worker.map_cell_costs`). That spawns
    one pool per dataset.
- **Which joint fits get orientation handling** (found 2026-12-08, fix list A1.20).
  - `orientation_layout` decides from parameter names alone: a varying `theta` or `phi`
    on any dataset turns it on.
  - The single-model path gates on `funcname in PDB_FUNCNAMES`, and so does the GUI
    (`_mcmc_is_pdb`). The joint engine does not.
  - Sixteen `Functions/ASAXS` models have a fittable `phi` that is a volume fraction.
  - Probe: a two-dataset joint fit of a non-protein model with `phi` free gets
    `_orient_seed = True` and `_angleindex = [2, 0, 2, 0]`. It runs a full orientation
    scan in which every cell fails, then wraps the volume fraction modulo 360.
  - That wrap is harmless for a value in [0, 0.6], but the run is misrouted.
- **Leave-one-out.** `joint_fit_stats.leave_one_out(jf)` returns an `LOOResult`, where
  `spread[m]` is the sd (ddof 1) of shared master m over the N refits. Nothing keeps it
  on `jf`, and only validators call it.

## 3. Scale choice and the exact likelihood (measured 2026-12-07)

**Question.** Should covariance joint fits run in Linear or Log? And does the
model-dependence of C(θ) in Linear make the exact likelihood
−2 ln L = rᵀC(θ)⁻¹r + ln det C(θ) worth building (roadmap §WS6, spec 20 §3.5)?

**Method.** `handoff/34-measure-scale-choice.py`, on El_Cat_Si_2_DOPC.
- **Truth:** the converged 13-set corrected-footprint fit of 2026-11-19, with `d_HGo` set
  to 6 Å (the fit rails at 5).
- **Window:** q 0.04-0.55, 97 points.
- **Simulated data:** y = f(θ*)·exp(W_sf a + w_fp b) + ε, with a ~ N(0, Σ_logc) for the 6
  attenuator configurations, b ~ N(0, var_fwhm) for the shared beam width, and
  ε ~ N(0, σ_meas²).
- **Five estimators**, each started at the truth:

  | estimator | what it fits |
  |---|---|
  | `lin_nocov` | Linear, σ_meas only |
  | `lin_data` | Linear, covariance, `data` mode |
  | `lin_model` | Linear, covariance, `model` mode (today's `outer_iterate`) |
  | `lin_exact` | Linear, exact likelihood (dense, scipy L-BFGS-B, stderr from 2H⁻¹) |
  | `log` | Log, covariance |

- **Three configurations**, 300 replicates each: `fixed` (densities fixed, 7 free),
  `free` (densities free, 9 free), and `free_x5` (as `free`, with the scale-factor and
  footprint sd ×5).

Inside the window the scale-factor sd is 0.15-0.43% and the footprint sd ≤ 0.45%. The
11% and 7% configurations lie below q = 0.04.

Replicate i uses seed 1000 + i, so `run CONFIG 300 OUT` followed by `summary OUT`
reproduces the tables below (about 12 min per configuration on 30 processes). The raw
result files are not kept.

**Results** (ranges over parameters; coverage is the share of ±1 stderr intervals that
contain the truth, nominal 0.68):

| estimator | bias / sd | stderr / sd | coverage | mean \|est − lin_exact\| / sd |
|---|---|---|---|---|
| `lin_nocov` | ≤ 0.11 (0.34 at ×5) | 0.35-0.81 (0.10-0.73 at ×5) | 0.22-0.60 (0.05-0.47 at ×5) | 0.2-1.1 (up to 3.4 at ×5) |
| `lin_data` | ≤ 0.10 | 0.86-1.02 | 0.64-0.76 | ≤ 0.024 |
| `lin_model` | ≤ 0.10 | 0.85-1.02 | 0.64-0.78 | ≤ 0.013 |
| `lin_exact` | ≤ 0.11 | 0.96-1.07 | 0.64-0.78 | — |
| `log` | ≤ 0.11, except bkg +0.35-0.40 | 0.87-1.02 | 0.64-0.78 | 0.04-0.09, bkg 0.26-0.32 |

- `rho_HG` has a +0.22 sd bias in every estimator, which is the ρ-d degeneracy's
  nonlinearity, not the estimator.
- `model` mode needed one round in 298-300 of 300 replicates.
- Ignoring the covariance also widens the scatter of the estimates: sd / sd(`lin_exact`)
  is 1.03-1.7, and 1.35-4.2 at ×5.

**Real data.** The four Si DOPC sets were refitted individually. Shifts are in units of
the `lin_model` stderr.
- `lin_exact` is within 0.32 of `lin_model`.
- `lin_data` agrees with `lin_model`, except on El_Cat_Si_1_DOPC (`yscale` −2.8,
  `rho_tail` −2.4).
- `log` moves `bkg` by +1.7 to +29, `sig_b` by ±0.6-1.9 and `yscale` by up to −1.4. That
  is far beyond the simulation, so on real data Linear and Log differ through how they
  weight model misfit, not through the error model.
- `lin_nocov` is 5-6.6 stderr off on `rho_tail`, `sig_b` and `yscale`.

**Decision (user, 2026-12-07).**
- Linear stays the default.
- The exact likelihood is dropped from WS6, because `model` mode and the frozen C are
  within 0.013 sd of it, even with the errors ×5.
- The code keeps a seam so the exact likelihood can be added later (§5.11), and a cheap
  check (§5.9) reports when the frozen C stops being close enough.

**When to revisit.**
- XMIN drops below 0.04 (into the 11% and 7% configurations).
- New data (LSS_Reader re-reduction, protein sets) carry scale-factor or footprint
  errors several times larger.
- The §5.9 check warns.

**Caveats.** One dataset type and an individual-fit simulation, not a joint one; protein
data not yet tested.

## 4. Approaches

- **(A) Ship the covariance to the workers.** Chosen by the user, 2026-12-07. Each
  worker receives the masked blocks and the fit scale once, in the pool initializer, and
  builds its own factor with the same `covariance_core` calls. One likelihood object
  serves both the serial residual and the workers, so the two paths agree by
  construction, and the exact likelihood later is a second implementation of that
  object.
- **(B) Sample the scale factors and beam width as explicit parameters** with Gaussian
  priors, keeping the likelihood diagonal. Rejected:
  - it adds about 6 dimensions per attenuator group, plus the beam width, to a sampler
    whose mixing is already the problem;
  - the MCMC would sample a different parameterisation from least squares.
- **Pickling the dense factor L itself** was considered inside (A) and rejected. It
  costs transfer, not residency: each worker holds L either way (N² × 8 bytes: 15 MB at
  N = 1,350, 128 MB at N = 4,000), plus a transient C of the same size while it
  factorises. Pickling L would push that through the pipe once per worker. Pickling the
  blocks is O(N K) without a dense term (a `'dense'` term is itself N × N) and gives the
  same factor.
- **Memory** (my call: dense in the workers). At 30 workers it is about 1 GB at
  N = 1,350, 2 GB at N = 2,000 and 8 GB at N = 4,000, against 62 GB on this machine.
  The likely sizes are 13 bilayer sets (N ≈ 1,350) and protein sets of a few datasets.
  A low-rank (Woodbury) whitening in the workers would avoid it, but the scan's
  least-squares needs a residual vector, which Woodbury doesn't give. If N grows past
  ~5,000, revisit.

## 5. Design

### 5.1 The likelihood seam (`covariance_core.py`)

Add one class:

```python
class FrozenGaussian:
    """Gaussian likelihood with C assembled once from masked blocks."""
    kind = 'frozen'
    def __init__(self, blocks, scale): ...   # assemble + factorize; keeps L, warnings, jitter
    def whitened(self, r, f=None): ...       # L^-1 r  (the least-squares residual)
    def neg2loglike(self, r, f=None): ...    # ||L^-1 r||^2  (ln det C is constant: dropped)
```

- `blocks` are the masked `Block`s `_factor_blocks` receives. `r` is the masked raw
  residual (d − f, or ln d − ln f).
- `f` is the masked model on the same rows. Every caller passes it, even though
  `FrozenGaussian` ignores it. That argument is the seam: an exact implementation needs
  f to rebuild C.
- **Pickling** keeps `blocks` and `scale` and drops `L`. Unpickling refactorises with
  the same `assemble` + `factorize` calls. Factorize warnings (jitter) come out the
  same; the worker keeps them and does not print them.
- Assembly and factorisation move here from `_factor_blocks`. `_factor_blocks` builds a
  `FrozenGaussian`, stores it as `self._lik`, and keeps `self._L = self._lik.L`. `_L` is
  read by `joint_fit_stats`, library restore and the validators, so it must stay.

### 5.2 The serial residual uses it

`_assemble_residual`'s covariance branch calls `self._lik.whitened(r, f)` in place of
`cc.whiten(self._L, r)`. Row rescaling stays where it is, before the call. Least squares
and serial MCMC then give results identical to today's.

### 5.3 A covariance `JointLogProb` (`pdb_joint_logprob.py`)

- `init_worker(models, datas, lik=None, cov_mask=None)`. With `lik`, the worker keeps
  the unpickled likelihood and the frozen `_cov_mask` (a bool array over the
  concatenated active rows, in residual order).
- `JointLogProb` gains `cov=False` in `__init__`. When `cov` is set:
  1. evaluate each model on its window and apply its `imask`, as `prepare_datas` already
     does;
  2. concatenate data and model;
  3. apply `cov_mask`;
  4. form r (Linear d − f, Log ln d − ln f);
  5. compute `val = -0.5 * (lik.neg2loglike(r, f) + sum(prior_rows**2))`.

  There is no max-normalisation and no `__lnsigma`. Non-finite values give `-1e100`, as
  today.
- The no-covariance code path is untouched.
- `_attach_joint_parallel` loses its `not self._use_cov` gate. Under the covariance it
  passes `lik=self._lik, cov_mask=self._cov_mask` to `init_worker` and `cov=True` to
  `JointLogProb`. It does this after `perform_fit` has frozen C: the data-based or
  model-based `_lik` built at ~1572-1590.
- **Resume keeps the target** (my call). Today a resumed `model`-mode run refreezes C at
  `self.result.params`, which after an emcee run are the posterior medians
  (`perform_fit` ~1581-1590, `minimizer.py` ~2292). Each segment then samples a slightly
  different target, and the backend joins them into one chain.
  - From WS6 on, `perform_fit` keeps the frozen likelihood of an emcee run as
    `self._mcmc_lik`, with the data stamp it was frozen under.
  - A resumed run (`reuse_sampler=True`, or a backend that already holds steps) reuses
    it when the stamp matches. Otherwise it refreezes and adds a `_RunWarning`: "the
    covariance was refrozen for this segment; the chain mixes two targets".
  - This applies serially too, so serial and parallel resume agree.
- `perform_fit`'s `_workers` gate and its "sampling runs serial" downgrade go.
  `xmodfit.run_joint_emcee`'s "runs serially, ignoring cores" print goes too (one
  upstream line).

### 5.4 Seeding under the covariance

- **The both-shared `joint` landscape scan runs in parallel under the covariance.**
  - `JointSeedScan` takes the same optional `cov`; its `residual` returns
    `lik.whitened(r, f)` followed by the prior rows.
  - `set_emcee_minimizer` sets `_seed_workers` under the covariance too.
  - `Minimizer.emcee`'s joint branch drops its `not _use_cov` condition.
  - The serial in-emcee scan already used the whitened residual, so the cost map is
    unchanged.
- **The per-walker profile refits use the pool too** (my call).
  - After the joint scan, `Minimizer.emcee` runs one `least_squares` per walker over the
    joint residual, serially in the main process (~2020-2077). That is about a quarter
    of the scan's evaluations, so at 16 or more cores it, not the scan, sets the seeding
    wall time.
  - They become one `pool.map` of the same profile function the scan cells use
    (`pdb_joint_seed_worker`), started at each walker's position.
  - This is a further `lmfit/minimizer.py` edit, local to that loop.
- **Per-dataset and mixed scans keep diagonal errors** (my call). They only place
  walkers, and the sampler runs on the full covariance. A note in the run output says
  so when a covariance is on: "orientation seed maps use per-dataset errors; sampling
  uses the covariance".

### 5.5 One pool per MCMC run (B7)

`perform_fit` (emcee, `emcee_cores > 1`) creates one spawn pool. Its initializer ships
every model and dataset, plus `lik` and `cov_mask` when a covariance is on. That one
pool serves:

- the per-dataset scans: `pdb_seed_worker.map_cell_costs` gains `pool=None` and a
  dataset index, and with a pool it evaluates the shipped model of that index in place
  of spawning;
- the joint landscape scan: `pdb_joint_seed_worker.map_cell_costs(..., pool=None)`
  passes the scan object with each chunk, since it pickles small;
- sampling: `Minimizer.emcee` uses `fitter._ext_pool` when it is set and does not
  terminate it.

`perform_fit` closes the pool in a `finally`, including on abort or an exception. The
`Minimizer.emcee` change is the smallest that works: if `_ext_pool` is set, use it in
place of creating one, in the `_ext_objective` block and in the joint seed-scan branch.

The single-model `Fit` path keeps its own pools.

### 5.6 B7 basin detection and seeding knobs

- **Orientation handling is gated on the model (A1.20, §1 Scope).**
  - `orientation_layout` counts a dataset's `theta`/`phi` only when
    `type(func).__name__` is in `lmfit.minimizer.PDB_FUNCNAMES`. With no such dataset it
    returns None.
  - Every orientation path goes through it: `set_emcee_minimizer`,
    `_build_orientation_seed`, the GUI's both-shared check and the in-emcee scan via
    `_orient_seed`. So this one gate covers them all.
  - A joint fit that mixes protein and non-protein datasets gets orientation handling on
    the protein datasets only.
  - `set_emcee_minimizer`'s `_pdb` flag uses the same test, so the two can't disagree.
  - The change is in `Joint_Fit_Routines.py`, which is fork-only, so no upstream edit.

- **Basin detection in `_seed_shared_axis`.** It calls `_detect_orientation_basins` on
  the summed shared-axis cost and guarantees `walkers_per_basin` walkers per detected
  basin, the way `seed_thetaphi_from_costmap` does for a pair. The detector works on
  (θ, φ) cells, so on a shared θ it runs over the regular map's θ rows (marginal cost),
  and on a shared φ over the φ columns. How to adapt it, a 1-D detector or rings, is
  the builder's.
- **Seeding knobs.** `seed_uniform_frac` and `walkers_per_basin` become keywords of
  `JointFit.perform_fit`, defaulting to `lmfit.minimizer.SEED_UNIFORM_FRAC` and
  `WALKERS_PER_BASIN`. They reach `Minimizer.emcee` for the in-emcee joint scan, and
  `seed_thetaphi_from_costmap` / `_seed_shared_axis` for the precomputed seeds. No GUI
  control.

### 5.7 MCMC convergence summary

**Which chain it describes** (my call). The whole stored chain, including earlier
segments of a resumed run, after discarding the first `emcee_burn` steps.
- `perform_fit` today passes `burn=0` to `minimize` (~1607), so `result.params[..].stderr`
  covers the whole chain, burn included, and the GUI applies burn on its own. That
  stays: the emcee result is not changed.
- The summary's τ, N/τ and posterior sd are computed from the post-burn chain
  (`sampler.get_chain(discard=emcee_burn)`), and its `steps` is that chain's length.
- `burn` records `emcee_burn`.
- The §5.9 draws and the §5.8 posterior sd come from the same post-burn chain.

After every joint emcee run, `jf.mcmc_summary` is a JSON-able dict:

| key | content |
|---|---|
| `nwalkers`, `steps`, `burn`, `thin` | as run |
| `workers` | processes that evaluated the log-probability (1 = serial) |
| `frozen_c` | `'model'`, `'data'` or `None` (no covariance) |
| `seeding` | `'joint'`, `'individual'`, `'per-dataset'`, `'mixed'` or `None` |
| `acceptance` | mean, min, max over walkers |
| `tau` | per varying parameter, `sampler.get_autocorr_time(tol=0)` (always returns) |
| `n_over_tau_min` | post-burn chain length ÷ max τ |
| `converged` | `n_over_tau_min >= 50` |
| `aborted` | bool |

- **Warnings.**
  - `converged` false: "chain is N/τ = x long; emcee advises ≥ 50: the posterior widths
    are not reliable yet".
  - Mean acceptance below 0.1 (my call): "low acceptance (x): walkers in separate basins
    or a poorly scaled start".
  - Both are `_RunWarning`, not downgrades.
- **The report text** (`_report`) prints a short MCMC block: the table of τ and
  posterior sd per shared master, N/τ, acceptance and the warnings.
- **Multimodality.** The seeding deliberately puts walkers in several orientation
  basins, and stretch-move τ is then large. The warning is correct in that case: the
  ensemble has not mixed between basins. The text should say so when the seeding
  detected more than one basin.
  - `mcmc_summary['basins']` is the count.
  - For the in-emcee joint scan, `Minimizer.emcee` stores it as `self._seed_basins` (one
    line in an upstream file).
  - `seed_thetaphi_from_costmap` and `_seed_shared_axis` return it alongside the seeds.

### 5.8 Leave-one-out next to the posterior width

- `leave_one_out(jf)` also stores its result on `jf` as `jf.last_loo = (stamp, LOOResult)`.
  The stamp is `_cov_data_stamp()` plus the windows and the set of shared masters.
- After an MCMC run, for each shared varying master, the report shows:
  - the posterior sd;
  - the LOO spread;
  - the jackknife sd, (N−1)/√N × spread.

  A note adds that with few datasets the jackknife is crude. The jackknife sd is the
  one comparable to a posterior sd.
- When the stamps don't match or there is no LOO: one `_RunWarning`, "no leave-one-out
  result for these data and ranges; a narrow posterior can be narrow and wrong. Run
  `joint_fit_stats.leave_one_out` to compare".
- Leave-one-out is never run automatically: it costs N refits.

### 5.9 The frozen-C check (the guard for §3)

- **When it runs:** when the requested `covariance_mode` is `'model'` and
  `cc.needs_intensity` is true (otherwise C doesn't depend on θ and the check is moot).
  That includes the downgraded case where C was frozen from the data because no
  matching prior fit existed, which is where the frozen C is furthest from C(θ). In
  `'data'` mode the data-based C is the chosen target, so the check doesn't run (my
  call). After the run, on `n_check` posterior
  draws (keyword, default 50; 0 turns it off).
- **What it computes:** in the main process, inside `quiet()`:

  Δ_s = [r_sᵀ C(f_s)⁻¹ r_s + ln det C(f_s)] − [r_sᵀ C_frozen⁻¹ r_s + ln det C_frozen],

  with C(f_s) assembled densely through `model_blocks` + `cc.assemble` +
  `cc.factorize`.
- **What it reports:** `sd(Δ)` over the draws in `mcmc_summary['frozen_c_check']`.
  Above 1 it warns: "the covariance changes across the posterior (sd of −2 ln L
  difference x); the frozen C may misstate the widths: see spec 34 §3".
- **Why sd(Δ):** a constant offset is irrelevant, and the spread of Δ is what would
  reshape the posterior. A threshold of 1 in −2 ln L units is my call.
- Cost: 50 dense factorisations, about 5 s at N = 1,350. Its code is also the test
  oracle for a future exact likelihood (§5.11).

### 5.10 Library records

When the method is emcee, the record's `result` dict gains `'mcmc'`: the `mcmc_summary`
dict, including `frozen_c_check`, plus the LOO comparison rows when they were shown.

- Older records read without it.
- `FORMAT` stays 1 if `FitRecord.from_json` passes `result` through unchanged. The
  builder confirms; otherwise bump `FORMAT` and keep reading 1.
- `_library_result` restores `mcmc_summary` from the record onto a reopened fit's
  `jf.mcmc_summary`.

### 5.11 Adding the exact likelihood later (not in WS6)

What a later change needs. WS6 must not make any of these harder:

1. A class `ExactGaussian(blocks, scale)` with the same interface. `neg2loglike(r, f)`
   rebuilds C at intensity f (Woodbury and the determinant lemma, O(N K²), when there is
   no dense term; dense otherwise) and adds ln det C.
2. `covariance_mode='exact'`, accepted by `perform_fit`, builds it in place of
   `FrozenGaussian` for MCMC. Workers, pools and seeding receive it unchanged, because
   they already get the blocks.
3. For least squares: the profile form (explicit scale-factor rows with prior rows), or a
   scalar optimiser on −2 ln L. That is spec 20 §3.5's open choice, decided then.
4. Test oracle: §5.9's dense Δ computation and `joint_fit_stats.exact_objective`.

WS6 does not add `'exact'` to `covariance_mode`: no dead switch.

## 6. Constraints

- CLAUDE.md rules 1-5 hold. In particular rule 4: `_cov_mask` is frozen once per
  `perform_fit`, and the workers receive that frozen mask; they never recompute it.
- **Error policy:** degrade and report. If the parallel setup fails, the run falls back
  to serial with a printed traceback and a `_RunWarning`.
  - This is new work at both fallback sites. Today `_attach_joint_parallel` prints a
    traceback but adds no warning (~1356-1358), and `Minimizer.emcee`'s external-pool
    fallback is silent (~2202-2205).
  - The minimizer side prints the traceback and sets a flag that `perform_fit` turns
    into the `_RunWarning`.
  - Tests stay strict.
- Headless scripts that reach a spawn pool need `if __name__ == '__main__':`.
- Upstream files touched: `lmfit/minimizer.py` and `xmodfit.py`. Record both in the
  handoff merge-risk section.
  - In `lmfit/minimizer.py`:
    - the §5.4 covariance gate;
    - the per-walker refits through the pool;
    - §5.5 pool reuse;
    - §5.6 knob plumbing;
    - §5.7 the basin count;
    - the §6 fallback flag.
  - In `xmodfit.py`: the one §5.3 print.
- The study script `handoff/34-measure-scale-choice.py` is committed with this spec. It
  reads data outside the repo (the bilayer `Extracted Data` folder) and is a record, not
  a test.

## 7. Acceptance tests

1. **Same log-probability.** On a 2-3 dataset covariance joint fixture (`scale_factor` +
   `footprint` terms, an `imask` on one dataset, a prior), `JointLogProb(cov=True)` in a
   spawn worker equals `-0.5 * sum(jf.residual(params, scale)**2)` to relative 1e-12, at
   20 random θ. Run it in both `model` and `data` frozen modes, and in Linear and Log.
   Run it on a non-XLayers model as well as an XLayers one (§1 Scope: every model).
2. **No-covariance unchanged.** The existing bit-identity check (0.0 difference) still
   passes, and the recovered `verify_joint_*parallel*` scripts pass.
3. **Parallel covariance MCMC end to end.**
   - Both-shared orientation fixture under the covariance, `emcee_cores = 4`: one pool is
     created (count pool constructions) and used by the scan and the sampler.
   - θ stays in [0, 180] and φ in [0, 360).
   - Progress and abort work; resume (`reuse_sampler`) works.
   - `mcmc_summary` is filled.
   - The same with per-dataset and mixed layouts.
3a. **Resume keeps C.**
    - A `model`-mode covariance run, resumed once: the second segment's log-probability
      at a fixed θ equals the first segment's.
    - Changing a window between segments refreezes C and gives the "mixes two targets"
      warning.
3b. **Parallel seeding equals serial.** The joint-scan cost map and the per-walker
    profile refits from the pool equal the serial ones (relative 1e-10; the cell costs
    come from least-squares, so not bit-exact), with and without the covariance.
4. **Serial equals parallel in distribution.** Same seed positions, 200 steps serial and
   parallel: posterior means within 3 Monte-Carlo errors on every varying parameter.
5. **Mixed-layout basin guarantee.** A synthetic two-basin shared-θ map: every detected
   basin gets at least `walkers_per_basin` walkers.
6. **Knobs reach the seeder.** `perform_fit(..., walkers_per_basin=k)` and
   `seed_uniform_frac` change the seed positions as the in-emcee path already does.
7. **Convergence warning.**
   - A 20-step run warns about N/τ; a long run on a Gaussian toy does not.
   - With `emcee_burn = b`, the summary's `steps` is the chain length minus b, and
     `result.params` equals what it is without the summary.
8. **LOO pairing.**
   - With `leave_one_out` run first, the report shows the jackknife sd beside the
     posterior sd.
   - After changing a window, it warns that there is no LOO.
9. **Frozen-C check.**
   - On a fixture whose terms depend on intensity, `frozen_c_check` is finite.
   - With a covariance whose terms don't depend on intensity, it is absent.
   - With a term inflated until Δ varies, it warns.
10. **Library round trip.** An emcee record stores `result['mcmc']` and reopens with
    `mcmc_summary`. An old record without it still loads.
11. `tests/run_all.py --quick` passes.
12. **Non-protein models get no orientation handling (A1.20).**
    - Fixture: a two-dataset joint fit of a non-protein model with a free `phi` that is a
      volume fraction (as in `Functions/ASAXS`), with and without the covariance, at
      `emcee_cores = 4`.
    - Checks: `orientation_layout` is None; there is no `_orient_seed`, no `_angleindex`
      and no orientation scan.
    - Sampling runs in parallel through the generic path, and every sampled `phi` equals
      what the serial generic path gives.
    - A mixed fixture (one XLayersPDB dataset, one non-protein dataset with a `phi`)
      marks angles on the protein dataset only.

## 8. Left to the builder

- Fixture sizes and the synthetic models used in the tests.
- How `_detect_orientation_basins` is adapted to one shared axis (§5.6).
- Exact wording of report lines, apart from the warnings quoted above.
- Whether the pool's initializer lives in `pdb_joint_logprob` or a small new root module.
  Not in `Functions/<category>/` (rule 1).

## 9. Unverified → measured (2026-12-08)

- **Speed-up, measured** with `handoff/34-measure-ws6-speedup.py` (a record, not a test):
  32 walkers, 50 steps, `covariance_mode='model'`, `emcee_cores` 1 vs 16, this machine.

  | benchmark | cores | wall | setup + seeding | sampling | per-worker peak RSS |
  |---|---|---|---|---|---|
  | bilayer: 12 sets, N = 1,239, 6 free, attenuator + footprint C | 1 | 530.4 s | 0.6 s | 529.8 s | (main 272 MB) |
  |  | 16 | 84.9 s | 21.6 s (pool spawn) | 63.2 s | ≤ 203 MB (main 284 MB) |
  | XLayersPDB pair under C, both-shared joint seeding | 1 | 93.4 s | 82.9 s | 10.5 s | (main 231 MB) |
  |  | 16 | 15.9 s | 11.8 s | 4.1 s | ≤ 195 MB (main 221 MB) |

  - Bilayer: ×6.25 wall, ×8.4 sampling. The 13th set, El_Cat_Si_1_Air, has no
    footprint covariance file, so 12 sets; every model is DOPC-shaped at
    El_Cat_Si_2_DOPC's values (a timing fixture, not the bilayer fit).
  - XLayersPDB: ×5.9 wall, ×7.0 setup + seeding (the full joint scan and the refits),
    ×2.6 sampling (a cheap model: 50 steps at 1 core take 10.5 s, so IPC shows).
  - Per-worker memory is far below §4's dense estimate (~33 MB per worker for L at
    N = 1,239 is inside the 203 MB, most of which is the imported stack).
  - The frozen-C check fired on both benchmarks (sd Δ 107-118 bilayer, 16-63 XLayersPDB).
    Not a defect: Δ is exactly 0 at the freeze point, and it grows with misfit, because
    r'C(f)⁻¹r scales with r. Both fixtures misfit badly (the XLayersPDB pair has
    −2 ln L ≈ 6,500 on N = 152), so a ~0.5% change of C(f) across the posterior moves the
    quadratic form by tens. §3's simulation was of well-fitting models. So on real data
    the check also reports misfit: a large value on a poor fit says the frozen C is not
    to be trusted *there*, which is the point of the guard.
- **`Block` / `DatasetCovariance` pickle as they are, measured:** the refactorised `L` of
  an unpickled `FrozenGaussian` is bit-identical (`validate_ws6_sampling.py` L3b).
