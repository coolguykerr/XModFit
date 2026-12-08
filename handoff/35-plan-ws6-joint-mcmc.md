# Spec 34 Implementation Plan: parallel covariance joint MCMC, seeding completeness, MCMC reporting

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Covariance joint MCMC samples in parallel. Every joint MCMC run reports
whether it converged, beside the leave-one-out spread, and the report reaches the
library. Orientation seeding is complete and reaches only the protein models.

**Architecture:**
- One likelihood object, `covariance_core.FrozenGaussian`, whitens the residual. It is
  used by the serial residual, the pool workers and the seed scans, so the serial and
  parallel paths agree by construction. It is also the seam for a later exact
  likelihood.
- One spawn pool per MCMC run, opened by the joint fit and closed in a `finally`, runs:
  - the per-dataset seed scans;
  - the joint seed scan;
  - the per-walker refits;
  - the sampling.
- Reporting is computed beside the emcee result, never in place of it.

**Tech Stack:** Python 3.9, numpy, scipy, emcee (vendored `lmfit/`), multiprocessing
(spawn).

**Spec:** `handoff/34-spec-ws6-joint-mcmc.md`, approved 2026-12-08 with the §1 "Scope"
conditions. Read the spec first; where this plan and the spec differ, the spec wins.

## Global Constraints

- **Interpreter:** `C:/Users/kerr/.conda/envs/cmc-py39/python.exe`.
- **Headless runs:**
  - set `QT_QPA_PLATFORM=offscreen`;
  - stub `sys.modules['xraydb']` before importing `xmodfit`;
  - guard everything that reaches a spawn pool with `if __name__ == '__main__':`.
- **Harnesses:**
  - import `from tests.harness import check, check_close, skip, finish`;
  - exit codes are 0 pass, 1 fail, 77 skip;
  - root `validate_*.py` files are picked up by `tests/run_all.py` automatically;
  - a harness that takes over 120 s gets a `REGISTRY` entry `{'slow': True, 'timeout': 1500}`.
- **Scope (spec §1):**
  - nothing in the sampling, covariance, summary, LOO, frozen-C or library code may
    branch on a model's class or on parameter names;
  - orientation handling only for `lmfit.minimizer.PDB_FUNCNAMES`.
- **Model namespace (CLAUDE.md rule 1):** no helper module goes in `Functions/<category>/`.
- **Fit mask (rule 4):** `_cov_mask` is frozen once per `perform_fit`, and the workers
  receive it; they never recompute it.
- **Exclusions (rule 3):** `nan_policy='raise'` stays on every least-squares path.
  Exclude points by dropping rows, never with NaN.
- **Unchanged results:**
  - the no-covariance `JointLogProb` and every least-squares result stay bit-identical;
  - `result.params`, the stderr and the chain of an emcee run are unchanged.
- **Upstream edits:**
  - `lmfit/minimizer.py`, only these:
    - the covariance gate (§5.4);
    - the per-walker refits through the pool;
    - pool reuse (§5.5);
    - knob plumbing (§5.6);
    - the basin count (§5.7);
    - the fallback flag (§6).
  - `xmodfit.py`: only the removal of the "Covariance joint MCMC runs serially" block in
    `run_joint_emcee` (~7658-7661).
- **Warning texts are fixed:** use the spec's quoted warnings verbatim, plus these two:
  - the fallback warning, "parallel MCMC setup failed (traceback above); sampling ran
    serial on one core";
  - the per-dataset-seeding note, "orientation seed maps use per-dataset errors;
    sampling uses the covariance".
- **Git:**
  - commit on the worktree's branch, never on `develop` directly;
  - never push, and never to `upstream`;
  - commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`;
  - never commit seeding-study or `julia/bakeoff/` material.

## Review Focus

1. **Log scale with a y ≤ 0 point inside the window.** `_cov_mask` drops that row. The
   worker must drop the same row before the log, or the rows misalign silently.
   Tested in Task 3 (`P1`, Log variant).
2. **A `__masked_x__` model under the covariance in the pool.** Its output is already
   active-only, so it must not be selected again before the `cov_mask`. Tested in Task 3
   (`P1m`).
3. **MCMC after an error-rescaled least-squares fit.** `perform_fit` sets
   `rescale_s = None` for emcee, so the worker never rescales, and the parallel
   log-probability equals the unrescaled serial one. Tested in Task 3 (`P8`).
4. **Resume in `data` mode, or from an `.h5` backend in a fresh session.**
   - A data-based C refreezes to the identical C, so it must not raise the
     "mixes two targets" warning.
   - A model-mode backend resume with no stored target must raise it.
   - Tested in Task 4 (`R4`, `R5`).
5. **A prior on a master together with the covariance in the seed scan.** The prior rows
   are appended after the whitening, as in the serial residual. Tested in Task 6 (`C1`
   fixture carries a prior).

---

### Task 1: Orientation handling only for protein models (A1.20)

**Files:**
- Modify: `Joint_Fit_Routines.py`:
  - `orientation_layout` (~1079-1121);
  - the `_pdb` flag in `set_emcee_minimizer` (~1385).
- Test: `validate_ws6_scope.py` (new)

**Interfaces:**
- Produces: `JointFit._is_protein(i: int) -> bool`, which is
  `type(self.objectives[i]["func"]).__name__ in lmfit.minimizer.PDB_FUNCNAMES`.
  `orientation_layout` skips the `theta`/`phi` of every dataset where it is False.
  `_pdb` becomes `any(self._is_protein(i) for i in range(len(self.objectives)))`.

- [ ] **Step 1: Write the failing tests** in `validate_ws6_scope.py`.

  The fixture is a module-level class `HardSphereLike`. It has `phi` as a volume fraction
  (value 0.0, bounds (-1, 1), varying) and `norm` (1.0, bounds (0.1, 10)), and
  `y = norm*(1 - 2*phi*exp(-x**2))`. There are two datasets on `x = linspace(0.1, 3, 60)`,
  `yerr = 0.01`, with no sharing. (This is the probe of 2026-12-08, made strict.)

  ```python
  check('S1 layout is None for a non-protein phi', jf.orientation_layout(jf.master_params) is None)
  fitter = jf.set_emcee_minimizer(fit_scale='Linear', emcee_walkers=8, emcee_steps=1, emcee_cores=1)
  check('S2 no orientation seeding', not getattr(fitter, '_orient_seed', False)
        and getattr(fitter, '_angleindex', None) is None and getattr(fitter, '_seed_pos', None) is None)
  # S3: monkeypatch pdb_seed_worker.map_cell_costs to raise a _Stop(BaseException); S2's call must not hit it
  check('S3 no orientation scan', not stop_hit)
  # S4: dataset 0 an XLayersPDB built as validate_seed_mask.build_model does, dataset 1 HardSphereLike
  check('S4 mixed: angles on the protein dataset only',
        lay['datasets'][1] == {'theta': None, 'phi': None}
        and lay['datasets'][0]['theta'] is not None and lay['datasets'][0]['phi'] is not None)
  # S5: perform_fit emcee, 32 walkers, 300 steps, emcee_cores=4, no covariance, truth phi = 0
  check('S5 phi not wrapped: >=5% of post-burn phi samples negative', frac_neg >= 0.05)
  check('S5b sampled in parallel', getattr(jf.fitter, '_ext_workers', 1) == 4)
  ```

- [ ] **Step 2: Run it to verify it fails**

  Run: `"C:/Users/kerr/.conda/envs/cmc-py39/python.exe" validate_ws6_scope.py`
  Expected: FAIL on S1, S2, S3 and S5. S4 fails or passes. S5b passes already, since
  the no-covariance path is parallel today.

- [ ] **Step 3: Implement `_is_protein`, and use it in `orientation_layout` and `_pdb`.**

- [ ] **Step 4: Run it to verify it passes**, and run
  `"C:/Users/kerr/.conda/envs/cmc-py39/python.exe" validate_seed_mask.py`.
  Expected: all PASS.

- [ ] **Step 5: Commit** with the message `fix(joint-mcmc): orientation handling only for protein models (A1.20)`.

### Task 2: The likelihood seam, `FrozenGaussian`, used by the serial residual

**Files:**
- Modify: `covariance_core.py` (new class after `whiten_jac`, ~601).
- Modify: `Joint_Fit_Routines.py`:
  - `_factor_blocks` (~745-760);
  - `_assemble_residual` (~959-975);
  - every `self._L = None` (195, 349, 361, 1565, 1869) also sets `self._lik = None`.
- Create: `tests/fixtures/make_ws6_serial_ref.py` and `tests/fixtures/ws6_serial_ref.json`.
- Test: `validate_ws6_sampling.py` (new)

**Interfaces:**
- Produces: `cc.FrozenGaussian(blocks: list[cc.Block], scale: 'Linear'|'Log')`.
  - Attributes: `kind = 'frozen'`, `blocks`, `scale`, `L` (ndarray), `warnings`
    (assemble + factorize warnings, in that order), `factor_warnings`, `jitter` (float:
    the value `_factor_blocks` computes today).
  - `whitened(r, f=None) -> ndarray` is `cc.whiten(L, r)`.
  - `neg2loglike(r, f=None) -> float` is `float(np.sum(whitened(r)**2))`.
  - `__getstate__` drops `L`; `__setstate__` reassembles and refactorises.
- Produces: `jf._lik` (a `FrozenGaussian` or None). `jf._L is jf._lik.L` whenever
  `_lik` is set.

- [ ] **Step 1: Record today's serial results first.**
  - Write `tests/fixtures/make_ws6_serial_ref.py`. It builds the two-dataset covariance
    fixture of `validate_joint_stats.make_jf`, using a `private_cov` term and a
    `shared_cov` term.
  - It runs `least_squares` in `model` and `data` modes, at Linear and Log.
  - It writes `chisqr` and every `params[k].value`/`.stderr` to
    `tests/fixtures/ws6_serial_ref.json`.
  - Run it at BASE and commit the JSON before any code change.

- [ ] **Step 2: Write the failing tests** in `validate_ws6_sampling.py`. The fixture blocks
  carry one multiplicative, one additive and one dense term.

  ```python
  C, _ = cc.assemble(blocks, scale); L, _ = cc.factorize(C)
  lik = cc.FrozenGaussian(blocks, scale)
  check('L1 whitened == whiten(L, r) bitwise', np.array_equal(lik.whitened(r, f), cc.whiten(L, r)))
  check('L2 neg2loglike == sum of squares', lik.neg2loglike(r, f) == float(np.sum(lik.whitened(r, f)**2)))
  lik2 = pickle.loads(pickle.dumps(lik))
  check('L3 pickled state has no L', 'L' not in lik.__getstate__())
  check('L3b refactorised L identical', np.array_equal(lik2.L, lik.L))
  check('L4 jitter warnings survive pickling', lik2.warnings == lik.warnings)  # near-singular fixture as validate_covariance.section_c6
  check('L5 jf._L is jf._lik.L', jf._L is jf._lik.L)
  check('L6 least squares unchanged', all four configurations equal ws6_serial_ref.json exactly)
  ```

  - If L3b is not bit-identical on this machine, ledger a ruling and compare at relative
    1e-12 instead.
  - Record which one held. It answers spec §9's second unverified item, whether `Block`
    pickles as it is.

- [ ] **Step 3: Run it to verify it fails**

  Run: `"C:/Users/kerr/.conda/envs/cmc-py39/python.exe" validate_ws6_sampling.py`
  Expected: FAIL with `AttributeError: module 'covariance_core' has no attribute 'FrozenGaussian'`.

- [ ] **Step 4: Implement the seam.**
  - Implement `FrozenGaussian`.
  - `_factor_blocks` builds `self._lik` and sets `self._L = self._lik.L`. Warnings,
    `_jitter` and `_cov_factor_warnings` come from the object.
  - In `_assemble_residual`, rebuild when `self._lik is None or self._cov_scale != fit_scale`,
    then use `y = self._lik.whitened(r, f)`.

- [ ] **Step 5: Run it to verify it passes**, then run `validate_covariance.py`,
  `validate_joint_gls.py` and `validate_joint_stats.py`.
  Expected: all PASS.

- [ ] **Step 6: Commit** with the message `feat(covariance): FrozenGaussian likelihood seam`.

### Task 3: Covariance `JointLogProb` and parallel covariance sampling

**Files:**
- Modify: `pdb_joint_logprob.py`: `init_worker`, `JointLogProb`.
- Modify: `Joint_Fit_Routines.py`:
  - `_attach_joint_parallel`;
  - `perform_fit` ~1591-1593 and ~1601-1605;
  - new `worker_payload`.
- Modify: `lmfit/minimizer.py` ~2202-2205 (the fallback flag).
- Modify: `xmodfit.py` ~7658-7661 (remove the block).
- Test: `validate_ws6_sampling.py`, `validate_ws6_scope.py`

**Interfaces:**
- Consumes: `jf._lik`, `jf._cov_mask` (Task 2).
- Produces:
  - **`init_worker`:** `pdb_joint_logprob.init_worker(models, datas, lik=None, cov_mask=None)`
    stores `_W['lik']` and `_W['cov_mask']`.
  - **`JointLogProb`:** `JointLogProb(..., cov=False, lik=None, cov_mask=None)`. The last
    two are for embedded serial use, like `models`/`datas`; they are dropped on pickle.
    With `cov=True`, `__call__` does this:
    - evaluate each model and select `sel`, as today;
    - concatenate the absolute masked `y` and the fit, with no max-normalisation;
    - apply `cov_mask`;
    - form `r = d - f` (Linear) or `log d - log f` (Log);
    - return `-0.5*(lik.neg2loglike(r, f) + sum(prior_rows**2))`;
    - non-finite values give `-1e100`.
  - **`worker_payload`:** `JointFit.worker_payload() -> (models, datas)`, the lists that
    `_attach_joint_parallel` builds today. Tasks 5 and 6 reuse it.
  - **`_mcmc_cov`:** `jf._mcmc_cov: bool`, the `cov_on` of this run, set in
    `perform_fit`. Every covariance decision in Tasks 3-6 reads it, not `_use_cov`.
  - **Fallback flag:** `Minimizer._ext_fallback = True` when the external-pool setup
    fails. It prints the traceback. `perform_fit` turns the flag, and an
    `_attach_joint_parallel` failure, into the fallback `_RunWarning`.

- [ ] **Step 1: Write the failing tests.**
  - The fixture is two or three datasets: a `scale_factor` multiplicative term shared
    across datasets, a per-dataset `footprint` multiplicative term, an `imask` on one
    dataset and a prior on one master.
  - Run it twice: with the synthetic pointwise model of `validate_seed_mask._Pointwise`,
    and with an XLayersPDB built as in `validate_seed_mask.build_model`.

  ```python
  # P1: for mode in (model, data), scale in (Linear, Log): perform_fit least_squares, then emcee
  #     steps=1 cores=1 to freeze; attach with _attach_joint_parallel(stub, scale, True, 4);
  #     spawn Pool(2, initializer=*stub._ext_obj_init); 20 random theta within +-5% of best fit
  check('P1 worker logprob == -0.5*sum(residual**2)', max_rel <= 1e-12)
  # P1 Log variant: one dataset has a y <= 0 point inside the window (Review Focus 1)
  # P1m: the same with a __masked_x__ model (validate_seed_mask._PointwiseMasked) (Review Focus 2)
  check('P2 no-covariance JointLogProb unchanged', the recovered parallel scripts and validate_seed_mask PASS)
  # P3: covariance, 32 walkers, 200 steps, emcee_cores=1 vs 4, same start positions
  check('P3 serial == parallel in distribution', all |mean_s - mean_p| < 3*sqrt(mcse_s**2 + mcse_p**2))
  check('P4 unpicklable model falls back with the warning',
        run completes and any(w.startswith('parallel MCMC setup failed') for w in jf.warnings))
  check('P5 minimizer pool failure falls back with the warning', same, with
        lmfit.minimizer.multiprocessing.get_context patched to raise)
  check('P6 no serial downgrade under the covariance', not any('sampling runs serial' in w for w in jf.warnings))
  check('P7 xmodfit print removed', 'Covariance joint MCMC runs serially' not in open('xmodfit.py').read())
  check('P8 MCMC after a rescaled LS fit samples unrescaled', jf.rescale_s is None and P1 equality holds)
  ```

  - **P3 notes.**
    - `mcse = sd*sqrt(tau/(steps*nwalkers))` with `get_autocorr_time(tol=0)`.
    - Fix the start with `np.random.seed(1234)` before each run. If the generic path draws
      p0 from a private `RandomState`, pass `pos` instead, and ledger which.
  - **P4 notes.** The model carries a `threading.Lock()`. Never use a raising pool
    initializer: spawn pools respawn workers forever.
  - **Also in `validate_ws6_scope.py`:** add `S6`, which is S5 with a `multiplicative`
    covariance term on `HardSphereLike`, at 4 cores. It checks that negative phi
    samples occur, and that `_ext_workers == 4`.

- [ ] **Step 2: Run it to verify it fails**

  Run: `"C:/Users/kerr/.conda/envs/cmc-py39/python.exe" validate_ws6_sampling.py`
  Expected: FAIL on P1 (`init_worker() got an unexpected keyword argument 'lik'`) and on
  P3-P7.

- [ ] **Step 3: Implement the parallel covariance path.**
  - Extend `init_worker` and `JointLogProb` with the covariance branch.
  - Add `worker_payload`.
  - Remove the `not self._use_cov` gate. Under `_mcmc_cov`, pass
    `lik=self._lik, cov_mask=self._cov_mask` and `cov=True`.
  - Remove the `_Downgrade` at ~1591 and the `not self._use_cov` term of `_workers`.
  - Add the minimizer flag and the two fallback warnings.
  - Delete the `xmodfit.py` block.

- [ ] **Step 4: Run it to verify it passes**, both harnesses.
  Expected: all PASS.

- [ ] **Step 5: Commit** with the message `feat(joint-mcmc): parallel sampling under the covariance`.

### Task 4: A resumed run keeps its target

**Files:**
- Modify: `Joint_Fit_Routines.py`, `perform_fit` ~1576-1590.
- Test: `validate_ws6_sampling.py`

**Interfaces:**
- Produces: `jf._mcmc_lik = (stamp, lik, cov_mask, frozen)`.
  - `stamp` is `(self._cov_data_stamp(), fit_scale, mode)`.
  - `frozen` is `'model'` or `'data'`.
  - It is set after every emcee freeze.
- A run is a resume when `reuse_sampler` is true, or when `backend` holds steps
  (`backend.iteration > 0`).
- On a resume with a matching stamp, `perform_fit` restores `_lik`, `_L`, `_cov_mask` and
  `frozen` from it and skips the freeze.
- On a resume without a match, it refreezes. It adds the spec §5.3 warning only when the
  new `frozen` is `'model'`. A data-based refreeze is identical.

- [ ] **Step 1: Write the failing tests.**

  ```python
  check('R1 resumed segment samples the same target',
        neg2 at fixed theta after segment 1 == after segment 2 (exactly), cores 1 and 4)
  check('R2 changed window refreezes with the warning',
        any('the chain mixes two targets' in w for w in jf.warnings))
  check('R3 a fresh run gives no refreeze warning', ...)
  check('R4 data-mode resume: no warning', ...)                                         # Review Focus 4
  check('R5 model-mode .h5 resume in a fresh JointFit warns', ...)                        # Review Focus 4
  ```

- [ ] **Step 2: Run it to verify it fails.** Expected: FAIL on R1, R2 and R5.
- [ ] **Step 3: Implement `_mcmc_lik` and the resume rule.**
- [ ] **Step 4: Run it to verify it passes.** Expected: all PASS.
- [ ] **Step 5: Commit** with the message `feat(joint-mcmc): a resumed run keeps its frozen covariance`.

### Task 5: One pool per MCMC run, and the per-walker refits in it

**Files:**
- Modify: `Joint_Fit_Routines.py`:
  - new `_open_mcmc_pool` and `_close_mcmc_pool`;
  - `set_emcee_minimizer`;
  - `_build_orientation_seed` (~1186);
  - `perform_fit`'s emcee branch, wrapped in `try`/`finally`.
- Modify: `pdb_seed_worker.py`: `map_cell_costs`.
- Modify: `pdb_joint_seed_worker.py`: `map_cell_costs`, new `walker_refit`.
- Modify: `lmfit/minimizer.py`:
  - the ext block ~2170-2205;
  - the joint seed branch ~1947-1965;
  - the walker loop ~2020-2077.
- Test: `validate_ws6_seeding.py` (new)

**Interfaces:**
- Consumes: `worker_payload` and `init_worker(..., lik, cov_mask)` (Task 3).
- Produces:
  - **`_open_mcmc_pool`:** `JointFit._open_mcmc_pool(fit_scale, emcee_cores) -> Pool | None`.
    - It is called in `set_emcee_minimizer` right after
      `self.push_params(self.emcee_params)`, which is a new line after `emcee_params` is
      set. Models are shipped in the pinned state that the per-dataset scans need.
    - It is a spawn pool with `initializer=pdb_joint_logprob.init_worker` and
      `initargs=(models, datas, lik, cov_mask)`; `lik` and `cov_mask` are None when not
      `_mcmc_cov`.
    - It is stored as `self._mcmc_pool` and `fitter._ext_pool`.
    - It returns None for one core or on failure; a failure gives the fallback warning.
  - **`_close_mcmc_pool`:** `JointFit._close_mcmc_pool(ok: bool)` does `close()` and
    `join()` when ok, `terminate()` otherwise, then sets `_mcmc_pool = None`. It is
    called in `perform_fit`'s `finally`. `ok` is False on an exception or `fit_abort`.
  - **Per-dataset scan:**
    `pdb_seed_worker.map_cell_costs(..., mask=None, yfit_masked=False, pool=None, index=None)`.
    - With a pool, each task carries
      `(index, fit_scale, nuisance_names, start_vals, cell)`.
    - The worker rebinds its `_G` from `pdb_joint_logprob._W['models'][index]`,
      `_W['datas'][index]` and `_W['fitsel'][index]`, whenever the
      `(index, nuisance_names, start_vals, fit_scale)` of a task differs from the last one
      it bound.
  - **Joint scan:** `pdb_joint_seed_worker.map_cell_costs(cells, scan, models, datas, workers, pool=None)`.
    With a pool, it maps chunks of `(scan, cells_chunk)`, about `4 * workers` chunks.
  - **Refits:**
    `pdb_joint_seed_worker.walker_refit(task: (scan, theta, phi, start_vals)) -> dict(x, jac, fun, cost)`.
    It is the same `least_squares(scan.residual, start, args=(theta, phi))` as a scan cell.
  - **`Minimizer.emcee`:**
    - If `getattr(self, '_ext_pool', None)` is set, it is used in place of a new pool in
      the ext block and in the joint seed branch, and never terminated there.
    - On the joint path the walker loop does this:
      1. draw every walker's (θ, φ) first;
      2. run one `pool.map(walker_refit, tasks)`;
      3. per walker, set `result_walker.x/.residual` from `x`/`fun`;
      4. build the covariance from `jac` exactly as today.
    - The single-model path is unchanged.
  - **Joint scan factory:**
    `JointFit.joint_seed_scan(var_names, params, fit_scale) -> JointSeedScan`.
    The minimizer calls it in place of building `JointSeedScan` inline.

- [ ] **Step 1: Write the failing tests.** The fixture is the XLayersPDB pair of
  `validate_seed_mask.make_joint`, with no covariance and 4 cores.

  ```python
  # count multiprocessing.pool.Pool.__init__ calls in the main process
  for layout in ('both-shared', 'per-dataset', 'mixed'):
      check('O1 one pool per run (%s)' % layout, n_pools == 1)
  check('O2 pool closed after success, abort, and an exception in sampling',
        jf._mcmc_pool is None and pool._state in (CLOSE, TERMINATE) in all three)
  # capture the scan map and p0 with a _Stop(BaseException) interceptor as validate_seed_mask does;
  # serial = emcee_cores=1, same np.random.seed
  check('O3 joint scan costs: pool == serial', max_rel <= 1e-10)
  check('O3b per-walker refit p0: pool == serial', max_rel <= 1e-10)
  ```

- [ ] **Step 2: Run it to verify it fails.** Expected: FAIL on O1 (more than one pool:
  scans and sampler each spawn) and on O3b if the refits are not yet pooled. O3 passes
  already.
- [ ] **Step 3: Implement the pool lifecycle, the pooled scans and the pooled refits.**
- [ ] **Step 4: Run it to verify it passes**, then run `validate_seed_mask.py` and
  `tests/run_all.py --only parallel`.
  Expected: all PASS.
- [ ] **Step 5: Commit** with the message `feat(joint-mcmc): one pool per run; per-walker refits in the pool`.

### Task 6: Seeding under the covariance

**Files:**
- Modify: `pdb_joint_seed_worker.py`: `JointSeedScan`.
- Modify: `Joint_Fit_Routines.py`:
  - `joint_seed_scan`;
  - `set_emcee_minimizer` ~1429-1437;
  - `_build_orientation_seed`.
- Modify: `lmfit/minimizer.py` ~1947 (drop `not _use_cov`).
- Test: `validate_ws6_seeding.py`

**Interfaces:**
- Consumes: `FrozenGaussian`, `_mcmc_cov` and the pool (Tasks 2, 3, 5).
- Produces:
  - **`JointSeedScan`:** `JointSeedScan(..., cov=False, lik=None, cov_mask=None)`. With
    `cov`, `residual` returns `lik.whitened(r, f)` and then the prior rows. `r` and `f`
    are built as in Task 3's `JointLogProb`. `lik` and `cov_mask` come from the
    constructor (serial) or `_W` (worker).
  - **`joint_seed_scan`** passes `cov=self._mcmc_cov`.
  - **`set_emcee_minimizer`:**
    - it sets `_seed_workers` under the covariance as well;
    - it drops the "orientation scan + sampling serial for now" print;
    - for per-dataset and mixed layouts under `_mcmc_cov`, it appends the fixed note
      (Global Constraints) to `self._cov_info_notes` and prints it.

- [ ] **Step 1: Write the failing tests.** The covariance fixture is Task 3's XLayersPDB
  pair, in model-frozen mode, with a prior on `protins` (Review Focus 5).

  ```python
  check('C1 joint scan costs under the covariance: pool == serial in-emcee scan', max_rel <= 1e-10)
  check('C1b per-walker refits under the covariance: pool == serial', max_rel <= 1e-10)
  for layout in ('both-shared', 'per-dataset', 'mixed'):     # cores=4, 20 steps
      check('C2 %s: one pool; theta in [0,180], phi in [0,360) over the whole chain' % layout, ...)
  check('C3 progress emitted >= steps times; abort after 3 steps returns and closes the pool', ...)
  check('C4 resume (reuse_sampler) adds 5 steps to the chain', ...)
  check('C5 per-dataset seeding note under the covariance', note in jf._cov_info_notes)
  ```

- [ ] **Step 2: Run it to verify it fails.** Expected: FAIL on C1 (the scan is serial
  under the covariance, or ignores C), C2 and C5.
- [ ] **Step 3: Implement the covariance in `JointSeedScan` and lift the gates.**
- [ ] **Step 4: Run it to verify it passes.** Expected: all PASS.
- [ ] **Step 5: Commit** with the message `feat(joint-mcmc): orientation seeding in parallel under the covariance`.

### Task 7: Basin detection on a shared axis, the seeding knobs, the basin count (B7)

**Files:**
- Modify: `Joint_Fit_Routines.py`:
  - `_seed_shared_axis` (~1263-1317);
  - `_build_orientation_seed`;
  - `set_emcee_minimizer`;
  - `perform_fit`.
- Modify: `lmfit/minimizer.py`:
  - `seed_thetaphi_from_costmap` (~247);
  - the in-emcee basin block (~2008-2018), which stores the count.
- Test: `validate_ws6_seeding.py`

**Interfaces:**
- Produces:
  - **`perform_fit` keywords:** `perform_fit(..., seed_uniform_frac=SEED_UNIFORM_FRAC, walkers_per_basin=WALKERS_PER_BASIN)`,
    forwarded to `set_emcee_minimizer`. The in-emcee scan gets them through
    `fitter.minimize(..., seed_uniform_frac=, walkers_per_basin=)`; `Minimizer.emcee`
    already accepts them. The precomputed seeds get them through
    `seed_thetaphi_from_costmap` and `_seed_shared_axis`.
  - **`seed_thetaphi_from_costmap`:** `seed_thetaphi_from_costmap(..., walkers_per_basin=..., return_basins=False)`
    returns `(theta, phi)`, or `(theta, phi, n_basins)` when asked.
  - **`_seed_shared_axis`:**
    `_seed_shared_axis(..., seed_uniform_frac=..., walkers_per_basin=...)`. It
    detects basins on the summed shared-axis cost and forces `walkers_per_basin` walkers
    into each, capped at half the walkers, as the in-emcee block does. A 1-D detector or
    rings is the builder's choice (spec §8).
  - **`Minimizer._seed_basins`:** an int, set by the in-emcee block.
  - **`JointFit._seed_basins`:** an int or None. It is the largest count over the seeded
    angle pairs (my call), or `fitter._seed_basins` for the in-emcee scan.

- [ ] **Step 1: Write the failing tests.**

  ```python
  # synthetic shared-theta map with minima at theta=40 and theta=130, nwalkers=20, k=3
  check('B1 two basins detected on the shared axis', n_basins == 2)
  check('B1b each basin has >= k walkers', all(count_in(b) >= 3 for b in basins))
  check('B2 knobs reach Minimizer.emcee (both-shared joint)', intercepted kwargs == (k, u))
  check('B2b knobs reach the precomputed seeders', intercepted kwargs == (k, u))
  check('B2c seeds change with the knobs', not np.allclose(p0_k1_u0, p0_k4_u05))
  check('B3 basin count recorded', jf._seed_basins == 2)
  ```

- [ ] **Step 2: Run it to verify it fails.** Expected: FAIL with `perform_fit() got an
  unexpected keyword argument 'walkers_per_basin'`; B1 fails as well.
- [ ] **Step 3: Implement the detector, the plumbing and the count.**
- [ ] **Step 4: Run it to verify it passes.** Expected: all PASS.
- [ ] **Step 5: Commit** with the message `feat(joint-mcmc): basin seeding on a shared axis; seeding knobs (B7)`.

### Task 8: The MCMC convergence summary

**Files:**
- Modify: `Joint_Fit_Routines.py`:
  - new `_summarize_mcmc`;
  - `perform_fit`'s emcee branch;
  - `set_emcee_minimizer` sets `self._seeding`;
  - `_report`.
- Test: `validate_ws6_reporting.py` (new)

**Interfaces:**
- Consumes: `_seed_basins` (Task 7), `_mcmc_cov`, `frozen` and the pool's worker count.
- Produces:
  - **`_summarize_mcmc`:** `JointFit._summarize_mcmc(burn, thin, workers, frozen, aborted) -> dict`.
    - It reads `self.fitter.sampler`, using `get_chain(discard=burn)`,
      `acceptance_fraction` and `get_autocorr_time(discard=burn, tol=0)`.
    - It returns exactly the keys of the spec §5.7 table plus `basins`. Every value is
      a plain Python type, so that `json.dumps` works.
    - It also stores per-master posterior sds for Task 9, as
      `self._mcmc_post_sd = {master: sd}`. They are not in the dict.
    - It is stored as `jf.mcmc_summary`; it is None before any emcee run, and reset by
      every `perform_fit`.
  - **`_seeding`:** `self._seeding` is one of `'joint'`, `'individual'`, `'per-dataset'`
    (`neither_shared`), `'mixed'` or None.
  - **Warnings:**
    - the two spec §5.7 `_RunWarning`s, verbatim;
    - when `basins > 1`, the N/τ warning gains "; walkers were seeded in %d orientation
      basins, so a long τ can mean the ensemble has not mixed between them".
  - **Report:** `_report` prints a block headed `MCMC:`, with τ and posterior sd per
    shared master, N/τ, acceptance and the warnings.

- [ ] **Step 1: Write the failing tests.**

  ```python
  check('M1 a 20-step run is not converged and warns', s['converged'] is False and any(w.startswith('chain is N/') for w in jf.warnings))
  check('M2 a 3000-step Gaussian toy converges, no N/tau warning', ...)   # y = a + b*x, 2 datasets, 32 walkers, serial
  check('M3 steps = chain length - burn', s['steps'] == 40 - 10)
  check('M3b result.params unchanged by the summary', params before == after a second _summarize_mcmc call)
  check('M4 keys and JSON', set(s) == TABLE_KEYS | {'basins'} and json.dumps(s))
  check('M5 low acceptance warns', ...)        # stub sampler: acceptance_fraction 0.05, get_chain, get_autocorr_time
  check('M6 multimodal wording when basins > 1', ...)
  check('M7 report has the MCMC block', 'MCMC:' in jf._report())
  check('M8 Task 6 C2 fixture: workers 4, frozen_c model, seeding joint', ...)   # completes spec test 3
  check('M9 scope: validate_ws6_scope S5 run reports workers == 4', ...)
  ```

- [ ] **Step 2: Run it to verify it fails.** Expected: FAIL with `AttributeError: ... 'mcmc_summary'`.
- [ ] **Step 3: Implement `_summarize_mcmc`, `_seeding`, the warnings and the report block.**
- [ ] **Step 4: Run it to verify it passes.** Expected: all PASS.
- [ ] **Step 5: Commit** with the message `feat(joint-mcmc): convergence summary in every joint MCMC report`.

### Task 9: Leave-one-out next to the posterior width

**Files:**
- Modify: `joint_fit_stats.py`, `leave_one_out` (~2097).
- Modify: `Joint_Fit_Routines.py`: new `_loo_stamp`; `_summarize_mcmc`; `_report`.
- Test: `validate_ws6_reporting.py`

**Interfaces:**
- Consumes: `_summarize_mcmc`, `_mcmc_post_sd` (Task 8).
- Produces:
  - **`_loo_stamp`:** `JointFit._loo_stamp() -> tuple` is
    `(self._cov_data_stamp(), windows as a sorted tuple, tuple(sorted(shared varying masters)))`.
  - **`last_loo`:** `leave_one_out` sets `jf.last_loo = (jf._loo_stamp(), res)` before
    returning.
  - **`mcmc_summary['loo']`:** a list of
    `{'master', 'posterior_sd', 'loo_spread', 'jackknife_sd', 'n'}`, where
    - `n` is the count of non-None `res.estimates[m]`;
    - `jackknife_sd = (n-1)/sqrt(n) * spread`.

    It is absent when there is no matching LOO, and then the spec §5.8 warning is given
    verbatim. The report prints the rows and the note "with few datasets the jackknife sd
    is crude".

- [ ] **Step 1: Write the failing tests.** The fixture is three datasets sharing a
  master, with no covariance.

  ```python
  check('L1 jackknife row', abs(row['jackknife_sd'] - (n - 1) / np.sqrt(n) * res.spread[m]) <= 1e-12 * row['jackknife_sd'])
  check('L1b report shows it', '%.4g' % row['jackknife_sd'] in jf._report())
  check('L2 changed window: no-LOO warning', ...)
  check('L3 never run: no-LOO warning', ...)
  ```

- [ ] **Step 2: Run it to verify it fails.** Expected: FAIL with `AttributeError: ... 'last_loo'`.
- [ ] **Step 3: Implement it.**
- [ ] **Step 4: Run it to verify it passes.** Expected: all PASS.
- [ ] **Step 5: Commit** with the message `feat(joint-mcmc): leave-one-out spread beside the posterior width`.

### Task 10: The frozen-C check

**Files:**
- Modify: `Joint_Fit_Routines.py`:
  - new `_frozen_c_check`;
  - `perform_fit` (new keyword `n_check=50`);
  - `_summarize_mcmc`.
- Test: `validate_ws6_reporting.py`

**Interfaces:**
- Consumes: the post-burn chain, `model_blocks`, `quiet` and `jf._lik`.
- Produces: `JointFit._frozen_c_check(chain, fit_scale, n_check) -> float | None`.
  - **When it runs:** only when the requested mode is `'model'`, `needs` is true (the
    `perform_fit` variable) and `n_check > 0`. That includes the data-frozen downgrade.
  - **Draws:** `n_check` rows of the flattened post-burn chain, drawn with
    `np.random.RandomState(0)`.
  - **Per draw:** Δ_s as in spec §5.9. The exact part is C(f_s) through `model_blocks` +
    `cc.assemble` + `cc.factorize`; the frozen part is `jf._lik` with
    ln det = 2 Σ log diag L.
  - **Return value:** `float(np.std(Δ, ddof=1))`, stored as
    `mcmc_summary['frozen_c_check']`.
  - **Threshold:** above 1, the spec §5.9 warning, verbatim.
  - **State:** it runs inside `quiet()`, and `result.params` is pushed back afterwards.

- [ ] **Step 1: Write the failing tests.**

  ```python
  check('F1 finite on an intensity-dependent fixture', np.isfinite(s['frozen_c_check']))   # multiplicative term, Linear
  check('F2 absent when C does not depend on intensity', 'frozen_c_check' not in s)        # additive only, Linear
  check('F3 absent in data mode', 'frozen_c_check' not in s)
  check('F4 inflated term warns', s['frozen_c_check'] > 1 and warning present)            # multiplicative cov x1e4
  check('F5 Delta equals a dense numpy oracle', max_rel <= 1e-9)                          # slogdet + solve, 3 draws
  check('F6 n_check=0 turns it off', 'frozen_c_check' not in s)
  ```

- [ ] **Step 2: Run it to verify it fails.** Expected: FAIL with `perform_fit() got an
  unexpected keyword argument 'n_check'`.
- [ ] **Step 3: Implement it.**
- [ ] **Step 4: Run it to verify it passes.** Expected: all PASS.
- [ ] **Step 5: Commit** with the message `feat(joint-mcmc): frozen-covariance check across the posterior`.

### Task 11: MCMC summaries in library records

**Files:**
- Modify: `joint_fit_library.py`, `_build_entry` (~1444; where the record's `result`
  dict is built).
- Modify: `Joint_Fit_Routines.py`, `_library_result` (~140).
- Test: `validate_ws6_reporting.py`

**Interfaces:**
- Consumes: `jf.mcmc_summary` (Tasks 8-10).
- Produces:
  - For an emcee fit, `record.result['mcmc']` is the summary dict, including `loo` and
    `frozen_c_check` when present.
  - `FORMAT` stays 1: `FitRecord.from_json` keeps `result` as a decoded dict, so a new
    key reads on old code paths.
  - `_library_result` sets `jf.mcmc_summary = record.result.get('mcmc')`.

- [ ] **Step 1: Write the failing tests.**

  ```python
  check('T1 round trip', jf2.mcmc_summary == jf.mcmc_summary)   # FitLibrary(tmp).add(...), then .live(eid, ...)
  check('T2 an old record without mcmc loads', jf3.mcmc_summary is None)   # a record written before this task, or the dict with 'mcmc' removed
  check('T3 least-squares records carry no mcmc', 'mcmc' not in rec.result)
  ```

- [ ] **Step 2: Run it to verify it fails.** Expected: FAIL on T1.
- [ ] **Step 3: Implement it.**
- [ ] **Step 4: Run it to verify it passes**, then run `validate_joint_library.py`.
  Expected: all PASS.
- [ ] **Step 5: Commit** with the message `feat(library): MCMC summary in emcee fit records`.

### Task 12: Close out — measurements, docs, the whole suite

**Files:**
- Modify: `handoff/34-spec-ws6-joint-mcmc.md`:
  - status: implemented, with the commit range;
  - §9: measured results.
- Modify: `handoff/02-mcmc-stack.md` and `handoff/03-orientation-seeding.md`:
  - the design as built;
  - the merge-risk section, listing every `lmfit/minimizer.py` and `xmodfit.py` edit;
  - section 7 updates.
- Modify: `handoff/10-fix-list.md`: A1.20 DONE with commits; the B7 items DONE.
- Modify: `handoff/14-roadmap.md`: WS6 done, except the exact likelihood, which is
  deferred (spec §3).
- Modify: `handoff/README.md` ~155: drop "covariance/GLS joint MCMC is still serial".
- Modify: `tests/run_all.py` `REGISTRY`: the slow `validate_ws6_*` harnesses.

- [ ] **Step 1: Measure the speed-up (spec §9).**
  - The setup is 32 walkers, 50 steps, `emcee_cores` 1 vs 16, under the covariance.
  - Use the 13-set bilayer fit if its `Extracted Data` folder is reachable (see
    `handoff/34-measure-scale-choice.py` for the path). Otherwise use Task 3's
    XLayersPDB fixture, and say so.
  - Record the wall times, the seeding time, the sampling time and the per-worker
    memory.
- [ ] **Step 2: Run the whole safety net.**

  Run:
  ```
  "C:/Users/kerr/.conda/envs/cmc-py39/python.exe" tests/run_all.py --quick
  "C:/Users/kerr/.conda/envs/cmc-py39/python.exe" tests/run_all.py --only ws6
  "C:/Users/kerr/.conda/envs/cmc-py39/python.exe" tests/run_all.py --only joint
  ```
  Expected: no FAIL or TIMEOUT. KNOWN-FAIL rows only where they were before BASE.
  Report every other non-PASS row by name.
- [ ] **Step 3: Write the docs** listed above, from what was built and measured.
- [ ] **Step 4: Commit** with the message `docs: WS6 implemented (spec 34); A1.20 and B7 done`.
