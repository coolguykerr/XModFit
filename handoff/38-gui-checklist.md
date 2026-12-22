# 38. Hand-run GUI checklist (2026-12-22)

These are the checks no headless harness covers: the WS6 joint-MCMC features (spec 34),
which have only ever run in scripts, the P4 items in [11-audit-plan.md](11-audit-plan.md)
§7, and a fresh-machine install. Each item says what to do and what counts as a pass. When
an item is confirmed or refuted, record it here and in the audit plan (CLAUDE.md, "Scope
discipline").

Use short MCMC runs (about 32 walkers, 50–100 steps). They check the plumbing, not the
posterior. Prerequisite for §1–7: a bilayer joint fit loaded from its `.jpar` and fitted
by hand to the same χ² as the scripted fit (see the bilayer reproduction note).

## 1. Joint MCMC on the bilayer fit, serial and parallel (spec 34 §5.3, §5.5)

- [ ] Run once with Parallel Cores = 1 and once with 8–16. Use the same walkers, steps
      and covariance mode both times.
  - At 16 cores, expect about ×6 overall. The timing benchmark took 530 s at 1 core and
    85 s at 16 (spec 34 §9). About 20 s of that is starting the worker processes.
  - The old "runs serially" message is gone.
  - Task Manager shows the worker processes.
  - The progress bar moves.
- [ ] Press Stop partway through the parallel run. The GUI stays responsive, and no
      python processes are left over afterwards.
- [ ] The two posteriors agree within Monte-Carlo noise.

## 2. The MCMC window, end to end (audit P4)

- [ ] Subset corner plot, summary heatmap, confidence-interval table, pop-out.
- [ ] Change the burn-in after the run. The table and the corner plot update.

## 3. The MCMC report block (spec 34 §5.7–5.9)

- [ ] The report prints, for each shared parameter, τ and the posterior sd, plus N/τ and
      acceptance.
- [ ] A short run warns that N/τ is below 50. Getting the warning is the pass.
- [ ] With covariance mode "model", the report shows the frozen-C check: sd of Δ in
      `frozen_c_check`.
  - It is expected to warn on a fit at redχ² ≈ 74: the check grows with misfit, and the
    benchmark fixtures gave sd Δ of 107–118.
  - Record the value here. It says how far the frozen covariance can be trusted on this
    fit.
- [ ] With covariance mode "data", the frozen-C check is absent.
- [ ] With no leave-one-out result, the report warns: "no leave-one-out result for these
      data and ranges; a narrow posterior can be narrow and wrong".

## 4. Resume ("reuse sampler") (spec 34 §7 test 3a; review finding I1)

- [ ] Resume a finished run with nothing changed. The chain gets longer, and there is no
      "mixes two targets" warning.
- [ ] Change one dataset's fit window, then resume. The covariance is frozen again, and
      the "mixes two targets" warning appears.

## 5. Leave-one-out from the GUI (spec 34 §5.8)

There is no menu item for leave-one-out.

- [ ] After a joint fit, open the Console tab and run `type(fit)`.
  - If it is the `JointFit`: run
    `import joint_fit_stats; joint_fit_stats.leave_one_out(fit)`, then rerun the MCMC.
    The report now shows the jackknife sd beside the posterior sd.
  - If it is not: leave-one-out cannot be reached from the GUI at all. Record that as a
    gap to fix.

## 6. Fit library round trip (spec 34 §5.10)

- [ ] Store the MCMC fit (File > Fit library > Store current joint fit), then use Reopen
      and Compare. The MCMC summary comes back with it.
- [ ] Open a library entry from before WS6. It still loads.

## 7. Per-dataset fit ranges and file paths (audit P4; spec 24 IO5)

- [ ] Give one dataset a different window. The number of points in the report changes by
      the right count.
- [ ] Save the `.jpar` and reload it. The window survived.
- [ ] Load the `.jpar` with the working directory somewhere else. GUI saves write absolute
      paths, so the data are still found.

## 8. Fixes since WS6 (fix list A1.21–A1.23)

- [ ] **A1.21:** load a joint `.jpar` whose XLayers datasets have different layer stacks.
      Each dataset keeps its own stack, not the last block's.
- [ ] **A1.22:** set Fit Iterations to a small number (e.g. 20) and run a joint
      least-squares fit. It stops at about that many evaluations.
- [ ] **A1.23:** with the same small limit, the fit stops early and the report warns that
      the lowest-χ² point it visited was kept. The χ² shown is that lowest value, not
      0 or −inf.

## 9. A protein joint fit under the covariance, cores > 1 (spec 34 §5.4, §5.6)

Use a two-dataset XLayersPDB fit, e.g. the TIM3 pair.

- [ ] Sampled θ stays within [0, 180] and φ within [0, 360).
- [ ] The report gives a basin count.
  - With more than one basin, it says the chain has not mixed between basins. That
    message is correct, not a fault.
- [ ] Changing walkers-per-basin changes the starting positions.
- [ ] The bilayer runs in §1 show no orientation seeding at all (A1.20).

## 10. Fresh-machine install (audit P5; `SETUP.md`)

- [ ] Clone the fork, check out `develop`, and follow `SETUP.md` alone: conda,
      Python 3.9, `pip install -r requirements.txt -r requirements_fork.txt`. Do not use
      `requirements_latest.txt`, which is upstream's Python 3.11 file.
- [ ] `python xmodfit.py` starts. XLayers, XLayersPDB, XFNTR_Plus and GIXOS can each be
      selected without an error dialog.
- [ ] Optional add-ons: `requirements_viewer.txt` (Tools > StructureViewer renders), and
      `requirements_xpr.txt` (the first use downloads about 1 GB of Julia).
- [ ] Bring the data across: data files, covariance files, `.jpar` and PDB structures are
      not on GitHub. `Data/*.jpar`, `Data/*.par` and `Data/*.pdb` (except `1ubq`, `Nd9`
      and `Pr4`) are git-ignored.
  - Load Joint Fit asks you to locate each data file it cannot find at its saved
    absolute path.
  - A covariance file that cannot be found gives a warning, and that dataset is fitted
    without a covariance. Check the report says the covariance is attached before
    comparing χ² with the original machine.
- [ ] The reloaded bilayer fit gives the same χ² as on the original machine.
- [ ] Optional, developers only: before `tests/run_all.py --quick`, point the two
      `INTERPS` entries at the new machine's `python.exe`.

## Known minor issues (spec 34 §9 and the WS6 ledger), not to chase

- MCMC warnings print twice.
- A reopened fit shows the posterior sd as n/a.
- The parallel seeding scan shows no progress and cannot be aborted.
- A seeded run does not reproduce its pre-WS6 starting positions for the same random
  seed (walker angles are now drawn before the refits).
- `Functions/FormFactors/Cylinder.py` and `Ellipsoid.py` import compiled
  `ff_cylinder` / `ff_ellipsoid` modules that are not in the repository (inherited from
  upstream). Those two models do not load on any fresh clone.

## Results

| item | date | result |
|---|---|---|
| | | |
