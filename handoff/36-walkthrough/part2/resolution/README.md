# Does modelling the Qz resolution fix the low-q fit? (2026-12-10)

This is a follow-up to part 2 §5. That section found three problems with the two-box fit of the NX DPPC curve:

- including the plateau and the critical edge (q ≥ 0.0175) gives χ² ≈ 1700;
- fixing `yscale` at 1 costs Δχ² = 40 even at q ≥ 0.03;
- the free value of `yscale`, 1.06, disagrees by 6 % with the reader's normalisation (stated error 0.19 %).

The model has no resolution, so the obvious first suspect is the resolution.

- `res.py`: the resolution-smeared model on XModFit's `XLayers`:
  data(q) = yscale · Σₖ fₖ ⟨R(q + qoff + ε)⟩_{ε ~ N(0, sₖ²)} / R_F(q).
  - R is the film's own reflectivity (`rrf=False`).
  - R_F is the bare air/subphase Fresnel curve at the **nominal** q, which is what the reducer divided by.
  - With no kernel it reproduces `XLayers(rrf=True)` to 4×10⁻¹⁶ (`python res.py`).
- `fit_resolution.py`: the tests below, about 10 min on 16 cores. Pass raw-R files (q, R, dR) with `--raw` to
  add them. It writes `../results/resolution.json`.

**The kernel.** The instrument's beam was measured by LSS_Reader2 (`docs/studies/focus_and_resolution`). The
focus is at S1. The beam has a core of 11.5 µrad (79 %, σ_Q = 1.17×10⁻⁴ Å⁻¹) and a tail of 71 µrad (21 %, 7.2×10⁻⁴).
The study is from the later beamtimes; whether this run is among them is not established.

## Results

**NX DPPC, full covariance (model mode), two boxes, all 87 points (q ≥ 0.0174):**

| kernel | χ², yscale free | χ², yscale = 1 | fitted kernel |
|---|---|---|---|
| none | 1685 | 1707 | – |
| one free Gaussian | 1685 | 1707 | σ_Q → 0 |
| the measured beam, fixed | 2046 | 2194 | – (worse than none) |
| beam core + free tail | 697 | 743 | a 6.6 % tail at σ 3×10⁻³ Å⁻¹, its bound: not a resolution |

- **The resolution cannot be measured from this run.** The edge falls entirely between two points: R/R_F 0.98 at
  0.02125 and 0.43 at 0.0225, with 0.00125 steps. That is also why the reader's own edge fit put σ_Q on its bound
  (`sqz`: unusable).
- **Where the misfit is** (no kernel, yscale free, as data/model − 1):

  | plateau (q < 0.0215) | edge (0.0215–0.026) | 0.026–0.04 | q ≥ 0.04 |
  |---|---|---|---|
  | −1.2 % | +1.4 % | **+5.0 %** | +1.5 % |

  The curve from 0.026 to 0.04 sits 5 % above where a two-box film puts it, relative to the plateau.
- **Resolution cannot move that.** A kernel acts only within about ±3σ_Q ≈ ±0.001 Å⁻¹ of q_c, and a flat plateau
  does not change when it is smeared. This step is the same 6 % that `yscale` = 1.06 absorbs at q ≥ 0.03.
- **At q ≥ 0.03, no kernel changes anything:** χ² 204.6–205.5, with the same structure.

**The subphase density, free in the model** (R_F kept as the reducer's: q_c 0.0217, ρ 0.3324):

| window | χ², ρ_w = 0.334 | χ², ρ_w free | ρ_w | yscale | head |
|---|---|---|---|---|---|
| q ≥ 0.0174, yscale free | 1485 | **563** | 0.367 | 0.994 | family A (d_h 9.3 Å) returns |
| q ≥ 0.0174, yscale = 1 | 1496 | 602 | 0.365 | 1 | family A |
| q ≥ 0.03, yscale = 1 | 236 | 212 | 0.343 | 1 | family A |

- **A denser subphase than the reducer assumed would produce exactly this step.** The plateau stays at 1, and
  R/R_F above the edge scales roughly as (ρ_true/ρ_used)².
- **Freeing it brings `yscale` to 1 and family A back.** But it needs ρ ≈ 0.367 at full q, 10 % above water.
  That is not credible for water, and the subphase isn't recorded in the SPEC file. A positive qoff keeps the
  edge where the data put it.
- **The full-q fit is still poor** (χ² 563). The remaining misfit moves to q ≥ 0.04.
- So the subphase is a lead, not an answer. A plateau loss at long footprints (as S8's start, LSS_Reader2#557)
  would act the same way.

**Two older lipid-only references** (raw R, 0.001 Å⁻¹ steps with a point on the edge, independent errors;
predating the mirror, so the measured kernel doesn't apply):

| file | none | one free Gaussian | core + free tail |
|---|---|---|---|
| d1, q ≥ 0.0175 | 61 822 | 8 807, σ_Q = 5.2×10⁻⁴ | 4 553 |
| tim3la1, q ≥ 0.0175 | 12 555 | 12 555, σ_Q → 0 | 5 613 |
| d1, q ≥ 0.026 | 877 | 740, σ_Q = 1.9×10⁻³ | – |
| tim3la1, q ≥ 0.026 | 344 | 263, σ_Q = 1.3×10⁻³ | – |

- **Where the edge is sampled, the method works:** on d1 a single Gaussian lands at 5.2×10⁻⁴, near the reader's
  median edge width of 3.9×10⁻⁴.
- **But χ² stays in the thousands.**
- **The q ≥ 0.026 widths are not resolution.** At 1.3–1.9×10⁻³ they are 3–5× any measured edge, so the kernel is
  being used to damp fringe contrast.

## What this means

- **Resolution is not why the low-q region fails here.** It belongs in the model, and it matters within about
  0.001 of q_c. But the dominant problem is a level step between the plateau and the curve just above the edge.
  That step is a normalisation, subphase or footprint question.
- **The data can't yet settle the resolution on this run.** The experiments that would are in LSS_Reader2's
  `docs/DATA_NEEDS_ADDENDUM_XMODJOINTFIT.md`.
- **The split of work.**
  - LSS_Reader2 measures the kernel and the beam at the sample, and states its normalisation.
  - XModFit applies the kernel inside the forward model, before dividing by the reducer's R_F, and fits the
    subphase density and footprint when they are uncertain.
