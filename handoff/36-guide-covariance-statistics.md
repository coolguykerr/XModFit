# 36 — Study guide: the statistics of correlated-error (covariance) fitting

**Written 2026-12-08.** A learning guide, not a spec. It explains, step by step, how the
covariance work extends the original point-by-point χ², and ends with a reading list. It
was written from specs 17, 20, 27 and 34 §3 and from `covariance_core.py`, not by running
code. Where this guide and a spec disagree, the spec wins. Numbers quoted here are the
specs' measurements.

---

## 1. Where we started: χ² is a Gaussian likelihood with independent errors

The original objective is

    χ² = Σᵢ ((yᵢ − fᵢ(θ)) / σᵢ)²

This is not arbitrary. If each point is yᵢ = fᵢ(θ) + εᵢ with independent εᵢ ~ N(0, σᵢ²),
then

    −2 ln L(θ) = Σᵢ rᵢ²/σᵢ² + Σᵢ ln σᵢ² + N ln 2π

The σ's are fixed, so the last two terms are constants, and minimising χ² is exactly
maximum likelihood. The key assumption is that **every point's error is independent**.
Everything below comes from dropping that assumption.

## 2. What breaks it: shared errors

A reflectivity curve is stitched from scans or attenuator settings. Each region is
multiplied by a scale factor, and that factor is uncertain. If region k's factor is off by
1 %, **every point in region k is off by the same 1 %**: one random error shared by many
points.

Stitching also chains. Scan m is matched to the already-merged data, so its error carries
the errors of every scan before it (spec 17 §4.3). In the simple case this is a random
walk:

    Σ[k,l] = Σ_{m=2..min(k,l)} δ_m²,   δ_m = facerr_m / fac_m

Per-point error bars cannot express this. Folding the scale error into each σᵢ (what
LSS_Reader's "total error" did) treats a region-wide offset as N independent wiggles, so
the fit pays for it N times and over-weights the stitching steps.

## 3. The covariance matrix and the generative model behind it

Write down how the data were made:

    y = f(θ) ∘ exp(W a) + ε,   a ~ N(0, Σ_t),   ε ~ N(0, diag(σ_meas²))

- **a**: the K hidden log-scale errors (one per scan or attenuator configuration).
- **W**: the N×K loading matrix. Row i says which regions point i came from: one-hot, or
  0.5/0.5 for an averaged overlap point.
- **ε**: counting noise. It must be the measurement-only error, or the stitching error is
  counted twice. That is why LSS_Reader writes `sigma_meas` separately.

Integrating out a (to first order) gives the covariance of y:

    C = diag(σ_meas²) + Σ_terms C_term

Three kinds of term (spec 17 §4.2):

| kind | C_term | example |
|---|---|---|
| multiplicative | D W Σ Wᵀ D, D = diag(intensity) | stitching, attenuator calibration, beam FWHM (legacy) |
| additive | W Σ Wᵀ | additive offsets |
| dense | a full N×N matrix | fallback |

Off-diagonal entries of C say "these two points' errors move together". The **scope** of
a term decides what that covers. A `dataset` term is private to one dataset. A `shared`
term (e.g. `attenuator_cal` in the bilayer bundle) uses the same random variables in
several datasets, so C gets off-diagonal blocks *between* datasets. Without shared terms C
is block-diagonal and the datasets are independent.

`optional_terms` (spec 27) are more terms of the same kind, for example `between_scan`,
which the reader may offer and which is included by default when the producer marked it
`applied`.

## 4. Generalised least squares: the Mahalanobis χ²

With correlated Gaussian errors:

    −2 ln L(θ) = rᵀ C⁻¹ r + ln det C + N ln 2π

The first term, **χ² = rᵀC⁻¹r**, is the generalised-least-squares (GLS) objective, the
*Mahalanobis distance* of the residual. With a diagonal C it reduces to the ordinary χ².

**The intuition worth keeping** (spec 17 §4.6). For a linear-Gaussian model, rᵀC⁻¹r is
identical to

    min over a of [ ‖(r − G a) / σ_meas‖² + aᵀ Σ⁻¹ a ]

That is, fitting hidden per-region scale factors with a Gaussian prior Σ, then eliminating
them. The covariance adds no parameter. It makes **misfit shaped like a plausible
region-wide offset cheap** and leaves every other misfit at full price. This is why the
implied scale factors are never reported as results. The optional *model–reduction
tension* diagnostic, ε̂ = Σ Wᵀ D C⁻¹ r with pull ε̂_k / √Σ_kk, shows what the fit leaned
on.

## 5. Cholesky factor and whitened residuals: how lmfit still does it

lmfit's least-squares minimisers want a residual vector whose sum of squares is the
objective. The trick:

1. **Cholesky factorisation**: C = L Lᵀ with L lower triangular. It exists for every
   symmetric positive-definite matrix. It is the matrix version of σ² → σ.
2. **Whiten**: z = L⁻¹ r, by a triangular solve (`covariance_core.whiten`,
   `solve_triangular`). L is never inverted explicitly.
3. Then ‖z‖² = rᵀ(LLᵀ)⁻¹r = rᵀC⁻¹r, and lmfit minimises ‖z‖² as before.

**Why "whitened".** Under a correct model the z's are independent standard normals:
"white". The correlated errors have been rotated and rescaled into the independent case.
Plotted whitened residuals should look like N(0, 1) scatter.

**Why lower-triangular means something.** zᵢ depends only on r₁…rᵢ. It is point i's
residual after removing what points 1…i−1 already predict about it. This is the
*prediction-error decomposition*, the chain rule p(y) = Π p(yᵢ | y_<i), and the WS2
per-dataset split (§10) is built on it.

**Jacobian.** Error bars and analytic gradients (XPR) use the same transform:
J_z = L⁻¹ J (`whiten_jac`).

**Jitter.** If C is numerically not positive-definite, `factorize` adds a small diagonal
jitter (or floors eigenvalues) and reports it, following the degrade-and-report policy.

## 6. Data mode vs model mode: Peelle's Pertinent Puzzle

A multiplicative term needs D = diag(*true* intensity), which is unknown.

- **Data mode**: D = diag(y). Biased: a point that fluctuated low gets a smaller variance,
  more weight, and pulls the fit down. The textbook case: measurements 1.5 and 1.0, each
  with 10 % independent error and a shared 20 % normalisation error. GLS with data-based C
  gives **0.882, below both**, with a negative weight on the larger point. This is
  *Peelle's Pertinent Puzzle*.
- **Model mode** (default): D = diag(f(θ)). Weights come from the prediction, not the
  noise. Implemented as an outer iteration (`outer_iterate`): fit, rebuild C from f(θ̂),
  refit, until every parameter moves < 0.1 stderr, or 5 rounds. On the bilayer simulation
  it converged in one round in 298–300 of 300 replicates (spec 34 §3).

## 7. Log scale

With r = ln y − ln f, a multiplicative error is an additive constant in log space. The
multiplicative terms are exactly W Σ Wᵀ with no intensity, and the two modes agree.
Additive and dense terms pick up a 1/I factor.

A side fix from this work: the old Log residual used log10, which understated every
residual by ln 10 ≈ 2.3. χ² was ~5.3× too small and MCMC posteriors ~2.3× too wide. It
now uses ln.

Measured (spec 34 §3): with the covariance, Linear and Log agree on simulated data. On
real data they differ through how they weight *model misfit*, not through the error model.
Linear stays the default.

## 8. The log-determinant and the exact likelihood

### 8.1 What ln det C is

The Gaussian likelihood has an exponent and a normalisation that makes it integrate to 1:

    p(y | θ) = (2π)^(−N/2) · (det C)^(−1/2) · exp(−½ rᵀ C⁻¹ r)

    −2 ln L = rᵀ C⁻¹ r   +   ln det C   +   N ln 2π
               (misfit)     (normalisation)

χ² measures how far the data are from the prediction, in units of the stated errors.
ln det C measures how spread out the prediction is. A model can make χ² small by claiming
large errors, and ln det C is the price it pays for that.

**Geometric picture.** √det C is proportional to the volume of the error ellipsoid. The
same probability spread over a bigger volume means a lower density at every point, so a
model with vague predictions assigns a lower density even to data it "fits".

It comes free from the Cholesky factor: ln det C = 2 Σⱼ ln L_jj.

### 8.2 In the independent case

With C = diag(σᵢ²), ln det C = Σᵢ ln σᵢ².

**When the σᵢ are fixed numbers** (ordinary error bars), this is the same for every θ. It
drops out of the minimisation and out of every Δχ², which is why ordinary fitting never
shows it. It matters only when absolute likelihoods under different error models are
compared, which is why spec 20 reports it "for completeness" in data mode.

**It matters as soon as the σ's depend on something being fitted.**

*Example 1: an unknown common error bar.* −2 ln L = Σ rᵢ²/σ² + N ln σ². Without the ln
term the best σ is ∞ (χ² → 0). With it, σ̂² = Σ rᵢ² / N, the RMS residual. The ln det
term is the only thing that stops the error bar absorbing the misfit. The N ln(RSS/N)
form of AIC is this likelihood with σ already fitted, and the Birge rescaling (§9)
carries the same kind of term, 2 Σ nᵢ ln sᵢ.

*Example 2: errors that depend on the model.* Poisson-like counts (variance = mean)
fitted by a constant μ, with true mean λ and large N:

| objective | σᵢ² | estimate converges to |
|---|---|---|
| Neyman χ²: Σ(y−μ)²/y | data | ≈ λ − 1 (**low**) |
| Pearson χ²: Σ(y−μ)²/μ | model, no ln det | √(λ² + λ) ≈ λ + ½ (**high**) |
| Gaussian likelihood: Σ(y−μ)²/μ + N ln μ | model, with ln det | **λ** |

For the last row, stationarity gives Nμ² + Nμ − Σy² = 0. With mean(y²) = λ + λ² for
Poisson data, μ = (−1 + √(1 + 4λ + 4λ²))/2 = λ.

This is the whole story in miniature:

- **Neyman** (errors from the data) is biased low for the reason behind Peelle's puzzle:
  low fluctuations get small errors and large weights. Data mode is the correlated version
  of this.
- **Pearson** (errors from the model, no ln det) is biased high: raising μ raises the
  variance and shrinks χ², and nothing pushes back.
- **With ln det**, raising μ also raises Σ ln μ, and the two pressures balance at the
  right answer.

### 8.3 Which modes actually see it

C is constant in every mode **except** the exact likelihood. "Exact" means the objective
is the true Gaussian likelihood of the generative model, with C(θ) depending on θ. It
does not mean "exactly one C".

| mode | C during the fit | role of ln det C |
|---|---|---|
| no covariance | diag(σᵢ²), fixed | constant: does nothing |
| data mode | built once from the measured y, fixed | constant: does nothing |
| model mode (outer iteration, default) | fixed *within* each round at C(θ_prev); rebuilt *between* rounds | constant within a round, so the optimiser never sees it |
| MCMC | frozen at C(θ̂) for the run | constant: does nothing |
| exact likelihood | C(θ) recomputed at every trial θ | varies with θ: the counterweight against inflating f to inflate the variance |

So in the exact likelihood, ln det must stay in, or an optimiser or sampler is rewarded
for inflating f to shrink χ² (the Pearson row above).

In Poisson-example terms: data mode is the Neyman row and the exact likelihood is the
"with ln det" row. Model mode sits between Pearson and exact. It weights by the model
without ever optimising ln det, like Pearson. But the iteration keeps C tied to the
data, so it does not run away. Here the variance-inflation pressure is tiny, so it lands
almost on the right answer (§8.4).

**Model mode is therefore an approximation to the exact likelihood.** Each round
minimises rᵀ C(θ_prev)⁻¹ r. That differs from the exact objective because
C(θ_prev) ≠ C(θ), and because the θ-gradients of ln det C(θ) and of C⁻¹ itself are
ignored. The iteration converges to a reweighting fixed point, not the exact optimum.
WS2 reports the gap (`fit_gap`) and a one-Newton-step estimate of the distance to the
exact optimum, in stderr units (spec 20 §3.5, §6.4 item 6).

**ln det does enter comparisons, even though no fit optimised it.** Two model-mode fits
are each scored under their own C(θ̂), with rᵀC⁻¹r + ln det C at each θ̂. Δ(−2 ln L) is
then a true likelihood ratio on one surface, and spec 20 §4.1 reports it as Δχ² and
Δ log det separately.

### 8.4 Why it is small here

In model mode C(θ) = Σ_meas + D(θ) W Σ Wᵀ D(θ), D = diag(f(θ)). By the matrix determinant
lemma, with G = DW,

    ln det C = ln det Σ_meas + ln det(I_K + Σ^½ Gᵀ Σ_meas⁻¹ G Σ^½)

The first part is fixed. Only a K×K determinant (K ≈ 6 attenuator configurations)
depends on θ. So ln det moves through about K numbers while χ² moves with all N points.
Each of those numbers moves only as far as the scale factors share in the variance, which
is 0.15–0.43 % within the q-window. In the Poisson example, by contrast, every point's
variance moves, and ln det is as large as χ².

That is why spec 34 §3 measured model mode within 0.013 sd of the exact optimum, even
with the errors ×5.

**Woodbury and the determinant lemma also make the exact likelihood cheap**, O(NK²)
instead of O(N³) per θ. That is designed (spec 20 §3.5) but **not built**. The exact
likelihood exists only as the `lin_exact` estimator in `handoff/34-measure-scale-choice.py`
(a dense L-BFGS-B fit). It was dropped from WS6, with a seam kept (spec 34 §5.11). Revisit
if XMIN drops below 0.04, if new data carry several-times-larger scale errors, or if the
spec 34 §5.9 frozen-C check warns.

### 8.5 Its effect on error bars

ln det also curves the likelihood, so it carries information. For a Gaussian with a
θ-dependent C, the Fisher information is

    I_pq = J_pᵀ C⁻¹ J_q  +  ½ tr(C⁻¹ ∂_p C · C⁻¹ ∂_q C)
          (from χ²)        (from ln det, through the variance)

The second (Slepian–Bangs) term is what *how noisy* the data are says about θ. It is
large in the Poisson example, where the scatter itself measures μ. Here it has rank at
most 2K and is small, so the WS2 report omits it and says "mean information only"
(spec 20 §6.2). lmfit's stderrs omit it too, as they come from the whitened Jacobian at
fixed C.

### 8.6 In short

- **Fixed error bars:** ln det C is a constant. Ignore it.
- **Error bars that depend on what is fitted** (an error scale, Poisson variances,
  model-mode C): it is the counterweight that stops the fit explaining misfit away with
  larger errors. Leaving it out biases the fit upward, as Pearson's χ² is.
- **XModFit model mode:** it is present in principle, but small in practice. It moves only
  about K directions, by the scale factors' share of the variance, which is why the
  fixed-C approximation holds within the q-window.

## 9. Error bars: absolute, not rescaled

lmfit's default `scale_covar=True` multiplies the parameter covariance by χ²_red, which
assumes the error bars are right only up to one unknown common factor. With a stated
covariance that would partly undo the covariance. So, with a covariance:

- the parameter covariance is (J_zᵀ J_z)⁻¹ = (Jᵀ C⁻¹ J)⁻¹, with `scale_covar=False`;
- profile confidence intervals use χ²_min + Δχ² (Δχ² = 1 for 68 %, one parameter);
- χ²_red is shown beside the errors as a **diagnostic**, with a warning when it is outside
  the central 99 % of χ²(ν)/ν, so misfit is visible instead of folded into the error
  bars.

**Birge-style rescaling** (σ → σ·√χ²_red per dataset) is opt-in and labelled. Its
likelihood counts the fitted scales, ln det(SCS) = ln det C + 2 Σ nᵢ ln sᵢ. It is not the
default because a large sᵢ is usually misfit, not under-estimated errors (spec 20 §6.3).

## 10. Masks, joint fits and reporting

- **Masking is marginalisation.** For a Gaussian, dropping points means deleting their
  rows and columns of C, exactly. The mask is frozen once per fit (lmfit needs a constant
  residual length).
- **Joint fits.** One C over all active points. Diagonal blocks per dataset, off-diagonal
  blocks only from shared terms.
- **Per-dataset χ² split** (spec 20 §3.2):
  - *sequential* sᵢ = ‖zᵢ‖²: sums exactly to the objective, independent χ²(nᵢ) under the
    model, but depends on dataset order;
  - *marginal* mᵢ = rᵢᵀ C_ii⁻¹ rᵢ: as if dataset i were fitted alone;
  - *coupling* = Σsᵢ − Σmᵢ: zero unless there are shared terms;
  - the additive "Mahalanobis split" rᵢᵀ(C⁻¹r)ᵢ was rejected: its terms can be negative
    and are correlated.
- **Calibrated comparison.** Δ = Σdᵢ ± sd(d)·√N over per-dataset likelihood differences,
  plus a sign count. This is the construction LOO-CV uses for the standard error of an
  elpd difference (ref. 10).
- **AIC/BIC** in the known-error form, −2 ln L + 2k (or + k ln N), not N ln(RSS/N), which
  assumes an unknown error scale.
- **Fisher shares.** Iᵢ = Jᵢᵀ C_ii⁻¹ Jᵢ: how much each dataset constrains each shared
  parameter. The second Fisher term from a θ-dependent C (the Slepian–Bangs term) is
  omitted, and the report says "mean information only".
- **MCMC.** ln L = −½‖z‖² with C frozen at the best fit (model mode), so ln det is
  constant. Spec 34 §5.9's check warns when freezing stops being adequate.

---

## Glossary

| term | one line |
|---|---|
| covariance matrix C | Cᵢⱼ = how much the errors on points i and j move together |
| GLS / Mahalanobis χ² | rᵀC⁻¹r, the χ² that respects correlations |
| Cholesky factor L | lower-triangular L with LLᵀ = C, a matrix square root |
| whitened residual | z = L⁻¹r, independent N(0, 1) if the model is right |
| nuisance parameter | a hidden variable (scale factor) integrated out, not reported |
| marginalisation | integrating out a variable; for Gaussians, also dropping rows/columns |
| log-determinant | the Gaussian's normalisation; matters only when C depends on θ (§8) |
| Neyman / Pearson χ² | χ² with errors from the data / from the model; biased low / high without ln det |
| exact likelihood | −2 ln L with C(θ) rebuilt at every θ, ln det included; measured, not built |
| Peelle's puzzle | the downward bias from building C from the measured data |
| Birge ratio | √χ²_red used to inflate error bars |
| Fisher information | JᵀC⁻¹J, curvature of the log-likelihood; its inverse ≈ parameter covariance |

## Reading list (roughly in order)

**Foundations**

1. Hogg, Bovy & Lang, *Data analysis recipes: Fitting a model to data* (2010),
   [arXiv:1008.4686](https://arxiv.org/abs/1008.4686). χ² ↔ likelihood, covariance,
   marginalising nuisance parameters.
2. Particle Data Group, *Review of Particle Physics*, "Statistics" chapter (Mathematical
   Tools), [pdg.lbl.gov](https://pdg.lbl.gov). Correlated least squares, Δχ² intervals,
   AIC/BIC; the "Introduction" explains the Birge-style scale factor S.
3. Press et al., *Numerical Recipes*, ch. 15 "Modeling of Data",
   [numerical.recipes](https://numerical.recipes). General linear least squares, Δχ²,
   confidence regions.

**Correlated and normalisation errors, Peelle's puzzle**

4. G. D'Agostini, "On the use of the covariance matrix to fit correlated data",
   *Nucl. Instrum. Meth. A* **346**, 306 (1994). The data-based bias, with the same
   two-point example.
5. R. Barlow, "Systematic errors: facts and fictions" (2002),
   [arXiv:hep-ex/0207026](https://arxiv.org/abs/hep-ex/0207026).

**Linear algebra: Cholesky, log det, Woodbury**

6. Rasmussen & Williams, *Gaussian Processes for Machine Learning*, ch. 2 and Appendix A,
   free at [gaussianprocess.org/gpml](http://gaussianprocess.org/gpml/). The same
   −½rᵀK⁻¹r − ½ ln|K| likelihood, computed by Cholesky.
7. Petersen & Pedersen, *The Matrix Cookbook* (free PDF). Woodbury, the determinant lemma,
   Gaussian identities.
8. Wikipedia quick references:
   [Generalized least squares](https://en.wikipedia.org/wiki/Generalized_least_squares),
   [Cholesky decomposition](https://en.wikipedia.org/wiki/Cholesky_decomposition),
   [Whitening transformation](https://en.wikipedia.org/wiki/Whitening_transformation),
   [Mahalanobis distance](https://en.wikipedia.org/wiki/Mahalanobis_distance),
   [Woodbury matrix identity](https://en.wikipedia.org/wiki/Woodbury_matrix_identity),
   [Fisher information](https://en.wikipedia.org/wiki/Fisher_information) (multivariate
   normal section, for the Slepian–Bangs term).

**Bayesian view and model comparison**

9. Sivia & Skilling, *Data Analysis: A Bayesian Tutorial* (OUP). Marginalisation and the
   "fit hidden factors with a prior" equivalence.
10. Vehtari, Gelman & Gabry, "Practical Bayesian model evaluation using leave-one-out
    cross-validation and WAIC" (2017), [arXiv:1507.04544](https://arxiv.org/abs/1507.04544).
    The √N·sd(d) standard error behind the calibrated comparison.
11. Foreman-Mackey et al., "emcee: The MCMC Hammer" (2013),
    [arXiv:1202.3665](https://arxiv.org/abs/1202.3665).

**Tool documentation**

12. lmfit, [Performing fits and analyzing outputs](https://lmfit.github.io/lmfit-py/fitting.html)
    (`scale_covar`, how stderr is computed).
13. SciPy, [`scipy.linalg.cholesky`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.cholesky.html)
    and [`solve_triangular`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.solve_triangular.html).

If you read three: Hogg et al. (1), Rasmussen & Williams ch. 2 (6), D'Agostini (4). Then
re-read spec 17 §4.6 (covariance = profiled hidden factors) and spec 20 §3.5 (the exact
likelihood), which the design rests on.
