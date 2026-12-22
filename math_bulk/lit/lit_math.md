# Literature search: modulus-only (phaseless) inverse scattering for step-like potentials

Date: 2026-12-15. Research only; no code touched.

**Problem searched for.** psi'' + (k^2 - V) psi = 0 with V = 0 for z < 0, V = V_b > 0 for z > L, arbitrary
bounded V on [0, L]. Characterise all potentials of this form with the same |r(k)| on the real axis.
In the equal-media case (V_b = 0) the answer is a zero-flip theorem. Has the step-like case (different
outer media) been treated?

**Evidence levels.**
- **FT**: I read the full text, or the relevant sections of it, from an open copy (arXiv, an author's
  site, OSTI). Section, theorem and equation numbers come from that copy.
- **R**: I read only an abstract, a zbMATH review, a publisher snippet, or a description in a citing
  paper. Content marked R is not verified against the paper.
- **[my reading]**: my own inference or derivation, not a claim made by the cited paper.

Where a pdftotext extraction lost complex-conjugation bars, I say so.

---

## 1. Table of relevant works

### 1a. Step-like (different outer media), the class actually asked about

| Work | Ev. | Setting | What it proves (relevant part) | Modulus-only? |
|---|---|---|---|---|
| **T. Aktosun & P. E. Sacks, "Inversion of reflectivity data for nondecaying potentials", SIAM J. Appl. Math. 60 (2000) 1340–1356**, doi:10.1137/S0036139999355588 (open PDF at fermat.uta.edu/published/siap60apr00.pdf) | FT | V = V1 + V2. V1 is supported in R_- with V1 in L^1_1. V2 - c^2 is in L^1_1(R_+), with c >= 0 and **c > 0 the main case**. No bound states. | Thm 2.1: direct problem, with \|L\| = 1 on [-c, c] (eqs. 2.1–2.3). Thm 2.2: V is determined by L on (0, inf), or by c, R on (c, inf) and \|T\| on (0, c). These are the Buslaev–Fomin / Cohen–Kappeler data. Thm 4.2: two-measurement uniqueness from {R1, \|L\|, \|L2\|} on k > c. **Section 5, eq. (5.2): L2 = L2^(0) · Π_j (k - a_j)/(k - ā_j)**, where the a_j are the zeros of L2 in C+. They are "symmetrically located with respect to the imaginary axis" and are "finite or countably infinite" in number. L2^(0) is the outer function with phase given by Hilbert-transform formula (5.3). The text then states: **"The zeros a_j cannot be determined from the values of \|L2\| on the real axis alone and must be evaluated using additional information."** It also says that for k in [0, c] the reflectivity reveals nothing except c (§2, before Thm 2.1). Strategies (i)–(v) are numerical extrapolations of the phase into (0, c). | Acknowledges the C+-zero ambiguity of \|L\| for step-like V, written in the k-plane. **No characterisation, no realisability theorem, no uniformising variable.** The ambiguity is sidestepped with a reference layer. (Conjugation bars in (5.2) were lost in extraction; the form above is my reconstruction of the standard Blaschke factor.) |
| **T. Aktosun & P. E. Sacks, "Phase recovery with nondecaying potentials", Inverse Problems 16 (2000) 821–838**, doi:10.1088/0266-5611/16/3/317; corrigendum IP 17 (2001) 364 (open PDF at fermat.uta.edu/published/ip16jun00.pdf) | FT | V - c^2 H in L^1_1, c >= 0. Bound states and exceptional potentials allowed. Unknown V2 supported in R_+. | Data (3.1) = {\|L\|, \|L2\|, V1}, i.e. with a known reference V1 ≠ 0. Thm 3.1: at most two V2. Thm 3.2: if there are two, then 1 - R1 L2 is a rational function with zeros and poles only on the imaginary axis (eq. 4.10). Thm 3.3: unique if there are no bound states. Prop. 4.1: L is analytic in C+ except for simple poles at bound states. Prop. 4.2: L on any interval determines V. §5: a quadrature continues L from (c, inf) into (0, c). | Reference-assisted only. Says nothing about \|L\| without a reference beyond the classical "phase and bound-state data are needed" (§1). |
| **T. J. Christiansen, "Resonances for steplike potentials: forward and inverse results", Trans. AMS 358 (2006) 2071–2089**, doi:10.1090/S0002-9947-05-03716-5, arXiv:math/0305335 | FT (arXiv v1) | V = V_+ for x > x_M, V = V_- for x < -x_M. V_+ ≠ V_-, with **V_+ < V_- assumed throughout**. V' compactly supported. | The resolvent continues to Ẑ, "the minimal Riemann surface on which (z-V_+)^{1/2} and (z-V_-)^{1/2} are single-valued", a **four-sheeted** cover. Sheet involutions ω_+, ω_-, ω_{+-} flip r_+, r_-, or both. Identities (5)–(13) hold on Ẑ, e.g. (6) R_-(ω_+(z)) R_-(z) = 1, (7) T_±(z) R_±(ω_∓(z)) = T_±(ω_∓(z)), (11) R_+(ω_-(z)) R_+(z) = 1. Thms 1.1–1.3 count resonances sheet by sheet. Lemmas 5.1–5.6 lead to **Thm 5.1: V_+, V_- and the resonance set determine V up to translation**, provided one of three criteria holds: (i) a point over V_+ is a resonance; (ii) V = V_β + p a priori; (iii) T_+(z0)/T_+(ω_-(z0)) > 0 at a point over V_+. Lemma 5.2 reconstructs \|R_-\| from T_-(z)T_-(ω_-(z)) through a quadratic in ρ = \|R_-\|. The only uniformisation is k = r_+(z) on the closure of the physical sheet. | **No.** The data are resonances, not \|R\|. There is no isoresonance characterisation (only the translation ambiguity is discussed) and no zero flipping. **Closest structural match**: identities (6), (7) and (11) are the sheet-involution relations. [my reading] In the variable w = k + k_b, the involution w → -k_c^2/w is (k, k_b) → (-k, k_b), i.e. the ω flipping the left-medium root. Applied to f = a e^{ikz} + b e^{-ikz} it gives b(w) = a(-k_c^2/w), which is identity (7) in uniformised form. (6)/(11) are the unimodularity of R on the total-reflection window, continued to Ẑ. |
| **I. Egorova, Z. Gladka, T. L. Lange, G. Teschl, "Inverse scattering theory for Schrödinger operators with steplike potentials", Zh. Mat. Fiz. Anal. Geom. 11 (2015) 123–158** (radon.mat.univie.ac.at/~gerald/ftp/articles/StepScat.pdf) | FT (intro and §2 skimmed; full text grepped) | q → c_± with m moments. | Necessary and sufficient conditions on the full scattering data (Thm 2.13 lists the necessary conditions). Marchenko approach. | No. A grep for phase/modulus/uniformisation found nothing phaseless. |
| Cohen & Kappeler, Indiana Univ. Math. J. 34 (1985) 127–180; Buslaev & Fomin, Vestnik LGU 17 (1962) | R (content as summarised in Aktosun–Sacks 2000 IP §2, eqs. 2.11–2.12, FT) | Steplike, finite moments. | V is determined by {L(k), k > 0} plus bound-state data, or by {R(k), k > c; \|T(k)\|, 0 < k < c} plus bound-state data. | No. |
| **I. Egorova & G. Teschl, "Reconstruction of the transmission coefficient for steplike finite-gap backgrounds", Oper. Matrices 3 (2009) 205–214** (ESI preprint 2053) | FT (§§1–3, Thm 3.3) | Jacobi operators, steplike quasi-periodic finite-gap backgrounds. | Thm 3.3: T_+ is reconstructed from R_+ and the eigenvalues by a Poisson–Jensen formula on the Riemann surface. This uses **\|T_+\|^2 on the doubly covered spectrum and arg R_+ on the singly covered part** (eqs. 3.13–3.15), where \|R_+\| = 1 and T_+/\bar T_+ = R_+. | No, but structurally informative. [my reading] The phase of R on the total-reflection window, exactly what \|r\| omits, is an input to reconstructing T = 1/a. So in the step-like case \|r\| does not fix a, unlike the equal-media case. |
| O. Bastille & A. Rybkin, Inverse Problems 28 (2012) 035001, arXiv:1107.3274 | R (abstract) | Steplike q known a priori on R_+. | Determinant formula for q on R_- from reflection data. | No (complex data). |
| P. E. Sacks, "Reconstruction of steplike potentials", Wave Motion 18 (1993) 21–30 | R (abstract snippet) | V = 0 on x < 0, V → c^2 >= 0, no bound states. | Numerical time-domain / impedance reconstruction. | Not determinable from the abstract; appears to use complex data. |
| T. Aktosun, J. Math. Phys. 40 (1999) 5289 ("steplike potentials"); J. Math. Phys. 41 (2000) (Darboux for steplike) | R (abstracts / ResearchGate snippets) | V → positive constant on the right. | Zero-energy limits and continuity of the scattering coefficients. Darboux transformation adding or removing bound states. | No. (Bound-state Darboux factors are another \|L\|-preserving freedom, but they leave the compact-support class.) |
| Nabiev, Saltan, Gürdal, Math. Methods Appl. Sci. 37 (2014); Bazargan, Dopov. NAN Ukr. 2008; Gladkaya 2014 | R (zbMATH) | Steplike, discontinuous coefficient. | Characterisation of full scattering data. | No. |

### 1b. Equal media (V_b = 0): the known zero-flip / isoresonance results

| Work | Ev. | What it proves |
|---|---|---|
| **E. Korotyaev, "Inverse resonance scattering on the real line", Inverse Problems 21 (2005) 325–341**, doi:10.1088/0266-5611/21/1/020 | R (zbMATH review Zbl 1074.34081 by V. G. Papanicolaou; no open copy found) | q real, integrable, supported in [0, 1]. (i) q → {zeros of the reflection coefficient} is 1-to-1 and onto. (ii) For q(1-x) = q(x), q → {bound states, resonances} is a bijection. (iii) In general, q → {bound states, resonances, sign sequence σ_n} is a bijection. This gives a complete characterisation of "isoresonance" potentials. The review does not mention \|r\| explicitly. |
| **E. Korotyaev & D. Mokeev, "Inverse resonance scattering for massless Dirac operators on the real line", arXiv:2009.07031; Asymptotic Anal. 132 (2023) 83–130** | FT | Class P_γ: q ∈ L^2 with **convex hull of supp q = [0, γ]**. Thm 2.1: q → b(·, q) is a homeomorphism P → B (Paley–Wiener class). Thm 2.2: q → (a, σ) is a bijection. Cor. 2.5: Iso(q_o) ↔ Σ(B). **Thm 2.6: q ∈ Iso(q_o) iff b(·, q) = b(·, q_o) P(k), with P(k) = e^{iφ} lim_r Π_{z_n ∈ G, \|z_n\| < r} (1 - k/z_n)(1 - k/z̄_n)^{-1}** over a non-real subsequence G of the zeros. The remark after it notes \|P\| = 1 on R, so \|r_±(k, q)\| = \|r_±(k, q_o)\| on R. Thm 2.9: a zero of b can be moved arbitrarily and the result stays in B. The introduction lists "step potentials [5]" (= Christiansen) among other unperturbed backgrounds and attributes the Schrödinger version of the methods to Korotyaev 2005. |
| E. Korotyaev, "Inverse resonance scattering for Jacobi operators", arXiv:0808.2805 | R (abstract) | Jacobi on Z with compactly supported (a - 1, b): the same two inverse problems with characterisation, plus the iso-resonance set. Equal background. Its spectral parameter λ = z + 1/z is the Joukowsky map. [my reading] That is the same algebraic form as k = (w + k_c^2/w)/2, but here it uniformises a single band rather than a step. |
| T. Aktosun, "Inverse scattering on the line with incomplete scattering data", arXiv:math-ph/0402021 (Contemp. Math.) | FT (abstract and introduction) | Compactly supported, square-integrable V with data R/T. A discrete set of potentials share the data, with L^2 norms related by bound-state energies. Equal media. |
| Bledsoe, Inverse Problems 28 (2012) 105003, arXiv:1201.1856 | R | Stability of the inverse resonance problem (zeros and poles of r in a disk). Equal media. |

### 1c. Phaseless (modulus-only) 1-D inverse scattering, general

| Work | Ev. | Setting / result | Different outer media? |
|---|---|---|---|
| M. V. Klibanov & P. E. Sacks, J. Math. Phys. 33 (1992) 3813–3821, doi:10.1063/1.529990 | R (zbMATH Zbl 0761.35111; described in Klibanov arXiv:1303.0923 §1.1–1.2, FT) | V supported on the half-line, data \|R_-(k)\|, "uniqueness theorems under certain conditions". Klibanov (1303.0923, §1.1) says the difficulty is zeros of r in C+, and that if r has no zeros in C+ it is determined by \|r\| (Prop. 4.2 of the KST 1995 survey). | Not stated in anything I could read. Appears to be the decaying case. Not verified. |
| Klibanov & Sacks, J. Comput. Phys. 112 (1994) 273 | R (zbMATH 0804.65084) | \|R\|^2 plus V on (0, ε), numerical. | No indication. |
| Klibanov, Sacks & Tikhonravov, "The phase retrieval problem", Inverse Problems 11 (1995) 1–28 (topical review); also "The phase problem in inverse scattering", Proc. UAB/GaTech 1994, 179–189 | R (zbMATH summaries) | Survey of phase retrieval for reflection coefficients and Fourier transforms on a half-line. | Unknown. Tikhonravov is a thin-film-optics author, so a substrate is plausible, but not verified. |
| A. V. Tikhonravov, M. V. Klibanov, I. V. Zuev, Inverse Problems 11 (1995) 251–270 | R | Numerical refractive-index profile from intensity reflectance, thin-film optics. | Optics (Helmholtz) setting. |
| K. V. Popov & A. V. Tikhonravov, Inverse Problems 13 (1997) 801–814; Comput. Math. Math. Phys. 36 (1996) 1625 ("New uniqueness classes … from its energy reflectance"); A. V. Tikhonravov, USSR Comp. Math. Math. Phys. 25 (1985) 77 ("Amplitude-phase properties of the spectral coefficients of laminar media"); Tikhonravov & Zuev, Mosc. Univ. Phys. Bull. 48 (1993) | R (zbMATH titles and summaries) | Optics of stratified media: amplitude-phase relations, uniqueness classes from energy reflectance. | Optical substrate, i.e. a different outer medium in the Helmholtz / impedance form. [my reading] At fixed angle with frequency as the variable, k_z ∝ ω in each medium, so there is **no square-root branch point and no total-reflection window**. Structurally this is the entire-function case, not the Schrödinger step. |
| R. G. Novikov, "Phaseless inverse scattering in the one-dimensional case", arXiv:1503.02159; Eurasian J. Math. Comput. Appl. 3 (2015) 63–69 | FT (§1) | v real, v ∈ L^1_1(R), v = 0 for x < 0 (decaying). \|s_21\|^2 alone is non-unique, e.g. translation, eqs. (1.8)–(1.9). Uniqueness with additional \|ψ^+(x, k)\|^2 at points x < 0. | **No** (decaying). |
| Z. T. Nazarchuk, R. O. Hryniv, A. T. Synyavskyy, Wave Motion 49 (2012) 719–736 | R (snippet) | Impedance-form Schrödinger, layered medium from the "modulus of the reflection coefficients" (plural, so probably reference-assisted). | Impedance form. Not checked. |
| Lung-Hui Chen, J. Math. Phys. (2026) doi:10.1063/5.0299809; J. Inverse Ill-Posed Probl. (2022) doi:10.1515/jiip-2021-0068 | R (Semantic Scholar abstracts) | Phaseless uniqueness with a known exterior layer; quotients of scattering coefficients. Both cite Korotyaev 2005. | Not indicated. |

### 1d. Resonance theory with nontrivial backgrounds (searched for inverse / isoresonance theorems)

| Work | Ev. | Note |
|---|---|---|
| M. Hitrik, CMP 208 (1999) 381–411 | R (abstract) | Super-exponentially decaying potentials, pole counting. No step-like content seen. |
| R. Froese, J. Differential Equations 137 (1997) 251–272 | R (abstract) | Resonance asymptotics, non-compact support, decaying. No step. |
| A. Iantchenko & E. Korotyaev, arXiv:1105.3397 | R (abstract) | Periodic Jacobi plus finitely supported perturbation. Bijection to scattering data; data from eigenvalues, resonances and zeros of R_- + 1. Band background, not step. |
| E. Korotyaev, arXiv:0710.2832, 0904.2871; Korotyaev & Schmidt arXiv:1107.2692 | R (abstracts) | Periodic plus compactly supported potentials (half-line and line). Forward results on resonances and antibound states. |
| B. M. Brown & R. Weikard, Inverse Problems 20 (2004), arXiv:math-ph/0306003 | R | Half-line, compactly supported perturbation of algebro-geometric potentials, uniqueness from Dirichlet eigenvalues plus resonances. |
| Marletta, Shterenberg & Weikard, CMP (2010), arXiv:0905.0171 | R | Half-line, compact support, stability. |
| V. Arrigoni, arXiv:2410.03374 | R | Perturbations of Pöschl–Teller. Zeros and poles of one reflection coefficient determine the perturbation. |
| S. Sottile, arXiv:2212.01075, 2312.14653, 2407.17580; de Hoop & Iantchenko, arXiv:2209.09998 | R | Love/Rayleigh seismic waves: half-line Robin problems, Jost functions on a Riemann surface. Not step-like on the line, not phaseless. |
| Isozaki & Korotyaev (2021); Korotyaev (2004, half line) | R | Half-line inverse resonance. |

### 1e. Applied (X-ray / neutron reflectometry) treatments of zeros with a substrate

These are physics-level and not rigorous, but they are the only places where zero flipping *with a
substrate* is actually carried out.

| Work | Ev. | Content |
|---|---|---|
| **K.-M. Zimmermann, PhD thesis, Dortmund 2005, "Advanced analysis techniques for X-ray reflectivities"** (OSTI 21269787, open) | FT (§§3.1–3.2.4) | Hilbert phase plus Blaschke product (eqs. 3.5–3.9, 3.23). With N pairs of non-real zeros there are 2^N profiles with equal \|r\|. §3.2.4 flips zeros in the *dynamical* theory with a Darboux-type transform, eq. (3.39), taken from G. Reiss (PhD thesis, FU Berlin 1995) and Reiss & Lipperheide (PRB 53 (1996) 8157). It notes that this is restricted to flipping LHP → UHP and needs the Hilbert profile. It cites Tikhonravov's spectral coefficients S1 = 1/T and S2 = R/T as "entire functions on C". [my reading] That is true only without a substrate step: with a substrate, 1/T has branch points at ±q_c. The thesis states (§3.1.2, end) that the kinematical results "may be obtained … within the dynamical scattering theory" without treating the branch point or the total-reflection window. |
| W. L. Clinton, PRB 48 (1993) 1 | R | Logarithmic dispersion relations. "Clinton criterion" for the absence of UHP zeros (quoted in Zimmermann §3.2.1). |
| G. Reiss & R. Lipperheide, PRB 53 (1996) 8157; Lipperheide, Reiss & Leeb, LNP 488 (1997) 64; Lipperheide et al., Physica B 234 (1997) 1117 | R | Marchenko inversion, phase from the log dispersion relation, ambiguities from zeros. Two-step inversion for samples on a thick substrate treated as a background potential (snippet). |
| K.-M. Zimmermann, M. Tolan et al., PRB 62 (2000) 10377; A. van der Lee, EPJB 13 (2000) 755; P. S. Pershan, PRE 50 (1994) 2369; Hohage, Giewekemeyer & Salditt, PRE 77 (2008) 051604 | R | Phase from a single reflectivity under prior knowledge. Experimental feasibility of phaseless inversion (critical film thickness for UHP zeros). Limits of uniqueness. Uniqueness conditions in the kinematic limit and for box models. |
| C. F. Majkrzak & N. F. Berk, PRB 58 (1998) 15416 | R | Exact phase by varying the fronting and backing media (reference method). |

### 1f. Function theory (item 4 of the brief)

| Work | Ev. | Note |
|---|---|---|
| Grohs, Koppensteiner, Rathmair, SIAM Rev. (2020), arXiv:1901.07911 | R (snippet) | 1-D compact-support Fourier phase retrieval: all solutions arise by flipping non-real zeros (Akutowicz, Walther, Hofstetter). |
| Jaming, Kellay, Perez, "Phase retrieval in spaces of analytic functions on the unit disk" | R (snippet) | Hardy or Nevanlinna functions without a singular part are fixed by the modulus on two circles. [my reading] Loosely analogous: in the w-plane, r is unimodular on \|w\| = k_c and \|r\| is known on the real axis. |
| Hardy spaces on finite Riemann surfaces (Widom, Hasumi, Fisher) | not searched in depth | [my reading] The surface here is genus 0 and w uniformises it, so the inner–outer factorisation is classical in w. The open part is not the function theory but **realisability** (a Paley–Wiener / Korotyaev-type characterisation in the step-like class). |

---

## 2. Verdict

**The modulus-only zero-flip characterisation for step-like potentials appears to be open, with partial
ingredients scattered across three literatures.**

What exists:
1. **The ambiguity has been recognised**, but not characterised. Aktosun & Sacks (SIAM J. Appl. Math.
   2000, §5, eq. 5.2, FT) write L2 for a potential tending to c^2 as an outer factor times a k-plane
   Blaschke product over its C+ zeros. They state explicitly that these zeros cannot be found from
   \|L2\| alone. They never ask which re-assignments of zeros are realised by admissible potentials;
   they remove the ambiguity with a reference layer (IP 2000 and SIAM 2000, FT).
2. **The resonance inverse problem for step-like potentials is partly solved** (Christiansen 2006,
   FT). Resonances plus V_± determine V up to translation under one of three criteria (Thm 5.1). There
   is no isoresonance set and no link to \|r\|.
3. **The equal-media characterisation is complete**: Korotyaev 2005 (R, via the zbMATH review) and
   Korotyaev–Mokeev Thm 2.6 for Dirac (FT). Flipping zeros of b by a Blaschke-type product P with
   \|P\| = 1 on R gives exactly the potentials with the same a, hence the same \|r\|, inside the class
   with fixed support hull.
4. **Applied reflectometry** (Zimmermann 2005 FT; Reiss–Lipperheide R; Clinton R) flips zeros with a
   substrate numerically. It treats the reflection coefficient as if it had the equal-media analytic
   structure and ignores the branch cut at \|q\| < q_c.

What I could not find anywhere:
- (a) A theorem saying which zero configurations of r (or b) are realised by step-like potentials with a
  compactly supported perturbation (in particular with the same support hull). There is no step-like
  analogue of Korotyaev's q → b homeomorphism (KM2020 Thm 2.1) or of KM2020 Thm 2.6.
- (b) Any use of the uniformising variable w = k + k_b for the step-like Schrödinger scattering problem.
  Christiansen uses k = r_+(z) and a four-sheeted surface. The KdV steplike literature reportedly uses a
  uniformisation κ (R, snippet; not checked), but for the Riemann–Hilbert asymptotics, not for an
  inverse problem.
- (c) Any statement identifying modulus-preserving changes of r with moving resonances on the sheet
  reached through the total-reflection window.

[my reading] Why the equal-media argument does not transfer directly:
- With equal media and no bound states, a is an outer function in C+ fixed by \|a\| = (1 - \|r\|^2)^{-1/2}
  on R. So iso-\|r\| equals isoresonance.
- In the step-like case, \|r\| = 1 on (0, k_c) and the boundary data that fix a there are the phase of
  r on the window. That is exactly what Egorova–Teschl (Thm 3.3, FT, Jacobi analogue) need as input to
  reconstruct T.
- So in the step-like case \|r\| does not fix a, and the iso-\|r\| set is genuinely larger than an
  isoresonance set. That is consistent with the brief's picture of resonances moving on the
  window-reached sheet.

## 3. Closest prior results and how they differ

1. **Aktosun & Sacks, SIAM J. Appl. Math. 60 (2000) §5 (FT).** Same physical class (V → c^2 on one
   side, unknown part on a half-line). They state the zero ambiguity of \|L\| in the k-plane.
   - They use a k-plane Blaschke product in C+. In the k-plane, the continuation of L into C- has a cut
     on [-c, c], so "flipping across the real axis" is only defined through \|k\| > c. They do not
     address the window or the second sheet.
   - There is no realisability or characterisation, no fixed-support statement, and no proof that a
     flipped L is the reflection coefficient of any admissible potential.
   - The goal is computational extrapolation; uniqueness comes from a reference layer.
2. **Christiansen, TAMS 358 (2006) (FT).** Same operator class (V' compactly supported, V_+ ≠ V_-),
   with the full Riemann-surface machinery: sheet involutions and identities (6), (7), (11). These are
   the exact counterparts of the brief's b(w) = a(-k_c^2/w) and of unimodularity on the window.
   - The data are resonances, not \|r\|. She proves uniqueness up to translation under criteria and
     does not describe the non-uniqueness set.
   - Uniformisation is only partial (k = r_+(z)); there is no w = k + k_b.
   - The proof stalls exactly at fixing T_-(z)T_-(ω_+(z)) (Lemma 5.4 discussion, "the sticking point").
     [my reading] This is the step-like counterpart of the sign data σ_n in Korotyaev 2005.
3. **Korotyaev 2005 (R) / Korotyaev–Mokeev 2020 Thm 2.6 (FT).** The target theorem, but for equal
   media (Schrödinger, resp. Dirac), where a and b are entire of exponential type. The step-like case
   loses entireness in k. In w, a and b are analytic on the w-plane minus 0, with an essential
   singularity at w = 0 from e^{ik_b L}-type factors [my reading, not checked against any paper]. So
   the Cartwright / Paley–Wiener characterisation behind their Thm 2.1 needs a new analogue.
4. **Egorova & Teschl, Oper. Matrices 3 (2009) Thm 3.3 (FT).** Jacobi, steplike finite-gap. It shows
   that the transmission coefficient needs arg R on the singly covered spectrum. This is the precise
   sense in which \|r\| loses information on the window. Full-data, not phaseless.
5. **Zimmermann 2005 thesis §3.2.4 (FT) and Reiss–Lipperheide 1996 (R).** Practical zero flipping in
   the dynamical theory, with a substrate present in the applications. Heuristic: it assumes
   S1 = 1/T and S2 = R/T entire, which fails with a substrate step.

---

## 4. Negative / null search log

Each row gives database: query → outcome. "No relevant hit" means nothing treating modulus-only data
for step-like / different-media potentials. For the zbMATH Open API (api.zbmath.org), HTTP 404
appeared on queries with zero hits; a few queries returned 502 (proxy) and were not retried. Treat
those as not run.

**WebSearch (general web)**
1. `phaseless inverse scattering steplike potential reflection coefficient modulus` (extended) → Aktosun–Sacks-related, Novikov, Teschl StepScat; summary explicitly: no source combines steplike + \|R\| only.
2. `Christiansen "Resonances for steplike potentials" Forum Mathematicum` → paper is TAMS 358 (2006), not Forum Math.
3. `Korotyaev "inverse resonance scattering" step potential OR steplike OR different asymptotics` → no Korotyaev steplike inverse paper.
4. `resonances Schrödinger operator "step-like" potential compactly supported perturbation inverse problem arXiv Korotyaev OR Iantchenko` (extended) → only Christiansen for steplike.
5. `Aktosun "On the Schrödinger equation with steplike potentials" J. Math. Phys. 1999` → found (direct theory).
6. `Aktosun Sacks "inverse problem on the line without phase information" Inverse Problems 1998` → found (decaying, reference).
7. `Aktosun Sacks "potential recovery" OR "phase recovery" reflectivity reference Inverse Problems 2000 nonuniqueness` → AS2000 IP and SIAM.
8. `Klibanov Sacks "phaseless inverse scattering and the phase problem in optics" 1992` → bibliographic only.
9. `Hitrik "Bounds on scattering poles in one dimension"…step potential` → abstract only: super-exponentially decaying, no step.
10. `"inverse resonance" OR "isoresonant" potential "half-line" "nonzero background" OR "constant background" OR "different limits" … uniformization` (extended) → no relevant hit.
11. `Sacks "Reconstruction of steplike potentials" Wave Motion 1993` → found (numerical, no phaseless indication).
12. `Clinton 1993 "phase determination … logarithmic dispersion relations" zeros substrate` → abstract only.
13. `Lipperheide Reiss Leeb Sofianos reflectometry substrate branch point zeros … nonuniqueness` → abstracts, no branch-point treatment visible.
14. `Reiss Lipperheide "Inversion and the phase problem in specular reflection"` → abstract only.
15. `Klibanov Sacks Tikhonravov "The phase retrieval problem" … layered medium substrate … zeros` → bibliographic only.
16. `Novikov "Phaseless inverse scattering in the one-dimensional case"` → found (decaying).
17. `Hohage Giewekemeyer Salditt reflectivity uniqueness … substrate zeros` → abstract only.
18. `Zimmermann Tolan "phase determination of x-ray reflection coefficients" … critical angle branch` → led to the open thesis (read FT).
19. `steplike potential "compactly supported" perturbation characterization scattering data "zeros of the reflection coefficient" Riemann surface` → no characterisation via zeros for steplike.
20. `phase retrieval reflectivity "total reflection" region … branch cut "critical" zeros Blaschke uniqueness neutron reflectometry substrate` → no rigorous treatment.
21. `steplike Schrödinger scattering uniformization variable "k + sqrt(k^2" OR Joukowsky OR uniformizing …` → no hit.
22. `Grunert OR Mikikits-Leitner OR Kotlyarov steplike KdV … uniformization Riemann-Hilbert` → only an RH-asymptotics uniformisation (snippet), no inverse or phaseless use.
23. `arXiv one-dimensional phaseless inverse scattering Schrödinger reflection coefficient modulus uniqueness 2018 2020 2022 …` (extended) → only Novikov 2015 and Klibanov 1303.0923 (pointing to the 1992 paper and Nazarchuk–Hryniv–Synyavskyy 2012).
24. `Hryniv Mykytyuk phaseless inverse scattering modulus of reflection coefficients …` → no phaseless steplike paper (their steplike-impedance work uses full data).
25. `Nazarchuk Hryniv Synyavskyy "Reconstruction of the impedance Schrödinger equation from the modulus …"` → bibliographic only.
26. `phase retrieval analytic function modulus on boundary "Riemann surface" OR two-sheeted OR "square-root branch point" inner factor …` (extended) → no hit for a branch-point / two-sheet phase-retrieval theory.
27. `"same reflectivity" OR "same modulus of the reflection coefficient" … substrate "total reflection" Darboux … zeros flipped` → only equal-media Darboux / zero papers (Ufa Math. J. 2016; Phys. Rev. C 66 (2002) phase-equivalent chains), not checked further.
28. `"homometric" reflectivity profiles substrate dynamical theory zeros … Pershan OR Lekner` → no hit.
29. `"resonances" "second sheet" "total reflection" Schrödinger step potential inverse problem modulus "antibound"` → no hit.
30. `Datchev resonances one dimension step OR "different constants" OR steplike` → no Datchev steplike paper.
31. `Froese "Asymptotic distribution of resonances in one dimension" step potential different limits` → no step content.
32. `Lekner reflection nonuniqueness … Physica B 1991` → no nonuniqueness theorem seen.
33. `Majkrzak Berk "variation of the surrounding media" … q less than critical` → reference methods only.
34. `Pershan 1994 "X-ray or neutron reflectivity: limitations …"` → abstract only.
35. `van der Lee "Experimental feasibility of phaseless inverse scattering methods …"` → abstract only.
36. `Aktosun "Darboux transformation for the Schrödinger equation with steplike potentials"` → abstract snippet only.

**zbMATH Open API**
- `steplike & phase` → 7 hits, none relevant.
- `steplike & modulus` → 1 hit, irrelevant.
- `step-like & reflection & modulus` → 0 (404).
- `steplike & reflectivity` → 0 (404).
- `phaseless & Schrödinger & line` → 3 hits: Novikov 2015 arXiv, a 2025 2-D paper, one masked 2022 entry.
- `"without phase" & reflection` → Aktosun–Sacks 1998 only relevant hit.
- `steplike & resonances` → Christiansen 2006; Egorova–Piorkowski–Teschl 2024 and Egorova–Michor 2021 (KdV/Toda asymptotics).
- `step-like & resonances` → Christiansen 2006 only relevant hit.
- `reflectivity & potential & phase` → nothing relevant.
- `"nondecaying potentials"` → Aktosun–Sacks IP 2000, SIAM 2000, corrigendum, plus unrelated 2-D work.
- `"steplike potential" & inverse` → Egorova et al. 2015, Nabiev et al. 2014, Bastille–Rybkin 2012, Efendiev 2026, Gladkaya 2014. All full-data.
- `"step-like potential" & inverse` → Alvarez-Romero & Lyubarskii (discrete multichannel), Christiansen, Bazargan.
- `"amplitude of the reflection coefficient"` → Klibanov–Sacks 1992 plus an unrelated hit.
- `"magnitude of the reflection coefficient"` → Aktosun–Sacks IP 2000 plus unrelated hits.
- `"isoresonance"` → Korotyaev 2005, Korotyaev–Mokeev 2023, Aldana 2010 (surfaces). No steplike.
- `"iso-resonance"` → Isozaki–Korotyaev 2021 (half-line / manifold).
- `"phase retrieval" & "reflection coefficient"` → one proceedings volume, irrelevant.
- `"inverse resonance" & steplike` → 0 (404).
- `"Joukowsky" & resonances` → 0 (404).
- `au:Tikhonravov` → 38 hits, all optics / thin films or phase-retrieval surveys. No Schrödinger step.
- `au:Lipperheide` → 8 hits. No rigorous substrate zero theorem.
- Not run (proxy 502 or 404): `"modulus of the reflection coefficient"` (502), `au:Klibanov & phase & ti:scattering` (502), `au:Sacks & phaseless`, `au:Aktosun & reflectivity`, `au:Aktosun & steplike`, `au:Novikov & phaseless & one-dimensional` (404, probably zero results under the author-field syntax).

**arXiv search (arxiv.org/search)**
- abstract: `steplike reflection coefficient` → 2 results (Bastille–Rybkin; Egorova–Michor–Teschl Jacobi). Neither phaseless.
- abstract: `reflectivity inverse scattering phase` (mathematics plus physics, 57 results; first 39 inspected) → only applied neural-network or reference papers. No step-like theorem.
- abstract: `"modulus of the reflection coefficient"` → 3 results, all wireless (RIS). Irrelevant.
- abstract: `phaseless one-dimensional` → 22 results. Only Novikov 2015 is 1-D Schrödinger (decaying).

**Citation chasing (Semantic Scholar API)**
- Citers of Korotyaev 2005 (87 listed) → inverse-resonance papers for Dirac, Jacobi, half-line, Stark, Pöschl–Teller, periodic backgrounds, plus Christiansen 2006 and two Lung-Hui Chen phaseless papers. **None treats a step-like modulus-only problem.**
- Citers of Christiansen 2006 (31 listed) → Love/Rayleigh waves, Jacobi half-lattice, Dirac, periodic perturbations, Stark, D'Ancona–Selberg dispersive estimate. **None phaseless.**
- Citers of Aktosun–Sacks SIAM 2000 (13) and IP 2000 (10) → neutron-reflectometry reference-layer papers, Bastille–Rybkin, Aktosun's steplike and Darboux papers, a Jacobi factorisation paper. **None treats \|L\| alone for c > 0.**
- Semantic Scholar keyword search was rate-limited (HTTP 429) for all six planned queries, so it was not used for keyword search.

**Not accessed (paywalled; R level at best):** Korotyaev 2005 full text; Klibanov–Sacks 1992; the KST 1995 review; Reiss–Lipperheide 1996; Clinton 1993; Pershan 1994; van der Lee 2000; Zimmermann et al. 2000; Popov–Tikhonravov 1996/97; Tikhonravov 1985; Nazarchuk–Hryniv–Synyavskyy 2012; Cohen–Kappeler 1985; Davies–Simon 1978 and Gesztesy–Nowell–Pötz 1997 (titles only, not examined). If any of these has a step-like modulus-only characterisation, this search missed it. The most plausible candidates for a hidden partial result are **Klibanov–Sacks–Tikhonravov 1995**, the **Popov–Tikhonravov 1996/1997** optics papers (substrate present, but probably without a branch point), and **Reiss's 1995 FU Berlin thesis**.

Returns were clearly diminishing by the end: the last ~15 queries produced no new relevant paper.
