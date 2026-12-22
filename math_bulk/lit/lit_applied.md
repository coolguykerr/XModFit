# Applied-literature search: does zero-flip non-uniqueness of |r| survive unequal outer media?

Compiled 2026-12-15. Research only, no code touched.

**Question.** Take psi'' + (k^2 - V(z)) psi = 0 with V = 0 for z < 0, V = V_b = k_c^2 > 0 for z > L, and an arbitrary film on [0, L]. Only |r(k)| is measured, and |r| = 1 for k < k_c. With equal outer media, or in the Born approximation, profiles with the same |r| come from flipping complex zeros of r across the real axis. Has anyone in the applied literature (reflectometry, thin-film optics, EE network/transmission-line synthesis, seismics, acoustics, QM) shown whether that exact dynamical ambiguity persists, changes, or disappears when the outer media differ?

**Evidence key** (used in every row and note):
- **FT**: I read the relevant section(s) of the full text myself (pdftotext or HTML). The section, equation and page are given.
- **FT-s**: full text read through a fetch-and-summarise tool that returned verbatim quotes. This is weaker than FT.
- **R**: only an abstract, search snippet, secondary citation or bibliographic record.
- **M**: from memory, not verified in this search.

---

## 1. Verdict

**Status: apparently open in the applied literature.** No applied source I found states and proves either answer for the exact (dynamical) problem with V_b != 0 and data |r| alone:

- (a) every zero flip of r yields another real film on the same substrate (persistence), or
- (b) the substrate, the k_c branch point or the total-reflection band removes or restricts the flips.

Nobody has constructed an exact dynamical homometric pair on a substrate, and nobody has proved that none exists. The closest rigorous treatment is Aktosun & Sacks (SIAM J. Appl. Math. 2000; Inverse Problems 2000). They set up exactly this steplike problem: analyticity of L(k) in C+, the Blaschke-type representation, and the statement that the zeros "cannot be determined from |L2| alone". But they assert that at the level of analytic-function representation, inside a reference-layer (two-measurement) programme. They never check whether a flipped candidate is a realizable reflection coefficient of a steplike potential.

**What the total-reflection region does, as stated with evidence:**
- It carries **no** phase information directly. Aktosun & Sacks 2000 SIAM §1–2 (FT); de Haan, van Well, Sacks, Adenwalla & Felcher 1995, final section (FT); Book & Kienzle 2020 (R).
- In principle the phase on (0, k_c) is fixed by analytic continuation from k > k_c (Aktosun & Sacks 2000, §2, §5). The data hole therefore costs nothing in principle, but nobody claims it adds a constraint.
- Structurally, on [-k_c, k_c] the reflection coefficient equals conj(T)/T, with T zero-free in C+ when there are no bound states (Aktosun & Sacks IP 2000, Eq. (2.7), FT). This is the only exact "substrate constraint" on r in the literature. Nobody has analysed whether it is compatible with Blaschke flips.

**Folk belief, and what backs it.** Practitioners widely hold that "dynamical effects near the critical edge remove (most of) the phase ambiguity", in two strengths:
- **Weak:** some phase information sits just above q_c. Pershan 1994, MRS Proc. 376 (R); Munteanu et al. 2024, citing Zhou & Chen 1995 (FT-s).
- **Strong:** van der Lee's lecture notes, §2.3 (FT): "The exact formulation, that of Parrat, contains only phase ambiguities within the resolution of the experiment."

Both strengths are supported only by worked examples. Born-approximation homometric partners of a film on a substrate (film/substrate swap, mirror image) give visibly different exact reflectivities between k_c and about 3 k_c (van der Lee §2.3, FT; Zimmermann thesis Fig. 2.9, FT; de Haan et al. 1995 Au roughness example, FT). That shows the *Born* partners are not *exact* partners. It does not show that no exact partner exists, because the exact partner of a given film, if it exists, is a different profile. **No proof backs the folk belief.**

The opposite belief also appears without proof: "the same results may be obtained … within the dynamical scattering theory" (Zimmermann thesis §3.1.2, FT; Zimmermann et al. PRB 2000, R). It factors R = R_F·F with R_F zero-free and flips zeros of F. That factorisation is kinematic, so applying it to the exact r is an assumption.

The reference-layer and surround-variation community (Majkrzak, Berk, Kirby, Leeb, Lipperheide, Masoudi) proceeds as if a single substrate does **not** fix the phase. A substrate is always present in their geometries, yet they require ≥ 2 measurements, and Kirby et al. 2012 cite "non-unique SLD profiles associated with single reflectivity data sets". This is practice, not a theorem about the single-substrate case.

**Analogues in other fields (closest proven results):**
- **Nondispersive layered media with unequal half-spaces** (seismic Goupillaud stacks; EE stepped-impedance and commensurate lines between unequal resistive terminations). The magnitude data fix the minimum-phase denominator but not the reflection numerator: "Since F(Z) is minimum-phase, then F(Z) may be calculated from its spectrum … However, we cannot get G from F" (Claerbout, FGDP 1976 §8-3, FT). Unequal *resistive* terminations therefore do **not** remove the zero choice.
- **EE broadband-matching theory with frequency-dependent loads** (Fano 1948, FT; Youla 1964, R). The zero/all-pass freedom of the reflection coefficient is **restricted** by interpolation (Taylor-coefficient) conditions at the load's transmission zeros.

In EE language the substrate half-space is a load that is purely reactive on a whole band (k < k_c) and has a branch point at k_c. That is outside the rational Fano–Youla theory. The analogy says such a load *can* restrict zero flips, but no EE source treats this load class. This is my inference (section 5), not a published result.

---

## 2. Table of relevant works

| # | Work | Ev. | Specific claim relevant to the question |
|---|---|---|---|
| 1 | T. Aktosun & P. E. Sacks, "Inversion of reflectivity data for nondecaying potentials", SIAM J. Appl. Math. 60 (2000) 1340–1356 | FT (§1, §2 Thms 2.1–2.2, §4 opening, §5 Eqs. (5.2)–(5.3)) | The exact steplike setting: V2 supported in R+, V2 → c^2 > 0. L2 analytic in C+ (Thm 2.1). "For k ∈ [0,c) the extra measurements provide no additional information about the phase" (§1). Eq. (5.2): L2 = L2^(0) Π (Blaschke factors over zeros a_j ∈ C+, symmetric about the imaginary axis, finitely or countably many). Eq. (5.3): Hilbert-type formula for L2^(0) from log\|L2\| on R. "The zeros a_j cannot be determined from the values of \|L2\| on the real axis alone" (§5). Thm 2.2: V determined by (i) L(k), k ∈ (0,∞), or (ii) c, R(k) for k > c and \|T(k)\| on (0,c). Two reflectivity measurements (with a known front layer) suffice for uniqueness (§4). **No discussion of whether L2·B is realizable for a steplike potential.** |
| 2 | T. Aktosun & P. E. Sacks, "Phase recovery with nondecaying potentials", Inverse Problems 16 (2000) 821–838 | FT (abstract, §1, §2 Eqs. (2.3)–(2.9); results lines on "at most two candidates") | Same setting, with bound states and exceptional cases allowed. Eq. (2.6): 1 − \|L\|^2 ∝ (κ/k)\|T\|^2 on R∖[−c,c]. **Eq. (2.7): L(k) = conj(T(k))/T(k) on [−c,c].** c = sup{k : \|L(t)\| = 1, 0 ≤ t ≤ k}. With a known front layer and two reflectivities: at most two potentials, uniqueness without bound states. Still a reference-layer problem. |
| 3 | V. O. de Haan, A. A. van Well, P. E. Sacks, S. Adenwalla & G. P. Felcher, "Toward the solution of the inverse problem in neutron reflectometry", ANL report 1995 (OSTI 510293; submitted to Physica B) | FT (intro, §2, closing section) | "If the phase is not known … in general the solution is not unique." Example: 25 nm Au, roughness on interface 1 vs 2 gives identical \|r\| (free film, no substrate contrast). For distinct limits with V(+∞) > V(−∞): "R(q) = 1 whenever V(−∞) < q² < V(+∞), thus there can be no information in this data. The three circles must coincide in this range. We are working on a method for filling in the missing small-q phase data." For V(+∞) < V(−∞) (incidence through the substrate), complex r above q_c is "not in principle adequate" (refs to Sacks/Cohen–Kappeler). |
| 4 | K.-M. Zimmermann, "Advanced analysis techniques for x-ray reflectivities", PhD thesis, TU Dortmund 2006 (doi 10.17877/de290r-26) | FT (§2.5, §3.1–3.2.2, "Support in the half line") | Phase problem stated as the choice of sign of Im a_j. R = R_F·F with R_F "an analytic function with no zeros in the UHP"; flips are done on F (kinematic), Eq. (3.32). §3.1.2: "the same results may be obtained … within the dynamical scattering theory" (asserted, not proved). Single layer on substrate, kinematic zeros: Eqs. (3.25)–(3.30). "The above discussion is also valid within the dynamical scattering theory except for the case ρ1/ρ0 > 1", where van der Lee 2000 found zeros in the UHP when d > d_crit (phenomenological). Fig. 2.9: Born-identical profiles differ at low q "due to dynamical scattering effects". For dynamical compact-support counting it defers to Klibanov–Sacks–Tikhonravov 1995. |
| 5 | K.-M. Zimmermann, M. Tolan, R. Weber, J. Stettner, A. K. Doerr & W. Press, "Phase determination of x-ray reflection coefficients", PRB 62 (2000) 10377 | R (abstract) | "Complex calculus guarantees that the so-called 'phase problem' is relaxed for certain situations"; reconstruction from a single measurement plus prior knowledge. |
| 6 | A. van der Lee, "Grazing incidence specular reflectivity: theory and experiment", lecture notes (hosted for AFC Reflecto 2018 school; text appears c. 2000s) | FT (§2.3 pp. 29–30; §3.3.3; §4.5.2.9) | **Strongest folk claim:** "the BA contains phase ambiguities that do not allow to discriminate between SP's that are widely different … The exact formulation, that of Parrat, contains only phase ambiguities within the resolution of the experiment." Example: single layer on substrate, four Born-equivalent SLD sets (swap/sign of ρ1, ρ2). "For wave numbers between kc and about 3kc the reflectivity is different and this permits to differentiate between the four different cases." Difference shrinks for thin layers. LDR zero-free conditions (4.12)–(4.13), plus d < d_crit when ρ_f < ρ_s (refined "for the dynamical case" by van der Lee EPJB 2000). |
| 7 | A. van der Lee, Eur. Phys. J. B 13 (2000) 755; Physica B 283 (2000) 4 ("Practical aspects…") | R (via #4 and #6) | Numerical, dynamical zero-location criterion with substrate: d_crit. Not a uniqueness theorem. |
| 8 | W. L. Clinton, "Phase determination in x-ray and neutron reflectivity using logarithmic dispersion relations", PRB 48 (1993) 1 | R (abstract; criterion via #4, #6) | Log-dispersion phase for F(q) with R = R_F\|F\|^2 (kinematic, Fresnel-normalised). Zero-free criterion ρ0 > Σ\|Δρ_j\|. |
| 9 | G. Reiss & R. Lipperheide, "Inversion and the phase problem in specular reflection", PRB 53 (1996) 8157 | R (abstract) | Marchenko inversion. Phase from a logarithmic dispersion relation; "the remaining ambiguities to be resolved by phase measurements are analyzed." Full text not obtained, so how it handles the substrate branch point is unknown. |
| 10 | R. Lipperheide, G. Reiss, H. Leeb & S. A. Sofianos, "Aspects of the inverse scattering problem in neutron specular reflection", Physica B 221 (1996) 514 | R (search-snippet abstract) | Two-step Marchenko inversion for samples on a thick substrate, with the substrate as a background potential. Phase problem for complex potentials; wave-number cut-off. |
| 11 | R. Lipperheide, J. Kasper, H. Leeb & G. Reiss, "The phase problem in neutron reflection", Physica B 234–236 (1997) 1117 | R (snippet) | "A dispersion relation reduces the phase problem to knowing the zeroes of the reflection coefficient for Im q > 0." Tested the uniqueness of a liquid-gallium surface analysis (vacuum/liquid Ga, i.e. **unequal media**) by finding "dominant zeros". Unknown whether the zeros were taken in the exact r or the Fresnel-normalised F. |
| 12 | R. Lipperheide, G. Reiss, H. Leeb, H. Fiedeldey & S. A. Sofianos, PRB 51 (1995) 11032; Fiedeldey et al., Phys. Lett. A 170 (1992) 347; Leeb, Lipperheide & Reiss, JPSJ 65 Suppl. A (1996) 138 | R | Group background: Marchenko inversion, reference-layer phase proposals, thin-reference-layer condition. |
| 13 | C. F. Majkrzak & N. F. Berk, PRB 52 (1995) 10827; PRB 58 (1998) 15416 (erratum PRB 60 16211) | R (abstracts) | Exact phase from three reference-layer values (1995), or from varying fronting/backing SLD (1998), "valid even in the dynamical regime". Varying the substrate is used as a *reference*, which implies one substrate is insufficient. |
| 14 | N. F. Berk & C. F. Majkrzak, JPSJ 65 Suppl. A (1996) 107 | R (OSTI abstract) | Symmetric compact free films: the phase of r follows from the phase of t (zero-free), so one reflectivity suffices. Equal-media construct, not applicable on a substrate. |
| 15 | B. J. Kirby, P. A. Kienzle, B. B. Maranville, N. F. Berk, J. Krycka, F. Heinrich & C. F. Majkrzak, Curr. Opin. Colloid Interface Sci. 17 (2012) 44 | FT (§1) | "Some examples of non-unique SLD profiles associated with single reflectivity data sets are presented in [27–29]" (Berk–Majkrzak 1995; Zimmermann et al. 2000; Majkrzak–Berk 2003). Uniqueness claimed only with reference media. |
| 16 | C. F. Majkrzak, NXS 2012 lecture slides (ORNL) | FT (slides) | "Ambiguous SLD profiles from reflected intensities"; "mathematically unique solutions are thus far only possible in one dimension and for non-absorbing potentials of finite extent" (with phase). |
| 17 | H. Leeb, H. Grötz, J. Kasper & R. Lipperheide, PRB 63 (2001) 045414 (arXiv cond-mat/0005246) | FT-s | Polarisation-based reference method "works also in the total reflection regime". Substrate enters only via the reference-plus-substrate reflection ρ_L. No analytic-structure discussion. |
| 18 | S. F. Masoudi & A. Pazirandeh, J. Phys.: Condens. Matter 17 (2005) 475 (arXiv cond-mat/0405456); Masoudi, Pazirandeh & Jafari arXiv cond-mat/0402541 | FT (introductions) | Restates: dispersion relation misses UHP zeros, "the phase problem reduces [to] determining these zeros". Standard non-uniqueness example is the mirror image of a **free-standing** film. Backing-variation methods assume a semi-infinite substrate. |
| 19 | A. Book & P. A. Kienzle, "Retrieval of the complex reflection coefficient below the critical edge for neutron reflectometry", Physica B 588 (2020) 412181 | R (abstract fragments) | Reference methods give r only above the edge. "Without the information below the critical edge, inverting the reflection … is futile." Fixed-point algorithm reconstructs r below the edge from r above it plus the film thickness. The total-reflection region is a data hole to fill, not a constraint. |
| 20 | P. S. Pershan, PRE 50 (1994) 2369; Pershan, MRS Proc. 376 (1994) 157 | R | PRE: "conditions under which uniqueness is, and is not, possible without some external … information." MRS: "a range of small angles just beyond the critical angle for which the reflectivity contains information on the phase of the surface scattering amplitude" (asymmetry of the density gradient). |
| 21 | V. Munteanu et al., J. Appl. Cryst. 57 (2024) 456 (arXiv 2307.05364) | FT-s (§II.1) | Born-identical classes. Multiple scattering: "some information about the phase can be recovered in the low [q region]" [citing Zhou & Chen 1995], yet "the difference between reflectivity curves can still become vanishingly small" [citing Pershan]. |
| 22 | X.-L. Zhou & S.-H. Chen, Phys. Rep. 257 (1995) 223; PRE 47 (1993) 3174 | R | Cited (by #21) for phase information in the low-q dynamical region. PRE 1993 reconstructs "a film on top of a known substrate" from reflectivity. No uniqueness theorem known to me. |
| 23 | T. Hohage, K. Giewekemeyer & T. Salditt, PRE 77 (2008) 051604 | R (abstract) | Uniqueness conditions only in the kinematic limit and for box models with Gaussian roughness. |
| 24 | D. Bessis & G. A. Mezincescu, Microelectron. J. 30 (1999) 953 (arXiv cond-mat/9903445) | FT (§II.A, Eqs. (2.3)–(2.13)) | Exact Schrödinger theory, **equal** (decaying) asymptotics. "Reflectance-preserving transformations": zero flips R± → (k−α)(k+α*)/((k−α*)(k+α))·R± with T unchanged (Eqs. (2.5)–(2.7)); bound-state insertion (2.3)–(2.4). The exact equal-media version of the flip family. |
| 25 | O. Bastille & A. Rybkin, Inverse Problems 28 (2012) 035001 (arXiv 1107.3274) | FT (intro) | Steplike potential partly known on R+ (with phase). Intro notes that for steplike potentials the reflection coefficient alone does not fix the potential, and points to neutron reflectometry. Not phaseless. |
| 26 | R. G. Novikov, Eurasian J. Math. Comput. Appl. 3 (2015) 63 (arXiv 1503.02159) | R | 1-D half-line potential. Phaseless data are near-field interference \|ψ\|² at points x < 0, not \|r\|. Not our data model. |
| 27 | M. V. Klibanov & P. E. Sacks, J. Math. Phys. 33 (1992) 3813; J. Comput. Phys. 112 (1994) 273; Klibanov, Sacks & Tikhonravov, Inverse Problems 11 (1995) 1; Tikhonravov, Klibanov & Zuev, Inverse Problems 11 (1995) 251 | R | Phaseless 1-D inverse scattering: ambiguity tied to C+ zeros of r; "a small amount of extra information about the potential can resolve the ambiguity" (1994 abstract). Thin-film optics (film on substrate, normal incidence) studied numerically (1995). Whether the substrate case is treated analytically was not verified. |
| 28 | R. M. Fano, "Theoretical limitations on the broadband matching of arbitrary impedances", MIT RLE TR-41 (1948) | FT (pp. 4, ~30–37) | "A two-terminal-pair reactive network is completely specified by either reflection coefficient, apart from an arbitrary all-pass phase-shift network connected in cascade at the opposite terminals." Realizability: at each load transmission zero, a fixed number of Taylor coefficients of ln(1/ρ) "must be equal to the corresponding coefficients for ln 1/ρ2 … independent of N''." **Zero/all-pass freedom of ρ is constrained by the load.** |
| 29 | D. C. Youla, "A new theory of broad-band matching", IEEE Trans. Circuit Theory CT-11 (1964) 30 | R (secondary) | Interpolation conditions ρ(s_i) = A(s_i) at load transmission zeros (rational loads). |
| 30 | J. F. Claerbout, Fundamentals of Geophysical Data Processing (1976), Ch. 8 §8-3/8-4 | FT (§8-3 text around Eq. (8-3-7), Fig. 8-9) | Stack "sandwiched in between two halfspaces" (arbitrary impedances). (8-3-7): \|F\|² − \|G\|² = const. "Since F(Z) is minimum-phase, then F(Z) may be calculated from its spectrum … However, we cannot get G from F." Magnitude data leave the numerator undetermined, **with unequal half-spaces** (nondispersive). |
| 31 | H. J. Riblet, "General synthesis of quarter-wave impedance transformers", IRE Trans. MTT 5 (1957) 36; R. E. Collin 1955 | R | Stepped transformers between **unequal** terminations designed from a prescribed insertion-loss (\|Γ\|²) function, Darlington-style, via Richards. Root selection gives the realization; I did not obtain an explicit count of alternative solutions. |
| 32 | Darlington-synthesis chapter, Springer 2025 (978-3-031-80987-3, ch. 1) | R (snippet) | LHP zeros of ρ give a minimum-phase impedance; RHP zeros give "the second solution for the terminal resistance". The zero choice can change the termination ratio, so knowing the termination excludes some choices. |
| 33 | B. Gralak, M. Lequime, M. Zerrad & C. Amra, JOSA A 32 (2015) 456 (arXiv 1401.0461); R. Grosse & V. Offermann, Appl. Phys. A 52 (1991) 138 | R | KK/log-Hilbert for multilayers on substrates at fixed angle. Zeros of r in the physical half-plane need extra terms. No uniqueness result for the substrate case. |
| 34 | Sossi (1974); B. Verly & J. A. Dobrowolski (Appl. Opt. 1990, 1996) | R | Fourier synthesis of index profiles on substrates: the phase of Q(σ) is a free parameter that does not affect the (approximate) spectral performance. Approximate (kinematic-like) evidence of a phase freedom with unequal media. |
| 35 | J. Schroeter & M. M. Sondhi, IEEE Trans. Speech Audio Proc. 2 (1994) 133; Sondhi & Gopinath, JASA 49 (1971) 1867 | R | Vocal tract (unequal glottis/lip terminations): impulse response or impedance gives a unique area function; spectral magnitude does not ("more than one tract geometry might produce the same speech spectrum"). |
| 36 | Z. T. Nazarchuk, R. Hryniv & A. Synyavskyy, Radiophys. Radioastron. 3 (2012) | R | Layered dielectric from \|transmission\| at normal incidence: "a reason for nonuniqueness … is explained"; fixed by a second measurement with a reference slab. |
| 37 | P. E. Sacks, "Reconstruction of steplike potentials", Wave Motion 18 (1993) 21; T. Aktosun, J. Math. Phys. 40 (1999) 5289; Cohen & Kappeler, Indiana Univ. Math. J. 34 (1985) 127 | R / M | Steplike direct and inverse theory **with phase**. Cohen–Kappeler gives the characterization of steplike scattering data (M). That characterization is what a "flipped" L would have to satisfy. |
| 38 | E. M. Hofstetter, IEEE Trans. IT 10 (1964) 119; Burge, Fiddy, Greenaway & Ross, Proc. R. Soc. A 350 (1976) 191; J. S. Toll, Phys. Rev. 104 (1956) 1760 | M (bibliographic verified) | Classic 1-D finite-support zero-flip enumeration (2^N) and causality/log-dispersion foundations. All are equal-media or Fourier-transform settings. |

---

## 3. Notes on the key works

### 3.1 Aktosun & Sacks, SIAM J. Appl. Math. 60 (2000) 1340 — FT

The closest rigorous paper. Setting (§1, Eqs. (1.1)–(1.3)):
- V = V1 + V2, with V1 supported in R− (known front layer) and V2 − c^2 ∈ L^1_1(R+).
- κ = sqrt(k^2 − c^2), branch with Im κ ≥ 0.
- No bound states; generic case. The authors note that "most physical applications in materials science correspond to the case c > 0".

Key statements, verbatim:
- §1: "the most important difference is that for k ∈ [0, c) the extra measurements provide no additional information about the phase of the reflection coefficient. Since this set of phase data is eventually needed for the recovery of V2, it must be inferred in some other way."
- §2: "In the nondecaying case, we have \|L2\| ≡ 1 and \|L\| ≡ 1 for k ∈ [0, c] no matter what V1 is; hence, except for revealing the value of c, the scattering data for small k cannot contain any information about V2 … As a theoretical matter we can overcome this obstacle by an analytic continuation argument."
- Thm 2.1: T, k/T, R1 and L2 are analytic in C+. Eq. (2.1) relates L to T on [−c,c]; the extraction is garbled, but the IP 2000 Eq. (2.7) gives L = conj(T)/T there. R(0) = L(0) = −1.
- Thm 2.2 (inverse problem; refs Buslaev–Fomin, Cohen–Kappeler): V is uniquely determined by (i) L(k) for k ∈ (0, +∞), or (ii) c, R(k) for k ∈ (c, +∞) and \|T(k)\| for k ∈ (0, c).
- §4: F := 1 − R1 L2 "has no zeros in C+, whereas this is in general not true for L2."
- §5, Eq. (5.2): L2(k) = L2^(0)(k) Π_j (Blaschke factor in a_j). "Here a_j are complex constants in C+ corresponding to the zeros of L2 in C+ and are symmetrically located with respect to the imaginary axis; the number of such zeros is either finite or countably infinite." Eq. (5.3) gives L2^(0) from log\|L2\| on R; note log\|L2\| = 0 on (−c, c).
- "The zeros a_j cannot be determined from the values of \|L2\| on the real axis alone and must be evaluated using additional information." Options (i)–(v) follow, e.g. (ii) "Approximate L2 by L2^(0) for k ∈ (0, c) … exact if L2 has no zeros in C+."

**Reading.** This is the only place where the Blaschke structure of the steplike reflection coefficient is written down. The statement about the zeros is made inside a two-measurement programme, where L2 is already known on k > c and only (0, c) must be filled. It is not a single-measurement non-uniqueness theorem. The paper also never asks whether multiplying a genuine steplike L2 by a Blaschke factor gives the reflection coefficient of some other steplike potential, i.e. whether L2·B meets the Cohen–Kappeler characterization, including the coupling (2.7) on [−c,c].

### 3.2 Aktosun & Sacks, Inverse Problems 16 (2000) 821 — FT

- §2, Eq. (2.3): κ maps C+ into itself.
- Eq. (2.6): on R∖[−c,c], 1 − \|L\|^2 equals (κ/k)\|T_l\|^2 and is nonzero.
- Eq. (2.7): L(k) = conj(T_l(k))/T_l(k) on [−c, c] (the asterisk is lost in extraction; consistent with L(0) = −1 and T vanishing linearly at k = 0).
- "c = sup{k ≥ 0 : \|L(t)\| = 1, 0 ≤ t ≤ k}": the critical edge reveals c.
- Main result (two-measurement data, steplike, bound states allowed): at most two potentials; unique without bound states. For a.e. k ∉ [−c,c], R1·L2 is determined up to the sign of its imaginary part.

**Reading.** Eq. (2.7) is the exact substrate constraint. On the total-reflection band the phase of L equals −2 arg T, and T is zero-free in C+ when there are no bound states. A Blaschke flip of L must be matched by a new T' that is zero-free in C+, has the same \|T'\| on \|k\| > c (fixed by (2.6) since \|L'\| = \|L\|) and satisfies arg T' = −½ arg(L·B) on (−c, c). Whether such a T' always exists, with the right behaviour at k = 0 and k = ±c, is the precise point where an answer would have to come from. No applied paper addresses it.

### 3.3 de Haan, van Well, Sacks, Adenwalla & Felcher, ANL 1995 report — FT

Closing section, verbatim from the OCR-cleaned text:

"for more realistic application to neutron or x-ray reflectometry, it is necessary to allow potentials having distinct limits at ±∞ … one must consider separately the two cases V(+∞) > V(−∞) and V(+∞) < V(−∞) … The first case … is somewhat simpler because knowledge of r for all q in principle suffices to determine the potential uniquely. The three circle method may still be adapted to recover the phase information, but only for q² > V(+∞). The reason for this is that R(q) = 1 whenever V(−∞) < q² < V(+∞), thus there can be no information in this data … We are working on a method for filling in the missing small-q phase data. … The remaining case when V(+∞) < V(−∞) will need a different idea, because even if phase information is available, the complex reflection coefficient r(q) for q² > V(−∞) is not in principle adequate to uniquely determine the potential."

The same report (§2) shows two gold films, with roughness placed on interface 1 vs interface 2 ("Au01" vs "Au10"), giving identical \|r\|. The geometry is fronting = backing (a free film), so it is an equal-media homometric pair.

### 3.4 Zimmermann thesis (2006) — FT

- §3.1.2: R(q) = R_F(q) F(q), with R_F "an analytic function with no zeros in the UHP. Finally it should be mentioned that the same results may be obtained for the reflection coefficient R(q) within the dynamical scattering theory." No proof.
- §3.2.2, Eq. (3.32): F = F0 · Π (q − a_j*)/(q − a_j). "If we have N pairs of zeros (a_j, −a_j*) … then there exist 2^N combinations, all of which have structure factors with the same modulus." This is kinematic, with the substrate absorbed in R_F.
- On compact vs half-line support: "The above discussion is also valid for the case of dynamical scattering when considering the impulse response function g(t) = FT{R(q_z)} instead of ρ'(z). A detailed discussion is given in Ref. [73]" (Klibanov, Sacks & Tikhonravov 1995).
- §3.2.1, single layer on a substrate: "The above discussion is also valid within the dynamical scattering theory except for the case ρ1/ρ0 > 1. For this case it was found [161 = van der Lee EPJB 2000], that zeros appear in the UHP whenever d > d_crit".
- §2.5, Fig. 2.9: two profiles with Born-identical reflectivities "differ at small q_z-values … due to dynamical scattering effects".

### 3.5 van der Lee lecture notes — FT

The single most explicit statement of the folk belief (quoted in table row 6). The supporting argument is one Born example (single layer on substrate, Eq. (2.63)–(2.64)), whose four Born-equivalent variants separate dynamically between k_c and about 3 k_c. Note that two of the four variants (sign changes) also change the substrate SLD, which the dynamical k_c pins directly. Only the swap ρ1 ↔ ρ2 keeps the substrate and is the genuine zero-flip analogue. Elsewhere (§4.5.2.9) the notes concede that LDR phase retrieval "cannot give an unambiguously unique SP".

### 3.6 Fano 1948 (EE) — FT

The general network-theory statement (pp. 4 and 37): a lossless two-port is fixed by its reflection coefficient up to an all-pass section at the far port. For matching to a load ρ2, the realizability conditions (p. ~31) are: "all the zeros of t2 which lie in the right half-plane or on the imaginary axis must appear as zeros of t1 … Moreover a certain number of coefficients of the Taylor series for ln 1/ρ1 about each of the zeros of transmission must be equal to the corresponding coefficients for ln 1/ρ2 … independent of N''."

So when the load (here: the substrate) has transmission zeros, multiplying ρ1 by a Blaschke factor changes those Taylor coefficients and can make ρ1 unrealizable. The load restricts the zero flips. With a constant resistive load (unequal but frequency-independent terminations) there are no such zeros, and the freedom is complete up to the termination-ratio choice.

### 3.7 Claerbout FGDP Ch. 8 (seismics) — FT

§8-3, Fig. 8-9: "a stack of layers be sandwiched in between two halfspaces". Eq. (8-3-7) gives \|F_k\|² − \|G_k\|² = Π(1 − c_k²), a constant. "Since F(Z) is minimum-phase, then F(Z) may be calculated from its spectrum F(Z)F(1/Z) … However, we cannot get G from F."

**My inference** (not stated by Claerbout): \|R\| fixes \|F\| hence F, and \|G\|² = \|F\|² − const fixes G only up to spectral-factor zero choice. The Goupillaud zero-flip ambiguity therefore persists with unequal half-spaces in the nondispersive (normal-incidence, all-propagating) case. That case has no total-reflection band and no branch point.

---

## 4. Closest prior results, ranked by closeness to the actual question

1. **Aktosun & Sacks 2000 (SIAM + IP)** (#1, #2). Exact steplike Schrödinger framework, Blaschke representation of L in C+, the total-reflection band carries no data, and the exact coupling L = conj(T)/T on [−c,c]. Asserts the zeros are not determined by \|L\| "alone", but proves uniqueness only with a reference layer, and never tests realizability of flipped candidates. This is the right framework in which the question would be settled.
2. **de Haan, van Well, Sacks et al. 1995** (#3). Explicit treatment of distinct limits at ±∞ (total reflection = no data; incidence-through-substrate case is worse). Also reference-layer based.
3. **Zimmermann 2006 / Zimmermann et al. 2000; van der Lee 2000; Clinton 1993** (#4–#8). Substrate case handled kinematically via R = R_F·F, with only numerical dynamical zero-location criteria. The "dynamical case is the same" claim is unproven.
4. **Fano 1948 / Youla 1964** (#28, #29). Proven, in a different field: frequency-dependent loads with transmission zeros constrain the all-pass/zero freedom of the input reflection coefficient. This is the only proven mechanism I found by which a "termination" removes or restricts zero flips. Rational loads only.
5. **Claerbout 1976; Riblet 1957** (#30, #31). Proven or standard: unequal *nondispersive* half-spaces or terminations leave the zero choice of the reflection numerator open.
6. **Bessis & Mezincescu 1999** (#24). Exact reflectance-preserving zero-flip transformations for equal asymptotics. The template one would try to generalise to steplike potentials.

---

## 5. What the question reduces to (my analysis, not from the literature)

Combining #1, #2 and #28 (all FT):

- In the steplike case, L(k) is analytic and bounded by 1 in C+. On (−c, c) it is unimodular and equals conj(T)/T, where T is analytic, zero-free in C+ (no bound states), vanishes linearly at k = 0, and has \|T\|² fixed by \|L\| on \|k\| > c (IP 2000, Eq. (2.6)).
- Candidate partners are L' = L·B with B a Blaschke product over flipped C+ zeros. In the steplike case the zeros of L are symmetric about the imaginary axis (#1, Eq. (5.2)).
- L' is admissible iff it satisfies the Cohen–Kappeler characterization of steplike left reflection coefficients. In particular, a T' must exist with \|T'\| = \|T\| on \|k\| > c, zero-free analytic in C+, and conj(T')/T' = L·B on (−c, c). Then Thm 2.2(i) gives a unique V'. One would also need V' to equal c² beyond some finite L', i.e. compact support of the film.
- In EE terms this is a Fano/Youla realizability problem for a load that is purely reactive on a whole band (k < k_c) with a branch point at k_c. Fano's rational-load conditions suggest a restriction is possible, but this load class is not treated anywhere I found.

So the applied literature supplies every ingredient, plus a folk belief in each direction, but not the answer.

---

## 6. Negative search log

All searches run 2026-12-15. "Nothing" means nothing addressing the unequal-media exact zero-flip question; generic hits were discarded.

| Query (abbreviated) | Database | Result |
|---|---|---|
| neutron reflectivity phase problem zeros reflection coefficient upper half plane substrate uniqueness | WebSearch (extended) | Lipperheide 1997, Masoudi 2005, Aktosun–Sacks IP 2000. No substrate-fixes-zeros statement. |
| Lipperheide Reiss Leeb Fiedeldey Sofianos reflectivity phase determination reference layer | WebSearch | Group papers (abstracts only). |
| Clinton 1993 PRB logarithmic dispersion | WebSearch | Abstract only; full text paywalled (link.aps.org returned HTML). |
| "Retrieval of phase information in neutron reflectometry" / "Inversion and the phase problem…" / "Inversion of reflectivity data for nondecaying potentials" / "Exact determination of the phase…" / "phase problem neutron reflection zeros" | OpenAlex search | Located #1, #3, #5, #9–#13. Semantic Scholar API returned 429 (rate-limited) for all queries. |
| abstracts by DOI: PRB 53 8157, 51 11032, 48 1, 52 10827, 58 15416, 52 10831, 62 10377; Physica B 221 514; 234 1117; EPJB 13 755; IP 11 1 | OpenAlex | Abstracts for #5, #8, #9, #12, #13 only. Others have no abstract in OpenAlex. |
| Reiss Lipperheide abstract zeros substrate | WebSearch | No full text. |
| van der Lee "Experimental feasibility of phaseless inverse scattering…" critical thickness | WebSearch | Paywalled; found lecture notes (#6). |
| Tikhonravov Klibanov Zuev thin-film optics substrate zeros | WebSearch | Abstracts only. |
| Darlington synthesis zeros choice unequal terminations Richards | WebSearch | Snippet #32; Baratchart–Olivi (matrix Darlington, not relevant). |
| nonuniform transmission line synthesis from \|Γ\| only, load impedance | WebSearch | Nothing relevant. |
| Sacks "Reconstruction of steplike potentials" | WebSearch | Bibliographic only. |
| Majkrzak Berk variation of surrounding media unique | WebSearch | Abstracts. |
| "total reflection" region phase information "below the critical" reference layer | WebSearch | Leeb et al. 2001 (works in total-reflection regime). No "phase undeterminable below q_c" theorem. |
| homometric thin films XRR dynamical critical edge substrate Born ambiguity removed | WebSearch | Generic tutorials; nothing. |
| Kramers–Kronig ATR / oblique incidence zeros UHP | WebSearch | Grosse–Offermann, Gralak, Bechhoefer, Kop et al. No substrate uniqueness result. |
| Goupillaud spectral factorization nonunique half-space impedance | WebSearch | Claerbout FGDP ch. 8 (read, #30). |
| phaseless inverse scattering steplike potential modulus uniqueness | WebSearch | Novikov (different data model). **No phaseless steplike result found.** |
| Aktosun Sacks "Inverse problem on the line without phase information" | WebSearch + Aktosun publications page | Downloaded IP 14 (1998), SIAM 56 (1996), JMAA 270 (2002), JMP 40 (1999). Only the two 2000 papers treat c > 0 with \|L\| data. |
| Klibanov Sacks "Use of partial knowledge…" | WebSearch | Abstract snippet only. |
| Klibanov Sacks 1992 JMP abstract | WebSearch / OpenAlex | No abstract retrievable (an OpenAlex DOI guess returned an unrelated paper). |
| "steplike" potential reflectivity "phase problem" substrate zeros "upper half" | WebSearch | Bastille–Rybkin (with phase), Aktosun–Sacks. |
| Hohage Novikov Sivkin background information | WebSearch | Multidimensional Born; not relevant. |
| Novikov phaseless 1-D | WebSearch | Near-field data model; not relevant. |
| Kirby Majkrzak PSNR review PDF | WebSearch + NIST | Read #15, #16. |
| Berk Majkrzak symmetric compact potentials | WebSearch + OSTI | #14 abstract. |
| Tikhonravov multilayer reflectance uniqueness zeros equivalent designs | WebSearch | Furman–Tikhonravov book (grep: no uniqueness/zeros discussion). Nothing. |
| Sossi Fourier synthesis phase arbitrary | WebSearch | #34 (abstract-level). |
| Riblet quarter-wave transformer choice of roots | WebSearch | Abstract-level only; no explicit alternative-solution count. |
| Pegis exact multilayer design roots | WebSearch | Abstract; Orfanidis ch. 6 blocked (HTML). |
| Youla broadband matching constraints | WebSearch | Fano 1948 PDF found and read (#28). MIT dspace copy returned HTML; cloudfront copy worked. |
| Gopinath Sondhi vocal tract uniqueness | WebSearch | #35 (R). |
| Bruckstein Kailath discrete transmission line | WebSearch | Abstract; no magnitude-only discussion seen. |
| Schroeter Sondhi nonuniqueness | WebSearch | #35. |
| reflection coefficient substrate uniformizing variable k + sqrt(k²−kc²) Riemann surface reflectometry | WebSearch | **Nothing in reflectometry** (only NLS nonzero-background literature). |
| phase-equivalent / reflectionless potentials with different asymptotic values | WebSearch | SUSY/bound-state families only (not applicable: no bound states in reflectometry generically). |
| Zhou Chen Phys Rep uniqueness | WebSearch / OpenAlex | No abstract or full text. |
| Sivia Hamilton Smith zeros | WebSearch | Abstract only; no zero discussion visible. |
| Pershan PRE 1994 / MRS 1994 | WebSearch, OpenAlex, Harvard DASH | DASH blocked by captcha; abstracts only (#20). |
| Hohage Giewekemeyer Salditt PDF | WebSearch | Abstract only. |
| Gralak KK phase retrieval zeros substrate | WebSearch, arXiv abs | Abstract only. |
| Leeb Lipperheide dissertation TU Wien | WebSearch | Nothing. |
| "logarithmic dispersion relation" substrate q_c branch cut Lipperheide | WebSearch | Nothing beyond #10. |
| "Blaschke" reflection film on substrate phase retrieval uniqueness | WebSearch | Book & Kienzle 2020 (#19), Babanov et al. 2015 (no abstract), Kozhevnikov 2008 (in situ). |
| homometric profiles identical exact Parratt substrate construction proof | WebSearch | **Nothing.** |
| Book Kienzle below critical edge | WebSearch, OpenAlex, ScienceDirect AM, MLZ repository | Abstract fragments only (AM page returned JS shell; MLZ page empty). |
| OpenAlex "cites" lists for Aktosun–Sacks SIAM 2000 (17 citing works), IP 2000 (18), Reiss–Lipperheide 1996 (31) | OpenAlex | No citing work addresses single-measurement uniqueness with a substrate. Citing works are reference-layer / polarised methods (Majkrzak, Leeb, Masoudi), Rybkin (with phase), Zimmermann thesis, Hohage et al. 2008, Bessis–Mezincescu. |

**Access failures that limit this report:**
- **Paywalled or blocked:** de Haan et al. PRB 1995 (digitalcommons 403), Clinton 1993, Reiss & Lipperheide 1996, Lipperheide et al. 1996/1997, Majkrzak & Berk 1995/1998, van der Lee EPJB 2000, Pershan 1994, Zhou & Chen 1995, Hohage et al. 2008, Klibanov–Sacks 1992/1994, Klibanov–Sacks–Tikhonravov 1995, Book & Kienzle 2020.
- **Most worth obtaining:**
  - Reiss & Lipperheide PRB 53 (1996) 8157 and Lipperheide et al. Physica B 221 (1996) 514: how they handle the substrate branch point in the log-dispersion relation.
  - Klibanov–Sacks–Tikhonravov (1995) review: whether it has a substrate or steplike section.
  - Pershan PRE 50 (1994) 2369: his uniqueness conditions.
