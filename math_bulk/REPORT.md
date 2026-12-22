# Zero-flip homometry when the two outer media differ (step-like potentials)

*Research note, 2026-12-15. All files are in `math_bulk/`; no XModFit code was touched. Committed to the repo on 2026-12-22.
Python: a private venv, `C:\Users\kerr\mathbulk-venv` (cmc-py39 base plus mpmath 1.3,
sympy 1.14, python-flint 0.6). Run scripts from this folder with
`C:/Users/kerr/mathbulk-venv/Scripts/python.exe <script>`; each writes a `.log` next to it.*

Evidence labels:
- **(a)** follows from a cited theorem whose full text was read (FT);
- **(b)** verified symbolically (sympy, exact), or a short argument whose algebraic steps a script checks;
- **(c)** numerically supported, at high precision; "certified" means interval arithmetic (arb via python-flint);
- **(d)** conjecture, or a proof sketch that no tool has checked.

---

## 0. Answer in brief

1. **Literature: apparently open.**
   - No paper characterises the potentials that share |r(k)| when the two outer media differ (section 1).
   - The closest results:
     - Aktosun & Sacks 2000 (FT) write the step-like r as an outer factor times a Blaschke product over
       its zeros in the upper half k-plane, and say those zeros "cannot be determined from |L| alone".
       They never ask which zero choices are realisable.
     - Christiansen 2006 (FT) proves the sheet identity that is our I1, but uses it only for the
       resonance inverse problem.
     - Korotyaev 2005 (R) and Korotyaev–Mokeev 2020 (FT) give the equal-media theorem.
2. **Exact zero-flip homometry survives the substrate, through a different mechanism.**
   - In the variable w = k + k_b, the reflection numerator is the transmission denominator reflected
     through w -> -k_c^2/w (I1, (b); also in Christiansen).
   - A zero of r on the k-plane continued across |k| > k_c therefore *is* a second-sheet resonance.
     Flipping it across the real axis is the ordinary Blaschke pair in **k**, unimodular on the whole real
     axis, the total-reflection window included (b).
   - What changes is a (b): a resonance on the sheet reached through the total-reflection window is
     swapped with its mirror image. When the outer media are equal, a stays fixed and only b changes.
3. **Every modulus-preserving partner is such a set of flips, up to translation.**
   - Proved at the level of zeros (b), with the factorisation step left as a sketch (d).
   - Checked on numerically realised partners to 1e-7 to 1e-8 (c).
4. **Every flip tested is realised by a real film on the same support** (c).
   - Two independent methods agree:
     - least-squares realisation by continuation (s3, s3b);
     - fit-free Gel'fand–Levitan–Marchenko reconstruction (s7), which converges as h -> 0 toward a film
       that equals the substrate beyond L.
   - This covers a strong-scattering film, an air/water protein-like film and a film with a zero 0.008
     above the window.
   - An "added zero" control has the same |r|, is analytic in the upper half-plane and passes the
     half-line (Herglotz) test, yet needs a tail beyond L: **the support is what makes the family discrete.**
5. **The film thickness is invariant (c, plus a (b) Paley–Wiener argument for the left edge). So are the
   interface jumps (c).** The flips also change two things |r| cannot see: the evanescent transmission
   |t(k)| below k_c, and the phase of t.
6. **Practical consequences.**
   - Enumerating flips of the zeros of the continued r(q), as route2.py does, gives exactly the exact
     homometric set, provided four rules are kept (section 4):
     - continue across q > q_c;
     - never flip a zero found by continuing through the window;
     - include zeros on the imaginary q axis, which flip alone and which route2.py's `Re q > 0` filter drops;
     - remember that zeros outside the measured band flip too.
   - Zeros near the critical edge need no special treatment beyond a finer q grid.

---

## 1. Literature verdict

Two searches were run in parallel. Full notes, with an evidence level per claim and logs of the searches
that found nothing: `lit/lit_math.md` (mathematics: about 36 web, 25 zbMATH and 4 arXiv queries, plus
citation lists) and `lit/lit_applied.md` (reflectometry, optics, electrical engineering, seismics).
Semantic Scholar was rate-limited, so OpenAlex and zbMATH were used for citation chasing.

| Work | Level | What it gives | Difference from our question |
|---|---|---|---|
| Aktosun & Sacks, SIAM J. Appl. Math. 60 (2000) 1340, §5 eq. (5.2); Thm 2.2 | FT | Step-like V -> c^2. L2 = L2^(0) * prod (k - a_j)/(k - conj a_j) over the zeros in C+, which "cannot be determined from the values of \|L2\| on the real axis alone". Thm 2.2: V is fixed by L(k), k > 0, or by {c, R(k) for k > c, \|T(k)\| for 0 < k < c}. | Ambiguity noted in the k-plane only. No realisability, no characterisation, no uniformisation. Removed with a reference layer. |
| Aktosun & Sacks, Inverse Problems 16 (2000) 821, eqs. (2.6)–(2.7), Thms 3.1–3.3 | FT | On [-c, c], L = conj(T)/T, with T zero-free in C+. Two measurements give at most two potentials. | The exact window constraint; our construction satisfies it automatically (section 2.4). |
| Christiansen, Trans. AMS 358 (2006) 2071, eqs. (6), (7), (11), Thm 5.1 | FT | Four-sheeted surface for steplike V' of compact support. Sheet relations: (7) T R(omega(z)) = T(omega(z)), which is our I1 in other notation. Resonances plus V+- give V up to translation, under one of three side conditions. | Data are resonances, not \|r\|. No zero flipping, no isoresonant set. |
| Korotyaev, Inverse Problems 21 (2005) 325 | R (zbMATH review) | Equal media: potential <-> zeros of r is a bijection; the isoresonant set is parametrised by signs. | Equal media only. |
| Korotyaev & Mokeev, arXiv:2009.07031, Thms 2.1, 2.6 | FT | Dirac, equal media: same resonances iff b = b0 P with P a Blaschke-type product; \|r\| unchanged; support hull [0, gamma] preserved. | Equal media; a fixed. |
| Egorova & Teschl, Oper. Matrices 3 (2009), Thm 3.3 | FT | Jacobi, steplike: T is reconstructed from \|T\|^2 on the doubly covered spectrum **and arg R on the window**. | Consistent with our finding that \|r\| does not fix a (section 2.7). |
| Zimmermann thesis (Dortmund 2005/06), §3.2; Reiss & Lipperheide PRB 53 (1996) | FT / R | Numerical zero flipping with a substrate; claims "the same results ... within dynamical theory". | No proof. Treats 1/T, R/T as entire (wrong with a step) and ignores the cut. |
| van der Lee lecture notes §2.3; Pershan 1994; Munteanu et al. 2024 | FT / R / FT-s | Folk belief that dynamical effects near q_c remove (part of) the phase ambiguity. | Only shows that Born-built partners fail dynamically. **Our result: exact dynamical partners exist; the folk belief is wrong as stated.** |
| de Haan, van Well, Sacks et al., ANL report 1995 | FT | "R = 1 ... thus there can be no information in this data" below the edge. | Agrees. |
| Fano 1948; Youla 1964; Claerbout 1976 §8-3; Riblet 1957 | FT / R | Fixed unequal terminations leave the zero choice open; frequency-dependent loads add Taylor constraints at transmission zeros. | Rational theory. The substrate is a non-rational (branch-point) load not covered. |

**Verdict: apparently open.** Three things were found nowhere:
- a step-like analogue of the Korotyaev q <-> zeros theorem;
- any use of w = k + k_b in step-like inverse scattering;
- any link between |r|-preserving changes and resonances on the sheet reached through the window.

**Caveat.** Some likely sources were paywalled and seen only as abstracts:
- the Klibanov–Sacks–Tikhonravov review (1995);
- Popov & Tikhonravov (1996/97);
- Reiss's 1995 thesis;
- Clinton (PRB 48, 1993);
- Lipperheide et al. (Physica B 1996/97).

Christiansen's I1 means **the structural identity is not new**. What appears new is its use: the flip
correspondence (2.4), the necessity statement (2.5) and the realisability evidence (2.6).

---

## 2. Results

### 2.1 Set-up and the uniformising variable
psi'' + (k^2 - V)psi = 0 with V = 0 for z < 0, V = c^2 for z > L, and V real and bounded on [0, L].
Let f = e^{ik_b(z-L)} for z > L, and write f = a e^{ikz} + b e^{-ikz} for z < 0, so that r = b/a.
Define A = 2ik a and B = 2ik b.

**w = k + k_b** makes k = (w + c^2/w)/2 and k_b = (w - c^2/w)/2 single-valued. The k-plane cut along
[-c, c] becomes |w| > c (the physical sheet). The real k-axis becomes the real segments |w| > c together
with the upper semicircle, which is the window (-c, c). The physical upper half-plane becomes
U = {|w| > c, Im w > 0}. The disc is the second sheet, reached by continuing down through the window.

### 2.2 Structural identities  (b)
`s1_identities.py` checks these exactly for 1, 2 and 3 slabs (C_j, S_j reduced by C^2 + q^2 S^2 = 1). With
the true trigonometric functions they hold to 1e-46 at 20 random complex w.
- **I1  B(w) = -A(-c^2/w)**: b(k, k_b) = a(-k, k_b), because f depends on (k^2, k_b) only. This holds for any film.
- **I2  a(w)a(-w) - b(w)b(-w) = k_b/k**: flux conservation, continued off the real axis.
- **I3  a(w)b(c^2/w) - b(w)a(c^2/w) = k_b/k**: the Wronskian of the two right-hand solutions.

### 2.3 Where zeros can be
- **A has no zeros in U** (no bound states; self-adjointness), (a). **Certified** for M1, M1x2 and M2 by the
  arb winding number of A around the upper exterior half-annulus (`s2_zeros.py`).
- **B has no zeros in the upper half of the disc** (I1 plus the previous point), (b).
- **Neither A nor B vanishes on |w| = c**, on either lip. Real k^2 < c^2 makes f real, so b = conj(a), (b).
  Certified for the test films: the arb contour integrals exclude 0 on |w| = c.
- **Count**: #zeros of B in c < |w| < R equals #zeros of A in c^2/R < |w| < c. Certified: 18 = 18 (M1), 38 = 38
  (M1 at twice the thickness: the count scales with L), and 9 = 9 (M2, air/water, |w| < 0.6 A^-1, i.e. q up to
  about 0.6 A^-1). In M2 all exterior zeros lie in the lower half-plane, so the parent is minimum-phase.
  One sits on the imaginary axis at q = -0.039i. The Newton search located 8 of the 9 certified zeros;
  the certified count is the authoritative one.
- **Labels are protected.** A zero cannot cross |w| = c, so continuously deforming V cannot move a zero
  between the exterior and the second sheet. Tracked numerically along route2's homotopy V -> lam V,
  c^2 -> lam c^2, from lam = 1 to 1e-3: every exterior zero stayed at |w|/c - 1 >= 3.1 (`s5_branch.py` S3), (b) + (c).

### 2.4 The flip  (b)
Let eta be an exterior zero of B, i.e. a zero of r on the k-plane continued across |k| > c. By I1,
zeta = -c^2/eta is a zero of A inside the disc. Swap {zeta, -conj zeta} -> {conj zeta, -zeta}:
A~ = A h with h(w) = (w + zeta)(w - conj zeta)/((w - zeta)(w + conj zeta)), and B~(w) = -A~(-c^2/w).
`s1` I4 checks the following exactly:
- h(w)h(-w) = 1, so I2 survives;
- r~/r = h(-c^2/w)/h(w) = 1/(h(w)h(c^2/w)) = **P(k) = (k - conj k_eta)(k + k_eta)/((k - k_eta)(k + conj k_eta))**,
  using K(-c^2/z) = -K(z).

P(k) is the usual symmetric Blaschke pair in k. **|P| = 1 on the whole real k axis, including the window**,
so |r|, the total-reflection plateau and k_c are all exactly preserved. `s3` confirms |P| = 1 to 15
digits and target = r P to 5e-16.

The exterior zeros of A are untouched, so no bound state is created. On (-c, c), r~ = conj(T~)/T~ holds
with T~ = 2ik/A~ zero-free in U: Aktosun–Sacks' window constraint is satisfied automatically.
A zero on the imaginary k axis flips alone: h = (w + zeta)/(w - zeta). The resulting factor is the
**normalised** one, r~/r = -(k - conj k_eta)/(k - k_eta), which equals 1 at k = 0 (`s1b_single_flip.py`, exact, (b)).
The unnormalised (k - conj k_eta)/(k - k_eta) equals -1 at k = 0 and would turn r(0) = -1 into +1, which is never
realisable. Pair factors already satisfy P(0) = 1. The other session confirmed this numerically (2026-12-15):
with the normalised factor, the imaginary-axis flip of i2_tim3_1000 (q = -0.0554i) inverts exactly onto the
same 15-cell grid, while the unnormalised one fails at about 2e4 per point.

**Mechanism.** When the outer media are equal, a is fixed by |r| and only b changes. Here a changes: a
second-sheet resonance zeta is replaced by its mirror image. Physically, a quasi-mode that is evanescent
on the air side and leaks into the substrate, or one that grows on the air side and decays into it, is
traded for its counterpart. b follows through I1.

### 2.5 Necessity: every partner is a set of such flips
Assume both potentials are admissible (V = 0 for z < 0, a bounded film, V = c^2 beyond, no bound states)
and |r~| = |r| on R. The data force the same c, because c is the edge of the |r| = 1 plateau.

1. **F = r~/r depends on k alone, with |F| = 1 on R and F(k)F(-k) = 1.**
   - Schwarz reflection on the real segments, where |F| = 1, gives F(conj w) = 1/conj F(w), (a).
   - Reflection in the semicircle, where both moduli are 1, gives F(c^2/conj w) = 1/conj F(w), (a).
   - Together these give F(c^2/w) = F(w), so F is invariant under the sheet swap.
   - **Corollary: a Blaschke factor in the w variable (or in q with the cut ignored) is never allowed.**
     It is not unimodular on the window.
   - **Corollary: F(0) = 1.** F(k)F(-k) = 1 gives F(0) = +-1, and r(0) = -1 holds for every admissible
     potential (no zero-energy half-bound state), so F(0) = +1. This fixes the sign of single (imaginary-axis) flips.
   - Measured on the realised partners: the sheet-swap defect of r~/r is 2e-8 to 9e-8 (`s4` P4), (c).
2. **Phi(w) = a(w)a(-w) is the same for both potentials, and |r| alone determines it:**
   Phi = (k_b/k)/(1 - R(w)), where R is the analytic continuation of |r|^2 (I2 plus step 1), (b).
   Measured on the realised partners: max |Phi~/Phi - 1| = 2-3e-7 (`s4` P3), (c).
3. **Zero bookkeeping.** The zeros of Phi are Z ∪ (-Z). Neither A nor A~ has zeros in U or on the boundary,
   so **the exterior zeros of A (the physical resonances) agree**, and interior zeros can differ only by
   quadruple swaps, (b).
   Measured on the realised partners (`s4` P1/P2), (c):
   - exterior and unflipped interior A-zeros move by at most 6e-8 (relative);
   - the flipped pair is found at conj(zeta) and -zeta to 3e-8 or better;
   - the B~ zero is at conj(eta).
4. **Closing the argument.** Hadamard factorisation of A in w and in 1/w (order 1 at both ends) gives
   A~ = A * prod h * e^{i(s1 k + s2 k_b)}, (d).
   - The factor e^{i s2 k_b} cancels in r, because by I1 it multiplies both A and B.
   - The factor e^{i s1 k} is a translation.
   - Infinitely many swaps need a convergence argument like Korotyaev's. It is not written out here.

**Corollary.** The partners form a discrete binary family, with no continuous homometric families of
compactly supported films apart from translation. This is (d) for the full statement and (c) by the
controls in 2.6.

### 2.6 Realisability: every tested flip is a real film on the same support  (c)
Test models:
- **M1**: c = 3, V = (8, 25, 12), d = (0.3, 0.4, 0.3), L = 1 (strong scattering, cL = 3).
- **M2s**: the air/water film rho = (0.30, 0.42, 0.38) e/A^3, d = (12, 20, 15) A, in units of L = 47 A
  (c = 0.511, cL = 0.51, i.e. q_c = 0.0218 A^-1).
- **M3**: V = (2, 20, 5), d = (1, 1, 1), c = 3. It has an exterior zero 2.2e-4 from the cut, at
  k = 2.801 + 0.0002i.
- **M4**: V = (60, 0), d = (0.25, 0.55), c = 3, L = 0.8. A thin film with a trapped well against the
  substrate; its zero sits just above the window at k = 2.809 + 0.0078i, with Re k < c.

**Method 1: continuation fit** (`s3_realise.py`, `s3b_realise.py`). A Chebyshev polynomial of degree p in
each parent slab (jumps allowed at the parent interfaces), integrated with 4th-order Magnus (M steps per
slab), is fitted to the complex target r_t. The target is continued in t, with the second-sheet zero moved
inside the disc, so the intermediates are realisable too.

| case | final rel. residual | interface jumps (parent) | off-band check | substrate edge |
|---|---|---|---|---|
| M1, flip 9.667-0.332i (band k<=45) | 7.0e-9 | -17.028, 13.003 (-17, 13) | 5e-4 on k in (45, 90] | free segment [L, 1.3L] stays at c^2 to 3e-4 |
| M1, flip 6.256+1.699i (a UHP zero) | 7.0e-9 | -17.016, 13.004 | 3e-4 | - |
| M1, flip 17.132-0.219i, band k<=45 | 1.2e-8 | -16.16, 13.81 (not pinned) | 1.5e-2 | 1e-3 |
| same flip, band k<=135 (s3b) | 2.2e-6 | **-16.998, 13.001** | **3e-5** on (135, 270] | - |
| M2s, flip 6.063-0.698i, band 3x (s3b) | 1.4e-3 (floor) | **-0.0937, 0.0313** (-0.0939, 0.0313) | 1.4e-3 | V(0+), V(L-) to 1e-4 |
| M3, near-cut flip 2.801+0.0002i (s3b) | 1.3e-4 (floor) | -17.997, 15.009 (-18, 15) | 3e-4 | V(0+) 2.0003, V(L-) 4.992 |
| control C1, M1: add zeros at 18.70+0.30i | **3.6e-2, flat in p, M** | - | - | - |
| control C1, M2s: add zeros at 20.25+0.30i | **3.6e-3, flat** | - | - | - |

Notes on the table:
- A band-limited fit can match in band yet miss jumps the band does not constrain. That happened for the
  17.13 flip at k <= 45 and was cured by widening the band.
- The optimiser floors (1e-3 to 1e-4) for M2s, M3 and M2s's other flip are optimiser-limited: they do not
  fall with p or M.
- This is why a fit-free method was added.
- (In s3 a second "control", which adds zeros at the conjugate of an existing zero, is algebraically the
  genuine flip, and it realises to 1.4e-8. In s3 M2s, the third row flips an imaginary-axis zero as if it
  were a pair. That double flip is not a valid target, and it fails at 0.15.)

**Method 2: fit-free GLM reconstruction** (`s7_glm.py`, `s7b_glm_convergence.py`, `s7c_glm_convergence_M4.py`).
- GLM of the V = 0 side: K + F + KF = 0 with F(s) = (1/2pi) int r e^{-iks} dk.
- F(s) = 0 for s < 0 because r is bounded and analytic in the upper half-plane. That is exactly the
  statement that the film starts at 0, and it holds for r~ = P r: **the left edge is invariant**, (b)/(a)
  (Paley–Wiener).
- V = 2 dK(x,x)/dx is checked on the parents.
- F~ = F + FT[(P - 1) r]. The difference decays like 1/k^3, so truncation does not matter.
- Measured: the maximum of |V~ - V_parent,rec| on (L, 1.5L].

| model | parent error beyond L | single flips | all in-band flips | control C1 (0.3i / 2.0i) |
|---|---|---|---|---|
| M2s air/water, h = 0.005 | 1.6e-6 | **5.7e-9 to 9.6e-8** | 5.7e-7 | **9.5e-3 / 1.6e-2** |
| M1, h = 0.005 | 0.41 | 2.5e-3 to 2.3e-2 | 0.13 | 0.88 / 1.53 |
| M4 near-cut, h = 0.004 | 1.2e-2 | near-cut 2.3e-2; others 1e-4 to 7e-4 | 4.5e-2 | **22** |

Convergence in h, M1 (s7b): h = 0.01 / 0.005 / 0.0025: parent 1.68 / 0.41 / 0.077; flip 9.667: 9.1e-2 / 2.3e-2 / **4.4e-3**; all 10 flips: 0.51 / 0.13 / **2.4e-2** (each halving divides by 4 to 5, i.e. O(h^2) to zero); control C1: 0.84 / 0.88 / **0.91** (no convergence).
Convergence in h, M4 near-cut (s7c): h = 0.008 / 0.004 / 0.002: parent 1.03 / 1.2e-2 / 4.5e-3; near-cut flip 3.3 / 2.3e-2 / **1.2e-2**; all 9 flips 0.89 / 4.5e-2 / **7.2e-3**; control C1 22.2 / 22.2 / **22.2**.

**Reading.**
- For the air/water film the reconstructed partners equal the substrate beyond L to 1e-8 to 1e-7. That
  is at the level of the method itself (the parent reconstructs to 1.6e-6).
- An added zero leaves a tail of order 1e-2 there, a factor of about 1e5 larger.
- For M1 the partners' deviation falls as h^2 like the parent's own error, while the control's stays O(1).
- **Flips are realised on the parent's support. Additions are not.**
- GLM from the air side is exponentially ill-conditioned with depth once there is a window (condition
  number 1e3 at x = 2 and 1e6 at x = 3 for M3, cL = 9). M3 therefore cannot be tested this way, and M4
  (cL = 2.4) was built instead. For air/water (cL = 0.5) the problem is well conditioned.

**Half-line test without support** (`s6_herglotz.py`). The Weyl function m = ik(1 - r)/(1 + r) is Herglotz
(min Im m / Im k^2 > 0 on the first quadrant) for every parent, every single flip, all flips at once, and
also the C1 controls (c). Without a support constraint, |r| therefore leaves continuous families, as it does
for equal media. Compact support is what selects the discrete flip family.

### 2.7 What the flip changes that |r| cannot see  (b), (c)
- |a~/a| = |h| on the window semicircle, and |h| != 1 there, while |a~/a| = 1 on the real exterior axis.
  Measured (`s4` P5): |A~/A| on the arc equals the predicted |h| to 5 digits, for example 0.978 to 1.31
  across the window for the M1 flips.
- So partners differ in **the evanescent transmission |t(k)| for k < k_c** and in the phase of t
  everywhere. This matches Aktosun–Sacks Thm 2.2(ii) (FT): {R(k > c), |T(k < c)|} determines V.
- **An observable that probes the evanescent field below the critical edge** (for example total-reflection
  fluorescence or standing-wave intensity in the subphase) would separate homometric partners. When the
  outer media are equal, |t| carries nothing that |r| lacks.

### 2.8 Branch and sheet rules near the critical edge  (b), (c)
- **Exterior sheet.** k_b = k sqrt(1 - c^2/k^2) is the exterior sheet on all of C \ [-c, c]. This is what
  route2.py uses. The principal sqrt(k^2 - c^2) agrees with it only for Re k > 0 (`s5` S2). That is safe
  for route2's Re q > 0 tracking, but wrong for the mirror zeros at Re q < 0.
- **Second-sheet zeros.** Zeros of r reached by continuing through the window are the images of the
  physical resonances: they sit at k = -k_res, in the upper half-plane (`s5` S1). Flipping one with P(k)
  puts a pole of r~ in the physical upper half-plane: |r~| = 1e7 at 1e-8 from it. **Never flip these.**
- **Zeros near the cut** (M3 at 2e-4, M4 at 8e-3) flip like any other. No zero can sit on the cut.
  The only practical needs are a q grid fine enough for the sharp feature and a continuation path that
  does not drag the zero past k_c.

---

## 3. Counterexamples and obstructions
1. **Factors in the wrong variable.** A Blaschke factor in w, or in q with the cut ignored, keeps |r| on
   |q| > q_c but breaks |r| = 1 on the window. It is never realisable (2.5 step 1), (b).
2. **Second-sheet flips.** Flipping a zero found through the window gives r~ with a pole in the physical
   upper half-plane. It is not realisable by any real potential (`s5` S1), (b) + (c).
3. **Added zeros.** G = (k - p)(k + conj p)/((k - conj p)(k + p)) with p in C+ arbitrary keeps |r|, keeps r
   analytic and bounded in C+, and passes the Herglotz test, so it is realised by *some* half-line potential.
   It is not realised on the parent's support (s3 fits flat at 3.6e-2 / 3.6e-3; GLM tail 0.9 to 22 against
   partners at 1e-8 to 1e-2), (c). **Consequence: the discreteness of the family rests entirely on knowing
   the support.**
4. **Physical admissibility.** Flips do not preserve V >= 0. Several M4 partners go negative (min V~ = -0.4
   to -11), as does route2's i2 partner at -0.106 e/A^3. Partners with V~ < 0 are excluded for X-rays,
   but they still have no bound states, because the exterior A-zeros are untouched.
5. **Imaginary-axis zeros** flip singly, with the normalised factor -(k - conj k_eta)/(k - k_eta), so that
   F(0) = 1. Two errors give unrealisable targets: treating the zero as a symmetric pair, which makes a
   double flip (s3 M2s, residual 0.15), and leaving out the minus sign (F(0) = -1, which flips r(0); the
   other session's first i2 test failed this way).

---

## 4. What this means for a film between air and water
- **Does flipping in-band zeros of the continued r(q) give all profiles with the same specular |r|?**
  - Every flip gives an exact homometric partner, and every homometric partner of a film on the same
    support is a set of flips. The second statement is (b) at the level of zeros and (d) for the
    factorisation; the realisability is (c).
  - The flips must be of the zeros on the sheet continued across q > q_c. In route2.py these are the zeros
    it tracks, and labels cannot change during its weak-scattering homotopy.
  - "All" needs **every** such zero, not only the in-band ones. Zeros at Re q above q_max (or deep in the
    lower half-plane) also flip exactly. Their partners differ at length scales the data do not resolve,
    so whether to count them is a modelling choice (grid, smoothness), not part of the exact group.
  - **Zeros on the imaginary q axis count, and flip alone, with the normalised factor (F(0) = 1).**
    M2 has one at q = -0.039i, and i2_tim3_1000 has one at q = -0.0554i, which inverts exactly when normalised.
    route2.py drops them: `qk = [qv for qv in qk if qv.real > 0]` removes the purely imaginary roots that
    come from positive real roots of the kinematic polynomial (route2.py line 79). This is a candidate
    missing generator; check whether edpscan's own family has the same filter.
  - With measured |r| only on a band, data-limited non-uniqueness comes on top of this exact group.
- **Anything special at the critical edge or the cut?**
  - No obstruction. P(k) is unimodular on the window, so the plateau and q_c are untouched.
  - Use the exterior-sheet continuation (route2.py already does).
  - Never flip zeros reached through the window.
  - Resolve sharp near-edge features with a fine q grid.
  - In the air/water geometry the cut is tiny compared with the zero spacing. All 9 exterior zeros of M2
    lie at |w|/c >= 3.8; apart from the imaginary-axis zero, the nearest has Re q = 0.16 A^-1. Near-cut zeros need a trapped well
    below the edge, which protein films on water lack (the tail-region contrast is about 0.03 e/A^3 over
    about 15 A).
- **Is the film thickness invariant?**
  - Yes. The left edge is invariant by Paley–Wiener (b).
  - The substrate edge is invariant numerically: free-segment fits stay at c^2 to 3e-4 to 1e-3, and
    the GLM partners equal c^2 beyond L to discretisation accuracy, with h^2 convergence (c).
  - Rational P does not change the exponential type of A and B (d).
  - **The span therefore cannot come from homometry**, which matches the earlier equal-media conclusion
    in DWBA_PARRATT_HOMOMETRY.md.
  - The interface jumps are also invariant: the asymptotic argument P = 1 + 4i Im k_eta / k + ...
    leaves the 1/k^2 terms alone (d), and the converged fits reproduce the parent jumps to 1e-3 (c).
- **A caution about "exact partner on the same grid"** (DWBA_PARRATT_HOMOMETRY.md section 3).
  - The exact partner of a gridded, erf-smoothed profile is a smooth profile, not a profile on the same grid.
  - route2's "residual ~0" is relative to the data errors, with K + 2 parameters fitted on the measured
    band. It is a data-level statement, not an exact one.
  - The conclusion still stands at data precision.
- **New lever.** Partners differ in the sub-critical evanescent transmission (2.7). A measurement of the
  evanescent field (total-reflection X-ray fluorescence from an ion or label in the subphase, or standing
  waves) carries phase-breaking information that |r| lacks, unlike in the equal-media case.

## 5. Open problems and next steps
1. **Prove realisability (sufficiency).** Route: show that A~ = A h satisfies the Cohen–Kappeler /
   Egorova–Gladka–Lange–Teschl characterisation (their Thm 2.13 conditions), then that the potential has
   V = c^2 beyond L. For the second step, a Paley–Wiener argument on alpha_1 + k_b alpha_2 of exponential
   type L should work. This would turn 2.6 from (c) into a theorem. A Korotyaev-style homeomorphism
   V <-> (second-sheet zeros of a) is the natural target.
2. **Write out step 4 of 2.5** (Hadamard in w and 1/w; convergence for infinitely many swaps).
3. **Quantify "almost compact" partners.** Added zeros with large Im p need tails that decay roughly like
   e^{-2 Im p (z - L)}. With a span that is only estimated, these approximately homometric continuous
   families are the real practical risk. Measure the tail size against Im p and the data errors.
4. **Run the enumeration on the real scans with the four rules of section 4**, adding the imaginary-axis
   zeros, and record how many members are physical (V >= 0).
5. **Evaluate the evanescent-field lever (2.7)** for the beamline geometry: how different are |t(q < q_c)|
   and the subphase standing wave across the i2 family?
6. **Stabilise the step-case GLM** (or use the high side) to test deep or strong films such as M3.
7. Check the paywalled sources listed in section 1, especially Reiss's thesis and the KST review, before
   claiming novelty in print.

## Files
| file | what |
|---|---|
| `mb_core.py` | shared functions: A, B in mpmath / arb / numpy; certified winding; Magnus integrator |
| `s1_identities.py/.log` | I1–I4, exact sympy (1–3 slabs), plus 50-digit numerics |
| `s1b_single_flip.py/.log` | imaginary-axis single flip: the normalised factor, F(0) = 1 |
| `s2_zeros.py/.log/.json` | certified zero counts and locations (M1, M1x2, M2) |
| `s3_realise.py/.log`, `s3_realise_M1.json` | continuation fits, k-band 1x; controls C1 |
| `s3b_realise.py`, `s3b_realise_*.log` | wider band, k^2 weighting, interior detour path (M1, M2s, M3) |
| `s4_partner_structure.py/.log/.json` | zero structure, Phi, sheet invariance and the window modulus of the realised M1 partners |
| `s5_branch.py/.log` | second-sheet zeros, branch comparison, label protection |
| `s6_herglotz.py/.log` | half-line (Weyl-function) realisability test |
| `s7_glm.py`, `s7_glm_M*.log` | fit-free GLM reconstruction (M1, M2s, M3 = ill-conditioned, M4) |
| `s7b_glm_convergence.py/.log`, `s7c_glm_convergence_M4.py/.log` | h-convergence of the GLM support test |
| `lit/lit_math.md`, `lit/lit_applied.md` | literature notes with evidence levels and the logs of searches that found nothing |
