"""s1b: the single flip of an imaginary-axis zero, and its normalisation.
zeta = i*y (interior zero of A on the imaginary axis), h(w) = (w + zeta)/(w - zeta), h(w)h(-w) = 1.
Check (exact): r~/r = h(-c^2/w)/h(w) equals  -(k + kap)/(k - kap),  kap = K(-c^2/zeta) (purely imaginary;
conj kap = -kap), i.e. the NORMALISED factor -(k - conj k_eta)/(k - k_eta), which is 1 at k = 0, so r(0) = -1
is kept. (The unnormalised (k - conj k_eta)/(k - k_eta) is -1 at k = 0 and is never realisable.)
Also: the pair factor P(k) has P(0) = 1."""
import sympy as sp
w, c, y = sp.symbols('w c y', positive=True)
k = (w + c**2 / w) / 2
K = lambda u: (u + c**2 / u) / 2
zeta = sp.I * y
h = lambda x: (x + zeta) / (x - zeta)
kap = sp.simplify(K(-c**2 / zeta))
F = h(-c**2 / w) / h(w)
print('kap =', kap, '; F - (-(k+kap)/(k-kap)) =', sp.simplify(sp.together(F + (k + kap) / (k - kap))))
print('F at k=0 (w = i c):', sp.simplify(F.subs(w, sp.I * c)))
ke, keb = sp.symbols('ke keb')
P = lambda kk: (kk - keb) * (kk + ke) / ((kk - ke) * (kk + keb))
print('pair factor P(0) =', sp.simplify(P(0)))
