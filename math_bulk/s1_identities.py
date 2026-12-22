"""s1: symbolic checks of the structural identities for a step-like potential.

Problem: psi'' + (k^2 - V) psi = 0, V = 0 (z<0), film on [0,L], V = c^2 (z>L).
Jost-type solution f = e^{i kb (z-L)} for z > L,  f = a e^{ikz} + b e^{-ikz} for z < 0.
Uniformising variable w = k + kb:  k = (w + c^2/w)/2,  kb = (w - c^2/w)/2.
Involutions:  w -> -w      : (k, kb) -> (-k, -kb)
              w -> c^2/w   : (k, kb) -> ( k, -kb)   (sheet swap)
              w -> -c^2/w  : (k, kb) -> (-k,  kb)

Slab j (thickness d_j, potential V_j) propagates (f, f') from its right edge to its left edge by
  [[C_j, -S_j], [q_j^2 S_j, C_j]],  C_j = cos(q_j d_j), S_j = sin(q_j d_j)/q_j, q_j^2 = k^2 - V_j.
C_j, S_j are even functions of q_j, i.e. functions of k^2 only, so they are invariant under all three
involutions. The only relation they satisfy is det = C_j^2 + q_j^2 S_j^2 = 1.

Checks (exact, sympy; n = 1, 2, 3 slabs, C_j and S_j as free symbols reduced by det = 1):
 I1  b(w) = a(-c^2/w)                          [ (k,kb) -> (-k,kb) swaps a and b ]
 I2  a(w) a(-w) - b(w) b(-w) = kb/k            [ Wronskian of f(w) and f(-w) ]
 I3  a(w) b(c^2/w) - b(w) a(c^2/w) = kb/k      [ Wronskian of the two right solutions ]
 I4  h(w) = (w+z)(w-zb)/((w-z)(w+zb)) (swap of an interior zero pair of a) satisfies h(w)h(-w) = 1,
     and F(w) = h(-c^2/w)/h(w) equals the rational Blaschke pair in k
       P(k) = (k - K(z))(k + K(zb)) / ((k + K(z))(k - K(zb))),  K(z) = (z + c^2/z)/2,
     where zb stands for conj(z) (treated as an independent symbol: the identity is algebraic).
 I5  the same identities with the true trigonometric C_j, S_j, at random complex w, to 50 digits (mpmath).
"""
import sympy as sp
import mpmath as mp
import random

w, c = sp.symbols('w c', nonzero=True)
k = (w + c**2 / w) / 2
kb = (w - c**2 / w) / 2


def ab_symbolic(n):
    """a, b as rational functions of w with free symbols C_j, S_j, V_j (f(L) = 1)."""
    Cs = sp.symbols('C1:%d' % (n + 1)); Ss = sp.symbols('S1:%d' % (n + 1)); Vs = sp.symbols('V1:%d' % (n + 1))
    f, fp = sp.Integer(1), sp.I * kb
    for j in reversed(range(n)):
        q2 = k**2 - Vs[j]
        f, fp = Cs[j] * f - Ss[j] * fp, q2 * Ss[j] * f + Cs[j] * fp
    a = (f + fp / (sp.I * k)) / 2
    b = (f - fp / (sp.I * k)) / 2
    return a, b, Cs, Ss, Vs


def reduce_det(expr, Cs, Ss, Vs):
    """Reduce modulo C_j^2 + (k^2 - V_j) S_j^2 - 1 (eliminate C_j^2)."""
    num = sp.numer(sp.together(sp.expand(expr)))
    num = sp.expand(num)
    for C, S, V in zip(Cs, Ss, Vs):
        num = sp.expand(num.subs(C**2, 1 - (k**2 - V) * S**2))
        # higher powers: repeat until no C^2 left
        for _ in range(4):
            p = sp.Poly(num, C)
            if p.degree() < 2:
                break
            num = sp.expand(sum(coef * C**m for (m,), coef in zip(p.monoms(), p.coeffs())).subs(C**2, 1 - (k**2 - V) * S**2))
    return sp.simplify(sp.together(num))


def sub_w(expr, new):
    return expr.subs(w, new)


results = []
for n in (1, 2, 3):
    a, b, Cs, Ss, Vs = ab_symbolic(n)
    I1 = sp.simplify(sp.together(b - sub_w(a, -c**2 / w)))
    I2 = reduce_det(a * sub_w(a, -w) - b * sub_w(b, -w) - kb / k, Cs, Ss, Vs)
    I3 = reduce_det(a * sub_w(b, c**2 / w) - b * sub_w(a, c**2 / w) - kb / k, Cs, Ss, Vs)
    results.append((n, I1, I2, I3))
    print('n=%d slabs:  I1 residual = %s   I2 residual = %s   I3 residual = %s' % (n, I1, I2, I3), flush=True)

# I4: flip factor
z, zb = sp.symbols('z zb', nonzero=True)
h = lambda x: (x + z) * (x - zb) / ((x - z) * (x + zb))
K = lambda u: (u + c**2 / u) / 2
I4a = sp.simplify(h(w) * h(-w) - 1)
F = h(-c**2 / w) / h(w)
P = (k - K(z)) * (k + K(zb)) / ((k + K(z)) * (k - K(zb)))
I4b = sp.simplify(sp.together(F - P))
# also F = 1/(h(w) h(c^2/w))
I4c = sp.simplify(sp.together(F - 1 / (h(w) * h(c**2 / w))))
print('I4: h(w)h(-w)-1 = %s ;  h(-c^2/w)/h(w) - P(k(w)) = %s ;  F - 1/(h(w)h(c^2/w)) = %s' % (I4a, I4b, I4c))
# where the zeros of b sit relative to the zeros of a: eta = -c^2/z has K(eta) = -K(z)
print('I4d: K(-c^2/z) + K(z) =', sp.simplify(K(-c**2 / z) + K(z)))

# I5: true trig functions, random complex w, 50 digits
mp.mp.dps = 50


def ab_num(wv, cv, V, d):
    kv = (wv + cv**2 / wv) / 2; kbv = (wv - cv**2 / wv) / 2
    f, fp = mp.mpf(1), 1j * kbv
    for Vj, dj in zip(reversed(V), reversed(d)):
        q = mp.sqrt(kv**2 - Vj)
        C = mp.cos(q * dj); S = mp.sin(q * dj) / q
        f, fp = C * f - S * fp, q**2 * S * f + C * fp
    return (f + fp / (1j * kv)) / 2, (f - fp / (1j * kv)) / 2, kv, kbv


random.seed(1)
V = [mp.mpf(x) for x in (8, 25, 12)]; d = [mp.mpf(x) for x in ('0.3', '0.4', '0.3')]; cv = mp.mpf(3)
worst = [0, 0, 0]
for _ in range(20):
    wv = mp.mpc(random.uniform(-6, 6), random.uniform(-6, 6))
    a, b, kv, kbv = ab_num(wv, cv, V, d)
    a1, b1, _, _ = ab_num(-cv**2 / wv, cv, V, d)
    a2, b2, _, _ = ab_num(-wv, cv, V, d)
    a3, b3, _, _ = ab_num(cv**2 / wv, cv, V, d)
    e1 = abs(b - a1) / abs(b); e2 = abs(a * a2 - b * b2 - kbv / kv); e3 = abs(a * b3 - b * a3 - kbv / kv)
    worst = [max(worst[0], e1), max(worst[1], e2), max(worst[2], e3)]
print('I5 (trig, 3 slabs, 20 random w, 50 digits): max |I1| rel %.1e, |I2| %.1e, |I3| %.1e' % tuple(float(x) for x in worst))
ok = all(r[1] == 0 and r[2] == 0 and r[3] == 0 for r in results) and I4a == 0 and I4b == 0 and I4c == 0 and max(worst) < 1e-40
print('ALL IDENTITIES VERIFIED' if ok else 'SOME IDENTITY FAILED')
