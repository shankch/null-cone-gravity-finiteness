"""
Independent verification of identities used in arXiv:2611.34924v1
(V. Chandrasekaran, "An algebraic quantization of gravity from the null cone").

Each check prints PASS or FAIL together with the equation label of the source
paper.  Symbolic checks use SymPy.  Numerical checks use mpmath at 30 digits.
Run:  .venv/bin/python code/01_verify_identities.py
"""
import sympy as sp
import mpmath as mp

mp.mp.dps = 30
results = []


def record(label, ok, note=""):
    results.append((label, bool(ok), note))
    print(f"[{'PASS' if ok else 'FAIL'}] {label} {note}")


# ---------------------------------------------------------------- 1
# Conformal metric parametrization, eq. (4.21)
z1, z2, d1, d2, e1, e2 = sp.symbols("z1 z2 d1 d2 e1 e2", real=True)
qbar = sp.Matrix([[sp.exp(z1), sp.exp(z1) * z2],
                  [sp.exp(z1) * z2, sp.exp(-z1) + sp.exp(z1) * z2 ** 2]])
record("(4.21a) det qbar = 1", sp.simplify(qbar.det() - 1) == 0)
dq = qbar.diff(z1) * d1 + qbar.diff(z2) * d2
dqp = qbar.diff(z1) * e1 + qbar.diff(z2) * e2
qi = qbar.inv()
gform = sp.simplify(sp.Rational(1, 2) * (qi * dq * qi * dqp).trace())
target = d1 * e1 + sp.exp(2 * z1) * d2 * e2
record("(4.21b,c) g = diag(1, exp(2 z1))", sp.simplify(gform - target) == 0)

# ---------------------------------------------------------------- 2
# Raychaudhuri equation in conformal variables, eq. (3.25)
u = sp.symbols("u", real=True)
Z1 = sp.Function("Z1")(u)
Z2 = sp.Function("Z2")(u)
rho = sp.Function("rho")(u)
qb = qbar.subs({z1: Z1, z2: Z2})
q = rho ** 2 * qb
K = q.diff(u) / 2
qinv = q.inv()
theta = sp.simplify((qinv * K).trace())
record("(3.25c) theta = 2 rho'/rho", sp.simplify(theta - 2 * rho.diff(u) / rho) == 0)
sigma = K - theta * q / 2
sig2 = sp.simplify((qinv * sigma * qinv * sigma).trace())
gzz = Z1.diff(u) ** 2 + sp.exp(2 * Z1) * Z2.diff(u) ** 2
record("sigma^2 = (1/2) g(z',z')", sp.simplify(sig2 - gzz / 2) == 0)
qbi = qb.inv()
dqb2 = sp.simplify((qbi * qb.diff(u) * qbi * qb.diff(u)).trace())
record("(dq)^{AB}(dq)_{AB} = 2 g(z',z')", sp.simplify(dqb2 - 2 * gzz) == 0)
ray = theta.diff(u) + theta ** 2 / 2 + sig2
record("(3.25e,f) C_l = (2/rho)[rho'' + (rho/8)(dq)^2]",
       sp.simplify(ray - (2 / rho) * (rho.diff(u, 2) + rho * dqb2 / 8)) == 0)

# ---------------------------------------------------------------- 3
# Integrated focusing, eq. (3.26)
v, p, rS = sp.symbols("v p rho_S", positive=True)
Xi = sp.Function("Xi")(v)
G = sp.Function("G")(v)          # G = g(z_v, z_v) >= 0
rho_u = p * sp.exp(-Xi)          # (3.26b)
ddu = lambda f: (rho_u / rS) * sp.diff(f, v)   # d/du = (dv/du) d/dv
rho_uu = ddu(rho_u)
shear_term = (rS * v / 8) * (rho_u / rS) ** 2 * 2 * G
res = sp.simplify((rho_uu + shear_term).subs(sp.Derivative(Xi, v), v * G / 4))
record("(3.26) rho_u = p exp(-Xi) solves Raychaudhuri with Xi' = (v/4) g", res == 0)

# ---------------------------------------------------------------- 4
# Homogeneous solutions of the linearized clock equation, eqs. (A.24)-(A.25)
U = sp.Function("U")(v)          # U = d v / d u
kap = -sp.diff(sp.log(U), v)
w = sp.symbols("w", positive=True)
Iint = sp.Function("I")(v)       # I' = 1/(v^2 U)
op = lambda f: sp.diff(f, v, 2) - kap * sp.diff(f, v) + kap * f / v
record("(A.25) f = v is homogeneous", sp.simplify(op(v)) == 0)
f2 = v * Iint
r2 = op(f2).subs(sp.Derivative(Iint, (v, 2)), sp.diff(1 / (v ** 2 * U), v))
r2 = r2.subs(sp.Derivative(Iint, v), 1 / (v ** 2 * U))
record("(A.25) f = v*Int dw/(w^2 U) is homogeneous", sp.simplify(r2) == 0)

# ---------------------------------------------------------------- 5
# JT prologue: clock and dilaton modes, eqs. (2.4), (2.8)
L, s, lam = sp.symbols("L sigma lambda", positive=True)
lam_of_s = L * sp.integrate(1 / sp.cos(s), s)
# lambda/L = log(tan + sec) is the inverse Gudermannian; sinh(log y) = (y - 1/y)/2
y_gd = sp.tan(s) + 1 / sp.cos(s)
gd_expr = (y_gd - 1 / y_gd) / 2 - sp.tan(s)
gd_sym = sp.simplify(sp.trigsimp(sp.together(gd_expr.rewrite(sp.cos).rewrite(sp.sin))))
gd_num = max(abs(complex(gd_expr.subs(s, val))) for val in (0.1, 0.7, 1.3, 1.5))
record("(2.4b) L tan(sigma) = L sinh(lambda/L)", gd_sym == 0 or gd_num < 1e-12,
       f"symbolic={gd_sym == 0}, max numeric residual={gd_num:.1e}")
record("(2.4a) d/dsigma log(tan+sec) = sec", sp.simplify(sp.diff(sp.log(y_gd), s) - 1 / sp.cos(s)) == 0)
tau = sp.symbols("tau", real=True)
x = [tau, s]
gmet = sp.diag(-L ** 2 / sp.cos(s) ** 2, L ** 2 / sp.cos(s) ** 2)
ginv = gmet.inv()


def christoffel(i, j, k):
    return sum(ginv[i, m] * (gmet[m, j].diff(x[k]) + gmet[m, k].diff(x[j])
                             - gmet[j, k].diff(x[m])) for m in range(2)) / 2


def hess(phi):
    return sp.Matrix(2, 2, lambda a, b: phi.diff(x[a]).diff(x[b])
                     - sum(christoffel(c, a, b) * phi.diff(x[c]) for c in range(2)))


ok = True
for phi in (sp.cos(tau) / sp.cos(s), sp.sin(tau) / sp.cos(s), sp.tan(s)):
    ok = ok and sp.simplify(hess(phi) - gmet * phi / L ** 2) == sp.zeros(2, 2)
record("(2.8) three dilaton modes solve Hess(Phi) = g Phi / L^2", ok)

# JT orthogonal family and dilation expectation, eqs. (2.14)-(2.15)
uu, n, hb = sp.symbols("u n hbar", positive=True)
h2 = 30 * uu ** 2 * (1 - uu) ** 2            # |h|^2 normalized on [0,1]
F = sp.integrate(h2, (uu, 0, uu))
lhs = sp.integrate(uu * sp.diff(2 * sp.pi * n * F, uu) * h2 * hb, (uu, 0, 1))
rhs = 2 * sp.pi * n * hb * sp.integrate(uu * h2 ** 2, (uu, 0, 1))
record("(2.15) dilation shift = 2 pi n hbar Int u |h|^4", sp.simplify(lhs - rhs) == 0)
ov = mp.quad(lambda t: mp.exp(2j * mp.pi * 3 * (10 * t ** 3 - 15 * t ** 4 + 6 * t ** 5))
             * 30 * t ** 2 * (1 - t) ** 2, [0, 1])
record("(2.14c) <Psi_0|Psi_3> = 0", abs(ov) < 1e-20, f"|overlap| = {mp.nstr(abs(ov), 3)}")

# ---------------------------------------------------------------- 6
# Graviton correlator integrals, eqs. (5.28d), (5.29), (5.76), (D.19)
a = mp.mpf("0.73")
val = mp.quad(lambda nu: nu * mp.cos(a * nu) / mp.sinh(mp.pi * nu), [0, mp.inf])
record("(5.76) Int nu cos(a nu)/sinh(pi nu) = sech^2(a/2)/4",
       abs(val - mp.sech(a / 2) ** 2 / 4) < 1e-20)
eta = sp.symbols("eta", real=True)
ratio = sp.exp(eta) * (2) ** 2 / (1 + sp.exp(eta)) ** 2
br = sp.simplify((ratio - 1 / sp.cosh(eta / 2) ** 2).rewrite(sp.exp))
record("(5.29) boost ratio = sech^2(eta/2) = 1 - tanh^2(eta/2)",
       br == 0 and sp.simplify((1 - sp.tanh(eta / 2) ** 2 - 1 / sp.cosh(eta / 2) ** 2).rewrite(sp.exp)) == 0)
tt, xx, om = sp.symbols("tau_r x omega", positive=True)
vac = sp.integrate(om * sp.exp(-tt * om) * sp.cos(om * xx), (om, 0, sp.oo))
record("(D.19) regulated vacuum shear correlator -> -1/x^2",
       sp.simplify(sp.limit(vac, tt, 0) + 1 / xx ** 2) == 0)

# ---------------------------------------------------------------- 7
# Area resolved trace identity, eq. (5.66)
ok = True
for sval in ("0.3", "5", "250"):
    sv = mp.mpf(sval)
    I = mp.quad(lambda sb: mp.exp(-(sv - sb) ** 2 / (4 * sb)) / mp.sqrt(4 * mp.pi * sb),
                [0, sv / 2, sv, 2 * sv, 10 * sv + 50, mp.inf])
    ok = ok and abs(I - 1) < 1e-15
record("(5.66) Int f_b ds_b/(4 pi s_b)^(1/2) = 1 for sigma_s^2 = 2 s_b", ok)

# ---------------------------------------------------------------- 8
# Pair amplitude, eqs. (4.33)-(4.34)
sv = mp.mpf(40)
direct = mp.nsum(lambda k: mp.exp(-2j * k / sv) / k ** 2, [1, mp.inf]) / (2 * sv ** 2)
closed = mp.polylog(2, mp.exp(-2j / sv)) / (2 * sv ** 2)
record("(4.33) sum = Li_2(exp(-2i/s))/(2 s^2)", abs(direct - closed) < 1e-20)
th = 2 / sv
asym = (mp.pi ** 2 / 6 - mp.pi * th / 2 + th ** 2 / 4
        - 1j * (th - th * mp.log(th) + th ** 3 / 72)) / (2 * sv ** 2)
record("small-angle form: Li_2(e^{-i th}) = pi^2/6 - pi th/2 + th^2/4 - i Cl_2(th)",
       abs(closed - asym) < 1e-12, f"rel.err = {mp.nstr(abs(closed - asym) / abs(closed), 3)}")

# ---------------------------------------------------------------- 9
# Entropy bookkeeping, eqs. (5.60), (5.61), (5.67)-(5.69)
qq = sp.Rational(257, 302)
record("(5.68) q/(1-q) = 2(106/45 + 1/2)", qq / (1 - qq) == 2 * (sp.Rational(106, 45) + sp.Rational(1, 2)))
record("(5.69) q/(2(1-q)) - 1/2 = 106/45", qq / (2 * (1 - qq)) - sp.Rational(1, 2) == sp.Rational(106, 45))
coef = sp.Rational(53, 45) / (4 * sp.pi) ** 2 * (8 * sp.pi * 8 * sp.pi) * sp.Rational(1, 2)
record("(5.67c) (53/45)(4pi)^-2 (8 pi * 8 pi)(1/2) = 106/45", sp.simplify(coef - sp.Rational(106, 45)) == 0)
xs = sp.symbols("x", positive=True)
qsol = sp.solve(sp.Eq(sp.Symbol("q"), xs ** 2 * (2 - sp.Symbol("q"))), sp.Symbol("q"))[0]
record("(5.61) q = 2x^2/(1+x^2), q/(2(1-q)) = x^2/(1-x^2)",
       sp.simplify(qsol - 2 * xs ** 2 / (1 + xs ** 2)) == 0
       and sp.simplify(qsol / (2 * (1 - qsol)) - xs ** 2 / (1 - xs ** 2)) == 0)
ell, t = sp.symbols("ell t", positive=True)
record("(5.60) u = u^2/ell + Int_u^ell (u/t)^2 dt",
       sp.simplify(uu ** 2 / ell + sp.integrate(uu ** 2 / t ** 2, (t, uu, ell)) - uu) == 0)

# ---------------------------------------------------------------- 10
# Schwarzschild facts used in Section 5.3 and in our Proposition 3
r, m = sp.symbols("r m", positive=True)
f = 1 - 2 * m / r
# ingoing Eddington-Finkelstein: ds^2 = -f dv^2 + 2 dv dr + r^2 dOmega^2
coords = sp.symbols("v_ef r th ph")
vv, rr, thh, phh = coords
gS = sp.Matrix([[-(1 - 2 * m / rr), 1, 0, 0], [1, 0, 0, 0],
                [0, 0, rr ** 2, 0], [0, 0, 0, rr ** 2 * sp.sin(thh) ** 2]])
gSi = gS.inv()


def Gam(i, j, k):
    return sum(gSi[i, l] * (gS[l, j].diff(coords[k]) + gS[l, k].diff(coords[j])
                            - gS[j, k].diff(coords[l])) for l in range(4)) / 2


# ingoing radial null vector n = -d/dr (v_ef = const): geodesic with r affine
nvec = [0, -1, 0, 0]
acc = [sp.simplify(sum(nvec[b] * sum(Gam(a, b, c) * nvec[c] for c in range(4)) for b in range(4)))
       for a in range(4)]
record("Schwarzschild: area radius r is affine on ingoing radial null rays", all(x == 0 for x in acc))
# outgoing radial null vector l = d/dv + (f/2) d/dr, l.n = -1
lvec = [1, (1 - 2 * m / rr) / 2, 0, 0]
ln = sum(gS[a, b] * lvec[a] * nvec[b] for a in range(4) for b in range(4))
th_l = 2 * lvec[1] / rr          # expansion = l^a d_a log(r^2)
th_n = 2 * nvec[1] / rr
prod = sp.simplify(th_l * th_n / (-ln))
record("Schwarzschild: theta_l theta_n /(-l.n) = -(2/r^2)(1-2m/r)",
       sp.simplify(prod + 2 * (1 - 2 * m / rr) / rr ** 2) == 0)
hawking = sp.simplify(rr / 2 * (1 + rr ** 2 * prod / 2))
record("Schwarzschild: Hawking mass of round spheres equals m", sp.simplify(hawking - m) == 0)

# ---------------------------------------------------------------- summary
nfail = sum(1 for _, ok, _ in results if not ok)
print(f"\n{len(results) - nfail} / {len(results)} checks passed")
raise SystemExit(1 if nfail else 0)
