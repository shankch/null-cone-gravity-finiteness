#!/usr/bin/env python3
"""
10_lightray_algebra.py   (paper 2, Sections 2 and 3)

Part A.  Reparametrization algebra of one null generator.
         Spin-0 pair q = area density, p = mu/(8 pi G), {q(v), p(v')} = delta(v - v').
         Generator density  T_b = -p q' + a q'' + b p',   a = 1/(8 pi G).
         A1  local transformation law of T_b: Witt term plus central term -2ab g'''.
         A2  generators on a segment that ends at a corner, with the corner charge
             a f'(1) q(1): closure and the central term, tested on polynomial data.

Part B.  Classical clock identities on one generator (vacuum Raychaudhuri equation).
         B1  affine length in the area gauge versus direct integration of the ODE.
         B2  exact "first law of the free area":
                 rho_free - rho_S = (1/4) int_0^U (U-u) rho |z_u|^2 du.
         B3  linear response: clock shift at fixed corner area and the weights
             v(1-v) (clock), v^2(1-v) (Killing boost about the corner).

All statements are verified symbolically (Part A) or to quadrature accuracy (Part B).
Output: logs/10_lightray_algebra.json, logs/10_lightray_algebra.log
"""
import json, os, sys, random
from fractions import Fraction
import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp, quad

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG = os.path.join(ROOT, "logs", "10_lightray_algebra.log")
OUT = os.path.join(ROOT, "logs", "10_lightray_algebra.json")
_lines = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    _lines.append(s)


res = {"checks": []}


def check(name, ok, detail=""):
    res["checks"].append({"name": name, "ok": bool(ok), "detail": str(detail)})
    say(("PASS " if ok else "FAIL ") + name + ("   " + str(detail) if detail else ""))


# ----------------------------------------------------------------------------
# Part A1: local transformation law
# ----------------------------------------------------------------------------
say("=" * 78)
say("Part A1: transformation law of T_b = -p q' + a q'' + b p'")
v = sp.symbols("v", real=True)
a, b = sp.symbols("a b", real=True)
q = sp.Function("q")(v)
p = sp.Function("p")(v)
g = sp.Function("g")(v)
f = sp.Function("f")(v)


def euler(density, field, order=4):
    """functional derivative of int density dv with respect to field (no boundary terms)"""
    out = 0
    for k in range(order + 1):
        dk = sp.Derivative(field, (v, k)) if k > 0 else field
        out += (-1) ** k * sp.diff(sp.diff(density, dk), (v, k))
    return sp.expand(out.doit())


def Tb(qq, pp):
    return -pp * sp.diff(qq, v) + a * sp.diff(qq, v, 2) + b * sp.diff(pp, v)


dens_g = g * Tb(q, p)
dq = euler(dens_g, p)            # {q, H[g]} =  dH/dp
dp = -euler(dens_g, q)           # {p, H[g]} = -dH/dq
say("  delta_g q =", sp.simplify(dq))
say("  delta_g p =", sp.simplify(dp))
check("A1.1 delta_g q = -(g q' + b g')", sp.simplify(dq + g * q.diff(v) + b * g.diff(v)) == 0)
check("A1.2 delta_g p = -((g p)' + a g'')", sp.simplify(dp + (g * p).diff(v) + a * g.diff(v, 2)) == 0)

# variation of T_b under (dq, dp)
eps = sp.symbols("epsilon")
T0 = Tb(q, p)
T_var = sp.diff(Tb(q + eps * dq, p + eps * dp), eps).subs(eps, 0).doit()
target = -(g * T0.diff(v) + 2 * g.diff(v) * T0) - 2 * a * b * g.diff(v, 3)
check("A1.3 delta_g T_b = -(g T_b' + 2 g' T_b) - 2ab g'''", sp.simplify(sp.expand(T_var - target)) == 0)
res["central_density_coefficient"] = "-2ab g'''"
res["classical_central_charge"] = "c/(24 pi) = 2ab  =>  c = 48 pi a b = 6 b / G  (divide by hbar for the quantum normalization)"
say("  central charge: c/(24 pi) = 2 a b; with a = 1/(8 pi G): c = 6 b /(G hbar)")
say("  untwisted focusing constraint (b = 0): no classical central term, for every a")

# ----------------------------------------------------------------------------
# Part A2: segment with a corner
# ----------------------------------------------------------------------------
say("=" * 78)
say("Part A2: segment [eps, 1], corner at v = 1, generators with f(1) = 0")
random.seed(20261128)
e0 = sp.Rational(1, 10)


def rpoly(deg):
    return sum(sp.Rational(random.randint(-9, 9), random.randint(1, 5)) * v ** k for k in range(deg + 1))


def H(fv, qv, pv, av, bv):
    """differentiable generator: bulk term plus corner charge a f'(1) q(1)"""
    dens = fv * (-pv * sp.diff(qv, v) + av * sp.diff(qv, v, 2) + bv * sp.diff(pv, v))
    bulk = sp.integrate(sp.expand(dens), (v, e0, 1))
    corner = av * sp.diff(fv, v).subs(v, 1) * qv.subs(v, 1)
    return bulk + corner


def grad(fv, qv, pv, av, bv):
    """functional derivatives of H[f] (the corner charge removes the boundary term)"""
    dHdq = sp.expand(sp.diff(fv * pv, v) + av * sp.diff(fv, v, 2))
    dHdp = sp.expand(-fv * sp.diff(qv, v) - bv * sp.diff(fv, v))
    return dHdq, dHdp


def bracket(fv, gv, qv, pv, av, bv):
    Fq, Fp = grad(fv, qv, pv, av, bv)
    Gq, Gp = grad(gv, qv, pv, av, bv)
    return sp.integrate(sp.expand(Fq * Gp - Fp * Gq), (v, e0, 1))


worst0, worstb, n_trials = 0, 0, 6
gf_vals = []
for trial in range(n_trials):
    qv, pv = rpoly(4), rpoly(4)
    # vector fields: vanish at the corner, vanish to third order at the cap
    fv = sp.expand((1 - v) * (v - e0) ** 3 * rpoly(2))
    gv = sp.expand((1 - v) * (v - e0) ** 3 * rpoly(2))
    com = sp.expand(fv * sp.diff(gv, v) - gv * sp.diff(fv, v))
    av = sp.Rational(random.randint(1, 7), random.randint(1, 5))
    bv = sp.Rational(random.randint(1, 7), random.randint(1, 5))
    # untwisted
    D0 = bracket(fv, gv, qv, pv, av, 0) + H(com, qv, pv, av, 0)
    worst0 = max(worst0, abs(D0))
    # twisted
    Db = bracket(fv, gv, qv, pv, av, bv) + H(com, qv, pv, av, bv)
    GF = sp.integrate(sp.expand(gv * sp.diff(fv, v, 3) - fv * sp.diff(gv, v, 3)), (v, e0, 1))
    worstb = max(worstb, abs(Db - av * bv * GF))
    gf_vals.append(float(GF))
check("A2.1 untwisted: {H[f],H[g]} = -H[[f,g]] exactly, corner charge included", worst0 == 0, f"max defect {worst0}")
check("A2.2 twisted: {H[f],H[g]} = -H[[f,g]] + a b int (g f''' - f g''')", worstb == 0, f"max defect {worstb}")
check("A2.3 the Gelfand-Fuchs term is nonzero on the test fields", min(abs(x) for x in gf_vals) > 0)
# the corner charge alone gives no cocycle: [f,g]'(1) = 0 when f(1) = g(1) = 0
F1, F2, G1, G2 = sp.symbols("F1 F2 G1 G2")
ff = F1 * (v - 1) + F2 * (v - 1) ** 2
gg = G1 * (v - 1) + G2 * (v - 1) ** 2
com1 = sp.diff(ff * sp.diff(gg, v) - gg * sp.diff(ff, v), v).subs(v, 1)
check("A2.4 [f,g]'(1) = 0 for f(1) = g(1) = 0 (no area-proportional corner cocycle)", sp.simplify(com1) == 0)

# ----------------------------------------------------------------------------
# Part B: classical clock identities
# ----------------------------------------------------------------------------
say("=" * 78)
say("Part B: clock identities on one generator")
EPS = 0.05
RS = 1.7


def zprime_area(vv, amp):
    """shear profile in the area gauge: dz/dv (one polarization)"""
    return amp * (2.0 * np.cos(5.0 * vv) + 3.0 * vv - 1.2 * np.sin(11.0 * vv + 0.4))


def Xi(vv, amp):
    val, _ = quad(lambda s: 0.25 * s * zprime_area(s, amp) ** 2, EPS, vv, epsabs=1e-13, epsrel=1e-13)
    return val


def ustar_area(amp):
    val, _ = quad(lambda x: np.exp(Xi(x, amp)), EPS, 1.0, epsabs=1e-12, epsrel=1e-12)
    return RS * val


def ustar_ode(amp):
    """integrate rho'' = -(1/4) rho |dz/du|^2 with rho(0) = eps rho_S, rho'(0) = 1 until rho = rho_S,
    where the shear is the given function of rho/rho_S"""
    def rhs(u, y):
        rho, drho = y
        zu = zprime_area(rho / RS, amp) * drho / RS
        return [drho, -0.25 * rho * zu ** 2]

    def hit(u, y):
        return y[0] - RS
    hit.terminal = True
    hit.direction = 1
    sol = solve_ivp(rhs, [0, 50 * RS], [EPS * RS, 1.0], events=hit, rtol=1e-12, atol=1e-13, dense_output=True)
    return sol.t_events[0][0], sol


b1 = []
for amp in (0.0, 0.3, 0.8, 1.5):
    ua = ustar_area(amp)
    uo, _ = ustar_ode(amp)
    b1.append({"amp": amp, "u_area_gauge": ua, "u_ode": uo, "rel_diff": abs(ua - uo) / uo})
    say(f"  amp={amp:4.1f}  u_* (area gauge) = {ua:.10f}   u_* (ODE) = {uo:.10f}")
res["B1"] = b1
check("B1 clock formula u_* = rho_S int e^Xi dv agrees with the Raychaudhuri ODE", max(r["rel_diff"] for r in b1) < 1e-8)

# B2: exact first law of the free area
b2 = []
for amp in (0.3, 0.8, 1.5):
    U, sol = ustar_ode(amp)
    rho_free = EPS * RS + U

    def integrand(u):
        rho, drho = sol.sol(u)
        zu = zprime_area(rho / RS, amp) * drho / RS
        return 0.25 * (U - u) * rho * zu ** 2
    I, _ = quad(integrand, 0, U, epsabs=1e-12, epsrel=1e-12, limit=400)
    # energy with the vector field xi_c = (U-u) (rho_S/rho) d/du ; 8 pi G T_uu = |z_u|^2/2
    def e_c(u):
        rho, drho = sol.sol(u)
        zu = zprime_area(rho / RS, amp) * drho / RS
        return (U - u) * (RS / rho) * rho ** 2 * 0.5 * zu ** 2      # = 8 pi G * (energy density with xi_c)
    Ec8piG, _ = quad(e_c, 0, U, epsabs=1e-12, epsrel=1e-12, limit=400)
    lhs = rho_free ** 2 - RS ** 2
    rhs = Ec8piG * (rho_free + RS) / (2 * RS)
    b2.append({"amp": amp, "rho_free_minus_rho_S": rho_free - RS, "duhamel": I,
               "area_density_excess": lhs, "8piG_Ec_times_factor": rhs})
    say(f"  amp={amp:4.1f}  rho_free - rho_S = {rho_free - RS:.10f}   (1/4) int (U-u) rho z_u^2 = {I:.10f}"
        f"   a_free - a_S = {lhs:.8f}   8 pi G E_c (rho_free+rho_S)/(2 rho_S) = {rhs:.8f}")
res["B2"] = b2
check("B2.1 rho_free - rho_S = (1/4) int (U-u) rho |z_u|^2 du (exact)",
      max(abs(r["rho_free_minus_rho_S"] - r["duhamel"]) for r in b2) < 1e-8)
check("B2.2 a_free - a_S = 8 pi G E_c (rho_free + rho_S)/(2 rho_S) (exact)",
      max(abs(r["area_density_excess"] - r["8piG_Ec_times_factor"]) for r in b2) < 1e-7)

# B3: linear response and weights
b3 = []
for amp in (0.2, 0.1, 0.05, 0.025):
    du = ustar_area(amp) - RS * (1 - EPS)
    lin, _ = quad(lambda s: (1 - s) * 0.25 * s * zprime_area(s, amp) ** 2, EPS, 1.0, epsabs=1e-14, epsrel=1e-13)
    lin *= RS
    b3.append({"amp": amp, "delta_u": du, "linear": lin, "ratio": du / lin})
    say(f"  amp={amp:6.3f}  delta u_* = {du:.6e}   rho_S int (1-v)(v/4)|z'|^2 = {lin:.6e}   ratio = {du / lin:.6f}")
res["B3"] = b3
check("B3 delta u_* -> rho_S int (1-v)(v/4)|z_v|^2 dv as the amplitude -> 0",
      abs(b3[-1]["ratio"] - 1) < 5e-3 and abs(b3[-1]["ratio"] - 1) < abs(b3[0]["ratio"] - 1))

# weights (per unit |z_v|^2 dv, corner at v = 1), normalized to slope -1 at the corner
res["weights"] = {
    "clock_shift_at_fixed_area": "v (1 - v)",
    "area_deficit_at_fixed_affine_length (vector field (1-v)/v)": "v (1 - v)",
    "killing_boost_energy_about_corner": "v^2 (1 - v)",
    "conformal_killing_energy_of_diamond": "v^3 (1 - v)",
    "common_behaviour_at_corner": "(1 - v) [1 + O(1 - v)]",
}
say("  weights on |z_v|^2: clock v(1-v); Killing boost v^2(1-v); diamond conformal Killing v^3(1-v)")

n_ok = sum(c["ok"] for c in res["checks"])
res["summary"] = f"{n_ok}/{len(res['checks'])} checks passed"
say("=" * 78)
say(res["summary"])
with open(OUT, "w") as fh:
    json.dump(res, fh, indent=1)
with open(LOG, "w") as fh:
    fh.write("\n".join(_lines) + "\n")
sys.exit(0 if n_ok == len(res["checks"]) else 1)
