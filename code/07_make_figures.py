"""
Figures for the manuscript, built from the JSON logs of scripts 03-06 and 09.
Palette: three categorical slots validated with the dataviz validator
(#257de0, #f47230, #00b894 on a white surface).  Identity is never carried by
colour alone: every series has its own marker and a direct label.
Run: .venv/bin/python code/07_make_figures.py
"""
import json
import os
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import clock_lib as lib

C1, C2, C3 = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "serif", "mathtext.fontset": "cm", "font.size": 9,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "axes.linewidth": 0.6,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "legend.fontsize": 8, "lines.linewidth": 1.6, "lines.markersize": 5.5,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
})
OUT = "manuscript/figures"
os.makedirs(OUT, exist_ok=True)


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.pdf")
    fig.savefig(f"{OUT}/{name}.png", dpi=200)
    plt.close(fig)


mk = dict(markeredgecolor="white", markeredgewidth=0.8)

# ---------------------------------------------------------------- Fig 1
d3 = json.load(open("logs/03_edge_mode_dichotomy.json"))
r = np.array(d3["rank_table"], dtype=float)
fig, ax = plt.subplots(figsize=(3.5, 2.6))
ax.plot(r[:, 0], r[:, 1], "-o", color=C1, label="clock independent of the boost variable", **mk)
ax.plot(r[:, 0], r[:, 2], "-s", color=C2, label="control clock, depends on both variables", **mk)
ax.set_xscale("log")
ax.set_xlabel("basis dimension $M$ of the corner mode")
ax.set_ylabel(r"rank of $\mathbf{1}_{[0,\ell]}(\hat u)$")
ax.annotate(r"$\propto M^{1/2}$", (r[-1, 0], r[-1, 1]), xytext=(-46, -14), textcoords="offset points", color=INK)
ax.annotate("saturates at 32", (r[-1, 0], r[-1, 2]), xytext=(-62, 7), textcoords="offset points", color=INK)
ax.set_ylim(0, 520)
ax.legend(loc="upper left")
save(fig, "fig1_edge_rank")

# ---------------------------------------------------------------- Fig 2
d4 = json.load(open("logs/04_clock_uv.json"))
tab = np.array(d4["radial_table"])
fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.6))
ax = axs[0]
Ns = tab[:, 0]
ax.plot(Ns, tab[:, 1], "o", color=C1, label="exact normal-mode sum", **mk)
nn = np.geomspace(2, 64, 100)
ax.plot(nn, d4["weyl_constant"] * nn ** 2, "-", color=C2, label=r"Weyl law $c_\epsilon N^2$")
ax.set_xscale("log", base=2)
ax.set_yscale("log")
ax.set_xlabel("radial pairs $N$ per harmonic")
ax.set_ylabel(r"zero-point value $\tilde e_0(N)$")
ax.legend(loc="upper left")
ax.set_title("(a)", loc="left", fontsize=9, color=INK)
ax = axs[1]
mc = np.array(d4["monte_carlo"]["rows"])
ax.plot(mc[:, 0], mc[:, 3], "-o", color=C1, **mk)
ax.set_xlabel("radial pairs $N$ per harmonic")
ax.set_ylabel(r"probability of $\bar u_*\leq\ell$")
ax.set_ylim(-0.05, 1.08)
ax.annotate("allowed", (mc[0, 0], mc[0, 3]), xytext=(8, -3), textcoords="offset points", color=INK)
ax.annotate("selected space empty", (mc[3, 0], mc[3, 3]), xytext=(-6, 9), textcoords="offset points", color=INK)
ax.set_title("(b)", loc="left", fontsize=9, color=INK)
fig.tight_layout(w_pad=2.0)
save(fig, "fig2_clock_uv")

# ---------------------------------------------------------------- Fig 3
d5 = json.load(open("logs/05_state_counting.json"))
rows = np.array(d5["count_rows"])
fig, ax = plt.subplots(figsize=(3.5, 2.6))
ss = np.geomspace(1e2, 1e7, 50)
ax.plot(ss, ss, "-", color=C2, label=r"stated in (S5.64): $s$")
ax.plot(rows[:, 0], rows[:, 1], "o", color=C1, label=r"graviton states, fixed corner data", **mk)
ax.plot(ss, d5["C_three_quarters"] * ss ** 0.75, "-", color=C1, linewidth=1.0)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel(r"dimensionless area $s=\mathscr{A}/4G_N\hbar$")
ax.set_ylabel("logarithm of the number of states")
ax.annotate(r"$2.1\,s^{3/4}$", (rows[-2, 0], rows[-2, 1]), xytext=(4, -13), textcoords="offset points", color=INK)
ax.legend(loc="upper left")
save(fig, "fig3_state_count")

# ---------------------------------------------------------------- Fig 4
from scipy import optimize


def log_Dup(nus_tilde, J, s, Delta):
    deg = 2 * (J * J + 2 * J - 3)
    nu = (16 * np.pi ** 2 / s) * nus_tilde
    R = Delta - deg * 0.5 * nu.sum()
    if R <= 0:
        return np.nan
    phi = lambda lb: np.exp(lb) * R - deg * np.sum(np.log1p(-np.exp(-np.exp(lb) * nu)))
    return optimize.minimize_scalar(phi, bounds=(-15.0, 25.0), method="bounded").fun


s, Delta = 1.0e4, 0.5
fig, ax = plt.subplots(figsize=(3.5, 2.6))
curves = {}
for N, col, m in ((1, C1, "o"), (2, C2, "s"), (4, C3, "^")):
    nt = lib.radial_spectrum(N)
    Js = np.arange(2, 16)
    vals = np.array([log_Dup(nt, int(J), s, Delta) for J in Js])
    curves[N] = (Js.tolist(), [None if np.isnan(v) else float(v) for v in vals])
    ok = ~np.isnan(vals)
    ax.plot(Js[ok], vals[ok], "-" + m, color=col, label=f"$N={N}$", **mk)
    jlast = Js[ok][-1]
    ax.annotate(f"$N={N}$", (jlast, vals[ok][-1]), xytext=(5, -2), textcoords="offset points", color=INK)
ax.set_xlabel("angular cutoff $J$")
ax.set_ylabel(r"$\log D_{\rm up}(N,J)$")
ax.set_xlim(1.5, 15.5)
ax.legend(loc="upper left", title="radial pairs", title_fontsize=8)
save(fig, "fig4_dimension_cutoff")
json.dump(curves, open("logs/07_fig4_curves.json", "w"), indent=1)
# ---------------------------------------------------------------- Fig 5
d9 = json.load(open("logs/09_joint_restriction.json"))
x9 = d9["curves_x"]
fig, ax = plt.subplots(figsize=(4.8, 3.2))
a = np.array(d9["curve_simplex"], dtype=float)
a = a[a[:, 1] > -1]
c = np.array(d9["curve_clock"], dtype=float)
c = c[c[:, 1] > -1]
p = np.array([[n, v] for n, v in d9["curve_periodic_x40"] if v is not None], dtype=float)
lo = {int(n): v for n, v in d9["curve_fidelity_x40"] if v is not None}
up = {int(n): v for n, v in d9["curve_upper_x40"] if v is not None}
nb = np.array(sorted(up))
upv = np.array([up[n] for n in nb])
lov = np.array([max(lo.get(n, 0.0), 0.0) for n in nb])
ax.fill_between(nb, lov, upv, color=MUTED, alpha=0.22, linewidth=0, label=r"states with concentration $\geq 1/2$: bounds")
ax.plot(nb, upv, "-", color=INK, linewidth=0.9)
ax.plot(nb, lov, "-", color=INK, linewidth=0.9)
for arr, col, m, step, lab in ((a, C1, "o", 8, "trace, area bound"), (c, C2, "s", 6, "trace, corner clock"),
                               (p, C3, "^", 4, "integer areas, exact count")):
    ax.plot(arr[:, 0], arr[:, 1], "-", color=col)
    ax.plot(arr[::step, 0], arr[::step, 1], m, color=col, **mk)
    ax.plot([], [], "-" + m, color=col, label=lab, **mk)
ax.axvline(x9, color=MUTED, linewidth=0.6, linestyle=(0, (3, 3)))
ax.annotate("$n=x_*$", (x9, 1.5), xytext=(4, 0), textcoords="offset points", color=MUTED, fontsize=8)
ax.set_xlabel("number of angular cells $n$")
ax.set_ylabel("logarithm")
ax.set_xlim(0, 112)
ax.set_ylim(0, 56)
h, l = ax.get_legend_handles_labels()
order = [1, 2, 3, 0]
ax.legend([h[k] for k in order], [l[k] for k in order], loc="upper right", ncol=1)
save(fig, "fig5_joint_restriction")
print("figures written to", OUT)
