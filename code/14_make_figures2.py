"""
Figures 6 to 8 of the manuscript (Section 8), built from the JSON logs of scripts 11, 12 and 16.
Palette: three categorical slots (#257de0, #f47230, #00b894 on a white surface).
Every series has its own marker or line style and a legend entry.
Run: .venv/bin/python code/14_make_figures2.py
"""
import json
import os
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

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
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "manuscript", "figures")
os.makedirs(OUT, exist_ok=True)
mk = dict(markeredgecolor="white", markeredgewidth=0.8)


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.pdf")
    fig.savefig(f"{OUT}/{name}.png", dpi=200)
    plt.close(fig)


def load(name):
    return json.load(open(os.path.join(ROOT, "logs", name)))


# ---------------------------------------------------------------- Fig 6: lattice illustration
d = load("11_lattice_unruh.json")
rows = [r for r in d["part1"]["2000"] if "kappa_fit_times_24pi" in r]
betas = np.array([r["beta"] for r in rows])
meas = np.array([r["kappa_fit_times_24pi"] * (1 / r["beta"] ** 2 - 1) for r in rows])
bb = np.linspace(0.45, 3.2, 300)
fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.7))
ax = axs[0]
ax.plot(bb, 1 / bb ** 2 - 1, "-", color=MUTED, linewidth=1.2, label=r"conformal field theory, $1/\beta^2-1$")
ax.plot(betas, meas, "o", color=C1, label="fitted coefficient, 2000 sites", **mk)
ax.plot([1.0], [0.0], "s", color=C2, label=r"$\beta=1$: the vacuum", **mk)
ax.axhline(0, color=MUTED, linewidth=0.6)
ax.set_xlabel(r"power $\beta$ of the reduced density matrix")
ax.set_ylabel(r"coefficient $\times\,(1/\beta^2-1)$")
ax.legend(loc="upper right")
ax.set_title("(a) uniform component of the energy density", fontsize=9, loc="left")
ax = axs[1]
p2 = d["part2"]
Ls = np.array([r["L"] for r in p2], float)
ax.plot(Ls, [r["S"] for r in p2], "-o", color=C1, label=r"entropy $S$", **mk)
ax.plot(Ls, [r["Var_K"] for r in p2], "-s", color=C2, label="variance of the modular Hamiltonian", **mk)
ax.set_xscale("log", base=2)
ax.set_xlabel(r"number of sites $L$")
ax.set_ylabel("nats")
ax.legend(loc="upper left")
ax.set_title(r"(b) growth as $\frac{1}{3}\ln L$", fontsize=9, loc="left")
fig.tight_layout()
save(fig, "fig6_lattice_unruh")

# ---------------------------------------------------------------- Fig 7: coefficient versus cell size
rr = np.geomspace(0.3, 1000, 400)
fig, ax = plt.subplots(figsize=(4.2, 3.0))
for c0, col, m, lab in ((0.1, C3, "^", r"simplex, $c_0=0.1$"), (1.0, C1, "o", r"simplex, $c_0=1$"), (10.0, C2, "s", r"simplex, $c_0=10$")):
    ax.plot(rr, 1 + (1 + np.log(c0 * rr)) / rr, "-", color=col, label=lab, marker=m, markevery=40, **mk)
ax.plot(rr, 1 + np.log(1 - np.exp(-rr)) / rr, "--", color=INK, linewidth=1.2, label=r"box, $c_0=1$")
ax.axhline(1.0, color=MUTED, linewidth=0.8)
ax.set_xscale("log")
ax.set_ylim(-1.0, 4.5)
ax.set_xlabel(r"cell size $r_n=s_*/n$ in units $4G_N\hbar$")
ax.set_ylabel(r"coefficient of $s_*$")
ax.legend(loc="upper right")
save(fig, "fig7_coefficient")

# ---------------------------------------------------------------- Fig 8: count of clock states in JT gravity
d = load("16_jt_count_test.json")
Lb = np.array(d["Lb"], float)
fig, ax = plt.subplots(figsize=(4.4, 3.0))
ax.plot(Lb, [r["n_half"] for r in d["perturbative"]], "-", color=INK, linewidth=1.4, label="perturbative theory")
for Nw, col, m in ((20, C3, "^"), (40, C2, "s"), (80, C1, "o")):
    rows = d["completed"][f"{Nw}_picket"]
    ax.plot(Lb, [r["predicted"] for r in rows], "-", color=col, linewidth=0.9)
    ax.plot(Lb, [r["n_half"] for r in rows], m, color=col, label=f"equally spaced, {Nw} levels", **mk)
rows = d["completed"]["80_gue"]
ax.plot(Lb, [r["n_half"] for r in rows], "o", markerfacecolor="white", markeredgecolor=C1, markeredgewidth=1.1,
        markersize=4.5, label="random matrix statistics, 80 levels")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_ylim(1.5, 1200)
ax.set_xlabel(r"bound $L_b$ on the clock")
ax.set_ylabel("number of independent states")
ax.legend(loc="upper left")
save(fig, "fig8_jt_count")
print("figures written to", OUT)
