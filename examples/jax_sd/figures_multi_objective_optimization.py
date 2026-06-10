"""
Didactic methodology figures for multi-objective policy optimization on World3.

FIG 1 : End-to-end pipeline overview — from calibrated World3 model through
         piecewise-linear control parameterisation, JAX-based forward simulation,
         time-discounted dual objectives (HWI & EF), to Pareto front via mNBI.

FIG 2 : Detailed schematic of the mNBI (modified Normal Boundary Intersection)
         Pareto exploration — showing the utopia point, payoff table, CHIM plane,
         normal direction, and how sub-problems carve out the efficient frontier.
"""
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import (
    FancyBboxPatch, FancyArrowPatch, Circle, Arc, Polygon, Rectangle,
    ConnectionPatch,
)
from matplotlib.lines import Line2D

# ═══════════════════════════════════════════════════════════════════════════════
# Colour palette (consistent with figures_methods.py)
# ═══════════════════════════════════════════════════════════════════════════════
GREEN  = dict(edge="#5C8A2F", fill="#EAF3E2", dark="#3E5E20")
PURPLE = dict(edge="#7B2D8E", fill="#EEE2F3", dark="#4E1A5C")
AMBER  = dict(edge="#B5731E", fill="#FBEEDD", dark="#7A4D12")
YELLOW = dict(edge="#9A8B1E", fill="#FBF6D0", dark="#6B5E12")
BLUE   = dict(edge="#1B6CA8", fill="#E2F0FA", dark="#0E3D63")
CORAL  = dict(edge="#C0392B", fill="#FDEAEA", dark="#7B241C")
TEAL   = dict(edge="#1A7F6D", fill="#E0F5F1", dark="#0E4F44")
RED, ORANGE, INK, GREY = "#C0392B", "#E8902A", "#222222", "#888888"

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "dejavuserif"})


def rounded_box(ax, cx, cy, w, h, pal, lw=2.2, z=0, alpha=1.0):
    """Draw a rounded rectangle centred at (cx, cy)."""
    ax.add_patch(FancyBboxPatch(
        (cx - w / 2, cy - h / 2), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.18",
        fc=pal["fill"], ec=pal["edge"], lw=lw, zorder=z, alpha=alpha,
    ))


def label_box(ax, cx, cy, w, h, pal, text, fs=11, lw=1.8, bold=False):
    """Draw a labelled rounded box."""
    ax.add_patch(FancyBboxPatch(
        (cx - w / 2, cy - h / 2), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.10",
        fc=pal["fill"], ec=pal["edge"], lw=lw, zorder=3,
    ))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs,
            color=pal["dark"], zorder=4,
            fontweight="bold" if bold else "normal")


def arrow(ax, start, end, color=INK, lw=2.0, style="->", rad=0.0):
    """Draw a curved arrow."""
    cs = f"arc3,rad={rad}" if rad else "arc3,rad=0"
    ax.add_patch(FancyArrowPatch(
        start, end, connectionstyle=cs,
        arrowstyle=style, mutation_scale=16, lw=lw, color=color, zorder=5,
    ))


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 1  — Multi-Objective Policy Optimization Pipeline
# ═══════════════════════════════════════════════════════════════════════════════
fig1, ax = plt.subplots(figsize=(14, 9.5))
ax.set_xlim(0, 14)
ax.set_ylim(0, 10)
ax.axis("off")

# ── Title ──
ax.text(7.0, 9.7, "Multi-Objective Policy Optimization Pipeline",
        ha="center", va="center", fontsize=16, fontweight="bold", color=INK)

# ── Stage 1: Calibrated World3 Model (top-left) ──
rounded_box(ax, 2.5, 8.2, 4.2, 1.4, GREEN, lw=2.5, z=0)
ax.text(2.5, 8.6, "Calibrated World3 Model", ha="center", va="center",
        fontsize=12, fontweight="bold", color=GREEN["dark"])
ax.text(2.5, 8.0, "55 constants optimised against\nhistorical data (1960–2020)",
        ha="center", va="center", fontsize=9.5, color=GREEN["dark"])

# ── Stage 2: Initial State Extraction ──
label_box(ax, 2.5, 6.5, 3.6, 0.9, TEAL,
          "Extract state at $t_0$ = 2000\n(population, capital, resources…)", fs=10)
arrow(ax, (2.5, 7.5), (2.5, 6.95), color=GREEN["edge"])

# ── Stage 3: Control Parameterisation (centre-left) ──
rounded_box(ax, 2.5, 4.6, 4.5, 2.0, PURPLE, lw=2.5, z=0)
ax.text(2.5, 5.35, "Control Parameterisation", ha="center", va="center",
        fontsize=12, fontweight="bold", color=PURPLE["dark"])
ax.text(2.5, 4.7, "Piecewise-linear (decadal nodes)\n"
        r"$\mathbf{u} = [\mathrm{fioaa},\,\mathrm{fioac},\,\mathrm{fioas}]$",
        ha="center", va="center", fontsize=10, color=PURPLE["dark"])
ax.text(2.5, 3.9, r"1st-order lag smoothing $(\tau=25\,\mathrm{yr})$",
        ha="center", va="center", fontsize=9.5, color=PURPLE["dark"], style="italic")
arrow(ax, (2.5, 6.05), (2.5, 5.6), color=TEAL["edge"])

# small illustration: piecewise-linear trajectory
_tt = np.linspace(0.7, 4.3, 100)
_uline = 3.35 + 0.15 * np.sin(2.2 * (_tt - 0.7))
ax.plot(_tt, _uline, "-", color=PURPLE["edge"], lw=1.3, zorder=3, alpha=0.6)
_tc = np.linspace(0.7, 4.3, 6)
_uc = 3.35 + 0.15 * np.sin(2.2 * (_tc - 0.7))
ax.plot(_tc, _uc, "o", mfc=PURPLE["edge"], mec="white", mew=1.0, ms=6, zorder=4)

# ── Stage 4: JAX Forward Simulation (centre) ──
rounded_box(ax, 8.0, 6.5, 4.8, 2.2, BLUE, lw=2.5, z=0)
ax.text(8.0, 7.3, "JAX Forward Simulation", ha="center", va="center",
        fontsize=12, fontweight="bold", color=BLUE["dark"])
ax.text(8.0, 6.7, "Euler ODE integration via jax.lax.scan\n"
        "5 coupled sectors × 200 timesteps",
        ha="center", va="center", fontsize=10, color=BLUE["dark"])
ax.text(8.0, 5.95, r"End-to-end AD: $\nabla_{\mathbf{u}} J$ via JAX",
        ha="center", va="center", fontsize=10, color=BLUE["dark"], style="italic")

# Arrows into simulation
arrow(ax, (4.75, 6.5), (5.6, 6.5), color=TEAL["edge"])
arrow(ax, (4.75, 4.8), (5.6, 5.9), color=PURPLE["edge"], rad=-0.2)

# ── Stage 5: Dual Objectives (right-centre) ──
rounded_box(ax, 8.0, 3.8, 5.0, 2.0, AMBER, lw=2.5, z=0)
ax.text(8.0, 4.55, "Dual Time-Discounted Objectives", ha="center", va="center",
        fontsize=12, fontweight="bold", color=AMBER["dark"])
ax.text(6.2, 3.85, r"$\max\;\sum_t \delta^t \cdot \mathrm{HWI}(t)\cdot\mathrm{POP}(t)$",
        ha="left", va="center", fontsize=10, color=AMBER["dark"])
ax.text(6.2, 3.25, r"$\min\;\sum_t \delta^t \cdot \mathrm{EF}(t)$",
        ha="left", va="center", fontsize=10, color=AMBER["dark"])
ax.text(10.1, 3.05, r"$\delta = \frac{1}{1+r},\; r=4\%$", ha="center",
        va="center", fontsize=9.5, color=AMBER["dark"], style="italic")

arrow(ax, (8.0, 5.4), (8.0, 4.8), color=BLUE["edge"])

# ── Stage 6: Constraint ──
label_box(ax, 12.5, 6.5, 2.6, 1.0, CORAL,
          "Feasibility\n" + r"$\sum_k u_k \leq 1$" + "\n(non-negative fioai)", fs=9.5)
arrow(ax, (11.8, 6.5), (10.4, 6.5), color=CORAL["edge"], style="-|>")

# ── Stage 7: Pareto front / mNBI (bottom) ──
rounded_box(ax, 8.0, 1.3, 6.0, 1.8, YELLOW, lw=2.5, z=0)
ax.text(8.0, 1.9, "mNBI Pareto Exploration (GEMSEO)", ha="center", va="center",
        fontsize=12, fontweight="bold", color=YELLOW["dark"])
ax.text(8.0, 1.15, "10 interior sub-problems + 2 anchors  →  Pareto front\n"
        "Each sub-problem solved by SLSQP (gradient-based, constrained)",
        ha="center", va="center", fontsize=9.5, color=YELLOW["dark"])

arrow(ax, (8.0, 2.8), (8.0, 2.2), color=AMBER["edge"])

# ── Feedback loop arrow (optimizer → control parameterisation) ──
ax.annotate("", xy=(0.5, 4.6), xytext=(0.5, 1.3),
            arrowprops=dict(arrowstyle="-|>", color=YELLOW["edge"], lw=2.5,
                            connectionstyle="arc3,rad=0.0"))
ax.plot([0.5, 2.5], [4.6, 4.6], "-", color=YELLOW["edge"], lw=2.0, zorder=2)
ax.plot([0.5, 5.0], [1.3, 1.3], "-", color=YELLOW["edge"], lw=2.0, zorder=2)
ax.text(0.2, 3.0, "update\ndesign\nvariables", ha="center", va="center",
        fontsize=9, color=YELLOW["dark"], rotation=90, style="italic")

# ── Small Pareto inset sketch ──
_ef = np.linspace(0.6, 2.0, 50)
_hwi = 2.5 - 1.3 * ((_ef - 0.6) / 1.4) ** 0.6
ax.plot(_ef + 11.0, _hwi - 0.9, "-", color=RED, lw=2.5, zorder=4)
ax.plot(np.linspace(11.3, 12.6, 8), (2.5 - 1.3 * ((np.linspace(0.3, 1.7, 8) - 0.0) / 2.0) ** 0.6) - 0.9,
        "o", mfc=RED, mec="white", mew=1.0, ms=6, zorder=5)
ax.text(12.0, 1.85, "Pareto\nfront", ha="center", va="center", fontsize=9,
        color=RED, style="italic")
ax.text(12.3, 0.55, r"EF $\rightarrow$", ha="center", va="center", fontsize=8.5, color=GREY)
ax.text(10.8, 1.2, r"$\leftarrow$ HWI", ha="center", va="center", fontsize=8.5,
        color=GREY, rotation=90)

fig1.tight_layout(rect=[0, 0, 1, 0.97])
fig1.savefig("multi_objective_optimization_methodology.pdf", bbox_inches="tight")
fig1.savefig("multi_objective_optimization_methodology.png", dpi=180, bbox_inches="tight")
print("saved multi_objective_optimization_methodology")


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 2  — mNBI Pareto Exploration Schematic
# ═══════════════════════════════════════════════════════════════════════════════
fig2, axes = plt.subplots(1, 2, figsize=(14, 6.5))

# ─── Panel (a): Objective-space geometry ─────────────────────────────────────
ax = axes[0]
ax.set_xlim(-0.5, 6.5)
ax.set_ylim(-0.5, 6.5)
ax.set_aspect("equal")
ax.set_xlabel(r"$f_1$ : Ecological Footprint (EF)", fontsize=11, color=INK)
ax.set_ylabel(r"$f_2$ : $-$ Total Welfare ($-$HWI$\times$POP)", fontsize=11, color=INK)
ax.set_title("(a) mNBI geometry in objective space", fontsize=13, fontweight="bold", color=INK)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

# Feasible region boundary (convex Pareto front)
t_par = np.linspace(0, 1, 200)
pf_x = 0.8 + 4.5 * t_par ** 1.4
pf_y = 5.0 - 4.2 * t_par ** 0.7
ax.fill_between(pf_x, pf_y, 6.5, alpha=0.08, color=GREY)
ax.plot(pf_x, pf_y, "-", color=INK, lw=2.8, zorder=3, label="Pareto front")

# Utopia point
ux, uy = 0.8, 0.8
ax.plot([ux], [uy], "*", mfc=AMBER["edge"], mec=INK, mew=1.0, ms=18, zorder=6)
ax.text(ux + 0.25, uy - 0.3, "utopia\npoint", ha="left", va="top", fontsize=10,
        color=AMBER["dark"], fontweight="bold")

# Anchor points
a1 = (0.8, 5.0)   # best EF anchor
a2 = (5.3, 0.8)   # best HWI anchor
ax.plot(*a1, "D", mfc=GREEN["edge"], mec="white", mew=1.4, ms=12, zorder=5)
ax.plot(*a2, "D", mfc=PURPLE["edge"], mec="white", mew=1.4, ms=12, zorder=5)
ax.text(a1[0] - 0.3, a1[1] + 0.2, r"$f^{*,1}$ (min EF)", ha="right", va="bottom",
        fontsize=10, color=GREEN["dark"])
ax.text(a2[0] + 0.15, a2[1] - 0.25, r"$f^{*,2}$ (max HWI)", ha="left", va="top",
        fontsize=10, color=PURPLE["dark"])

# CHIM plane (line connecting anchors in 2-D)
ax.plot([a1[0], a2[0]], [a1[1], a2[1]], "--", color=BLUE["edge"], lw=2.0, zorder=4)
ax.text(3.0, 3.4, "CHIM\nplane", ha="center", va="center", fontsize=10,
        color=BLUE["dark"], fontweight="bold", rotation=-42)

# Normal direction from a point on CHIM
mid = (2.5, 3.2)
# unit normal pointing into feasible set
dx, dy = a2[0] - a1[0], a2[1] - a1[1]
norm_len = np.sqrt(dx ** 2 + dy ** 2)
nx, ny = -dy / norm_len, dx / norm_len  # perpendicular
end_n = (mid[0] + 1.8 * nx, mid[1] + 1.8 * ny)
ax.annotate("", xy=end_n, xytext=mid,
            arrowprops=dict(arrowstyle="-|>", color=RED, lw=2.2))
ax.text(end_n[0] + 0.15, end_n[1] + 0.1, r"$\hat{n}$ (normal)", ha="left",
        va="bottom", fontsize=10, color=RED)

# Sub-problem solutions on the Pareto front
n_sub = 8
beta = np.linspace(0, 1, n_sub + 2)
for b in beta[1:-1]:
    px = a1[0] + b * (a2[0] - a1[0])
    py = a1[1] + b * (a2[1] - a1[1])
    # project onto Pareto front (approximate)
    t_approx = b
    fx = 0.8 + 4.5 * t_approx ** 1.4
    fy = 5.0 - 4.2 * t_approx ** 0.7
    ax.plot([px], [py], "x", color=BLUE["edge"], ms=8, mew=1.8, zorder=4)
    ax.plot([fx], [fy], "o", mfc=RED, mec="white", mew=1.2, ms=9, zorder=5)
    ax.plot([px, fx], [py, fy], ":", color=GREY, lw=1.0, zorder=2)

ax.legend(loc="upper right", fontsize=10, framealpha=0.9)

# ─── Panel (b): Algorithm workflow ───────────────────────────────────────────
ax = axes[1]
ax.set_xlim(0, 10)
ax.set_ylim(0, 10)
ax.axis("off")
ax.set_title("(b) mNBI algorithm workflow", fontsize=13, fontweight="bold", color=INK)

# Steps as labelled boxes with arrows
steps = [
    (5.0, 9.0, BLUE, "1. Solve anchor problems\n"
     r"$\min f_1$ (pure EF), $\min f_2$ (pure HWI)"),
    (5.0, 7.2, GREEN, "2. Construct payoff table\n"
     r"→ utopia point $f^U$ + CHIM vertices"),
    (5.0, 5.4, PURPLE, "3. Distribute $\\beta_k$ on CHIM\n"
     r"$\beta_k = k/(n+1),\; k=1,\dots,n$"),
    (5.0, 3.6, AMBER, "4. For each $\\beta_k$: SLSQP sub-problem\n"
     r"$\min\; t \;$ s.t. $\; \Phi\beta + t\hat{n} = f(x)$"),
    (5.0, 1.8, CORAL, "5. Collect Pareto-optimal points\n"
     "Filter dominated solutions → efficient frontier"),
]

bw, bh = 7.4, 1.2
for (cx, cy, pal, txt) in steps:
    rounded_box(ax, cx, cy, bw, bh, pal, lw=2.0, z=0)
    ax.text(cx, cy, txt, ha="center", va="center", fontsize=10.5, color=pal["dark"])

for i in range(len(steps) - 1):
    y_top = steps[i][1] - bh / 2
    y_bot = steps[i + 1][1] + bh / 2
    arrow(ax, (5.0, y_top), (5.0, y_bot), color=INK, lw=2.0, style="-|>")

# Side annotation: SLSQP details
ax.text(9.6, 3.6, "SLSQP\n• gradient-based\n• bound constraints\n"
        r"• $\sum u_k \leq 1$" + "\n• JAX Jacobians",
        ha="center", va="center", fontsize=9, color=AMBER["dark"],
        bbox=dict(boxstyle="round,pad=0.3", fc=AMBER["fill"], ec=AMBER["edge"], lw=1.2))

fig2.tight_layout()
fig2.savefig("mnbi_pareto_methodology.pdf", bbox_inches="tight")
fig2.savefig("mnbi_pareto_methodology.png", dpi=180, bbox_inches="tight")
print("saved mnbi_pareto_methodology")
