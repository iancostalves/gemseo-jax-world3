"""
Didactic methodology figures for World3 constant calibration.

FIG 1 : End-to-end calibration pipeline — from historical data ingestion
         through JAX-differentiable simulation, normalised error computation,
         gradient-based optimisation (L-BFGS-B), to sector-level validation.

FIG 2 : Internal anatomy of the calibration loop — showing the JAXChain
         computational graph, forward-mode AD tape, constant-to-initial-state
         mapping, and how the Euler integration produces differentiable outputs.
"""
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import (
    FancyBboxPatch, FancyArrowPatch, Circle, Polygon, Rectangle,
)
from matplotlib.lines import Line2D

# ═══════════════════════════════════════════════════════════════════════════════
# Colour palette
# ═══════════════════════════════════════════════════════════════════════════════
GREEN  = dict(edge="#5C8A2F", fill="#EAF3E2", dark="#3E5E20")
PURPLE = dict(edge="#7B2D8E", fill="#EEE2F3", dark="#4E1A5C")
AMBER  = dict(edge="#B5731E", fill="#FBEEDD", dark="#7A4D12")
YELLOW = dict(edge="#9A8B1E", fill="#FBF6D0", dark="#6B5E12")
BLUE   = dict(edge="#1B6CA8", fill="#E2F0FA", dark="#0E3D63")
CORAL  = dict(edge="#C0392B", fill="#FDEAEA", dark="#7B241C")
TEAL   = dict(edge="#1A7F6D", fill="#E0F5F1", dark="#0E4F44")
SLATE  = dict(edge="#4A6274", fill="#E8EEF2", dark="#2C3E50")
RED, ORANGE, INK, GREY = "#C0392B", "#E8902A", "#222222", "#888888"

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "dejavuserif"})


def rounded_box(ax, cx, cy, w, h, pal, lw=2.2, z=0, alpha=1.0):
    ax.add_patch(FancyBboxPatch(
        (cx - w / 2, cy - h / 2), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.18",
        fc=pal["fill"], ec=pal["edge"], lw=lw, zorder=z, alpha=alpha,
    ))


def label_box(ax, cx, cy, w, h, pal, text, fs=11, lw=1.8, bold=False):
    ax.add_patch(FancyBboxPatch(
        (cx - w / 2, cy - h / 2), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.10",
        fc=pal["fill"], ec=pal["edge"], lw=lw, zorder=3,
    ))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs,
            color=pal["dark"], zorder=4,
            fontweight="bold" if bold else "normal")


def arrow(ax, start, end, color=INK, lw=2.0, style="-|>", rad=0.0):
    cs = f"arc3,rad={rad}" if rad else "arc3,rad=0"
    ax.add_patch(FancyArrowPatch(
        start, end, connectionstyle=cs,
        arrowstyle=style, mutation_scale=16, lw=lw, color=color, zorder=5,
    ))


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 1  — Calibration Pipeline Overview
# ═══════════════════════════════════════════════════════════════════════════════
fig1, ax = plt.subplots(figsize=(14, 10.5))
ax.set_xlim(0, 14)
ax.set_ylim(0, 11)
ax.axis("off")

ax.text(7.0, 10.7, "World3 Constant Calibration Methodology",
        ha="center", va="center", fontsize=16, fontweight="bold", color=INK)

# ── Row 1: Historical Data Sources (top) ──
rounded_box(ax, 3.5, 9.5, 6.0, 1.2, BLUE, lw=2.5)
ax.text(3.5, 9.85, "Historical Calibration Data (1960–2020)", ha="center",
        va="center", fontsize=12, fontweight="bold", color=BLUE["dark"])
ax.text(3.5, 9.15, "Population (POP) • Life Expectancy (LE) • Arable Land (AL)",
        ha="center", va="center", fontsize=10, color=BLUE["dark"])

# Data-source sub-boxes
for i, (txt, x) in enumerate([
    ("UN Population\nDivision", 1.5),
    ("World Bank\n(life expectancy)", 3.5),
    ("FAO/FAOSTAT\n(arable land)", 5.5),
]):
    ax.add_patch(FancyBboxPatch(
        (x - 0.9, 8.55), 1.8, 0.55,
        boxstyle="round,pad=0.01,rounding_size=0.06",
        fc="white", ec=BLUE["edge"], lw=1.2, zorder=3,
    ))
    ax.text(x, 8.82, txt, ha="center", va="center", fontsize=8.5, color=BLUE["dark"])

# ── Excluded data annotation (NR) ──
label_box(ax, 10.5, 9.5, 3.5, 1.2, SLATE,
          "Non-Renewable Resources\n(excluded from objective)\n"
          "nri fixed from proved reserves", fs=9.5)
ax.plot([6.5, 8.75], [9.5, 9.5], "--", color=SLATE["edge"], lw=1.5, zorder=2)

# ── Row 2: Normalisation ──
label_box(ax, 3.5, 7.8, 5.0, 0.8, TEAL,
          r"Normalise by reference year (2000):  $\hat{x}_t = x_t / x_{2000}^{\mathrm{data}}$",
          fs=10.5)
arrow(ax, (3.5, 8.9), (3.5, 8.2), color=BLUE["edge"])

# ── Row 3: Design Variables ──
rounded_box(ax, 10.5, 7.8, 3.8, 0.9, PURPLE, lw=2.2)
ax.text(10.5, 8.05, "Design Variables", ha="center", va="center",
        fontsize=11, fontweight="bold", color=PURPLE["dark"])
ax.text(10.5, 7.6, r"$\theta \in \mathbb{R}^{55}$ (all World3 constants)",
        ha="center", va="center", fontsize=10, color=PURPLE["dark"])

# ── Row 4: JAX-Differentiable Simulation ──
rounded_box(ax, 7.0, 6.0, 10.0, 1.8, GREEN, lw=2.5)
ax.text(7.0, 6.65, "JAX-Differentiable Forward Simulation (1900–2100)", ha="center",
        va="center", fontsize=12, fontweight="bold", color=GREEN["dark"])
ax.text(7.0, 5.9, "Euler integration (jax.lax.scan) • 5 coupled sectors • "
        r"vmap output extraction • $\nabla_\theta$ via forward-mode AD",
        ha="center", va="center", fontsize=9.5, color=GREEN["dark"])
# detail boxes inside
for i, (txt, x) in enumerate([
    ("Agriculture", 3.0), ("Capital", 5.5),
    ("Pollution", 8.0), ("Population", 10.5),
]):
    ax.add_patch(FancyBboxPatch(
        (x - 0.85, 5.25), 1.7, 0.45,
        boxstyle="round,pad=0.01,rounding_size=0.06",
        fc="white", ec=GREEN["edge"], lw=1.1, zorder=3,
    ))
    ax.text(x, 5.47, txt, ha="center", va="center", fontsize=8.5, color=GREEN["dark"])
# Resource sector (greyed out because NR excluded from objective)
ax.add_patch(FancyBboxPatch(
    (12.15, 5.25), 1.7, 0.45,
    boxstyle="round,pad=0.01,rounding_size=0.06",
    fc=SLATE["fill"], ec=SLATE["edge"], lw=1.1, zorder=3,
))
ax.text(13.0, 5.47, "Resource", ha="center", va="center", fontsize=8.5,
        color=SLATE["dark"], style="italic")

arrow(ax, (3.5, 7.4), (3.5, 6.9), color=TEAL["edge"])
arrow(ax, (10.5, 7.35), (10.5, 6.9), color=PURPLE["edge"])

# ── Row 5: Error Computation ──
rounded_box(ax, 5.0, 3.8, 7.5, 1.6, AMBER, lw=2.5)
ax.text(5.0, 4.4, "Normalised Squared-Error Objective", ha="center",
        va="center", fontsize=12, fontweight="bold", color=AMBER["dark"])
ax.text(5.0, 3.7,
        r"$J(\theta) = \sum_t \left(\frac{\hat{p}_t - p_t^{\mathrm{data}}}"
        r"{\,p_{2000}^{\mathrm{data}}}\right)^2 "
        r"+ \left(\frac{\hat{\ell}_t - \ell_t^{\mathrm{data}}}"
        r"{\,\ell_{2000}^{\mathrm{data}}}\right)^2 "
        r"+ \left(\frac{\hat{a}_t - a_t^{\mathrm{data}}}"
        r"{\,a_{2000}^{\mathrm{data}}}\right)^2$",
        ha="center", va="center", fontsize=10, color=AMBER["dark"])

arrow(ax, (5.0, 5.1), (5.0, 4.6), color=GREEN["edge"])

# ── Row 6: Gradient-Based Optimizer ──
rounded_box(ax, 5.0, 2.0, 6.0, 1.2, CORAL, lw=2.5)
ax.text(5.0, 2.4, "L-BFGS-B Gradient-Based Optimisation", ha="center",
        va="center", fontsize=12, fontweight="bold", color=CORAL["dark"])
ax.text(5.0, 1.7, r"Bounded: $0.5\theta^{\mathrm{nom}} \leq \theta \leq "
        r"2\theta^{\mathrm{nom}}$ • Fractions clipped to (0.01, 0.99)",
        ha="center", va="center", fontsize=9.5, color=CORAL["dark"])

arrow(ax, (5.0, 3.0), (5.0, 2.6), color=AMBER["edge"])

# ── Feedback loop ──
ax.annotate("", xy=(0.7, 7.8), xytext=(0.7, 2.0),
            arrowprops=dict(arrowstyle="-|>", color=CORAL["edge"], lw=2.5,
                            connectionstyle="arc3,rad=0.0"))
ax.plot([0.7, 2.0], [2.0, 2.0], "-", color=CORAL["edge"], lw=2.0, zorder=2)
ax.plot([0.7, 8.6], [7.8, 7.8], "-", color=CORAL["edge"], lw=2.0, zorder=2)
ax.text(0.3, 4.9, "update\nconstants\n" + r"$\theta^{(k+1)}$", ha="center",
        va="center", fontsize=9, color=CORAL["dark"], rotation=90, style="italic")

# ── Row 7: Validation ──
label_box(ax, 11.5, 2.0, 3.5, 1.2, GREEN,
          "Sector Validation Plots\nBAU vs Calibrated vs Data\n(5 sector figures)",
          fs=10)
arrow(ax, (8.0, 2.0), (9.75, 2.0), color=CORAL["edge"])

# ── Small inset: time-series sketch ──
_t = np.linspace(0, 3.0, 80)
_bau = 1.0 + 0.4 * _t + 0.1 * np.sin(2 * _t)
_cal = 1.0 + 0.35 * _t + 0.15 * np.sin(1.8 * _t + 0.3)
_dat = 1.0 + 0.37 * np.array([0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]) + 0.08 * np.random.default_rng(42).normal(size=7)
ax.plot(_t + 11.0, _bau * 0.28 + 0.55, "-", color=BLUE["edge"], lw=1.5, zorder=3, alpha=0.8)
ax.plot(_t + 11.0, _cal * 0.28 + 0.55, "--", color=GREEN["edge"], lw=1.5, zorder=3, alpha=0.8)
ax.plot(np.linspace(11.0, 14.0, 7), _dat * 0.28 + 0.55, "o", mfc=RED, mec="white",
        mew=0.8, ms=5, zorder=4)

fig1.tight_layout(rect=[0, 0, 1, 0.97])
fig1.savefig("calibration_methodology_pipeline.pdf", bbox_inches="tight")
fig1.savefig("calibration_methodology_pipeline.png", dpi=180, bbox_inches="tight")
print("saved calibration_methodology_pipeline")


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 2  — Internal Anatomy of the Calibration Loop
# ═══════════════════════════════════════════════════════════════════════════════
fig2, axes = plt.subplots(1, 2, figsize=(14, 7.5))

# ─── Panel (a): JAXChain computational graph ─────────────────────────────────
ax = axes[0]
ax.set_xlim(0, 10)
ax.set_ylim(0, 10)
ax.axis("off")
ax.set_title("(a) Differentiable computational graph (JAXChain)",
             fontsize=12, fontweight="bold", color=INK, pad=10)

# Constants vector at the top
rounded_box(ax, 5.0, 9.2, 6.0, 1.0, PURPLE, lw=2.0)
ax.text(5.0, 9.2, r"$\theta = [\theta_1, \theta_2, \dots, \theta_{55}]$ "
        "(World3 constants)", ha="center", va="center", fontsize=10.5, color=PURPLE["dark"])

# Constant-to-state mapping
rounded_box(ax, 2.5, 7.5, 3.8, 1.0, TEAL, lw=1.8)
ax.text(2.5, 7.8, "Constant → State mapping", ha="center", va="center",
        fontsize=10, fontweight="bold", color=TEAL["dark"])
ax.text(2.5, 7.15, r"ali→al, p1i→p1, nri→nr, …",
        ha="center", va="center", fontsize=9, color=TEAL["dark"], style="italic")
arrow(ax, (3.5, 8.7), (2.5, 8.0), color=PURPLE["edge"], rad=0.15)

# Initial state
label_box(ax, 2.5, 6.0, 3.2, 0.8, BLUE,
          r"$\mathbf{x}_0(\theta)$ (initial state vector)", fs=10)
arrow(ax, (2.5, 7.0), (2.5, 6.4), color=TEAL["edge"])

# RHS function (model equations)
rounded_box(ax, 7.0, 7.5, 3.8, 1.0, GREEN, lw=1.8)
ax.text(7.0, 7.8, "Model RHS (output chain)", ha="center", va="center",
        fontsize=10, fontweight="bold", color=GREEN["dark"])
ax.text(7.0, 7.15, r"$\dot{\mathbf{x}} = f(\mathbf{x}, \theta, t)$",
        ha="center", va="center", fontsize=10, color=GREEN["dark"])
arrow(ax, (6.0, 8.7), (7.0, 8.0), color=PURPLE["edge"], rad=-0.15)

# Euler integrator
rounded_box(ax, 5.0, 4.8, 7.5, 1.6, AMBER, lw=2.2)
ax.text(5.0, 5.35, "Euler Integration (jax.lax.scan)", ha="center",
        va="center", fontsize=11, fontweight="bold", color=AMBER["dark"])
ax.text(5.0, 4.6, r"$\mathbf{x}_{k+1} = \mathbf{x}_k + \Delta t \cdot "
        r"f(\mathbf{x}_k, \theta, t_k)$      "
        r"$k = 0, 1, \dots, N{-}1$",
        ha="center", va="center", fontsize=10, color=AMBER["dark"])

arrow(ax, (2.5, 5.6), (2.5, 5.6), color=BLUE["edge"])
arrow(ax, (2.5, 5.6), (1.8, 5.6), color=BLUE["edge"])
# Connect initial state and RHS to Euler
ax.plot([2.5, 2.5], [5.6, 5.6], "o", mfc=BLUE["edge"], mec="white", ms=6, zorder=6)
arrow(ax, (7.0, 7.0), (7.0, 5.6), color=GREEN["edge"])
arrow(ax, (2.5, 5.6), (1.6, 5.1), color=BLUE["edge"], rad=0.1)

# vmap output extraction
rounded_box(ax, 5.0, 3.0, 6.0, 0.9, SLATE, lw=1.8)
ax.text(5.0, 3.0, "vmap: extract POP, LE, AL at calibration years",
        ha="center", va="center", fontsize=10, color=SLATE["dark"])
arrow(ax, (5.0, 4.0), (5.0, 3.45), color=AMBER["edge"])

# Error computation
rounded_box(ax, 5.0, 1.6, 5.5, 1.0, CORAL, lw=2.0)
ax.text(5.0, 1.9, "Squared-error objective", ha="center",
        va="center", fontsize=10.5, fontweight="bold", color=CORAL["dark"])
ax.text(5.0, 1.25, r"$J = \|\hat{p} - p^{\mathrm{data}}\|^2 / p_{ref}^2 + \cdots$",
        ha="center", va="center", fontsize=10, color=CORAL["dark"])
arrow(ax, (5.0, 2.55), (5.0, 2.1), color=SLATE["edge"])

# AD gradient tape annotation
ax.annotate("", xy=(9.2, 1.6), xytext=(9.2, 9.2),
            arrowprops=dict(arrowstyle="<|-", color=ORANGE, lw=2.8,
                            connectionstyle="arc3,rad=0.0", linestyle="dashed"))
ax.text(9.5, 5.5, "JAX\nforward-mode\nAD tape\n" + r"$\nabla_\theta J$",
        ha="left", va="center", fontsize=9.5, color=ORANGE, fontweight="bold")

# ─── Panel (b): Convergence and bounds illustration ──────────────────────────
ax = axes[1]
ax.set_xlim(0, 10)
ax.set_ylim(0, 10)
ax.axis("off")
ax.set_title("(b) Optimisation convergence & bound strategy",
             fontsize=12, fontweight="bold", color=INK, pad=10)

# Bounds illustration
rounded_box(ax, 5.0, 8.5, 8.5, 2.2, PURPLE, lw=2.0)
ax.text(5.0, 9.35, "Bounds on Constants", ha="center", va="center",
        fontsize=11, fontweight="bold", color=PURPLE["dark"])

# Draw a number line for a generic constant
ax.plot([1.5, 8.5], [8.0, 8.0], "-", color=INK, lw=1.5, zorder=2)
# nominal
nom_x = 5.0
ax.plot([nom_x], [8.0], "D", mfc=PURPLE["edge"], mec="white", mew=1.3, ms=10, zorder=5)
ax.text(nom_x, 7.55, r"$\theta^{\mathrm{nom}}$", ha="center", va="top",
        fontsize=11, color=PURPLE["dark"])
# lower bound
lb_x = 2.5
ax.plot([lb_x, lb_x], [7.75, 8.25], "-", color=RED, lw=3, zorder=4)
ax.text(lb_x, 8.4, r"$0.5\,\theta^{\mathrm{nom}}$", ha="center", va="bottom",
        fontsize=9.5, color=RED)
# upper bound
ub_x = 7.5
ax.plot([ub_x, ub_x], [7.75, 8.25], "-", color=RED, lw=3, zorder=4)
ax.text(ub_x, 8.4, r"$2.0\,\theta^{\mathrm{nom}}$", ha="center", va="bottom",
        fontsize=9.5, color=RED)
# feasible region shading
ax.fill_between([lb_x, ub_x], [7.85, 7.85], [8.15, 8.15],
                alpha=0.2, color=GREEN["edge"], zorder=1)

# Special case: fractions
ax.text(5.0, 7.3, "Fraction-type constants: clipped to [0.01, 0.99]\n"
        "(lfh, pl, lfpf, frpm, imef, fipm, fioacc)",
        ha="center", va="center", fontsize=9, color=PURPLE["dark"], style="italic")

# Convergence sketch
rounded_box(ax, 5.0, 4.5, 8.5, 4.0, GREEN, lw=2.0)
ax.text(5.0, 6.3, "L-BFGS-B Convergence", ha="center", va="center",
        fontsize=11, fontweight="bold", color=GREEN["dark"])

# Sketch a convergence curve
_it = np.linspace(0, 6, 100)
_loss = 3.5 * np.exp(-0.8 * _it) + 0.3 + 0.15 * np.exp(-0.3 * _it) * np.sin(5 * _it)
# Scale to fit in box
_it_sc = _it / 6 * 7.0 + 1.5
_loss_sc = _loss / 4.0 * 2.8 + 3.0
ax.plot(_it_sc, _loss_sc, "-", color=GREEN["edge"], lw=2.5, zorder=3)
ax.plot([1.5], [_loss_sc[0]], "o", mfc=CORAL["edge"], mec="white", mew=1.2, ms=9, zorder=4)
ax.plot([8.5], [_loss_sc[-1]], "*", mfc=GREEN["edge"], mec="white", mew=1.0, ms=14, zorder=4)
ax.text(1.5, _loss_sc[0] + 0.25, "start\n(nominal)", ha="center", va="bottom",
        fontsize=9, color=CORAL["dark"])
ax.text(8.5, _loss_sc[-1] - 0.25, "converged\n(calibrated)", ha="center", va="top",
        fontsize=9, color=GREEN["dark"])
# Axes labels
ax.text(5.0, 2.8, "Iteration →", ha="center", va="center", fontsize=10, color=GREY)
ax.text(1.1, 4.5, r"$J(\theta)$", ha="center", va="center", fontsize=11,
        color=GREY, rotation=90)

# Key insight box
rounded_box(ax, 5.0, 1.3, 8.5, 1.6, AMBER, lw=2.0)
ax.text(5.0, 1.8, "Key Design Choices", ha="center", va="center",
        fontsize=11, fontweight="bold", color=AMBER["dark"])
ax.text(5.0, 1.05,
        "• Constants as dynamic JAX inputs → end-to-end gradients\n"
        "• nri fixed (not optimised) — reserves grew, contradicts model\n"
        "• Reference-year normalisation → equal per-variable contribution",
        ha="center", va="center", fontsize=9.5, color=AMBER["dark"])

fig2.tight_layout()
fig2.savefig("calibration_methodology_anatomy.pdf", bbox_inches="tight")
fig2.savefig("calibration_methodology_anatomy.png", dpi=180, bbox_inches="tight")
print("saved calibration_methodology_anatomy")
