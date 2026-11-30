"""Didactic figures for the World3 constant-calibration method.

Companion to ``figures_methods.py`` / ``figures_policy_opt.py`` (same visual
vocabulary).  These schematics document the methodology implemented in
``world3_calibration.py``:

  FIG 1 : calibration as an end-to-end *differentiable* optimization loop
          constants -> World3 ODE (scan) -> sample @ data years -> error J(c)
          with a JAX-autodiff backward pass feeding L-BFGS-B.
  FIG 2 : three design choices that make the calibration well-posed
          (a) per-variable normalization (comparable magnitudes)
          (b) why ``nri`` is fixed from data and ``nrfr`` is excluded from J
          (c) bound-constrained gradient descent on the error surface

The figures are conceptual; numbers shown are illustrative, not fitted.
"""
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Ellipse

# --- shared palette ----------------------------------------------------------
GREEN  = dict(edge="#5C8A2F", fill="#EAF3E2", dark="#3E5E20")
PURPLE = dict(edge="#7B2D8E", fill="#EEE2F3", dark="#4E1A5C")
AMBER  = dict(edge="#B5731E", fill="#FBEEDD", dark="#7A4D12")
YELLOW = dict(edge="#9A8B1E", fill="#FBF6D0", dark="#6B5E12")
BLUE   = dict(edge="#2C6E9B", fill="#E1EEF6", dark="#163B54")
RED, ORANGE, INK, GREY = "#C0392B", "#E8902A", "#222222", "#888888"

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "dejavuserif"})


# --- helpers -----------------------------------------------------------------
def box(ax, cx, cy, w, h, pal, lw=2.0, z=3, rounding=0.12):
    ax.add_patch(FancyBboxPatch(
        (cx - w / 2, cy - h / 2), w, h,
        boxstyle=f"round,pad=0.02,rounding_size={rounding}",
        fc=pal["fill"], ec=pal["edge"], lw=lw, zorder=z))


def stage(ax, cx, cy, w, h, pal, title, body=None,
          title_fs=12.5, body_fs=9.6, lw=2.0, z=3):
    box(ax, cx, cy, w, h, pal, lw=lw, z=z)
    if body:
        ax.text(cx, cy + h * 0.27, title, ha="center", va="center",
                fontsize=title_fs, fontweight="bold", color=pal["dark"], zorder=z + 1)
        ax.text(cx, cy - h * 0.17, body, ha="center", va="center",
                fontsize=body_fs, color=INK, zorder=z + 1)
    else:
        ax.text(cx, cy, title, ha="center", va="center",
                fontsize=title_fs, fontweight="bold", color=pal["dark"], zorder=z + 1)


def arrow(ax, p0, p1, color=INK, lw=2.0, rad=0.0, style="-|>", ms=16, z=2, ls="-"):
    ax.add_patch(FancyArrowPatch(
        p0, p1, connectionstyle=f"arc3,rad={rad}",
        arrowstyle=style, mutation_scale=ms, lw=lw, color=color,
        zorder=z, linestyle=ls))


# =============================================================================
# FIGURE 1 -- calibration as a differentiable optimization loop
# =============================================================================
fig1, ax = plt.subplots(figsize=(14.2, 6.4))
ax.set_xlim(0, 14.2)
ax.set_ylim(0, 6.4)
ax.axis("off")

yb = 4.5
W, H = 2.7, 1.7
cxs = [1.75, 5.05, 8.35, 11.65]

stage(ax, cxs[0], yb, W, H, PURPLE, "Design variables",
      "55 World3 constants\nvector $c$")
stage(ax, cxs[1], yb, W, H, GREEN, "World3 simulation",
      "Euler ODE via\n$jax.lax.scan$\n(differentiable)", body_fs=9.2)
stage(ax, cxs[2], yb, W, H, BLUE, "Sample @ data years",
      "$pop,\\,le,\\,al$\n(1960–2020)")
stage(ax, cxs[3], yb, W, H, AMBER, "Objective",
      "$J(c)=\\sum\\left(\\frac{sim-data}{ref}\\right)^{2}$", body_fs=10.0)

# forward arrows (top)
for a, b in zip(cxs[:-1], cxs[1:]):
    arrow(ax, (a + W / 2, yb + 0.18), (b - W / 2, yb + 0.18), color=INK, lw=2.2)
ax.text((cxs[0] + cxs[3]) / 2, yb + H / 2 + 0.35, "forward simulation",
        ha="center", va="center", fontsize=10, color=INK, style="italic")

# backward autodiff chain (dashed, just under the band)
for a, b in zip(cxs[1:], cxs[:-1]):
    arrow(ax, (a - W / 2, yb - 0.5), (b + W / 2, yb - 0.5),
          color=PURPLE["edge"], lw=1.8, ls=(0, (6, 3)), ms=14)
ax.text((cxs[0] + cxs[3]) / 2, yb - 0.95,
        "JAX autodiff (forward-mode):  $\\partial J/\\partial c$  through the ODE integration",
        ha="center", va="center", fontsize=9.8, color=PURPLE["dark"], style="italic")

# L-BFGS-B optimizer box + closing loop
box(ax, 6.7, 1.7, 7.2, 1.15, YELLOW, lw=1.9)
ax.text(6.7, 1.95, "L-BFGS-B  ·  bound-constrained quasi-Newton",
        ha="center", va="center", fontsize=11, fontweight="bold", color=YELLOW["dark"])
ax.text(6.7, 1.45, "uses $\\nabla J$ to propose new constants  $c \\leftarrow c - $ step",
        ha="center", va="center", fontsize=9.4, color=INK)

arrow(ax, (cxs[3], yb - H / 2), (10.3, 2.27),
      color=PURPLE["edge"], lw=1.9, rad=-0.18, ls=(0, (6, 3)))
ax.text(11.7, 3.2, "$\\nabla J$", ha="center", va="center",
        fontsize=11, color=PURPLE["dark"])
arrow(ax, (3.1, 2.27), (cxs[0], yb - H / 2),
      color=PURPLE["edge"], lw=2.0, rad=-0.18)
ax.text(1.9, 3.2, "new $c$", ha="center", va="center",
        fontsize=10, color=PURPLE["dark"])

# convergence note
ax.text(6.7, 0.7, "iterate until  $J$  converges  "
        "($x_{tol}=10^{-4}$, $f_{tol}=10^{-6}$, $\\leq 1000$ iters)",
        ha="center", va="center", fontsize=9.2, color="#666", style="italic")

fig1.suptitle("World3 calibration — an end-to-end differentiable optimization loop",
              y=0.985, fontsize=14.5, fontweight="bold")
fig1.tight_layout(rect=[0, 0, 1, 0.95])
fig1.savefig("calibration_pipeline.pdf", bbox_inches="tight")
fig1.savefig("calibration_pipeline.png", dpi=170, bbox_inches="tight")
print("saved calibration_pipeline")


# =============================================================================
# FIGURE 2 -- three design choices
# =============================================================================
fig2, axes = plt.subplots(1, 3, figsize=(15.0, 5.2))
pals = [BLUE, AMBER, GREEN]
for a, pal in zip(axes, pals):
    a.set_xlim(0, 10)
    a.set_ylim(0, 10)
    a.axis("off")
    a.add_patch(FancyBboxPatch((0.3, 0.3), 9.4, 9.4,
                boxstyle="round,pad=0.02,rounding_size=0.18",
                fc="#FCFCFA", ec=pal["edge"], lw=2.0, zorder=-2))

# ---- (a) normalization across scales ---------------------------------------
ax = axes[0]
ax.text(0.6, 9.35, "(a)  normalize each variable", ha="left", va="top",
        fontsize=12.5, fontweight="bold", color=BLUE["dark"])
ax.text(5.0, 8.55, "÷ value at year 2000  →  equal weight in $J$",
        ha="center", va="center", fontsize=9.4, color="#555", style="italic")


def bar(ax, x, h, w, color, base=2.0):
    ax.add_patch(Rectangle((x - w / 2, base), w, h, fc=color, ec="none",
                           alpha=0.9, zorder=3))


# raw: pop dwarfs le
ax.text(2.55, 7.95, "raw residuals", ha="center", va="center",
        fontsize=9.6, color=INK, fontweight="bold")
bar(ax, 1.9, 5.6, 0.85, BLUE["edge"])
bar(ax, 3.2, 0.18, 0.85, RED)
ax.text(1.9, 1.6, "$pop$\n$\\sim\\!6{\\times}10^{9}$", ha="center", va="top",
        fontsize=8.6, color=BLUE["dark"])
ax.text(3.2, 1.6, "$le$\n$\\sim\\!67$", ha="center", va="top",
        fontsize=8.6, color=RED)
ax.plot([1.0, 4.1], [2.0, 2.0], "-", color="#999", lw=1.2)

# arrow
arrow(ax, (4.35, 4.6), (5.65, 4.6), color="#555", lw=2.0, ms=15)
ax.text(5.0, 5.05, "normalize", ha="center", va="center", fontsize=9, color="#555")

# normalized: comparable
ax.text(7.45, 7.95, "normalized", ha="center", va="center",
        fontsize=9.6, color=INK, fontweight="bold")
bar(ax, 6.8, 3.4, 0.85, BLUE["edge"])
bar(ax, 8.1, 3.0, 0.85, RED)
ax.text(6.8, 1.6, "$pop/ref$", ha="center", va="top", fontsize=8.6, color=BLUE["dark"])
ax.text(8.1, 1.6, "$le/ref$", ha="center", va="top", fontsize=8.6, color=RED)
ax.plot([5.9, 9.0], [2.0, 2.0], "-", color="#999", lw=1.2)
ax.text(5.0, 0.95, "ref = data at 2000 (all 3 sources present)",
        ha="center", va="center", fontsize=8.8, color="#666", style="italic")

# ---- (b) nri fixed / nrfr excluded -----------------------------------------
ax = axes[1]
ax.text(0.6, 9.35, "(b)  fix $nri$, exclude $nrfr$", ha="left", va="top",
        fontsize=12.5, fontweight="bold", color=AMBER["dark"])

# mini time axis 1980..2020
gx0, gx1, gy0, gy1 = 1.8, 8.6, 2.4, 7.6
ax.annotate("", xy=(gx1 + 0.3, gy0), xytext=(gx0 - 0.3, gy0),
            arrowprops=dict(arrowstyle="-|>", color="#555", lw=1.3))
ax.annotate("", xy=(gx0, gy1 + 0.3), xytext=(gx0, gy0),
            arrowprops=dict(arrowstyle="-|>", color="#555", lw=1.3))
for yr, xx in [(1980, gx0), (2000, (gx0 + gx1) / 2), (2020, gx1)]:
    ax.text(xx, gy0 - 0.45, str(yr), ha="center", va="top", fontsize=8.6, color="#555")

xs = np.linspace(gx0, gx1, 100)
# oil reserves rising ~2.5x (data)
res = gy0 + 0.6 + (gy1 - gy0 - 0.9) * (np.linspace(0, 1, 100) ** 0.85)
ax.plot(xs, res, "-", color=BLUE["edge"], lw=2.8, zorder=3)
ax.plot([gx1], [res[-1]], "o", mfc=BLUE["edge"], mec="white", mew=1.2, ms=9, zorder=4)
ax.text(gx1 + 0.15, res[-1], "oil reserves\n(data, ×2.5)", ha="left", va="center",
        fontsize=8.8, color=BLUE["dark"], fontweight="bold")
# model nrfr falling monotonically
nrfr = gy1 - 0.2 - (gy1 - gy0 - 1.0) * np.linspace(0, 1, 100) ** 1.15
ax.plot(xs, nrfr, "-", color=RED, lw=2.8, zorder=3)
ax.plot([gx1], [nrfr[-1]], "o", mfc=RED, mec="white", mew=1.2, ms=9, zorder=4)
ax.text(gx1 + 0.15, nrfr[-1], "model $nrfr$\n(monotone $\\downarrow$)", ha="left", va="center",
        fontsize=8.8, color=RED, fontweight="bold")

ax.text((gx0 + gx1) / 2, gy1 + 0.75,
        "data $\\uparrow$  vs  model $\\downarrow$  $\\Rightarrow$  contradiction",
        ha="center", va="center", fontsize=9.4, color=AMBER["dark"], fontweight="bold")
box(ax, 5.0, 1.35, 8.2, 1.0, YELLOW, lw=1.6)
ax.text(5.0, 1.35, "$nri$ pinned to data-derived value · $nrfr$ left out of $J$",
        ha="center", va="center", fontsize=9.2, color=YELLOW["dark"])

# ---- (c) bound-constrained gradient descent --------------------------------
ax = axes[2]
ax.text(0.6, 9.35, "(c)  descent on the error surface", ha="left", va="top",
        fontsize=12.5, fontweight="bold", color=GREEN["dark"])

cen = np.array([6.0, 5.0])
# level sets of J(c) (rotated ellipses)
for r in (1.0, 1.9, 2.8, 3.7):
    ax.add_patch(Ellipse(cen, width=r * 2.4, height=r * 1.35, angle=32,
                         fc="none", ec="#bfcdb0", lw=1.4, zorder=1))
ax.text(cen[0] + 1.0, cen[1] + 2.7, "level sets of $J(c)$",
        ha="left", va="center", fontsize=9, color="#7f936a")

# L-BFGS-B descent path
path = np.array([[2.2, 8.4], [3.0, 7.0], [3.7, 6.7], [4.6, 5.7],
                 [5.1, 5.6], [5.6, 5.15], [6.0, 5.0]])
for p0, p1 in zip(path[:-1], path[1:]):
    arrow(ax, tuple(p0), tuple(p1), color=PURPLE["edge"], lw=2.0, ms=13, z=4)
ax.plot(path[:, 0], path[:, 1], "o", mfc="white", mec=PURPLE["edge"],
        mew=1.6, ms=7, zorder=5)
ax.plot([path[0, 0]], [path[0, 1]], "o", mfc=PURPLE["edge"], mec="white",
        mew=1.4, ms=10, zorder=6)
ax.text(path[0, 0] - 0.05, path[0, 1] + 0.45, "start $c_0$", ha="left", va="bottom",
        fontsize=9, color=PURPLE["dark"])
ax.plot([cen[0]], [cen[1]], "*", mfc=RED, mec="white", mew=1.0, ms=20, zorder=7)
ax.text(cen[0] + 0.3, cen[1] - 0.5, "$c^{\\star}$", ha="left", va="center",
        fontsize=12, color=RED, fontweight="bold")

# bound wall (a constraint the optimizer can ride)
ax.add_patch(Rectangle((1.2, 1.2), 0.5, 7.6, fc="#d9d2e6", ec=PURPLE["edge"],
                       lw=1.4, alpha=0.7, zorder=0))
ax.text(1.45, 1.0, "bound\n(e.g. fraction → [0.01, 0.99])", ha="center", va="top",
        fontsize=8.2, color=PURPLE["dark"])
ax.text(5.0, 0.75, "bound-constrained quasi-Newton steps along  $-\\nabla J$",
        ha="center", va="center", fontsize=9, color="#666", style="italic")

fig2.suptitle("Three choices that make the World3 calibration well-posed",
              y=0.99, fontsize=14.5, fontweight="bold")
fig2.tight_layout(rect=[0, 0, 1, 0.94])
fig2.savefig("calibration_design.pdf", bbox_inches="tight")
fig2.savefig("calibration_design.png", dpi=170, bbox_inches="tight")
print("saved calibration_design")
