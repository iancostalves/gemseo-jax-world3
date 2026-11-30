"""Didactic figures for the multi-objective World3 policy-optimization method.

Companion to ``figures_methods.py`` (same visual vocabulary: rounded panels,
arrows, serif type, four-colour palette).  These schematics document the
methodology implemented in ``world3_multi_opt_simulation.py`` and
``world3_pareto_simulation.py``:

  FIG 1 : the end-to-end policy-optimization pipeline
          controls -> parameterization -> World3 -> objectives -> mNBI loop
  FIG 2 : (a) how mNBI spreads points along the HWI/EF Pareto front
          (b) how a policy is encoded (decade control points -> lag-smoothed
              exogenous trajectory)

The figures are conceptual; numbers shown are illustrative, not simulated.
"""
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon

# --- shared palette (matches figures_methods.py) -----------------------------
GREEN  = dict(edge="#5C8A2F", fill="#EAF3E2", dark="#3E5E20")
PURPLE = dict(edge="#7B2D8E", fill="#EEE2F3", dark="#4E1A5C")
AMBER  = dict(edge="#B5731E", fill="#FBEEDD", dark="#7A4D12")
YELLOW = dict(edge="#9A8B1E", fill="#FBF6D0", dark="#6B5E12")
BLUE   = dict(edge="#2C6E9B", fill="#E1EEF6", dark="#163B54")
RED, ORANGE, INK, GREY = "#C0392B", "#E8902A", "#222222", "#888888"

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "dejavuserif"})


# --- small drawing helpers ---------------------------------------------------
def box(ax, cx, cy, w, h, pal, lw=2.0, z=3, rounding=0.12):
    ax.add_patch(FancyBboxPatch(
        (cx - w / 2, cy - h / 2), w, h,
        boxstyle=f"round,pad=0.02,rounding_size={rounding}",
        fc=pal["fill"], ec=pal["edge"], lw=lw, zorder=z))


def stage(ax, cx, cy, w, h, pal, title, body=None,
          title_fs=12.5, body_fs=9.6, lw=2.0, z=3):
    """A pipeline box with a bold title and an optional smaller body."""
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


def first_order_lag(u, dt, tau):
    """Replicate smooth_first_order_delay() for the illustrative trajectory."""
    y = np.empty_like(u)
    y[0] = u[0]
    a = dt / tau
    for k in range(1, len(u)):
        y[k] = y[k - 1] + a * (u[k - 1] - y[k - 1])
    return y


# =============================================================================
# FIGURE 1 -- the policy-optimization pipeline
# =============================================================================
fig1, ax = plt.subplots(figsize=(14.2, 7.2))
ax.set_xlim(0, 14.2)
ax.set_ylim(0, 7.2)
ax.axis("off")

# pipeline band ---------------------------------------------------------------
yb = 4.15
W, H = 2.35, 1.75
cxs = [1.55, 4.35, 7.1, 9.85, 12.62]

stage(ax, cxs[0], yb, W, H, PURPLE, "Decision variables",
      "control points $u_k$\n(one per decade)\n$f_{aa}\\,/\\,f_{ac}\\,/\\,f_{as}$")
stage(ax, cxs[1], yb, W, H, GREEN, "Parameterization",
      "linear interp\n+ first-order lag\n$\\tau = 25$ yr")
stage(ax, cxs[2], yb, W, H, GREEN, "World3 (JAX)",
      "WorldOptMulti\nEuler ODE\n$vmap$ outputs")
stage(ax, cxs[3], yb, W, H, AMBER, "Objectives",
      "$obj_{hwi}=-\\sum d_t\\,HWI_t\\,pop_t/pop_0$\n"
      "$obj_{ef}=\\sum d_t\\,EF_t/EF_0$", body_fs=8.6)
stage(ax, cxs[4], yb, W, H, PURPLE, "mNBI + SLSQP",
      "$F=(obj_{ef},\\,obj_{hwi})$\nNBI sub-problems\n+ simplex constraint",
      body_fs=9.0)

for a, b in zip(cxs[:-1], cxs[1:]):
    arrow(ax, (a + W / 2, yb), (b - W / 2, yb), color=INK, lw=2.2)

# outer optimizer loop (routed up-and-over the band) -------------------------
y_loop = 6.12
ax.plot([cxs[4], cxs[4]], [yb + H / 2, y_loop], ls=(0, (6, 3)),
        color=PURPLE["edge"], lw=2.0, zorder=1)
ax.plot([cxs[4], cxs[0]], [y_loop, y_loop], ls=(0, (6, 3)),
        color=PURPLE["edge"], lw=2.0, zorder=1)
arrow(ax, (cxs[0], y_loop), (cxs[0], yb + H / 2),
      color=PURPLE["edge"], lw=2.0, ls=(0, (6, 3)))
ax.text(7.1, 6.5,
        "outer loop  —  every mNBI sub-problem is an SLSQP solve that "
        "updates the controls $u$",
        ha="center", va="center", fontsize=10.5, color=PURPLE["dark"], style="italic")

# discount-weight note under the objectives ----------------------------------
ax.text(cxs[3], yb - H / 2 - 0.45, "$d_t=(1+r)^{-(t-t_0)}$,  $r\\approx 3\\%/$yr",
        ha="center", va="center", fontsize=9.2, color=AMBER["dark"])

# bottom callouts, each directly under its stage (no overlaps) ----------------
# A: fixed first control point (under "Decision variables")
box(ax, cxs[0], 1.5, W, 1.2, YELLOW, lw=1.7)
ax.text(cxs[0], 1.78, "first point pinned", ha="center", va="center",
        fontsize=10, fontweight="bold", color=YELLOW["dark"])
ax.text(cxs[0], 1.28, "$u_0$ = reference at $t_0$", ha="center", va="center",
        fontsize=9, color=INK)
ax.plot([cxs[0], cxs[0]], [yb - H / 2, 2.12], ":", color=GREY, lw=1.3, zorder=1)

# B: feasibility simplex (under "Parameterization")
box(ax, cxs[1], 1.5, 2.95, 1.2, AMBER, lw=1.7)
ax.text(cxs[1], 1.84, "feasibility (every $k$):", ha="center", va="center",
        fontsize=9.4, fontweight="bold", color=AMBER["dark"])
ax.text(cxs[1], 1.3, "$f_{aa}+f_{ac}+f_{as}\\leq 1$\n$\\Rightarrow f_{ai}\\geq 0$",
        ha="center", va="center", fontsize=8.8, color=INK)
ax.plot([cxs[1], cxs[1]], [yb - H / 2, 2.12], ":", color=GREY, lw=1.3, zorder=1)

# C: initial state (under "World3")
box(ax, cxs[2], 1.5, W, 1.2, GREEN, lw=1.7)
ax.text(cxs[2], 1.78, "initial state at $t_0$", ha="center", va="center",
        fontsize=9.6, fontweight="bold", color=GREEN["dark"])
ax.text(cxs[2], 1.28, "from calibrated baseline", ha="center", va="center",
        fontsize=8.8, color=INK)
ax.plot([cxs[2], cxs[2]], [yb - H / 2, 2.12], ":", color=GREY, lw=1.3, zorder=1)

fig1.suptitle("Multi-objective World3 policy optimization — method pipeline",
              y=0.985, fontsize=14.5, fontweight="bold")
fig1.tight_layout(rect=[0, 0, 1, 0.95])
fig1.savefig("policy_opt_pipeline.pdf", bbox_inches="tight")
fig1.savefig("policy_opt_pipeline.png", dpi=170, bbox_inches="tight")
print("saved policy_opt_pipeline")


# =============================================================================
# FIGURE 2 -- mNBI front geometry (a) + control parameterization (b)
# =============================================================================
fig2 = plt.figure(figsize=(13.8, 6.3))
gs = fig2.add_gridspec(1, 2, width_ratios=[1.22, 1.0], wspace=0.12)
axa = fig2.add_subplot(gs[0, 0])
axb = fig2.add_subplot(gs[0, 1])
for a in (axa, axb):
    a.set_xlim(0, 10)
    a.set_ylim(0, 10)
    a.axis("off")

# ---- (a) mNBI / Pareto-front geometry --------------------------------------
ax = axa
ax.add_patch(FancyBboxPatch((0.3, 0.3), 9.4, 9.4,
             boxstyle="round,pad=0.02,rounding_size=0.18",
             fc="#FBFCF9", ec=GREEN["edge"], lw=2.0, zorder=-2))
ax.text(0.6, 9.35, "(a)  mNBI spreads points along the front",
        ha="left", va="top", fontsize=13, fontweight="bold", color=GREEN["dark"])

# objective-space axes
ax.annotate("", xy=(9.3, 1.6), xytext=(1.6, 1.6),
            arrowprops=dict(arrowstyle="-|>", color="#555", lw=1.5))
ax.annotate("", xy=(1.6, 9.0), xytext=(1.6, 1.6),
            arrowprops=dict(arrowstyle="-|>", color="#555", lw=1.5))
ax.text(9.3, 1.18, "$f_1 = obj_{ef}$  (minimise $\\rightarrow$)",
        ha="right", va="center", fontsize=10.5, color="#444")
ax.text(1.25, 9.0, "$f_2 = obj_{hwi}$\n(minimise $\\uparrow$)",
        ha="left", va="top", fontsize=10.5, color="#444")

# anchors (single-objective optima) and convex front toward the origin
A1 = np.array([2.7, 8.3])   # best EF  (min f1, welfare sacrificed)
A2 = np.array([8.3, 2.7])   # best welfare (min f2, EF sacrificed)
t = np.linspace(0, 1, 200)
base = A1[None, :] * (1 - t)[:, None] + A2[None, :] * t[:, None]
nrm = np.array([-1, -1]) / np.sqrt(2)          # toward the origin / lower-left
front = base + (1.95 * np.sin(np.pi * t))[:, None] * nrm[None, :]

# feasible region (above/right of the front) -- light shade
poly = np.vstack([front, [9.2, 9.2]])
ax.add_patch(Polygon(poly, closed=True, fc="#EDEDED", ec="none", alpha=0.55, zorder=0))
ax.text(6.6, 7.2, "feasible\nobjective region", ha="center", va="center",
        fontsize=9, color="#9a9a9a", style="italic")

# CHIM (line between anchors)
ax.plot([A1[0], A2[0]], [A1[1], A2[1]], "--", color=PURPLE["edge"], lw=1.8, zorder=2)
ax.text(5.95, 5.95, "CHIM (anchor hull)", ha="center", va="center",
        rotation=-45, fontsize=9.5, color=PURPLE["dark"])

# the Pareto front itself
ax.plot(front[:, 0], front[:, 1], "-", color=INK, lw=2.8, zorder=3)

# evenly spaced reference points on CHIM + normal search to the front
tref = np.linspace(0.08, 0.92, 6)
for i, tr in enumerate(tref):
    bpt = A1 * (1 - tr) + A2 * tr
    fpt = bpt + 1.95 * np.sin(np.pi * tr) * nrm
    ax.plot([bpt[0]], [bpt[1]], "o", mfc="white", mec=GREY, mew=1.5, ms=8, zorder=4)
    arrow(ax, tuple(bpt), tuple(fpt), color=PURPLE["edge"], lw=1.5, ms=12, z=4)
    ax.plot([fpt[0]], [fpt[1]], "o", mfc=INK, mec="white", mew=1.4, ms=11, zorder=5)

# label one normal (lower-right) as the SLSQP search direction
bpt = A1 * (1 - tref[4]) + A2 * tref[4]
ax.annotate("normal search\n(SLSQP sub-problem)",
            xy=tuple((bpt + 1.0 * nrm)), xytext=(8.05, 5.45),
            ha="center", va="center", fontsize=9.2, color=PURPLE["dark"],
            arrowprops=dict(arrowstyle="-|>", color=PURPLE["edge"], lw=1.4,
                            connectionstyle="arc3,rad=-0.25"))

# anchors as stars
for A, lbl, dx, dy in [(A1, "anchor:\nbest EF", 0.15, 0.55),
                       (A2, "anchor:\nbest welfare", 0.15, -0.75)]:
    ax.plot([A[0]], [A[1]], "*", mfc=RED, mec="white", mew=1.0, ms=20, zorder=6)
    ax.text(A[0] + dx, A[1] + dy, lbl, ha="left", va="center",
            fontsize=9.4, color=RED, fontweight="bold")

# ideal / utopia point
ax.plot([A1[0]], [A2[1]], "o", mfc="white", mec="#555", mew=1.6, ms=9, zorder=5)
ax.text(A1[0] - 0.15, A2[1] - 0.1, "ideal", ha="right", va="center",
        fontsize=9, color="#555")

ax.text(5.3, 0.75, "anchors (2) + $n_{sub}$ interior points  →  evenly "
        "spread, non-dominated solutions", ha="center", va="center",
        fontsize=9.2, color="#666", style="italic")

# ---- (b) control parameterization ------------------------------------------
ax = axb
ax.add_patch(FancyBboxPatch((0.3, 0.3), 9.4, 9.4,
             boxstyle="round,pad=0.02,rounding_size=0.18",
             fc="#FBFAFC", ec=PURPLE["edge"], lw=2.0, zorder=-2))
ax.text(0.6, 9.35, "(b)  how one policy is encoded",
        ha="left", va="top", fontsize=13, fontweight="bold", color=PURPLE["dark"])

# coordinate maps: year -> x, fraction value -> y
yr0, yr1 = 2000.0, 2100.0
lb, ub = 0.10, 0.90            # CONTROL_BOUNDS["fioac"]
x_lo, x_hi = 1.5, 9.0
y_lo, y_hi = 2.2, 8.4


def xt(yr):
    return x_lo + (yr - yr0) / (yr1 - yr0) * (x_hi - x_lo)


def yv(v):
    return y_lo + (v - lb) / (ub - lb) * (y_hi - y_lo)


# bounds band
ax.fill_between([x_lo, x_hi], [yv(lb)] * 2, [yv(ub)] * 2,
                color=PURPLE["fill"], alpha=0.45, zorder=0)
ax.text(x_hi - 0.1, yv(ub) + 0.18, "bounds $[lb, ub]$", ha="right", va="bottom",
        fontsize=8.8, color=PURPLE["dark"])

# time axis
ax.annotate("", xy=(x_hi + 0.4, y_lo - 0.5), xytext=(x_lo - 0.2, y_lo - 0.5),
            arrowprops=dict(arrowstyle="-|>", color="#555", lw=1.4))
for yr in (2000, 2050, 2100):
    ax.plot([xt(yr)], [y_lo - 0.5], marker="|", color="#555", ms=8)
    ax.text(xt(yr), y_lo - 0.85, str(yr), ha="center", va="top", fontsize=9, color="#555")
ax.text(x_hi + 0.45, y_lo - 0.5, "$t$", ha="left", va="center", fontsize=11, color="#555")

# decade control points (decision variables) and the two derived curves
decades = np.arange(2000, 2101, 10, dtype=float)
ctrl = np.array([0.43, 0.50, 0.58, 0.55, 0.48, 0.40,
                 0.36, 0.34, 0.33, 0.33, 0.33])
years = np.arange(2000, 2101, dtype=float)
lin = np.interp(years, decades, ctrl)
lag = first_order_lag(lin, dt=1.0, tau=25.0)

ax.plot(xt(years), yv(lin), "-", color=GREY, lw=1.4, zorder=2)
ax.plot(xt(years), yv(lag), "-", color=INK, lw=2.8, zorder=3)
ax.plot(xt(decades), yv(ctrl), "o", mfc=PURPLE["edge"], mec="white", mew=1.3,
        ms=10, zorder=5)

# pin the first control point
ax.plot([xt(2000)], [yv(ctrl[0])], "o", mfc="white", mec=RED, mew=2.4, ms=16, zorder=6)
ax.annotate("fixed $u_0$\n(= reference)", xy=(xt(2000), yv(ctrl[0])),
            xytext=(xt(2016), yv(0.80)), ha="center", va="center",
            fontsize=9, color=RED, fontweight="bold",
            arrowprops=dict(arrowstyle="-|>", color=RED, lw=1.4,
                            connectionstyle="arc3,rad=-0.25"))

# legend-like labels
ax.text(xt(2052), yv(0.605), "control points $u_k$", ha="left", va="bottom",
        fontsize=9.4, color=PURPLE["dark"], fontweight="bold")
ax.text(xt(2030), yv(0.355), "linear interp", ha="center", va="top",
        fontsize=9, color=GREY)
ax.annotate("first-order lag\n($\\tau = 25$ yr)", xy=(xt(2038), yv(lag[38])),
            xytext=(xt(2068), yv(0.235)), ha="center", va="center",
            fontsize=9.2, color=INK,
            arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.3,
                            connectionstyle="arc3,rad=0.2"))
ax.text(x_lo - 0.05, y_hi + 0.35, "allocation fraction (e.g. $f_{ac}$)",
        ha="left", va="bottom", fontsize=9.6, color=PURPLE["dark"])

fig2.suptitle("From decade controls to a Pareto front of World3 policies",
              y=0.99, fontsize=14.5, fontweight="bold")
fig2.subplots_adjust(left=0.02, right=0.98, top=0.92, bottom=0.04, wspace=0.12)
fig2.savefig("policy_opt_mnbi.pdf", bbox_inches="tight")
fig2.savefig("policy_opt_mnbi.png", dpi=170, bbox_inches="tight")
print("saved policy_opt_mnbi")
