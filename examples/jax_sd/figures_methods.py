"""
Simplified, didactic figures for trajectory optimization.
  FIG 1 : taxonomy overview (optimal-control matrix + other families)
  FIG 2 : four visual method schematics (shooting, collocation, indirect, DP)
"""
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle

GREEN  = dict(edge="#5C8A2F", fill="#EAF3E2", dark="#3E5E20")
PURPLE = dict(edge="#7B2D8E", fill="#EEE2F3", dark="#4E1A5C")
AMBER  = dict(edge="#B5731E", fill="#FBEEDD", dark="#7A4D12")
YELLOW = dict(edge="#9A8B1E", fill="#FBF6D0", dark="#6B5E12")
RED, ORANGE, INK, GREY = "#C0392B", "#E8902A", "#222222", "#888888"

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "dejavuserif"})

def panel(ax, cx, cy, w, h, pal, lw=2.2, z=0):
    ax.add_patch(FancyBboxPatch((cx-w/2, cy-h/2), w, h,
                 boxstyle="round,pad=0.02,rounding_size=0.22",
                 fc=pal["fill"], ec=pal["edge"], lw=lw, zorder=z))

def cell(ax, cx, cy, w, h, pal, text, fs=12, lw=2.0):
    ax.add_patch(FancyBboxPatch((cx-w/2, cy-h/2), w, h,
                 boxstyle="round,pad=0.02,rounding_size=0.10",
                 fc=pal["fill"], ec=pal["edge"], lw=lw, zorder=3))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs,
            color=pal["dark"], zorder=4)

# =============================================================================
# FIGURE 1  --  taxonomy overview
# =============================================================================
fig1, ax = plt.subplots(figsize=(12, 5.6))
ax.set_xlim(0, 12); ax.set_ylim(0, 5.8); ax.axis("off")

# --- Panel A: optimal control matrix ---
panel(ax, 3.6, 3.0, 6.7, 5.0, GREEN)
ax.text(0.55, 5.05, "Optimal control", ha="left", va="center",
        fontsize=15, color=GREEN["dark"], fontweight="bold")
# headers / row labels
ax.text(3.55, 4.25, "direct",   ha="center", va="center", fontsize=13, color=INK)
ax.text(5.55, 4.25, "indirect", ha="center", va="center", fontsize=13, color=INK)
ax.text(1.35, 3.30, "shooting",    ha="center", va="center", fontsize=13, color=INK)
ax.text(1.30, 2.05, "collocation", ha="center", va="center", fontsize=13, color=INK)
cw, ch = 1.8, 1.0
cell(ax, 3.55, 3.30, cw, ch, PURPLE, "direct\nshooting", fs=12)
cell(ax, 5.55, 3.30, cw, ch, GREEN,  "indirect\nshooting", fs=12)
cell(ax, 3.55, 2.05, cw, ch, GREEN,  "direct\ncollocation", fs=12)
cell(ax, 5.55, 2.05, cw, ch, GREEN,  "indirect\ncollocation", fs=12)
# "this paper" -> direct shooting
ax.text(0.85, 0.95, "this paper", ha="left", va="center", fontsize=13, color=PURPLE["dark"])
ax.add_patch(FancyArrowPatch((2.05, 0.95), (3.05, 2.85), connectionstyle="arc3,rad=-0.3",
             arrowstyle="-|>", mutation_scale=16, lw=2.0, color=PURPLE["edge"], zorder=5))

# --- Panel B: other families ---
panel(ax, 9.45, 3.0, 4.3, 5.0, YELLOW)
ax.text(7.5, 5.05, "Other families", ha="left", va="center",
        fontsize=15, color=YELLOW["dark"], fontweight="bold")
others = [("dynamic programming", True), ("genetic algorithm", False),
          ("simulated annealing", False), ("graph search ($A^*$)", False)]
oy = [4.05, 3.20, 2.35, 1.50]
for (txt, emph), y in zip(others, oy):
    ax.add_patch(FancyBboxPatch((7.9, y-0.33), 3.1, 0.66,
                 boxstyle="round,pad=0.02,rounding_size=0.08",
                 fc="white" if not emph else AMBER["fill"],
                 ec=AMBER["edge"] if emph else YELLOW["edge"], lw=1.8, zorder=3))
    ax.text(9.45, y, txt, ha="center", va="center", fontsize=12,
            color=AMBER["dark"] if emph else YELLOW["dark"],
            fontweight="bold" if emph else "normal", zorder=4)
ax.text(9.45, 0.85, "more\u2026", ha="center", va="center", fontsize=12,
        color=YELLOW["dark"], style="italic")

fig1.suptitle("A simplified overview of trajectory optimization approaches",
              y=0.99, fontsize=14, fontweight="bold")
fig1.tight_layout(rect=[0, 0, 1, 0.94])
fig1.savefig("oc_overview.pdf", bbox_inches="tight")
fig1.savefig("oc_overview.png", dpi=170, bbox_inches="tight")
print("saved oc_overview")

# =============================================================================
# FIGURE 2  --  four didactic method schematics
# =============================================================================
fig2, axes = plt.subplots(2, 2, figsize=(12, 8.6))
for a in axes.ravel():
    a.set_xlim(0, 10); a.set_ylim(0, 10); a.axis("off")

def title(ax, pal, txt, tag=None):
    ax.text(0.3, 9.5, txt, ha="left", va="top", fontsize=13.5,
            fontweight="bold", color=pal["dark"])
    if tag:
        ax.add_patch(FancyBboxPatch((7.2, 9.05), 2.55, 0.7,
                     boxstyle="round,pad=0.02,rounding_size=0.12",
                     fc=PURPLE["fill"], ec=PURPLE["edge"], lw=1.6))
        ax.text(8.47, 9.4, tag, ha="center", va="center", fontsize=10.5,
                color=PURPLE["dark"], fontweight="bold")

def taxis(ax, y=1.4, x0=1.0, x1=9.3):
    ax.annotate("", xy=(x1+0.4, y), xytext=(x0-0.2, y),
                arrowprops=dict(arrowstyle="-|>", color="#555", lw=1.4))
    ax.text(x1+0.45, y, "$t$", ha="left", va="center", color="#555", fontsize=11)

# ---- (a) single shooting ----------------------------------------------------
ax = axes[0,0]; pal = GREEN
panel(ax, 5, 5, 9.6, 9.0, pal, lw=2.0, z=-2)
title(ax, pal, "single shooting", tag="this paper")
taxis(ax, y=1.4)
tt = np.linspace(1.0, 9.0, 200)
xcurve = 3.0 + 3.6*(0.5-0.5*np.cos(np.pi*(tt-1)/8))**0.9
# controls (decision variables) on a strip near the top
tc = np.linspace(1.0, 8.6, 5)
uc = 8.3 + 0.45*np.sin(2.2*(tc-1))
ax.plot(tc, uc, "-", color=PURPLE["edge"], lw=1.6, zorder=3)
ax.plot(tc, uc, "o", mfc=PURPLE["edge"], mec="white", mew=1.2, ms=11, zorder=4)
ax.text(3.0, 8.85, "controls $u$ (decision variables)", ha="center",
        va="bottom", fontsize=10.5, color=PURPLE["dark"])
# integrate down to produce the state
ax.add_patch(FancyArrowPatch((2.2, 7.7), (2.0, 5.0), connectionstyle="arc3,rad=0.25",
             arrowstyle="-|>", mutation_scale=15, lw=2.0, color=GREY, zorder=4))
ax.text(2.7, 6.5, "integrate\nforward", ha="left", va="center", fontsize=10,
        color="#555", style="italic")
ax.plot(tt, xcurve, color=INK, lw=2.6, zorder=3)
ax.plot([1.0], [xcurve[0]], "o", mfc=INK, mec="white", mew=1.4, ms=12, zorder=5)
ax.text(0.95, xcurve[0]-0.55, "$x_0$ fixed", ha="left", va="top", fontsize=11, color=INK)
ax.plot([9.0], [xcurve[-1]], "o", mfc="white", mec=INK, mew=2.2, ms=13, zorder=5)
ax.annotate("evaluate $J$ at $t_f$", xy=(9.0, xcurve[-1]), xytext=(6.4, 4.6),
            ha="center", va="center", fontsize=10, color=INK,
            arrowprops=dict(arrowstyle="-|>", color="#777", lw=1.4,
                            connectionstyle="arc3,rad=-0.2"))
ax.text(5.0, 2.05, "one trajectory from a fixed start", ha="center", va="center",
        fontsize=9.5, color="#666", style="italic")

# ---- (b) direct collocation -------------------------------------------------
ax = axes[0,1]; pal = GREEN
panel(ax, 5, 5, 9.6, 9.0, pal, lw=2.0, z=-2)
title(ax, pal, "direct collocation")
taxis(ax, y=1.4, x0=1.2, x1=8.8)
# one interval [t_k, t_{k+1}] with nodes + interior collocation points
tk, tk1 = 1.6, 8.4
# a cubic-ish state segment through the two nodes
xs = np.linspace(tk, tk1, 200)
seg = 4.4 + 1.4*np.sin(1.1*(xs-tk)-0.4) + 0.05*(xs-tk)
ax.plot(xs, seg, color=INK, lw=2.6, zorder=3)
# nodes (filled) = state variables
for xx in (tk, tk1):
    yy = np.interp(xx, xs, seg)
    ax.plot([xx],[yy], "o", mfc=INK, mec="white", mew=1.4, ms=13, zorder=5)
    ax.plot([xx, xx], [1.4, yy], ":", color=INK, lw=1.2, zorder=2)
ax.text(tk, 1.0, "$t_k$", ha="center", va="top", fontsize=12, color=RED)
ax.text(tk1, 1.0, "$t_{k+1}$", ha="center", va="top", fontsize=12, color=RED)
ax.plot([tk, tk1], [1.4, 1.4], "-", color=RED, lw=4, solid_capstyle="butt", zorder=2)
# interior collocation points (slope must equal f)
cps = [3.4, 5.6, 7.0]
for i, cc in enumerate(cps):
    yy = np.interp(cc, xs, seg)
    ax.plot([cc, cc], [1.4, yy], ":", color=GREY, lw=1.1, zorder=2)
    ax.text(cc, 1.75, f"$c_{i+1}$", ha="center", va="bottom", fontsize=11, color=GREY)
    ax.plot([cc],[yy], "o", mfc="white", mec=INK, mew=1.6, ms=8, zorder=4)
# highlight one collocation point: tangent slope = f
cc = 5.6; yy = np.interp(cc, xs, seg)
sl = (np.interp(cc+0.05, xs, seg)-np.interp(cc-0.05, xs, seg))/0.1
ax.plot([cc-1.0, cc+1.0], [yy-sl*1.0, yy+sl*1.0], color=PURPLE["edge"], lw=3, zorder=5)
ax.plot([cc],[yy], "o", mfc=ORANGE, mec="#9a5a10", mew=1.4, ms=12, zorder=6)
ax.annotate(r"slope $=\dot{x}=f(x,u)$", xy=(cc+0.55, yy+sl*0.55), xytext=(5.3, 8.3),
            fontsize=10.5, color=PURPLE["dark"], ha="center",
            arrowprops=dict(arrowstyle="-|>", color=PURPLE["edge"], lw=1.6,
                            connectionstyle="arc3,rad=-0.3"))
ax.text(5.0, 2.4, "states at nodes, slope matched to $f$ at interior points",
        ha="center", va="center", fontsize=9.5, color="#666", style="italic")

# ---- (c) indirect (Pontryagin) ----------------------------------------------
ax = axes[1,0]; pal = GREEN
panel(ax, 5, 5, 9.6, 9.0, pal, lw=2.0, z=-2)
title(ax, pal, "indirect (Pontryagin)")
x0, x1 = 1.2, 8.8
tt = np.linspace(x0, x1, 200)
# state x(t) on the upper band, integrated forward
xline = 6.3 + 1.1*np.sin(0.9*(tt-x0)-0.3)
ax.plot(tt, xline, color=INK, lw=2.6, zorder=3)
ax.plot([x0],[xline[0]], "o", mfc=INK, mec="white", mew=1.3, ms=12, zorder=5)
ax.text(x0-0.05, xline[0]+0.55, "$x_0$ known", ha="left", va="bottom", fontsize=10.5, color=INK)
ax.annotate("", xy=(6.4, np.interp(6.4,tt,xline)), xytext=(3.0, np.interp(3.0,tt,xline)),
            arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.8))
ax.text(2.6, 8.3, "state $x$  \u2192  forward", ha="left", va="center", fontsize=11, color=INK)
# costate lambda(t) on the lower band, integrated backward
lam = 3.3 + 0.9*np.cos(0.8*(tt-x0))
ax.plot(tt, lam, color=PURPLE["edge"], lw=2.6, zorder=3)
ax.plot([x1],[lam[-1]], "o", mfc=PURPLE["edge"], mec="white", mew=1.3, ms=12, zorder=5)
ax.text(x1+0.05, lam[-1]-0.55, r"$\lambda(t_f)=\varphi_x$", ha="right", va="top",
        fontsize=10.5, color=PURPLE["dark"])
ax.annotate("", xy=(3.4, np.interp(3.4,tt,lam)), xytext=(6.8, np.interp(6.8,tt,lam)),
            arrowprops=dict(arrowstyle="-|>", color=PURPLE["edge"], lw=1.8))
ax.text(7.2, 2.05, r"costate $\lambda$  \u2190  backward", ha="right", va="center",
        fontsize=11, color=PURPLE["dark"])
# coupling
cc = 5.0
ax.plot([cc, cc], [np.interp(cc,tt,lam), np.interp(cc,tt,xline)], ":", color=GREY, lw=1.6, zorder=2)
ax.text(cc+0.2, 4.9, r"$u^*=\arg\min_u H(x,\lambda,u)$", ha="left", va="center",
        fontsize=10.5, color="#444")

# ---- (d) dynamic programming ------------------------------------------------
ax = axes[1,1]; pal = AMBER
panel(ax, 5, 5, 9.6, 9.0, pal, lw=2.0, z=-2)
title(ax, pal, "dynamic programming")
# lattice of states (rows) x time (cols)
cols = [1.8, 3.7, 5.6, 7.5]
rows = [3.0, 4.6, 6.2, 7.8]
for cx in cols:
    for ry in rows:
        ax.plot([cx],[ry], "o", mfc="white", mec=AMBER["edge"], mew=1.6, ms=10, zorder=3)
# faint forward edges
for ci in range(len(cols)-1):
    for r0 in rows:
        for r1 in rows:
            ax.plot([cols[ci], cols[ci+1]], [r0, r1], "-", color="#e0c79a", lw=0.5, zorder=1)
# optimal path (feedback choice at each stage)
path = [(cols[0], rows[1]), (cols[1], rows[2]), (cols[2], rows[1]), (cols[3], rows[3])]
px, py = zip(*path)
ax.plot(px, py, "-", color=RED, lw=3.2, zorder=4)
for cx, ry in path:
    ax.plot([cx],[ry], "o", mfc=RED, mec="white", mew=1.4, ms=11, zorder=5)
# backward "cost-to-go" arrow
ax.add_patch(FancyArrowPatch((8.3, 8.6), (1.4, 8.6), arrowstyle="-|>",
             mutation_scale=16, lw=2.0, color=AMBER["dark"], zorder=4))
ax.text(4.85, 9.0, "cost-to-go computed backward", ha="center", va="center",
        fontsize=10.5, color=AMBER["dark"])
# little feedback arrows at a couple of nodes
for cx, ry in [(cols[1], rows[1]), (cols[2], rows[2]), (cols[0], rows[2])]:
    ax.annotate("", xy=(cx+0.55, ry+0.30), xytext=(cx, ry),
                arrowprops=dict(arrowstyle="-|>", color="#b08a3a", lw=1.3))
ax.text(5.0, 1.7, "best action at every state  \u2192  feedback $u^*(x,t)$",
        ha="center", va="center", fontsize=9.8, color="#6e5320", style="italic")
ax.text(1.5, 2.2, "states", ha="center", va="center", fontsize=10, color=AMBER["dark"], rotation=90)
ax.text(4.7, 2.25, "time \u2192", ha="center", va="center", fontsize=10, color=AMBER["dark"])

fig2.suptitle("How each family treats the trajectory", y=0.985, fontsize=14, fontweight="bold")
fig2.tight_layout(rect=[0, 0, 1, 0.95])
fig2.savefig("oc_method_schematics.pdf", bbox_inches="tight")
fig2.savefig("oc_method_schematics.png", dpi=170, bbox_inches="tight")
print("saved oc_method_schematics")