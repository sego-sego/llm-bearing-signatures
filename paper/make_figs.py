"""Figures 3-5 of the paper (strategies by condition, balanced accuracy vs effective
demodulation band, expert edit). Input: runs/_stats/programs.csv written by src/paper_stats.py;
the per-rule-set values of Figures 3 and 5 are the published summaries (report.md, expert_edit
summary) and are listed below.
usage: python paper/make_figs.py runs/_stats/programs.csv paper/figures"""
import sys, math, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os
prog_csv, out = sys.argv[1:3]
os.makedirs(out, exist_ok=True)

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5, "legend.fontsize": 7.5,
                     "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.4,
                     "font.family": "serif", "mathtext.fontset": "dejavuserif"})
W = 6.3  # inches, MDPI text width

# ------------------------------------------------------------ Fig B: BA vs effective band
P = pd.read_csv(prog_csv)
P = P[P.eff_band.notna() & P.rules_model.isin(["qwen2.5-32b", "gemma3-27b"])]
rng = np.random.default_rng(1)
fig, ax = plt.subplots(figsize=(W, 3.6))
ax.axvspan(1, 300, color="#f4f4f4", zorder=0); ax.axvspan(1500, 7000, color="#eef5fd", zorder=0)
for model, col, mk, lab in (("qwen2.5-32b", BLUE, "o", "Rules by Qwen2.5-32B"), ("gemma3-27b", ORANGE, "s", "Rules by Gemma-3-27B")):
    d = P[P.rules_model == model]
    xj = d.eff_band * np.exp(rng.normal(0, 0.06, len(d)))
    ax.scatter(xj, d.ba, s=16, marker=mk, facecolor=col, edgecolor="white", linewidth=0.5, alpha=0.85, label=lab, zorder=3)
ax.axhline(0.55, color=INK2, lw=0.8, ls="--"); ax.text(1.15, 0.565, "working (BA $\\geq$ 0.55)", color=INK2, fontsize=7)
ax.axhline(0.25, color=INK2, lw=0.6, ls=":"); ax.text(1.15, 0.235, "chance", color=INK2, fontsize=7, va="top")
# hand-written implementations of the strategies (Section 4.6); widths on the evaluation bearing
hw = [("A", 575, 0.42, (8, -3)), ("B, width $\\geq$1500 Hz", 1500, 0.65, (-95, 8)), ("D", 6000, 0.67, (-16, 8))]
for name, w, b, off in hw:
    ax.scatter([w], [b], s=70, marker="D", facecolor="white", edgecolor=INK, linewidth=1.2, zorder=4)
    ax.annotate(name, (w, b), xytext=off, textcoords="offset points", fontsize=7.5, color=INK)
ax.scatter([], [], s=40, marker="D", facecolor="white", edgecolor=INK, linewidth=1.2, label="Hand-written strategy")
ax.set_xscale("log"); ax.set_xlim(1, 8000); ax.set_ylim(0.15, 0.82)
ax.set_xlabel("Effective demodulation band of the program (Hz)"); ax.set_ylabel("Balanced accuracy")
ax.text(16, 0.80, "< 300 Hz: 6 of 61 programs work", color=INK2, fontsize=7.5, ha="center")
ax.text(3100, 0.80, "$\\geq$ 1500 Hz: 47 of 70 work", color=INK2, fontsize=7.5, ha="center")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), frameon=False, ncol=3)
fig.tight_layout(); fig.savefig(f"{out}/fig_band.pdf"); fig.savefig(f"{out}/fig_band.png", dpi=200)

# ------------------------------------------------------------ Fig C: expert edit (paired)
Q = {"C1/0": (0.35, 0.53, 0.55), "C1/1": (0.46, 0.72, 0.72), "C1/2": (0.39, 0.51, 0.35), "C1/3": (0.46, 0.37, 0.59),
     "C2/1": (0.48, 0.38, 0.72), "C2/2": (0.43, 0.24, 0.64), "C2/3": (0.45, 0.51, 0.69), "C2/4": (0.25, 0.25, 0.28)}
G = {"C1/1": (0.32, 0.47, 0.49), "C1/3": (0.29, 0.50, 0.58), "C1/4": (0.56, 0.28, 0.41), "C2/0": (0.35, 0.60, 0.35)}
fig, axes = plt.subplots(1, 2, figsize=(W, 3.0), sharey=True, gridspec_kw={"width_ratios": [1, 1]})
ax = axes[0]
for k, (none, neu, bw) in Q.items():
    ax.plot([0, 1], [none, bw], color=BLUE, lw=1.0, alpha=0.8, marker="o", ms=4, mec="white", mew=0.5)
    ax.plot([0, -1], [none, neu], color=INK2, lw=0.6, alpha=0.6, marker="o", ms=3, mec="white", mew=0.4)
mn = np.mean([v[0] for v in Q.values()]); mb = np.mean([v[2] for v in Q.values()]); mu = np.mean([v[1] for v in Q.values()])
ax.plot([0, 1], [mn, mb], color=INK, lw=2.4, zorder=5); ax.plot([0, -1], [mn, mu], color=INK2, lw=1.8, ls="--", zorder=5)
ax.set_xticks([-1, 0, 1]); ax.set_xticklabels(["+ neutral\nsentence", "unchanged", "+ bandwidth\nsentence"])
ax.set_xlim(-1.3, 1.35); ax.set_title("Qwen2.5-32B: 8 rule sets", loc="left")
ax.text(1.07, mb, f"{mb:.2f}", va="center", fontsize=7.5, fontweight="bold"); ax.text(0.05, mn - 0.045, f"{mn:.2f}", fontsize=7.5, fontweight="bold")
ax.text(-1.27, mu, f"{mu:.2f}", va="center", fontsize=7.5, color=INK2)
ax.set_ylabel("Balanced accuracy (mean of 3 compilations)")
ax = axes[1]
for k, (none, bw, cont) in G.items():
    ax.plot([0, 1, 2], [none, bw, cont], color=ORANGE, lw=1.0, alpha=0.85, marker="s", ms=4, mec="white", mew=0.5)
mg = [np.mean([v[i] for v in G.values()]) for i in range(3)]
ax.plot([0, 1, 2], mg, color=INK, lw=2.4, zorder=5)
for i, v in enumerate(mg):
    ax.text(i + 0.08, v - 0.045, f"{v:.2f}", fontsize=7.5, fontweight="bold")
ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["unchanged", "+ bandwidth\nsentence", "+ continuous-\nscore sentence"])
ax.set_xlim(-0.3, 2.4); ax.set_title("Gemma-3-27B: 4 rule sets", loc="left")
ax.text(2.0, 0.17, "degenerate scores: 38 % → 33 % → 0 %", ha="right", fontsize=7, color=INK2)
for a in axes:
    a.axhline(0.55, color=INK2, lw=0.6, ls="--"); a.set_ylim(0.15, 0.8); a.grid(axis="y", color=GRID, lw=0.6); a.set_axisbelow(True)
fig.tight_layout(); fig.savefig(f"{out}/fig_edit.pdf"); fig.savefig(f"{out}/fig_edit.png", dpi=200)

# ------------------------------------------------------------ Fig D: strategies by condition
conds = ["C0\nnone", "C1\nrelevant", "C2\ncorrupted", "C3\nirrelevant"]
S = {"Qwen2.5-32B": ([[3, 0, 2, 0], [1, 4, 0, 0], [1, 4, 0, 0], [0, 0, 0, 5]], [0.33, 0.45, 0.36, 0.60], None),
     "Gemma-3-27B": ([[0, 0, 5, 0], [0, 3, 2, 0], [0, 1, 4, 0], [0, 0, 5, 0]], [0.42, 0.35, 0.47, 0.34], [5, 0, 1, 4])}
cols = [BLUE, ORANGE, AQUA, YELLOW]
labels = ["A: band around fault frequencies", "B: resonance band (spectral kurtosis)", "C: other or unspecified filter", "D: whole signal"]
fig, axes = plt.subplots(1, 2, figsize=(W, 3.1), sharey=True)
for ax, (name, (cnt, ba, inv)) in zip(axes, S.items()):
    cnt = np.array(cnt); xs = np.arange(4); bottom = np.zeros(4)
    for j in range(4):
        h = cnt[:, j]
        ax.bar(xs, h, bottom=bottom, color=cols[j], width=0.62, edgecolor="white", linewidth=1.5, label=labels[j])
        bottom += h
    ax.set_xticks(xs); ax.set_xticklabels(conds); ax.set_ylim(0, 6.6); ax.set_title(name, loc="left")
    ax2 = ax.twinx() if False else None
    for i, b in enumerate(ba):
        ax.text(i, 5.15, f"BA {b:.2f}", ha="center", fontsize=7.5, color=INK)
    if inv is not None:
        ax.text(-0.45, 5.95, "exchanged sidebands:", fontsize=7, color=INK2, ha="left")
        for i, v in enumerate(inv):
            ax.text(i, 5.62, f"{v}/5", ha="center", fontsize=7.5, color=INK2)
axes[0].set_ylabel("Rule sets (of 5)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.13, 1, 1)); fig.savefig(f"{out}/fig_strategies.pdf"); fig.savefig(f"{out}/fig_strategies.png", dpi=200)
print("figures written to", out)
