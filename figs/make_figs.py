"""Figures for the report. Run from the repo root: python figs/make_figs.py"""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path(__file__).parent
mpl.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "legend.fontsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#666666",
    "axes.labelcolor": "#191919", "xtick.color": "#666666", "ytick.color": "#666666",
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "pdf.fonttype": 42,
})
BLUE, ORANGE, AQUA, YELLOW, GRAY = "#257de0", "#f47230", "#00b894", "#f2a600", "#8c8c8c"
ENVS = [("halfcheetah", "HalfCheetah"), ("hopper", "Hopper"), ("walker2d", "Walker2d")]

d = pd.read_csv("policy_results.raw.csv")
d["score"] = 100 * d.real_return / d.dataset_return
d["kept"] = 100 * d.real_reward_per_step / d.img_reward_per_step   # % of the imagined reward actually achieved

# ------------------------------------------------------------------ Fig: return and exploitation gap vs lambda
PEN = [("epi_norm", "Variance of means (paper's penalty)", BLUE, "o"),
       ("ale_norm", "Max predicted std (MOPO)", ORANGE, "s"),
       ("pair_norm", "Max pairwise disagreement", AQUA, "^")]
lams = [1, 3, 10, 30, 100]
ROWS = [("score", "real return\n(% of dataset policy)"),
        ("kept", "real reward as % of\nimagined reward")]
fig, axes = plt.subplots(2, 3, figsize=(7.0, 3.9), constrained_layout=True, sharex=True)
for c, (env, title) in enumerate(ENVS):
    e = d[d.env == env]
    for r, (col, ylab) in enumerate(ROWS):
        ax = axes[r, c]
        paper = e[e.penalty == "epi_raw"][col].mean()      # the paper's setting: its penalty, lambda = 1, unscaled
        none = e[e.penalty == "none"][col].mean()
        ax.axhline(paper, color="#191919", lw=1.3, ls="--", zorder=1, label="Paper's setting ($\\lambda$=1, unscaled)")
        ax.axhline(none, color=GRAY, lw=1.1, ls=":", zorder=1, label="No penalty")
        ax.axhline(0, color="#cccccc", lw=0.8, zorder=0)
        if col == "kept":
            ax.axhline(100, color="#2a9d4a", lw=1.0, ls="-", alpha=0.6, zorder=0)
            ax.text(1.0, 100, "no exploitation ", transform=ax.get_yaxis_transform(), ha="right", va="bottom",
                    fontsize=6.5, color="#2a7a3a")
            ax.set_ylim(top=110)
        for i, (pn, lab, colr, mk) in enumerate(PEN):
            g = e[e.penalty == pn].groupby("lam")[col]
            mu, sd = g.mean().reindex(lams), g.std().reindex(lams)
            x = np.array(lams) * (1 + 0.06 * (i - 1))
            ax.errorbar(x, mu, yerr=sd, color=colr, lw=1.6, marker=mk, ms=4.5, mec="white", mew=0.8,
                        elinewidth=0.8, capsize=0, label=lab, zorder=3)
        ax.set_xscale("log"); ax.set_xticks(lams); ax.set_xticklabels([str(l) for l in lams]); ax.minorticks_off()
        if r == 0:
            ax.set_title(title)
        else:
            ax.set_xlabel(r"penalty strength $\lambda$ (rescaled)")
        if c == 0:
            ax.set_ylabel(ylab)
h, l = axes[0, 0].get_legend_handles_labels()
order = [2, 3, 4, 0, 1]
fig.legend([h[i] for i in order], [l[i] for i in order], loc="outside upper center", ncol=3, frameon=False)
fig.savefig(OUT / "return_vs_lambda.pdf")

# ------------------------------------------------------------------ Fig: action-support penalty
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.4), constrained_layout=True)
unc = ["epi_norm", "ale_norm", "pair_norm", "epi_raw", "ale_raw", "pair_raw"]
names = {"epi": "paper", "ale": "MOPO", "pair": "pairwise"}
betas = ["0.1", "0.3", "1", "3"]
ramp = ["#f9cf7f", "#f5b53a", "#e09400", "#a86e00"]          # one hue, light -> dark = small -> large beta
for ax, (env, title) in zip(axes, ENVS):
    e = d[d.env == env]
    cand = e[e.penalty.isin(unc)].groupby(["penalty", "lam"]).score
    best_p, best_l = cand.mean().idxmax()
    rows = [("none", e[e.penalty == "none"].score, GRAY),
            ("paper", e[e.penalty == "epi_raw"].score, "#191919"),
            ("best\nunc.", e[(e.penalty == best_p) & (e.lam == best_l)].score, BLUE)]
    rows += [(b, e[e.penalty == f"bc{b}"].score, c) for b, c in zip(betas, ramp)]
    x = np.arange(len(rows))
    for xi, (lab, s, c) in zip(x, rows):
        ax.bar(xi, s.mean(), width=0.72, color=c, edgecolor="white", linewidth=1.0, zorder=2)
        ax.errorbar(xi, s.mean(), yerr=s.std(), color="#444444", elinewidth=0.8, capsize=0, zorder=3)
    ax.axhline(0, color="#999999", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels([r[0].replace("\n", " ") for r in rows], fontsize=7, rotation=35, ha="right", rotation_mode="anchor")
    ax.grid(axis="x", visible=False)
    kind, rest = best_p.split("_")
    ax.set_title(f"{title}  (best unc.: {names[kind]}, $\\lambda$={best_l:g}{', raw' if rest == 'raw' else ''})",
                 fontsize=7.5)
    ax.annotate(r"action-support penalty $\beta$", xy=(4.5, 0), xycoords=("data", "axes fraction"),
                xytext=(0, -38), textcoords="offset points", ha="center", fontsize=6.5, color="#666666")
axes[0].set_ylabel("real return (% of dataset policy)")
fig.savefig(OUT / "action_penalty.pdf")
print("wrote", sorted(p.name for p in OUT.glob("*.pdf")))
