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

# ------------------------------------------------------------------ Fig: return vs lambda
PEN = [("epi_norm", "Variance of means (paper)", BLUE, "o"),
       ("ale_norm", "Max predicted std (MOPO)", ORANGE, "s"),
       ("pair_norm", "Max pairwise disagreement", AQUA, "^")]
lams = [1, 3, 10, 30, 100]
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.15), constrained_layout=True)
for ax, (env, title) in zip(axes, ENVS):
    e = d[d.env == env]
    base = e[e.penalty == "none"].score
    ax.axhline(base.mean(), color=GRAY, lw=1.2, ls="--", zorder=1)
    ax.axhline(0, color="#bbbbbb", lw=0.8, zorder=0)
    for i, (p, lab, c, mk) in enumerate(PEN):
        g = e[e.penalty == p].groupby("lam").score
        mu, sd = g.mean().reindex(lams), g.std().reindex(lams)
        x = np.array(lams) * (1 + 0.06 * (i - 1))            # small dodge so error bars don't overlap
        ax.errorbar(x, mu, yerr=sd, color=c, lw=1.6, marker=mk, ms=4.5, mec="white", mew=0.8,
                    elinewidth=0.8, capsize=0, label=lab, zorder=3)
    ax.set_xscale("log"); ax.set_xticks(lams); ax.set_xticklabels([str(l) for l in lams])
    ax.minorticks_off()
    ax.set_title(title); ax.set_xlabel(r"penalty strength $\lambda$")
    ax.text(1.0, base.mean(), "no penalty ", transform=ax.get_yaxis_transform(), color="#666666",
            fontsize=6.5, va="bottom", ha="right",
            bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.85))
axes[0].set_ylabel("real return (% of dataset policy)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="outside upper center", ncol=3, frameon=False)
fig.savefig(OUT / "return_vs_lambda.pdf")

# ------------------------------------------------------------------ Fig: action-support penalty
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.2), constrained_layout=True)
unc = ["epi_norm", "ale_norm", "pair_norm", "epi_raw", "ale_raw", "pair_raw"]
names = {"epi": "paper", "ale": "MOPO", "pair": "pairwise"}
betas = ["0.1", "0.3", "1", "3"]
ramp = ["#f9cf7f", "#f5b53a", "#e09400", "#a86e00"]          # one hue, light -> dark = small -> large beta
for ax, (env, title) in zip(axes, ENVS):
    e = d[d.env == env]
    cand = e[e.penalty.isin(unc)].groupby(["penalty", "lam"]).score
    best_p, best_l = cand.mean().idxmax()
    rows = [("no\npenalty", e[e.penalty == "none"].score, GRAY),
            (f"best\nunc.", e[(e.penalty == best_p) & (e.lam == best_l)].score, BLUE)]
    rows += [(rf"$\beta$={b}", e[e.penalty == f"bc{b}"].score, c) for b, c in zip(betas, ramp)]
    x = np.arange(len(rows))
    for xi, (lab, s, c) in zip(x, rows):
        ax.bar(xi, s.mean(), width=0.72, color=c, edgecolor="white", linewidth=1.0, zorder=2)
        ax.errorbar(xi, s.mean(), yerr=s.std(), color="#444444", elinewidth=0.8, capsize=0, zorder=3)
    ax.axhline(0, color="#999999", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels([r[0] for r in rows], fontsize=6.5)
    ax.grid(axis="x", visible=False)
    kind, rest = best_p.split("_")
    ax.set_title(f"{title}  (best unc.: {names[kind]}, $\\lambda$={best_l:g}{', raw' if rest == 'raw' else ''})",
                 fontsize=7.5)
    ax.annotate("action-support penalty", xy=(3.5, 0), xycoords=("data", "axes fraction"),
                xytext=(0, -31), textcoords="offset points", ha="center", fontsize=6.5, color="#666666")
axes[0].set_ylabel("real return (% of dataset policy)")
fig.savefig(OUT / "action_penalty.pdf")
print("wrote", sorted(p.name for p in OUT.glob("*.pdf")))
