import pandas as pd, numpy as np
from figstyle import *
style()
R = "/home/claude/comp765_uncertainty/results_final/"
d = pd.read_csv(R + "runs.csv"); d["lam"] = pd.to_numeric(d.lam, errors="coerce")
fig, axs = plt.subplots(1, 4, figsize=(7.0, 1.85))
for ax, e in zip(axs, ENVS):
    for m, k in [("epi", "tuned"), ("knn", "dist")]:
        g = d[(d.env == e) & (d.method == m)].groupby("lam").real_pct
        mu = g.mean(); lo = g.min(); hi = g.max()
        ax.plot(mu.index, mu.values, color=C[k], marker="o", ms=2.8, label="Paper's signal" if m == "epi" else "Distance to data")
        ax.fill_between(mu.index, lo.values, hi.values, color=C[k], alpha=0.18, lw=0)
    p = d[(d.env == e) & (d.method == "paper")].real_pct
    ax.axhline(p.mean(), color=C["paper"], lw=0.9, ls=(0, (5, 2)), label="Paper (as published)")
    bm = d[(d.env == e) & (d.method == "bcmedium")].real_pct.mean()
    ax.axhline(bm, color=C["bcmed"], lw=0.9, ls=(0, (3, 2)), label="BC (medium only)")
    n = d[(d.env == e) & (d.method == "none")].real_pct.mean()
    ax.axhline(n, color=C["none"], lw=0.9, ls=(0, (1, 1.5)), label="No penalty")
    ax.set_xscale("log"); ax.set_xticks([0.03, 0.3, 3, 30]); ax.set_xticklabels(["0.03", "0.3", "3", "30"])
    ax.set_title(ENAME[e]); ax.set_xlabel("$\\lambda$"); ax.set_ylim(-10, 135)
axs[0].set_ylabel("Real return (% of medium)")
for ax in axs[1:]:
    ax.set_yticklabels([])
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.12), handlelength=1.6)
fig.subplots_adjust(wspace=0.08)
fig.savefig("figures/lambda_sweep.pdf"); fig.savefig("figures/lambda_sweep.png", dpi=200)
