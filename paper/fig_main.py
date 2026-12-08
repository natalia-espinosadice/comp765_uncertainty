import pandas as pd, numpy as np
from figstyle import *
style()
R = "/home/claude/comp765_uncertainty/results_final/"
t = pd.read_csv(R + "final_scores.csv")
M = dict(none="none", paper="paper", tuned="epi", resync="modesync10", dist="knn", bc="bc", bcmed="bcmedium")
fig, ax = plt.subplots(figsize=(7.0, 2.3))
w = 0.115; keys = list(M)
for j, k in enumerate(keys):
    for i, e in enumerate(ENVS):
        r = t[(t.env == e) & (t.method == M[k])].iloc[0]
        x = i + (j - (len(keys) - 1) / 2) * w
        ax.bar(x, r.iqm, w * 0.88, color=C[k], label=LABEL[k] if i == 0 else None, zorder=2)
        ax.errorbar(x, r.iqm, yerr=[[r.iqm - r.ci_lo], [r.ci_hi - r.iqm]], fmt="none", ecolor="#333333", elinewidth=0.7, capsize=1.2, zorder=3)
ax.axhline(100, color="#555555", lw=0.7, ls=(0, (3, 2)), zorder=1)
ax.text(-0.47, 101.5, "medium data", fontsize=6.5, color="#555555", ha="left", va="bottom")
ax.set_xticks(range(len(ENVS))); ax.set_xticklabels([ENAME[e] for e in ENVS]); ax.grid(axis="x", visible=False)
ax.set_ylabel("Real return (% of medium data)"); ax.set_ylim(-8, 135); ax.axhline(0, color="#888888", lw=0.6)
ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.27), columnspacing=1.2, handlelength=1.2)
fig.savefig("figures/main_results.pdf"); fig.savefig("figures/main_results.png", dpi=200)
