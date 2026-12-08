import pandas as pd, numpy as np
from figstyle import *
style()
R = "/home/claude/comp765_uncertainty/results_final/"
w_ = pd.read_csv(R + "wm_uncertainty_raw.csv")
w_ = w_[(w_["mode"] == "mean") & (w_.test_set == "id")]
V = [("main", "Paper's design", "#f47230"), ("h2", "2 heads", "#257de0"), ("h10", "10 heads", "#00b894"),
     ("indep", "Independent networks", "#f2a600"), ("boot", "Bootstrapped data", "#ee7fac"),
     ("fbmember", "Trained on own predictions", "#008a17"), ("fbsync4", "Trained re-synced every 4 steps", "#6a4ce2")]
def ci(x, n=2000):
    rs = np.random.default_rng(0); b = [rs.choice(x, len(x)).mean() for _ in range(n)]
    return np.quantile(b, [.025, .975])
fig, ax = plt.subplots(figsize=(3.45, 2.25))
w = 0.115
for j, (v, lab, col) in enumerate(V):
    for i, e in enumerate(ENVS):
        x_ = 100 * w_[(w_.env == e) & (w_.variant == v)].cov1_epi.values
        lo, hi = ci(x_); mu = x_.mean(); x = i + (j - 3) * w
        ax.bar(x, mu, w * 0.88, color=col, label=lab if i == 0 else None, zorder=2)
        ax.errorbar(x, mu, yerr=[[mu - lo], [hi - mu]], fmt="none", ecolor="#333333", elinewidth=0.6, capsize=0.8, zorder=3)
ax.axhline(68.3, color="#555555", lw=0.7, ls=(0, (3, 2)))
ax.text(3.45, 64, "honest (68%)", fontsize=6.5, color="#555555", ha="right", va="top")
ax.set_xticks(range(len(ENVS))); ax.set_xticklabels([ENAME[e] for e in ENVS]); ax.grid(axis="x", visible=False)
ax.set_ylabel("Errors inside $\\pm1\\sigma$ (%)"); ax.set_ylim(0, 75)
ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.36), columnspacing=0.8, handlelength=1.0, fontsize=6.3)
fig.savefig("figures/ensemble_design.pdf"); fig.savefig("figures/ensemble_design.png", dpi=200)
