import pandas as pd, numpy as np
from figstyle import *
style()
R = "/home/claude/comp765_uncertainty/results_final/"
w_ = pd.read_csv(R + "wm_uncertainty_raw.csv")
w_ = w_[(w_.variant == "main") & (w_.test_set == "id")]
modes = [("mean", "Paper's rollout (average fed back)", C["tuned"]), ("sync5", "Re-sync every 5 steps", "#8fdcc8"),
         ("sync10", "Re-sync every 10", "#2fc4a2"), ("sync25", "Re-sync every 25", "#00977a"), ("member", "Never re-sync (each head alone)", "#005c4a")]
def ci(x, n=2000):
    rs = np.random.default_rng(0); b = [rs.choice(x, len(x)).mean() for _ in range(n)]
    return np.quantile(b, [.025, .975])
fig, ax = plt.subplots(figsize=(3.45, 2.2))
w = 0.16
for j, (m, lab, col) in enumerate(modes):
    for i, e in enumerate(ENVS):
        x_ = 100 * w_[(w_.env == e) & (w_["mode"] == m)].cov1_epi.values
        lo, hi = ci(x_); mu = x_.mean(); x = i + (j - 2) * w
        ax.bar(x, mu, w * 0.88, color=col, label=lab if i == 0 else None, zorder=2)
        ax.errorbar(x, mu, yerr=[[mu - lo], [hi - mu]], fmt="none", ecolor="#333333", elinewidth=0.7, capsize=1.0, zorder=3)
ax.axhline(68.3, color="#555555", lw=0.7, ls=(0, (3, 2)))
ax.text(3.45, 70, "honest (68%)", fontsize=6.5, color="#555555", ha="right")
ax.set_xticks(range(len(ENVS))); ax.set_xticklabels([ENAME[e] for e in ENVS]); ax.grid(axis="x", visible=False)
ax.set_ylabel("Errors inside $\\pm1\\sigma$ (%)"); ax.set_ylim(0, 100)
ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.36), columnspacing=0.8, handlelength=1.0, fontsize=6.3)
fig.savefig("figures/calibration.pdf"); fig.savefig("figures/calibration.png", dpi=200)
