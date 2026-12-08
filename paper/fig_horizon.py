import pandas as pd, numpy as np
from figstyle import *
style()
R = "/home/claude/comp765_uncertainty/results_final/"
h = pd.read_csv(R + "horizon.csv")
K = [50, 100, 200, 300, 500, 1000]
M = dict(none="none", paper="paper", tuned="epi", dist="knn", bcmed="bcmedium")
def iqm(x):
    x = np.sort(x); k = int(np.floor(0.25 * len(x))); return x[k:len(x) - k].mean()
def ci(x, n=2000):
    rs = np.random.default_rng(0); b = [iqm(rs.choice(x, len(x))) for _ in range(n)]; return np.quantile(b, [.025, .975])
fig, axs = plt.subplots(1, 4, figsize=(7.0, 1.85))
for ax, e in zip(axs, ENVS):
    for k, m in M.items():
        g = h[(h.env == e) & (h.method == m)]
        if g.empty: continue
        mu, lo, hi = [], [], []
        for s in K:
            x = g[f"score_reset@{s}"].values; mu.append(iqm(x)); a, b = ci(x); lo.append(a); hi.append(b)
        ax.plot(K, mu, color=C[k], marker="o", ms=2.5, label=LABEL[k] if k != "tuned" else "Paper's signal, tuned $\\lambda$")
        ax.fill_between(K, lo, hi, color=C[k], alpha=0.16, lw=0)
    ax.axvline(50, color="#aaaaaa", lw=0.6, ls=(0, (2, 2)))
    ax.set_xscale("log"); ax.set_xticks([50, 100, 300, 1000]); ax.set_xticklabels(["50", "100", "300", "1000"])
    ax.set_title(ENAME[e]); ax.set_xlabel("Steps from reset"); ax.set_ylim(-15, 150)
axs[0].set_ylabel("Return so far (% of medium)")
for ax in axs[1:]: ax.set_yticklabels([])
h_, l_ = axs[0].get_legend_handles_labels()
fig.legend(h_, l_, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.12), handlelength=1.6)
fig.subplots_adjust(wspace=0.08)
fig.savefig("figures/horizon.pdf"); fig.savefig("figures/horizon.png", dpi=200)
