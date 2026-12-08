import pandas as pd, numpy as np
from figstyle import *
style()
R = "/home/claude/comp765_uncertainty/results_final/"
f = pd.read_csv(R + "curves_fig3.csv")
fig, axs = plt.subplots(1, 4, figsize=(7.0, 1.75), sharey=True)
for ax, e in zip(axs, ENVS):
    g = f[f.env == e]
    ax.plot(g.step, g.rmse, color="#2b2b2b", label="Real error (RMSE)")
    ax.fill_between(g.step, g.rmse_lo, g.rmse_hi, color="#2b2b2b", alpha=0.18, lw=0)
    ax.plot(g.step, g.epi_std, color=C["paper"], ls=(0, (4, 1.5)), label="Paper's uncertainty (epistemic std)")
    ax.fill_between(g.step, g.epi_lo, g.epi_hi, color=C["paper"], alpha=0.25, lw=0)
    ax.set_yscale("log"); ax.set_title(ENAME[e]); ax.set_xlabel("Steps ahead"); ax.set_xticks([1, 25, 50, 75, 100])
axs[0].set_ylabel("Per dimension\n(normalised units)")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.13), handlelength=2)
fig.subplots_adjust(wspace=0.08)
fig.savefig("figures/error_vs_uncertainty.pdf"); fig.savefig("figures/error_vs_uncertainty.png", dpi=200)
