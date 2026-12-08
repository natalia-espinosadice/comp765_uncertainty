import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
C = dict(dist="#257de0", paper="#f47230", resync="#00b894", tuned="#f2a600", bc="#ee7fac", bcmed="#008a17", none="#8a8f98")
LABEL = dict(none="No penalty", paper="Paper (as published)", tuned="Paper's signal, tuned $\\lambda$",
             resync="Re-sync every 10 steps", dist="Distance to data", bc="BC (final data)", bcmed="BC (medium only)")
ENVS = ["hopper", "walker2d", "halfcheetah", "antnc"]
ENAME = dict(hopper="Hopper", walker2d="Walker2d", halfcheetah="HalfCheetah", antnc="Ant")
def style():
    mpl.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#888888", "axes.linewidth": 0.6, "xtick.color": "#555555", "ytick.color": "#555555",
        "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5, "axes.axisbelow": True,
        "font.family": "DejaVu Sans", "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "legend.frameon": False, "lines.linewidth": 1.6})
