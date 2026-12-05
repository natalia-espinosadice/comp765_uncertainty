"""Coverage map: where is the data, and where do trained policies go (and fall)?

For one robot it loads the final dataset (medium / replay / noisy states) and the states that trained policies
visited in the real simulator (saved by uwm.diagnose), all in the world model's normalised units, and reports

  covered      share of a policy's real states whose nearest dataset state is no farther than the 95th
               percentile of held-out data states' nearest-neighbour distance ("inside the data")
  dist_<src>   median nearest-neighbour distance to each source, relative to held-out episodes of that source
               (1 = as close as unseen data of that source is)
  prefall_*    the same for the policy's states in the 50 steps before a real fall, and their distance to the
               data's own pre-fall states ("do policies fall where the data falls?")

and draws a 2-D map (PCA of the data's states): sources as background, policy states and their pre-fall states
on top, one panel per method.

python -m uwm.coverage_map --data $SCRATCH/final_data/hopper.npz --wm $SCRATCH/uwm_runs/final_hopper_main_s0 \
    --states $SCRATCH/final/diag/states --runs-csv final_runs.csv --out figs_final/coverage_hopper
"""
from __future__ import annotations

import argparse
import json
import pickle
import re
from pathlib import Path

import numpy as np
import torch

from .data import Normalizer, split_episodes

PLOT = ("none", "paper", "epi", "knn", "seq8", "act", "modesync10", "bc")   # panels drawn (all methods go in the csv)
SRC_COL = {"medium": "#2a6fdb", "replay": "#9aa5b1", "noisy": "#e8a33d"}


def nn_dist(x, ref):
    x, ref = torch.as_tensor(x, dtype=torch.float32), torch.as_tensor(ref, dtype=torch.float32)
    return torch.cat([torch.cdist(x[i:i + 1024], ref).min(-1).values for i in range(0, len(x), 1024)]).numpy()


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True); p.add_argument("--wm", required=True)
    p.add_argument("--states", required=True, help="dir of <run>.npz written by uwm.diagnose")
    p.add_argument("--groups", default="", help="json {label: regex on run name}; default: one group per method")
    p.add_argument("--n", type=int, default=30000)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    rng = np.random.default_rng(0)
    norm = Normalizer.from_state(pickle.load(open(Path(a.wm) / "norm.pkl", "rb")))
    eps = list(np.load(a.data, allow_pickle=True)["episodes"])
    kind = Path(a.data).stem
    tr, te = split_episodes(eps, 0.1, seed=12345)          # same split as the world models: held-out = unseen episodes
    by, pre, byh = {}, [], {}
    for e in tr:                                       # noisy episodes: only the steps after the branch (the 31
        o = np.clip(norm.obs(e["obs"][int(e.get("branch", 0)):]), -10, 10).astype(np.float32)   # before copy medium)
        by.setdefault(str(e["src"]), []).append(o)
        if bool(e["term"]):
            pre.append(o[max(0, len(o) - 51):-1])
    for e in te:
        byh.setdefault(str(e["src"]), []).append(np.clip(norm.obs(e["obs"][int(e.get("branch", 0)):]), -10, 10).astype(np.float32))
    data = {s: np.concatenate(v) for s, v in by.items()}
    sub = {s: v[rng.permutation(len(v))[:a.n]] for s, v in data.items()}
    held = {s: (lambda v: v[rng.permutation(len(v))[:2000]])(np.concatenate(v)) for s, v in byh.items()}
    ref = np.concatenate(list(sub.values()))
    data_pre = np.concatenate(pre)[rng.permutation(sum(len(x) for x in pre))[:a.n]] if pre else np.zeros((0, ref.shape[1]))
    base_all = nn_dist(np.concatenate(list(held.values())), ref)
    thr, base = np.quantile(base_all, 0.95), np.median(base_all)
    base_src = {s: np.median(nn_dist(held[s], sub[s])) for s in sub}
    # PCA on the data
    mu = ref.mean(0); _, _, Vt = np.linalg.svd(ref[rng.permutation(len(ref))[:20000]] - mu, full_matrices=False)
    P = lambda x: (x - mu) @ Vt[:2].T

    files = sorted(Path(a.states).glob("*.npz"))
    files = [f for f in files if re.match(kind + "_", f.stem)]
    if a.groups:
        groups = json.loads(a.groups)
    else:                                                    # method = run name without the seed
        groups = {}
        for f in files:
            m = re.sub(r"_s\d+$", "", f.stem)
            groups.setdefault(m, "^" + re.escape(m) + r"_s\d+$")
    rows, panels = [], []
    for label, rx in groups.items():
        fs = [f for f in files if re.search(rx, f.stem)]
        if not fs:
            continue
        z = [np.load(f) for f in fs]
        real = np.concatenate([x["real"] for x in z]); pf = np.concatenate([x["real_prefall"] for x in z])
        imag = np.concatenate([x["imag"] for x in z])
        d = nn_dist(real, ref)
        row = dict(env=kind, method=label, n_policies=len(fs), n_states=len(real), covered=float((d <= thr).mean()),
                   dist_all=float(np.median(d) / base),
                   imag_covered=float((nn_dist(imag[rng.permutation(len(imag))[:5000]], ref) <= thr).mean()),
                   prefall_share=float(pf.mean()))
        for s in sub:
            row[f"dist_{s}"] = float(np.median(nn_dist(real, sub[s])) / base_src[s])
        if pf.any():
            dp = nn_dist(real[pf], ref)
            row.update(prefall_covered=float((dp <= thr).mean()), prefall_dist_all=float(np.median(dp) / base))
            if len(data_pre):
                row["prefall_dist_to_data_falls"] = float(np.median(nn_dist(real[pf], data_pre)) / base)
        rows.append(row)
        short = re.sub(r"^%s_" % kind, "", label); short_m = re.sub(r"_lam[0-9.]+$", "", short)
        if a.groups or short_m in PLOT:
            panels.append((short, P(real), P(real[pf]) if pf.any() else None))

    import pandas as pd
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows); df.to_csv(out.with_suffix(".csv"), index=False)
    pd.set_option("display.width", 220)
    print(df.round(2).to_string(index=False))

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    n = max(1, len(panels)); cols = min(4, n); rws = -(-n // cols)
    fig, axs = plt.subplots(rws, cols, figsize=(4.2 * cols, 4.0 * rws), squeeze=False)
    bg = {s: P(v[:6000]) for s, v in sub.items()}
    dp2 = P(data_pre[:3000]) if len(data_pre) else None
    for ax, (label, xy, xyf) in zip(axs.flat, panels):
        for s, v in bg.items():
            ax.scatter(v[:, 0], v[:, 1], s=1, c=SRC_COL.get(s, "#cccccc"), alpha=0.25, linewidths=0, label=f"data: {s}")
        if dp2 is not None:
            ax.scatter(dp2[:, 0], dp2[:, 1], s=2, c="#7a3db8", alpha=0.35, linewidths=0, label="data: 50 steps before a fall")
        ax.scatter(xy[:, 0], xy[:, 1], s=3, c="#111111", alpha=0.5, linewidths=0, label="policy (real)")
        if xyf is not None:
            ax.scatter(xyf[:, 0], xyf[:, 1], s=6, c="#d62728", alpha=0.8, linewidths=0, label="policy: 50 steps before a fall")
        ax.set_title(label, fontsize=9); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("#bbbbbb")
    for ax in list(axs.flat)[len(panels):]:
        ax.axis("off")
    h, l = axs.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, markerscale=6, frameon=False, fontsize=9)
    fig.suptitle(f"{kind}: where the data is (PCA of states) and where trained policies go", fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 0.96))
    fig.savefig(out.with_suffix(".png"), dpi=150)
    print("->", out.with_suffix(".png"), out.with_suffix(".csv"))


if __name__ == "__main__":
    main()
