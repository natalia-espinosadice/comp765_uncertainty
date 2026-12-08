"""Export per-step curves of the main world models for the paper's figures (small CSVs, run on Mila).

  curves_modes.csv   env, mode, seed, step, cov1_epi, cov1, rmse, spearman_within       (held-out data, all steps)
  curves_fig3.csv    env, step, rmse, rmse_lo, rmse_hi, epi_std, epi_lo, epi_hi         (paper's rollout; per-dimension
                     RMSE and epistemic std over all held-out windows of the 5 seeds, 95% bootstrap intervals)

python -m uwm.export_curves --wm-root $SCRATCH/uwm_runs --out results_final
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

ENVS = ("hopper", "walker2d", "halfcheetah", "antnc")
MODES = ("mean", "sync5", "sync10", "sync25", "member")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--wm-root", required=True); p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    root, out = Path(a.wm_root), Path(a.out)
    rows, fig3 = [], []
    for env in ENVS:
        E, U = [], []
        for s in range(5):
            d = root / f"{env}_main_s{s}"
            for m in MODES:
                f = d / f"eval_{m}_curves.npz"
                if not f.exists():
                    continue
                z = np.load(f)
                H = len(z["id|rmse"])
                for k in range(H):
                    rows.append(dict(env=env, mode=m, seed=s, step=k + 1,
                                     **{c: float(z[f"id|{c}"][k]) for c in ("cov1_epi", "cov1", "rmse", "spearman_within")}))
                if m == "mean":
                    D = len(pickle.load(open(d / "norm.pkl", "rb"))["mean"])
                    E.append(z["id|err2_w"]); U.append(z["id|u_w"] / D)
        if not E:
            continue
        E, U = np.concatenate(E), np.concatenate(U)
        rs = np.random.default_rng(0)
        bi = [rs.integers(0, len(E), len(E)) for _ in range(300)]
        eb = np.sqrt(np.stack([E[i].mean(0) for i in bi])); ub = np.sqrt(np.stack([U[i].mean(0) for i in bi]))
        em, um = np.sqrt(E.mean(0)), np.sqrt(U.mean(0))
        for k in range(E.shape[1]):
            fig3.append(dict(env=env, step=k + 1, rmse=em[k], rmse_lo=np.quantile(eb[:, k], .025), rmse_hi=np.quantile(eb[:, k], .975),
                             epi_std=um[k], epi_lo=np.quantile(ub[:, k], .025), epi_hi=np.quantile(ub[:, k], .975),
                             n_windows=len(E)))
    pd.DataFrame(rows).to_csv(out / "curves_modes.csv", index=False)
    pd.DataFrame(fig3).to_csv(out / "curves_fig3.csv", index=False)
    print(f"-> {out}/curves_modes.csv ({len(rows)} rows), curves_fig3.csv ({len(fig3)} rows)")


if __name__ == "__main__":
    main()
