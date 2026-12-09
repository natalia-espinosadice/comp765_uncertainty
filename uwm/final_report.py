"""Final study: pick the best lambda, and collect every result into tables (IQM + 95% bootstrap intervals).

  select   best lambda per robot and method = highest mean real score over the sweep seeds (0, 1);
           writes best_lambda.txt ('env method lambda') and final_runs.txt (the 5-seed run names at best lambda)
  report   all tables for the paper (see below), written to --out
  demos    imagined-vs-real videos from recorded mid-episode states for the main policies of each robot

Run names: <env>_<method>[_lam<lambda>]_s<seed>. Real score = real return as % of the medium data's return.
IQM = interquartile mean over seeds (mean of the middle 50%; with 5 seeds, the middle 3); intervals are 95%
percentile bootstrap intervals over seeds.

python -m uwm.final_report select --runs $FINAL/policies --out $FINAL/best_lambda.txt
python -m uwm.final_report report --final $FINAL --wm-root $SCRATCH/uwm_runs --out results_final
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ENVS = ("hopper", "walker2d", "halfcheetah", "antnc", "ant")
NAME = re.compile(r"^(hopper|walker2d|halfcheetah|antnc|ant)_(.+?)(?:_lam([0-9.]+))?_s(\d+)$")
GRID = Path(os.environ.get("WM_GRID") or Path(__file__).resolve().parent.parent / "slurm" / "final" / "wm.txt")
SWEEP_SEEDS = (0, 1)
N_BOOT = 2000


def iqm(x):
    x = np.sort(np.asarray(x, float)); x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan
    k = int(np.floor(0.25 * len(x)))
    return float(x[k:len(x) - k].mean()) if len(x) - 2 * k > 0 else float(x.mean())


def boot_ci(x, f=iqm, n=N_BOOT, seed=0):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) < 2:
        return np.nan, np.nan
    rs = np.random.default_rng(seed)
    b = [f(x[rs.integers(0, len(x), len(x))]) for _ in range(n)]
    return float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))


def p_better(x, y):
    """P(a random seed of x scores higher than a random seed of y) (ties count half)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) == 0 or len(y) == 0:
        return np.nan
    d = x[:, None] - y[None, :]
    return float((d > 0).mean() + 0.5 * (d == 0).mean())


def load_runs(runs: Path) -> pd.DataFrame:
    rows = []
    for f in runs.glob("*/result.json"):
        m = NAME.match(f.parent.name)
        if not m:
            continue
        r = json.loads(f.read_text()); fr = r["final_real"]
        rows.append(dict(run=f.parent.name, env=m[1], method=m[2], lam=m[3] or "", seed=int(m[4]),
                         real_pct=100 * fr["ret_mean"] / r["dataset_return"], real_return=fr["ret_mean"],
                         real_len=fr["len_mean"], dataset_return=r["dataset_return"],
                         img_reward_per_step=r["final_img_reward_per_step"], real_reward_per_step=fr["per_step"],
                         exploitation_gap=r["exploitation_gap"], u_epi_rel=r.get("final_u_epi_rel"),
                         reward_term=r.get("final_reward_term"), penalty_term=r.get("final_penalty_term")))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ select
def cmd_select(a):
    df = load_runs(Path(a.runs))
    sw = df[(df.lam != "") & df.seed.isin(SWEEP_SEEDS)]
    g = sw.groupby(["env", "method", "lam"]).real_pct.agg(["mean", "count"]).reset_index()
    best = g.loc[g.groupby(["env", "method"])["mean"].idxmax()]
    lines = [f"{r.env} {r.method} {r.lam}" for r in best.itertuples()]
    Path(a.out).write_text("\n".join(lines) + "\n")
    print(best.round(1).to_string(index=False))
    # the final set: 5 seeds of every method, lambda methods at their best lambda
    names = []
    nolam = df[df.lam == ""][["env", "method"]].drop_duplicates()
    for r in nolam.itertuples():
        names += [f"{r.env}_{r.method}_s{s}" for s in range(5)]
    for r in best.itertuples():
        names += [f"{r.env}_{r.method}_lam{r.lam}_s{s}" for s in range(5)]
    Path(a.out).with_name("final_runs.txt").write_text("\n".join(names) + "\n")
    print(f"-> {a.out}, {len(names)} final run names in final_runs.txt")


# ------------------------------------------------------------------------------------------------ report
def summarize_final(df, best):
    """5-seed table at the best lambda, with IQM, CI, and probability of beating BC / no penalty."""
    key = {(e, m): l for e, m, l in best}
    fin = df[[(r.lam == "" or key.get((r.env, r.method)) == r.lam) for r in df.itertuples()]]
    rows = []
    for (env, m), g in fin.groupby(["env", "method"]):
        x = g.real_pct.values
        lo, hi = boot_ci(x)
        bc = fin[(fin.env == env) & (fin.method == "bc")].real_pct.values
        bcm = fin[(fin.env == env) & (fin.method == "bcmedium")].real_pct.values
        no = fin[(fin.env == env) & (fin.method == "none")].real_pct.values
        x_new = g[~g.seed.isin(SWEEP_SEEDS)].real_pct.values if g.lam.iloc[0] else x
        rows.append(dict(env=env, method=m, lam=g.lam.iloc[0], n_seeds=len(x), iqm=iqm(x), ci_lo=lo, ci_hi=hi,
                         mean_unseen_seeds=float(np.mean(x_new)) if len(x_new) else np.nan,   # lambda not chosen on these
                         mean=float(np.mean(x)), std=float(np.std(x)), min=float(np.min(x)), max=float(np.max(x)),
                         p_beats_bc=p_better(x, bc), p_beats_bc_medium=p_better(x, bcm), p_beats_none=p_better(x, no),
                         exploitation_gap=float(g.exploitation_gap.mean())))
    return pd.DataFrame(rows).sort_values(["env", "iqm"], ascending=[True, False]), fin


def load_jsonl(d: Path):
    rows = [json.loads(l) for f in sorted(d.glob("*.jsonl")) for l in f.read_text().splitlines() if l] if d.exists() else []
    rows = [r for r in rows if "error" not in r]
    return pd.DataFrame(rows).drop_duplicates("run", keep="last") if rows else pd.DataFrame()


def wm_uncertainty(wm_root: Path, envs=ENVS):
    rows = []
    mine = {l.split("|")[0] for l in GRID.read_text().splitlines() if l.strip()}   # this study's models only
    for f in wm_root.glob("*/eval_*.json"):
        name = f.parent.name
        if name not in mine:
            continue
        m = re.match(r"^(%s)_(.+)_s(\d+)$" % "|".join(envs), name)
        if not m:
            continue
        r = json.loads(f.read_text())
        for ts, v in r.items():
            if not isinstance(v, dict) or "n_windows" not in v:
                continue
            short = ts if ts.startswith("id") else ts.split("/")[-1].replace("-v0", "")
            rows.append(dict(env=m[1], variant=m[2], seed=int(m[3]), mode=r["eval_feedback"], test_set=short,
                             **{k: v.get(k) for k in ("cov1_epi", "cov2_epi", "cov1", "cov2", "mean_abs_z",
                                                       "spearman_within_mean", "spearman_pooled", "rmse@1", "rmse@10",
                                                       "rmse@32", "rmse@100", "cov1@1", "cov1@10", "cov1@100",
                                                       "auroc_u_sum@1", "auroc_u_sum@10", "auroc_u_sum@100",
                                                       "auroc_oracle_err@100")}))
    df = pd.DataFrame(rows)
    if df.empty:
        return df, df
    num = [c for c in df.columns if c not in ("env", "variant", "seed", "mode", "test_set")]
    agg = df.groupby(["env", "variant", "mode", "test_set"])[num].mean().reset_index()
    return df, agg


def fig3_curves(wm_root: Path, out: Path):
    """Fig.-3-style curves averaged over all held-out windows: error vs uncertainty per step, 95% intervals."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    envs = [e for e in ENVS if any(wm_root.glob(f"{e}_main_s*/eval_mean_curves.npz"))]
    fig, axs = plt.subplots(1, max(len(envs), 1), figsize=(4.4 * max(len(envs), 1), 3.8), squeeze=False)
    axs = axs[0]
    rows = []
    for ax, env in zip(axs, envs):
        E, U = [], []
        for d in sorted(wm_root.glob(f"{env}_main_s*")):
            f = d / "eval_mean_curves.npz"
            if f.exists():
                import pickle
                D = len(pickle.load(open(d / "norm.pkl", "rb"))["mean"])
                z = np.load(f); E.append(z["id|err2_w"]); U.append(z["id|u_w"] / D)   # both per dimension
        if not E:
            ax.set_title(f"{env}: no results"); continue
        E, U = np.concatenate(E), np.concatenate(U)          # [windows, steps]; mean over dims / sum over dims
        D = None
        rs = np.random.default_rng(0); k = np.arange(1, E.shape[1] + 1)
        bi = [rs.integers(0, len(E), len(E)) for _ in range(200)]
        e_m = np.sqrt(E.mean(0)); u_m = np.sqrt(U.mean(0))
        e_b = np.array([np.sqrt(E[i].mean(0)) for i in bi]); u_b = np.array([np.sqrt(U[i].mean(0)) for i in bi])
        ax.plot(k, e_m, color="#d62728", lw=2, label="real error (RMSE per dim)")
        ax.fill_between(k, *np.quantile(e_b, [.025, .975], 0), color="#d62728", alpha=.2, lw=0)
        ax.plot(k, u_m, color="#1f77b4", lw=2, label="paper's uncertainty (epistemic std per dim)")
        ax.fill_between(k, *np.quantile(u_b, [.025, .975], 0), color="#1f77b4", alpha=.2, lw=0)
        ax.set_yscale("log"); ax.set_xlabel("steps ahead"); ax.set_title(f"{env} ({len(E)} held-out windows)")
        for s in (1, 10, 50, 100):
            if s <= len(k):
                rows.append(dict(env=env, step=s, rmse=float(e_m[s - 1]), epi_std=float(u_m[s - 1]),
                                 ratio=float(e_m[s - 1] / max(u_m[s - 1], 1e-12))))
    axs[0].legend(fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig(out / "fig3_averaged.png", dpi=150)
    return pd.DataFrame(rows)


def cmd_report(a):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    fin_dir = Path(a.final).resolve()
    df = load_runs(fin_dir / "policies"); df.to_csv(out / "runs.csv", index=False)
    best = [tuple(l.split()) for l in (fin_dir / "best_lambda.txt").read_text().splitlines() if l.strip()]
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500); pd.set_option("display.max_columns", 60)
    # 1. real score at the best lambda
    table, fin = summarize_final(df, best)
    table.to_csv(out / "final_scores.csv", index=False)
    print("=== Real score (% of medium data return) at the best lambda, 5 seeds ===")
    print(table.round(2).to_string(index=False))
    # 2. lambda curves (all seeds that exist at each lambda) + analysis metrics
    ana = load_jsonl(fin_dir / "analysis")
    if not ana.empty:
        ana.to_csv(out / "analysis.csv", index=False)
        ana["pred_vs_real_pct"] = 100 * ana.paired_pred / ana.paired_real
        df2 = df.merge(ana[["run", "paired_u_rel", "paired_pred", "paired_real", "pred_vs_real_pct", "replay_u_rel",
                            "paired_real_fall", "paired_model_fall", "img_u_rel", "img_penalty_term", "img_reward_term"]],
                       on="run", how="left")
    else:
        df2 = df
    num = [c for c in df2.columns if c not in ("run", "env", "method", "lam", "seed")]
    curves = df2[df2.lam != ""].groupby(["env", "method", "lam"])[num].mean().reset_index()
    curves["lam_f"] = curves.lam.astype(float); curves = curves.sort_values(["env", "method", "lam_f"])
    curves.to_csv(out / "lambda_curves.csv", index=False)
    # 3. figure-1 metrics on the final set (IQM)
    fset = set(fin.run)
    m3 = df2[df2.run.isin(fset)].groupby(["env", "method"])[
        [c for c in ("real_pct", "paired_u_rel", "pred_vs_real_pct", "paired_real_fall", "paired_model_fall") if c in df2]
    ].agg(iqm).reset_index()
    m3.to_csv(out / "final_metrics.csv", index=False)
    print("\n=== Figure-1 metrics at the best lambda (IQM over 5 seeds): (1) uncertainty vs data, "
          "(2) predicted / real reward %, (3) real score ===")
    print(m3.round(2).to_string(index=False))
    # 4. world-model uncertainty (coverage, ranking, shift detection), per variant, rollout mode and data source
    raw, agg = wm_uncertainty(Path(a.wm_root))
    if not agg.empty:
        raw.to_csv(out / "wm_uncertainty_raw.csv", index=False); agg.to_csv(out / "wm_uncertainty.csv", index=False)
        print("\n=== World-model uncertainty on held-out data (coverage: honest = 0.68) ===")
        print(agg[agg.test_set.str.startswith("id")][["env", "variant", "mode", "test_set", "cov1_epi", "cov1",
                                                         "spearman_within_mean", "rmse@10", "rmse@100"]].round(3).to_string(index=False))
        sh = agg[~agg.test_set.str.startswith("id")]
        if not sh.empty:
            print("\nShift detection (AUROC, held-out vs simple / expert data):")
            print(sh[["env", "variant", "mode", "test_set", "auroc_u_sum@1", "auroc_u_sum@100", "auroc_oracle_err@100"]].round(3).to_string(index=False))
    f3 = fig3_curves(Path(a.wm_root), out)
    if not f3.empty:
        f3.to_csv(out / "fig3_averaged.csv", index=False)
        print("\n=== Fig. 3 averaged over held-out windows: real error / uncertainty ===")
        print(f3.round(4).to_string(index=False))
    # 5. signal test, diagnosis, coverage maps, start check (each writes its own csv)
    here = Path.cwd()
    try:
        import os; os.chdir(out)
        if (fin_dir / "signal").exists():
            from .signal_test import summarize as sig_sum
            print("\n=== Which uncertainty signal tracks the model's error (all policies) ===")
            sig_sum(fin_dir / "signal", prefix="signal")
        if (fin_dir / "horizon").exists():
            from .horizon_eval import summarize as hz_sum
            print("\n=== Short-term vs full-episode success (% of the medium data over the same steps; IQM) ===")
            hz_sum(fin_dir / "horizon", "horizon.csv")
        if (fin_dir / "diag").exists():
            from .diagnose import summarize as diag_sum
            print("\n=== What the uncertainty misses (final policies, 300-step paired rollouts) ===")
            diag_sum(fin_dir / "diag", "diagnose.csv")
    finally:
        os.chdir(here)
    for f in sorted((fin_dir / "figs").glob("coverage_*.csv")) if (fin_dir / "figs").exists() else []:
        print(f"\n=== Coverage map {f.stem} ==="); print(pd.read_csv(f).round(2).to_string(index=False))
        (out / f.name).write_text(f.read_text())
    for f in sorted((fin_dir / "figs").glob("*.png")) if (fin_dir / "figs").exists() else []:
        (out / f.name).write_bytes(f.read_bytes())
    for f in sorted(Path(a.data).glob("*_report.json")) + sorted(Path(a.data).glob("*_noisy.json")):
        (out / f.name).write_text(f.read_text())
    if (fin_dir / "start_check.csv").exists():
        (out / "start_check.csv").write_text((fin_dir / "start_check.csv").read_text())
    print(f"\n-> {out}/")


# ------------------------------------------------------------------------------------------------ demos
def cmd_demos(a):
    df = load_runs(Path(a.runs))
    best = {(l.split()[0], l.split()[1]): l.split()[2] for l in Path(a.runs).parent.joinpath("best_lambda.txt").read_text().splitlines() if l.strip()}
    table, _ = summarize_final(df, [(e, m, l) for (e, m), l in best.items()])
    for env in ENVS:
        t = table[table.env == env]
        if t.empty:
            continue
        top = t[~t.method.isin(["bc", "bcmedium"])].iloc[0]
        picks = {"no_penalty": f"{env}_none_s0", "paper": f"{env}_paper_s0",
                 f"best_{top.method}": f"{env}_{top.method}" + (f"_lam{top.lam}" if top.lam else "") + "_s0"}
        for label, run in picks.items():
            rd = Path(a.runs) / run
            if not (rd / "policy.pt").exists():
                continue
            wm = Path(a.wm_root) / Path(json.loads((rd / "result.json").read_text())["args"]["wm"]).name
            for seed in (0, 1):
                if (Path(a.out) / f"{env}_{label}_start{seed}.mp4").exists():
                    continue
                cmd = [sys.executable, "-m", "uwm.demo_video", "imag-vs-real", "--policy", str(rd), "--wm", str(wm),
                       "--start", "data", "--seed", str(seed), "--steps", "300",
                       "--title", f"{env}: {label.replace('_', ' ')}",
                       "--subtitle", "left: inside the world model   right: real simulator\nsame recorded start state",
                       "--out", str(Path(a.out) / f"{env}_{label}_start{seed}.mp4")]
                print(" ".join(cmd), flush=True); subprocess.run(cmd)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["select", "report", "demos"])
    p.add_argument("--runs"); p.add_argument("--out", required=True)
    p.add_argument("--final"); p.add_argument("--wm-root"); p.add_argument("--data", default=".")
    a = p.parse_args(argv)
    {"select": cmd_select, "report": cmd_report, "demos": cmd_demos}[a.cmd](a)


if __name__ == "__main__":
    main()
