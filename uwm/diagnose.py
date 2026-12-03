"""What does the uncertainty miss? Long paired rollouts of trained policies (CPU).

From 32 recorded mid-episode states, each policy runs T steps (default 300) inside the world model and in the
real simulator from the same state. Per policy it records
  * falls: real fall rate and step, model-predicted fall rate and step, and how many real falls the model
    predicts within +-20 steps ("does the model see the fall coming?")
  * uncertainty (paper's signal) in the 20 steps before each real fall vs the first 20 steps of the same rollout
    and vs recorded data ("does the uncertainty rise before the fall?")
  * predicted vs real reward per step over steps 1-50 (the training horizon) and 51-T (beyond it)
  * the model's error per observation dimension at steps 10 / 25 / 50 (normalised units, rollouts still alive
    in both) ("which part of the state does the model get wrong first?")

python -m uwm.diagnose --runs $SCRATCH/uwm_policy --wm-root $SCRATCH/uwm_runs --out $SCRATCH/uwm_diag --chunk 0 --nchunks 12
python -m uwm.diagnose --summarize $SCRATCH/uwm_diag
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch

from .analyze_policies import WM
from .policy import ActorCritic, Imagination, terminated

NAMES = {
    "hopper": ["z", "torso angle", "thigh", "leg", "foot", "vx", "vz", "torso ang vel", "thigh vel", "leg vel", "foot vel"],
    "walker2d": ["z", "torso angle", "thigh R", "leg R", "foot R", "thigh L", "leg L", "foot L", "vx", "vz",
                 "torso ang vel", "thigh R vel", "leg R vel", "foot R vel", "thigh L vel", "leg L vel", "foot L vel"],
    "halfcheetah": ["z", "torso angle", "back thigh", "back shin", "back foot", "front thigh", "front shin",
                    "front foot", "vx", "vz", "torso ang vel", "back thigh vel", "back shin vel", "back foot vel",
                    "front thigh vel", "front shin vel", "front foot vel"],
}
KEEP = r"_(none|epi_norm(_lam\d+)?|knn_norm_lam\d+)_s\d$"
K, CHECK = 32, (10, 25, 50)


@torch.no_grad()
def diagnose(run: Path, wm: WM, T: int):
    r = json.loads((run / "result.json").read_text()); pa = r["args"]
    ck = torch.load(run / "policy.pt", map_location="cpu", weights_only=False)
    ac = ActorCritic(ck["D"], ck["A"]); ac.load_state_dict(ck["state"]); ac.eval()
    wm.model.feedback = wm.args["feedback"]
    M, kind = wm.M, wm.kind
    std, mean = torch.as_tensor(wm.norm.std), torch.as_tensor(wm.norm.mean)
    # model
    img = Imagination(wm.model); img.reset(wm.o[:K, :M], wm.a[:K, :M - 1])
    p_obs = torch.zeros(T, K, std.shape[0]); p_rew = torch.zeros(T, K); p_u = torch.zeros(T, K)
    m_fall = np.full(K, -1); alive = torch.ones(K, dtype=torch.bool)
    for t in range(T):
        mu, _, rp = img.step(ac.pi(img.cur).clamp(-1, 1))
        p_obs[t] = img.cur; p_rew[t] = wm.rs(rp.mean(0)); p_u[t] = mu.var(0, unbiased=False).sum(-1)
        term = terminated(kind, img.cur * std + mean) & alive
        m_fall[term.numpy()] = t; alive &= ~term
    # reality
    r_obs = np.full((T, K, std.shape[0]), np.nan, np.float32); r_rew = np.zeros((T, K)); r_fall = np.full(K, -1)
    for i in range(K):
        wm.env.reset(seed=i); o = wm.set_state(wm.raw_start(i))
        for t in range(T):
            o, rw, term, _, _ = wm.env.step(ac.pi(wm.on(o)).clamp(-1, 1).numpy())
            r_obs[t, i] = wm.on(o).numpy(); r_rew[t, i] = rw
            if term:
                r_fall[i] = t; break
    # falls
    rf = r_fall >= 0
    seen = [(m_fall[i] >= 0 and abs(m_fall[i] - r_fall[i]) <= 20) for i in np.where(rf)[0]]
    u_before, u_early = [], []
    for i in np.where(rf & (r_fall >= 40))[0]:
        f = r_fall[i]; u_before.append(float(p_u[f - 20:f, i].mean())); u_early.append(float(p_u[:20, i].mean()))
    # reward, inside and beyond the training horizon (only while alive in reality)
    ralive = np.array([[t < (r_fall[i] if r_fall[i] >= 0 else T) for i in range(K)] for t in range(T)])
    def per_step(x, a, b):
        m = ralive[a:b]; return float((x[a:b] * m).sum() / max(m.sum(), 1))
    # per-dimension error at fixed steps, rollouts alive in both
    dim_err = {}
    for k in CHECK:
        if k > T:
            continue
        ok = ralive[k - 1] & ~((m_fall >= 0) & (m_fall < k))
        if ok.sum() == 0:
            continue
        e = np.abs(p_obs[k - 1].numpy()[ok] - r_obs[k - 1][ok])
        dim_err[k] = e.mean(0).tolist()
    return dict(run=run.name, env=kind, wm=Path(pa["wm"]).name, penalty=pa["penalty"], lam=pa["lam"], raw=pa.get("raw", False),
                rollout=pa.get("rollout", "model"), T=T,
                real_fall_rate=float(rf.mean()), model_fall_rate=float((m_fall >= 0).mean()),
                real_fall_step=float(r_fall[rf].mean()) if rf.any() else np.nan,
                model_fall_step=float(m_fall[m_fall >= 0].mean()) if (m_fall >= 0).any() else np.nan,
                falls_seen=float(np.mean(seen)) if seen else np.nan,
                u_before_fall_vs_early=float(np.mean(u_before) / max(np.mean(u_early), 1e-12)) if u_before else np.nan,
                u_before_fall_vs_data=float(np.mean(u_before) / wm.u_data) if u_before else np.nan,
                pred_1_50=per_step(p_rew.numpy(), 0, 50), real_1_50=per_step(r_rew, 0, 50),
                pred_51_T=per_step(p_rew.numpy(), 50, T), real_51_T=per_step(r_rew, 50, T),
                dim_err={str(k): v for k, v in dim_err.items()})


def summarize(d: Path):
    import pandas as pd
    rows = [json.loads(l) for f in sorted(d.glob("*.jsonl")) for l in f.read_text().splitlines() if l]
    rows = [r for r in rows if "error" not in r]
    df = pd.DataFrame(rows).drop_duplicates("run")
    df["setting"] = np.where(df.penalty == "none", "no penalty",
                             np.where(df.raw, "paper (unscaled)", df.penalty + " λ=" + df.lam.astype(str)))
    cols = ["real_fall_rate", "model_fall_rate", "real_fall_step", "model_fall_step", "falls_seen",
            "u_before_fall_vs_early", "u_before_fall_vs_data", "pred_1_50", "real_1_50", "pred_51_T", "real_51_T"]
    pd.set_option("display.width", 250)
    print(f"{len(df)} policies, {df['T'].iloc[0]}-step paired rollouts from 32 recorded states each\n")
    print(df.groupby(["env", "setting"])[cols].mean().round(2).to_string())
    print("\nWhich part of the state is the model wrong about? Mean |error| (normalised units), top 5 dims")
    for env, g in df.groupby("env"):
        for k in ("10", "25", "50"):
            e = np.nanmean([r[k] for r in g.dim_err if k in r], 0)
            top = np.argsort(e)[::-1][:5]
            print(f"  {env:12s} step {k:>2}: " + ", ".join(f"{NAMES[env][j]} {e[j]:.2f}" for j in top))
    df.drop(columns=["dim_err"]).to_csv("diagnose.csv", index=False)
    print("\n-> diagnose.csv")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--runs"); p.add_argument("--wm-root"); p.add_argument("--out")
    p.add_argument("--T", type=int, default=300); p.add_argument("--filter", default=KEEP)
    p.add_argument("--chunk", type=int, default=0); p.add_argument("--nchunks", type=int, default=1)
    p.add_argument("--summarize")
    a = p.parse_args(argv)
    if a.summarize:
        return summarize(Path(a.summarize))
    runs = sorted((d for root in a.runs.split(",") for d in Path(root).iterdir()
                   if (d / "policy.pt").exists() and re.search(a.filter, d.name)),
                  key=lambda d: (json.loads((d / "result.json").read_text())["args"]["wm"], d.name))
    per = -(-len(runs) // a.nchunks); mine = runs[a.chunk * per:(a.chunk + 1) * per]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); fout = out / f"chunk{a.chunk:03d}.jsonl"
    done = {json.loads(l)["run"] for l in fout.read_text().splitlines() if l} if fout.exists() else set()
    cache = {}
    with open(fout, "a") as f:
        for run in mine:
            if run.name in done:
                continue
            wmname = Path(json.loads((run / "result.json").read_text())["args"]["wm"]).name
            if wmname not in cache:
                cache.clear(); cache[wmname] = WM(Path(a.wm_root) / wmname)
            try:
                row = diagnose(run, cache[wmname], a.T)
            except Exception as ex:
                row = dict(run=run.name, error=repr(ex))
            f.write(json.dumps(row) + "\n"); f.flush(); print({k: v for k, v in row.items() if k != "dim_err"}, flush=True)


if __name__ == "__main__":
    main()
