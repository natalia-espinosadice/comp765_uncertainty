"""Short-term vs full-episode success of trained policies (CPU).

Imagined rollouts in training last 50 steps (100 in the paper), but the main score is the return of a full
1000-step episode. This separates the two, always as % of the MEDIUM data over the same number of steps:

  from reset      10 real episodes from the simulator's reset; cumulative return after k = 50, 100, 200,
                  300, 500, 1000 steps (a fall ends the return), and the share still standing at k
                  -> score_reset@k = policy return over the first k steps / medium data's over its first k
  from data       32 recorded mid-episode medium states (step >= 32 of held-out-free training episodes); the
                  policy runs 50 / 100 steps from each -> score_data@k = its return / what the medium data
                  itself collected over the next k steps from the same states
                  (the setting the policy was trained in: imagined rollouts start from recorded states)

python -m uwm.horizon_eval --runs $FINAL/policies --wm-root $SCRATCH/uwm_runs --out $FINAL/horizon --chunk 0 --nchunks 32
python -m uwm.horizon_eval --summarize $FINAL/horizon
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch

from .analyze_policies import WM
from .envs import medium_eps
from .policy import ActorCritic

KS = (50, 100, 200, 300, 500, 1000)
KD = (50, 100)
N_RESET, N_DATA = 10, 32


class Ref:
    """Medium data's own returns at each horizon, under a given reward function."""

    def __init__(self, wm: WM, reward: str, seed=0):
        med = medium_eps(wm.train_eps)
        rr = (lambda e: wm.track.np(e["obs"][1:])) if reward == "track" else (lambda e: e["rew"])
        cum = [np.cumsum(rr(e)) for e in med]
        self.reset = {k: float(np.mean([c[min(k, len(c)) - 1] for c in cum])) for k in KS}
        rs = np.random.default_rng(seed)
        ok = [(i, t) for i, e in enumerate(med) for t in range(wm.M, len(e["act"]) - max(KD), 25)]
        pick = [ok[j] for j in rs.permutation(len(ok))[:N_DATA]]
        self.starts = [med[i]["obs"][t] for i, t in pick]
        self.data = {k: float(np.mean([rr(med[i])[t:t + k].sum() for i, t in pick])) for k in KD}


@torch.no_grad()
def evaluate(run: Path, wm: WM, ref: Ref):
    r = json.loads((run / "result.json").read_text()); pa = r["args"]
    ck = torch.load(run / "policy.pt", map_location="cpu", weights_only=False)
    ac = ActorCritic(ck["D"], ck["A"]); ac.load_state_dict(ck["state"]); ac.eval()
    rk = pa.get("reward", "env")
    act = lambda o: ac.pi(wm.on(o)).clamp(-1, 1).numpy()
    env = wm.env
    cum = np.zeros((N_RESET, max(KS))); alive = np.zeros((N_RESET, max(KS)), bool)
    for i in range(N_RESET):
        o, _ = env.reset(seed=10_000 + i); R = 0.0
        for t in range(max(KS)):
            o, rw, term, trunc, _ = env.step(act(o)); R += wm.real_reward(rk, o, rw)
            cum[i, t] = R; alive[i, t] = not term
            if term or trunc:
                cum[i, t + 1:] = R; break
    out = dict(run=run.name, env=wm.kind, penalty=pa["penalty"], lam=pa["lam"], reward=rk, seed=pa["seed"])
    for k in KS:
        out[f"ret_reset@{k}"] = float(cum[:, k - 1].mean())
        out[f"score_reset@{k}"] = 100 * out[f"ret_reset@{k}"] / ref.reset[k]
        out[f"standing_reset@{k}"] = float(alive[:, k - 1].mean())
    dc = {k: [] for k in KD}; ds = {k: [] for k in KD}
    for j, s0 in enumerate(ref.starts):
        env.reset(seed=j); o = wm.set_state(s0); R, up = 0.0, True
        for t in range(max(KD)):
            o, rw, term, _, _ = env.step(act(o))
            if up:
                R += wm.real_reward(rk, o, rw)
            up = up and not term
            if t + 1 in KD:
                dc[t + 1].append(R); ds[t + 1].append(up)
            if term:
                for k in KD:
                    if k > t + 1:
                        dc[k].append(R); ds[k].append(False)
                break
    for k in KD:
        out[f"ret_data@{k}"] = float(np.mean(dc[k]))
        out[f"score_data@{k}"] = 100 * out[f"ret_data@{k}"] / ref.data[k]
        out[f"standing_data@{k}"] = float(np.mean(ds[k]))
    return out


def summarize(d: Path, csv="horizon.csv"):
    import pandas as pd
    from .final_report import NAME, iqm
    rows = [json.loads(l) for f in sorted(d.glob("*.jsonl")) for l in f.read_text().splitlines() if l]
    df = pd.DataFrame([r for r in rows if "error" not in r]).drop_duplicates("run", keep="last")
    df["method"] = [NAME.match(n)[2] if NAME.match(n) else "" for n in df.run]
    df["lam_s"] = [NAME.match(n)[3] or "" if NAME.match(n) else "" for n in df.run]
    df.to_csv(csv, index=False)
    cols = [c for c in df.columns if c.startswith(("score_", "standing_"))]
    pd.set_option("display.width", 250)
    print(df.groupby(["env", "method", "lam_s"])[cols].agg(iqm).round(1).to_string())
    print(f"-> {csv}")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--runs"); p.add_argument("--wm-root"); p.add_argument("--out")
    p.add_argument("--list", default=""); p.add_argument("--filter", default=""); p.add_argument("--tag", default="")
    p.add_argument("--chunk", type=int, default=0); p.add_argument("--nchunks", type=int, default=1)
    p.add_argument("--summarize"); p.add_argument("--csv", default="horizon.csv")
    a = p.parse_args(argv)
    if a.summarize:
        return summarize(Path(a.summarize), a.csv)
    runs = sorted((d for d in Path(a.runs).iterdir() if (d / "policy.pt").exists() and re.search(a.filter, d.name)),
                  key=lambda d: (json.loads((d / "result.json").read_text())["args"]["wm"], d.name))
    if a.list:
        keep = set(Path(a.list).read_text().split()); runs = [d for d in runs if d.name in keep]
    per = -(-len(runs) // a.nchunks); mine = runs[a.chunk * per:(a.chunk + 1) * per]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); fout = out / f"{a.tag}chunk{a.chunk:03d}.jsonl"
    done = {json.loads(l)["run"] for g in out.glob("*.jsonl") for l in g.read_text().splitlines() if l}
    cache = {}
    with open(fout, "a") as f:
        for run in mine:
            if run.name in done:
                continue
            pa = json.loads((run / "result.json").read_text())["args"]
            wmname = Path(pa["wm"]).name; rk = pa.get("reward", "env")
            if wmname not in cache:
                cache.clear(); cache[wmname] = (WM(Path(a.wm_root) / wmname), {})
            w, refs = cache[wmname]
            if rk not in refs:
                refs[rk] = Ref(w, rk)
            try:
                row = evaluate(run, w, refs[rk])
            except Exception as ex:
                import traceback; traceback.print_exc(); row = dict(run=run.name, error=repr(ex))
            f.write(json.dumps(row) + "\n"); f.flush()
            print({k: (round(v, 1) if isinstance(v, float) else v) for k, v in row.items() if "score" in k or k == "run"}, flush=True)


if __name__ == "__main__":
    main()
