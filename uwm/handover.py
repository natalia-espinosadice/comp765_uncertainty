"""Hand-over test (CPU, no training): in the real simulator, the behaviour-cloned policy drives the first K steps
of each episode, then the policy trained in the world model takes over. Compares with the trained policy alone.

python -m uwm.handover --runs $SCRATCH/uwm_policy,$SCRATCH/uwm_policy_knn --bc $SCRATCH/uwm_policy_bconly \
    --wm-root $SCRATCH/uwm_runs --out $SCRATCH/uwm_handover --chunk 0 --nchunks 8
python -m uwm.handover --summarize $SCRATCH/uwm_handover
"""
from __future__ import annotations

import argparse
import json
import pickle
import re
from pathlib import Path

import numpy as np
import torch

from .data import Normalizer
from .policy import OBS_CLIP, ActorCritic, make_real_env

KEEP = r"_(none|epi_norm(_lam\d+)?|epi_raw|knn_norm_lam\d+)_s\d$"


def load_pol(run: Path):
    ck = torch.load(run / "policy.pt", map_location="cpu", weights_only=False)
    ac = ActorCritic(ck["D"], ck["A"]); ac.load_state_dict(ck["state"]); ac.eval()
    return ac


@torch.no_grad()
def episodes(pol, bc, env, norm, K, n, seed=777):
    rets, lens = [], []
    for i in range(n):
        o, _ = env.reset(seed=seed * 1000 + i); R, T, done = 0.0, 0, False
        while not done:
            x = torch.as_tensor(np.clip(norm.obs(o), -OBS_CLIP, OBS_CLIP), dtype=torch.float32)
            a = (bc if T < K else pol).pi(x).clamp(-1, 1).numpy()
            o, r, term, trunc, _ = env.step(a); R += float(r); T += 1; done = term or trunc
        rets.append(R); lens.append(T)
    return float(np.mean(rets)), float(np.mean(lens))


def summarize(d: Path):
    import pandas as pd
    rows = [json.loads(l) for f in sorted(d.glob("*.jsonl")) for l in f.read_text().splitlines() if l]
    df = pd.DataFrame([r for r in rows if "error" not in r]).drop_duplicates("run")
    df["setting"] = df.run.str.replace(r"^(halfcheetah|hopper|walker2d)_(shared|independent)_none_", "", regex=True).str.replace(r"_s\d$", "", regex=True)
    for c in ("alone", "bc_then_policy", "bc_alone"):
        df[c + "_pct"] = 100 * df[c] / df.dataset_return
    g = df.groupby(["env", "setting"])[["alone_pct", "bc_then_policy_pct", "bc_alone_pct", "alone_len", "bc_then_policy_len"]].mean().round(1)
    print(f"{len(df)} policies;  % of dataset return, real simulator, {df.n_eps.iloc[0]} episodes each")
    print("alone = trained policy from reset;  bc_then_policy = BC drives first K steps, then trained policy\n")
    print(g.to_string())
    df.to_csv("handover.csv", index=False); print("\n-> handover.csv")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--runs"); p.add_argument("--bc"); p.add_argument("--wm-root"); p.add_argument("--out")
    p.add_argument("--k", type=int, default=32); p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--chunk", type=int, default=0); p.add_argument("--nchunks", type=int, default=1)
    p.add_argument("--summarize")
    a = p.parse_args(argv)
    if a.summarize:
        return summarize(Path(a.summarize))
    runs = sorted(d for root in a.runs.split(",") for d in Path(root).iterdir()
                  if (d / "policy.pt").exists() and re.search(KEEP, d.name))
    per = -(-len(runs) // a.nchunks); mine = runs[a.chunk * per:(a.chunk + 1) * per]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); fout = out / f"chunk{a.chunk:03d}.jsonl"
    done = {json.loads(l)["run"] for l in fout.read_text().splitlines() if l} if fout.exists() else set()
    with open(fout, "a") as f:
        for run in mine:
            if run.name in done:
                continue
            try:
                r = json.loads((run / "result.json").read_text()); pa = r["args"]
                wm = Path(pa["wm"]).name                                     # e.g. hopper_shared_none_s1
                env_, wmt, s = re.match(r"(\w+?)_(shared_none|independent_none)_s(\d)$", wm).groups()
                bcdir = Path(a.bc) / f"{env_}_{wmt}_fix_bc_only_s{s}"
                norm = Normalizer.from_state(pickle.load(open(Path(a.wm_root) / wm / "norm.pkl", "rb")))
                spec = json.load(open(Path(a.wm_root) / wm / "args.json"))["train"] if (Path(a.wm_root) / wm / "args.json").exists() \
                    else torch.load(Path(a.wm_root) / wm / "model.pt", map_location="cpu", weights_only=False)["args"]["train"]
                env = make_real_env(spec)
                pol, bc = load_pol(run), load_pol(bcdir)
                al, al_len = episodes(pol, pol, env, norm, 0, a.episodes)
                hb, hb_len = episodes(pol, bc, env, norm, a.k, a.episodes)
                bo, _ = episodes(bc, bc, env, norm, 0, a.episodes)
                row = dict(run=run.name, env=env_, dataset_return=r["dataset_return"], n_eps=a.episodes, k=a.k,
                           alone=al, alone_len=al_len, bc_then_policy=hb, bc_then_policy_len=hb_len, bc_alone=bo)
            except Exception as ex:
                row = dict(run=run.name, error=repr(ex))
            f.write(json.dumps(row) + "\n"); f.flush(); print(row, flush=True)


if __name__ == "__main__":
    main()
