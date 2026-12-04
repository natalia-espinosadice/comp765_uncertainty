"""Build the final dataset of one robot (medium + PPO replay buffer + noisy-medium) and report its falls.

Every episode is tagged with its source ('medium' | 'replay' | 'noisy') and whether it ended in a fall.
Load it with the spec  final:$SCRATCH/final_data/<env>.npz  (or ...npz@medium,replay for a subset); the
train / held-out split is made per source (10% of each source's episodes), see data.split_episodes.

Data report, per source:
  episodes, steps, mean return (and % of the medium data's), % of episodes that end in a fall, mean fall step,
  number of transitions in the 50 steps before a fall ("about to fall" states the model must learn), how many
  of those the world model can train on (step >= 32: it needs a 32-step history), and
  how close those pre-fall states are to medium states: median distance to the nearest medium state divided
  by the same for held-out medium states (1 = as close as medium data itself; >> 1 = falls from states the
  medium data never visits).

python -m uwm.build_final --env hopper --replay $SCRATCH/replay/hopper_replay.npz \
    --noisy $SCRATCH/final_data/hopper_noisy.npz --out $SCRATCH/final_data/hopper.npz
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .data import load_source
from .envs import healthy_np

PRE = 50
HIST = 32


def fell(kind, e):
    if "term" in e:
        return bool(e["term"])
    return bool(not healthy_np(kind, e["obs"][-1])[0])


def report(kind, eps, seed=0):
    rng = np.random.default_rng(seed)
    med = [e for e in eps if e["src"] == "medium"]
    allo = np.concatenate([e["obs"] for e in med])
    mean, std = allo.mean(0), np.maximum(allo.std(0), 1e-3)
    nz = lambda x: torch.as_tensor((x - mean) / std, dtype=torch.float32)
    perm = rng.permutation(len(allo))
    nr = min(20000, len(allo) // 2)
    ref, held = nz(allo[perm[:nr]]), nz(allo[perm[nr:nr + 2000]])
    nn_ = lambda x: torch.cat([torch.cdist(x[i:i + 1024], ref).min(-1).values for i in range(0, len(x), 1024)])
    base = float(nn_(held).median()) if len(held) else float("nan")
    med_ret = float(np.mean([e["rew"].sum() for e in med]))
    rows = []
    for src in ("medium", "replay", "noisy", "all"):
        sub = eps if src == "all" else [e for e in eps if e["src"] == src]
        if not sub:
            continue
        f = np.array([fell(kind, e) for e in sub]); L = np.array([len(e["act"]) for e in sub])
        pre = [e["obs"][max(0, len(e["obs"]) - 1 - PRE):len(e["obs"]) - 1] for e, ff in zip(sub, f) if ff]
        pre_n = int(sum(len(x) for x in pre))
        pre_train = int(sum(len(e["act"]) - max(len(e["act"]) - PRE, HIST) for e, ff in zip(sub, f)
                            if ff and len(e["act"]) > HIST))
        br = np.array([int(e.get("branch", 0)) for e in sub]); L_ = L - br
        if pre:
            x = np.concatenate(pre); x = x[rng.permutation(len(x))[:4000]]
            ratio = float(nn_(nz(x)).median()) / base
        else:
            ratio = float("nan")
        rets = np.array([e["rew"][int(e.get("branch", 0)):].sum() for e in sub])
        rows.append(dict(env=kind, source=src, episodes=len(sub), steps=int(L.sum()),
                         mean_return=float(rets.mean()), pct_of_medium=100 * float(rets.mean()) / med_ret,
                         fall_pct=100 * float(f.mean()), mean_fall_step=float(L_[f].mean()) if f.any() else float("nan"),
                         prefall_transitions=pre_n, prefall_trainable=pre_train, prefall_dist_vs_medium=ratio))
    return rows


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--env", required=True)
    p.add_argument("--medium", default=None)
    p.add_argument("--replay", required=True); p.add_argument("--noisy", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    med = load_source(a.medium or f"minari:mujoco/{a.env}/medium-v0")
    rep = list(np.load(a.replay, allow_pickle=True)["episodes"])
    noi = list(np.load(a.noisy, allow_pickle=True)["episodes"])
    eps = []
    for src, part in (("medium", med), ("replay", rep), ("noisy", noi)):
        for e in part:
            d = dict(obs=np.asarray(e["obs"], np.float32), act=np.clip(np.asarray(e["act"], np.float32), -1, 1),
                     rew=np.asarray(e["rew"], np.float32), src=src, branch=int(e.get("branch", 0)))
            d["term"] = fell(a.env, e)
            eps.append(d)
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, episodes=np.array(eps, dtype=object))
    rows = report(a.env, eps)
    out.with_name(f"{a.env}_report.json").write_text(json.dumps(rows, indent=1))
    import pandas as pd
    pd.set_option("display.width", 200)
    print(pd.DataFrame(rows).round(2).to_string(index=False))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
