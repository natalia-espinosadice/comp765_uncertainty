"""Is the world model accurate at the start of an episode? (CPU, no policy involved)

For held-out dataset episodes it replays the recorded actions through the model for H steps and compares
predicted with recorded reward per step, and reports the ensemble disagreement, for two kinds of start:
  mid    : a mid-episode window (full 32-step recorded history), as used to start imagined rollouts
  reset  : the episode's first state, history padded with that state and zero actions (--reset-frac)

python -m uwm.start_check --wm-root $SCRATCH/uwm_runs --out start_check.csv
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .data import Normalizer, load_source, split_episodes
from .model import EnsembleWorldModel
from .envs import env_kind

H = 50


@torch.no_grad()
def check(path: Path, n=64):
    ck = torch.load(path / "model.pt", map_location="cpu", weights_only=False); wa = ck["args"]
    m = EnsembleWorldModel(ck["D"], ck["A"], wa["members"], wa["trunk"], wa["feedback"]); m.load_state_dict(ck["state"]); m.eval()
    norm = Normalizer.from_state(pickle.load(open(path / "norm.pkl", "rb")))
    M = wa["hist"]
    eps = load_source(wa["train"], None, seed=wa["seed"])
    _, te = split_episodes(eps, wa["test_frac"], seed=12345)
    te = [e for e in te if len(e["act"]) >= 2 * M + H + 1][:n]
    rows = []
    for kind in ("reset", "mid"):
        oh, ah, af, rr = [], [], [], []
        for e in te:
            o = norm.obs(e["obs"]).astype(np.float32)
            if kind == "reset":
                oh.append(np.repeat(o[:1], M, 0)); ah.append(np.zeros((M - 1, e["act"].shape[1]), np.float32))
                af.append(e["act"][:H].astype(np.float32)); rr.append(e["rew"][:H])
            else:
                s = M                                         # current state at t = 2M-1
                oh.append(o[s:s + M]); ah.append(e["act"][s:s + M - 1].astype(np.float32))
                af.append(e["act"][s + M - 1:s + M - 1 + H].astype(np.float32)); rr.append(e["rew"][s + M - 1:s + M - 1 + H])
        oh, ah, af = map(lambda x: torch.from_numpy(np.stack(x)), (oh, ah, af))
        acts = torch.cat([ah, af], 1)
        mu, _, r = m.rollout(oh, acts, H)
        pred = (r.mean(0) * norm.r_std + norm.r_mean).numpy()
        real = np.stack(rr)
        rows.append(dict(wm=path.name, env=env_kind(wa["train"]), start=kind, n=len(te),
                         pred_per_step=float(pred.mean()), real_per_step=float(real.mean()),
                         abs_err_per_step=float(np.abs(pred - real).mean()),
                         first10_abs_err=float(np.abs(pred[:, :10] - real[:, :10]).mean()),
                         u_epi=float(mu.var(0, unbiased=False).sum(-1).mean())))
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(); p.add_argument("--wm-root", required=True); p.add_argument("--out", default="start_check.csv")
    p.add_argument("--filter", default="_none_s")  # substring of the world-model directory name
    a = p.parse_args(argv)
    rows = []
    for d in sorted(Path(a.wm_root).iterdir()):
        if (d / "model.pt").exists() and a.filter in d.name and any(k in d.name.lower() for k in ("halfcheetah", "hopper", "walker2d", "ant")):
            rows += check(d); print(rows[-2]); print(rows[-1], flush=True)
    df = pd.DataFrame(rows); df.to_csv(a.out, index=False)
    print(df.groupby(["env", "start"])[["pred_per_step", "real_per_step", "abs_err_per_step", "first10_abs_err", "u_epi"]].mean().round(3))


if __name__ == "__main__":
    main()
