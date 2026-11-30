"""Does the world model's predicted reward actually depend on the actions?

From mid-episode dataset states, roll the model out for 50 steps under different action sequences
and compare its predicted reward per step with the REAL reward from the same start state (the MuJoCo
state is set from the observation, x position = 0):
  dataset  the recorded actions
  zero     all actions 0 (do nothing)
  random   uniform random actions
  max      random +-1 (motors at their limits)
If the model predicts roughly the same reward for 'zero' as for 'dataset' while the real reward
collapses, the model ignores the actions over this horizon, and a policy trained in it gets no
signal to learn the task, whatever the penalty.

python -m uwm.action_sensitivity --wm $SCRATCH/uwm_runs/halfcheetah_shared_none_s0
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from .data import Normalizer, WindowSet, load_source, split_episodes
from .model import EnsembleWorldModel
from .policy import OBS_CLIP, env_kind

ENV_IDS = {"halfcheetah": "HalfCheetah-v5", "hopper": "Hopper-v5", "walker2d": "Walker2d-v5"}
NQ_SKIP = {"halfcheetah": 8, "hopper": 5, "walker2d": 8}


@torch.no_grad()
def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--wm", required=True)
    p.add_argument("--n", type=int, default=64)
    p.add_argument("--horizon", type=int, default=50)
    a = p.parse_args(argv)
    ck = torch.load(Path(a.wm) / "model.pt", map_location="cpu", weights_only=False)
    wa = ck["args"]; M, H = wa["hist"], a.horizon
    model = EnsembleWorldModel(ck["D"], ck["A"], wa["members"], wa["trunk"], wa["feedback"])
    model.load_state_dict(ck["state"]); model.eval()
    norm = Normalizer.from_state(pickle.load(open(Path(a.wm) / "norm.pkl", "rb")))
    kind = env_kind(wa["train"]); env = gym.make(ENV_IDS[kind]); u = env.unwrapped; n = NQ_SKIP[kind]
    eps = load_source(wa["train"], None, seed=wa["seed"])
    tr, _ = split_episodes(eps, wa["test_frac"], seed=12345)
    W = WindowSet(tr, norm, M, H, stride=97)
    ids = np.random.default_rng(0).choice(len(W), min(a.n, len(W)), replace=False)
    o_n, act_data, _ = W.get(ids)
    raw_start = o_n[:, M - 1] * norm.std + norm.mean            # real-unit observation at the branch point
    rng = np.random.default_rng(1)
    A = act_data.shape[-1]
    seqs = {
        "dataset": act_data,
        "zero": np.concatenate([act_data[:, :M - 1], np.zeros((len(ids), H + 1, A), np.float32)], 1),
        "random": np.concatenate([act_data[:, :M - 1], rng.uniform(-1, 1, (len(ids), H + 1, A)).astype(np.float32)], 1),
        "max": np.concatenate([act_data[:, :M - 1], rng.choice([-1.0, 1.0], (len(ids), H + 1, A)).astype(np.float32)], 1),
    }
    print(f"{kind}: {len(ids)} start states, {H} steps. Reward per step.")
    print(f"{'actions':10s} {'model':>8s} {'real':>8s}")
    for name, acts in seqs.items():
        _, _, rr = model.rollout(torch.from_numpy(o_n[:, :M]), torch.from_numpy(acts), H)
        pred = float((rr.mean(0) * norm.r_std + norm.r_mean).mean())
        real = []
        for i in range(len(ids)):
            env.reset(seed=i)
            u.set_state(np.concatenate([[0.0], raw_start[i][:n]]), raw_start[i][n:n + u.model.nv])
            R, T = 0.0, 0
            for k in range(H):
                _, r, term, _, _ = env.step(acts[i, M - 1 + k]); R += r; T += 1
                if term:
                    break
            real.append(R / H)
        print(f"{name:10s} {pred:8.2f} {np.mean(real):8.2f}")


if __name__ == "__main__":
    main()
