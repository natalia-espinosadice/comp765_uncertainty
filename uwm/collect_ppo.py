"""Replay-buffer dataset, like the paper's 'Mixed' data: every transition seen while training PPO from scratch
in the real MuJoCo env (random -> medium-ish behaviour, falls included).

python -m uwm.collect_ppo --env hopper --steps 1000000 --out $SCRATCH/replay/hopper_replay.npz
Load with spec  npz:$SCRATCH/replay/hopper_replay.npz
"""
from __future__ import annotations

import argparse
from pathlib import Path

import gymnasium as gym
import numpy as np

ENV_IDS = {"halfcheetah": "HalfCheetah-v5", "hopper": "Hopper-v5", "walker2d": "Walker2d-v5"}
EPISODES: list[dict] = []


class Record(gym.Wrapper):
    """Stores every finished episode (obs incl. the last one, executed actions, rewards)."""

    def reset(self, **kw):
        o, info = self.env.reset(**kw)
        self.obs, self.act, self.rew = [o], [], []
        return o, info

    def step(self, a):
        a = np.clip(a, -1, 1).astype(np.float32)
        o, r, term, trunc, info = self.env.step(a)
        self.obs.append(o); self.act.append(a); self.rew.append(r)
        if term or trunc:
            EPISODES.append(dict(obs=np.asarray(self.obs, np.float32), act=np.asarray(self.act, np.float32),
                                 rew=np.asarray(self.rew, np.float32)))
        return o, r, term, trunc, info


def main(argv=None):
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import DummyVecEnv
    p = argparse.ArgumentParser()
    p.add_argument("--env", required=True, choices=list(ENV_IDS)); p.add_argument("--steps", type=int, default=1_000_000)
    p.add_argument("--seed", type=int, default=0); p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    venv = make_vec_env(ENV_IDS[a.env], n_envs=8, seed=a.seed, wrapper_class=Record, vec_env_cls=DummyVecEnv)
    PPO("MlpPolicy", venv, seed=a.seed, verbose=0).learn(total_timesteps=a.steps)
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, episodes=np.array(EPISODES, dtype=object))
    rets = [e["rew"].sum() for e in EPISODES]
    print(f"[collect] {a.env}: {len(EPISODES)} episodes, {sum(len(e['act']) for e in EPISODES)} steps; "
          f"return first 10% {np.mean(rets[:len(rets)//10]):.0f}, last 10% {np.mean(rets[-len(rets)//10:]):.0f} -> {out}")


if __name__ == "__main__":
    main()
