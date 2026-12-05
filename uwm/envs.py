"""Everything robot-specific in one place: Gymnasium ids, observation layout, health check (termination),
the benchmark reward computed from states, velocity tracking, and resetting the simulator to a recorded state.

Observation layouts (Gymnasium v5, default kwargs):
  hopper      11 = qpos[1:6]  (z, torso angle, 3 joints)          + qvel[0:6]
  walker2d    17 = qpos[1:9]  (z, torso angle, 6 joints)          + qvel[0:9]
  halfcheetah 17 = qpos[1:9]  (z, torso angle, 6 joints)          + qvel[0:9]
  ant        105 = qpos[2:15] (z, quaternion, 8 joints)           + qvel[0:14] + 78 clipped contact forces
  antnc       27 = ant without the contact forces (as the paper's ANYmal observation, which has none)
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import torch

KINDS = ("halfcheetah", "hopper", "walker2d", "antnc", "ant")       # antnc before ant (name matching)
ENV_IDS = {"halfcheetah": "HalfCheetah-v5", "hopper": "Hopper-v5", "walker2d": "Walker2d-v5", "ant": "Ant-v5",
           "antnc": "AntNoContact-v5"}
NPOS = {"halfcheetah": 8, "hopper": 5, "walker2d": 8, "ant": 13, "antnc": 13}   # qpos entries in the observation
VX = dict(NPOS)                                                      # forward velocity = first qvel entry
VY = {"ant": 14, "antnc": 14}                                        # lateral velocity (ant only)
HEALTHY = {"halfcheetah": 0.0, "hopper": 1.0, "walker2d": 1.0, "ant": 1.0, "antnc": 1.0}
CTRL_W = {"halfcheetah": 0.1, "hopper": 1e-3, "walker2d": 1e-3, "ant": 0.5, "antnc": 0.5}
OBS_DIM = {"antnc": 27}                                              # datasets are sliced to this many dims


def _register():
    import gymnasium as gym
    if "AntNoContact-v5" not in gym.registry:
        gym.register(id="AntNoContact-v5", entry_point="gymnasium.envs.mujoco.ant_v5:AntEnv", max_episode_steps=1000,
                     kwargs=dict(include_cfrc_ext_in_observation=False))


try:
    _register()
except Exception:   # gymnasium missing (e.g. plotting machine)
    pass
CONTACT_W = {"ant": 5e-4}


def names(kind: str, D: int) -> list[str]:
    n = {
        "hopper": ["z", "torso angle", "thigh", "leg", "foot", "vx", "vz", "torso ang vel", "thigh vel", "leg vel",
                   "foot vel"],
        "walker2d": ["z", "torso angle", "thigh R", "leg R", "foot R", "thigh L", "leg L", "foot L", "vx", "vz",
                     "torso ang vel", "thigh R vel", "leg R vel", "foot R vel", "thigh L vel", "leg L vel", "foot L vel"],
        "halfcheetah": ["z", "torso angle", "back thigh", "back shin", "back foot", "front thigh", "front shin",
                        "front foot", "vx", "vz", "torso ang vel", "back thigh vel", "back shin vel", "back foot vel",
                        "front thigh vel", "front shin vel", "front foot vel"],
        "antnc": ["z", "quat w", "quat x", "quat y", "quat z"] + [f"joint {i}" for i in range(8)]
               + ["vx", "vy", "vz", "roll rate", "pitch rate", "yaw rate"] + [f"joint {i} vel" for i in range(8)],
        "ant": ["z", "quat w", "quat x", "quat y", "quat z"] + [f"joint {i}" for i in range(8)]
               + ["vx", "vy", "vz", "roll rate", "pitch rate", "yaw rate"] + [f"joint {i} vel" for i in range(8)],
    }[kind]
    return n + [f"contact {i}" for i in range(D - len(n))]


def env_kind(spec: str) -> str:
    """Robot name from a dataset spec. Looks only at dataset / file names, never at directories."""
    kind, rest = spec.split("#")[0].split(":", 1)
    if kind == "minari":
        parts = [p.split("/")[1] for p in rest.split("+")]
    elif kind in ("npz", "final"):
        parts = [Path(rest.split("@")[0]).stem]
    else:                                   # gym:Hopper-v5:random:20
        parts = [rest.split(":")[0]]
    s = parts[0].lower()
    for k in KINDS:
        if re.match(k, s) or re.search(r"(^|[_\-/])" + k, s):
            return k
    raise ValueError(f"cannot tell the robot from {spec!r}")


def make_env(kind: str, **kw):
    import gymnasium as gym
    return gym.make(ENV_IDS[kind], **kw)


def healthy_np(kind: str, obs: np.ndarray) -> np.ndarray:
    return ~terminated(kind, torch.as_tensor(np.atleast_2d(obs), dtype=torch.float32)).numpy()


def terminated(kind: str, obs: torch.Tensor) -> torch.Tensor:
    """Gymnasium v5 health checks on REAL-unit observations [B, D] -> bool [B] (True = fell)."""
    if kind == "halfcheetah":
        return ~torch.isfinite(obs).all(-1)
    z, ang = obs[:, 0], obs[:, 1]
    finite = torch.isfinite(obs).all(-1)
    if kind == "hopper":
        healthy = finite & (obs[:, 1:].abs() < 100).all(-1) & (z > 0.7) & (ang.abs() < 0.2)
    elif kind == "walker2d":
        healthy = finite & (z > 0.8) & (z < 2.0) & (ang > -1.0) & (ang < 1.0)
    else:  # ant / antnc: torso height in [0.2, 1.0] (it flipped or jumped otherwise)
        healthy = finite & (z >= 0.2) & (z <= 1.0)
    return ~healthy


def state_reward(kind: str, obs: torch.Tensor, nxt: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
    """The benchmark reward computed from states (real units), as RWM-U does: forward velocity (average of the
    two states' velocity, since Gymnasium uses the displacement over the step) + healthy bonus - control cost
    (- contact cost for ant). obs, nxt [B, D]; act [B, A] -> [B]."""
    i = VX[kind]
    r = 0.5 * (obs[:, i] + nxt[:, i]) + HEALTHY[kind] - CTRL_W[kind] * (act ** 2).sum(-1)
    if kind == "ant":
        r = r - CONTACT_W["ant"] * (nxt[:, 27:].clamp(-1, 1) ** 2).sum(-1)
    return r


class Track:
    """ANYmal-style velocity tracking: exp(-((vx - v_cmd)^2 + vy^2) / sigma^2) (vy only for ant).
    v_cmd = mean forward velocity of the MEDIUM data (the 'command'); sigma = 25% of v_cmd. Over-predicting
    speed does not pay, unlike the 'run as fast as possible' benchmark reward."""

    def __init__(self, ref_eps, kind):
        self.i, self.j = VX[kind], VY.get(kind)
        v = np.concatenate([e["obs"][1:, self.i] for e in ref_eps])
        self.v_cmd = float(v.mean()); self.sigma = max(0.25 * abs(self.v_cmd), 0.1)
        r = self.np(np.concatenate([e["obs"][1:] for e in ref_eps]))
        self.r_mean, self.r_std = float(r.mean()), float(r.std() + 1e-6)
        self.data_ret = float(np.mean([self.np(e["obs"][1:]).sum() for e in ref_eps]))

    def _e(self, o, lib):
        e = (o[..., self.i] - self.v_cmd) ** 2
        if self.j is not None:
            e = e + o[..., self.j] ** 2
        return lib.exp(-e / self.sigma ** 2)

    def np(self, obs):
        return self._e(np.asarray(obs), np)

    def torch(self, obs):
        return self._e(obs, torch)


def set_state(env, kind: str, raw_obs: np.ndarray):
    """Put the simulator in the state of a recorded observation (x, y set to 0). Returns the new observation."""
    u = env.unwrapped; n = NPOS[kind]; nq, nv = u.model.nq, u.model.nv
    raw_obs = np.asarray(raw_obs, np.float64)
    u.set_state(np.concatenate([np.zeros(nq - n), raw_obs[:n]]), raw_obs[n:n + nv])
    return u._get_obs()


def medium_eps(eps: list[dict]) -> list[dict]:
    """The medium-quality episodes of a dataset (all of it if episodes carry no source tag)."""
    m = [e for e in eps if str(e.get("src", "medium")) == "medium"]
    return m or eps
