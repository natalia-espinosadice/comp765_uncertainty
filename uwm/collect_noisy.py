"""Noisy-medium data: a behaviour-cloned copy of the medium policy, run in the real simulator with action noise
and occasional bursts of random actions, so the data contains falls that start from good, medium-like states.

  0. Every episode starts from a recorded medium state (random episode, random step >= 31; the simulator is set
     to it), so the falls start from medium-like states even if the BC copy is imperfect. The 31 recorded
     steps before it are kept as the episode's first steps ('branch' = 31), so the world model (32-step history)
     can train on every step after the branch, including falls that come quickly.
  1. Fit a deterministic BC policy to the medium dataset (3x256 MLP, MSE).
  2. Three noise levels per episode (x0.5, x1, x2 of a global scale s): Gaussian action noise with std 0.1*s*m,
     and at every step a chance 0.005*s*m of starting a burst of 5-20 uniformly random actions.
  3. s is tuned on short pilots until 30-60% of episodes end in a fall (target 45%).
  4. Episodes are collected until --steps transitions; each is tagged src='noisy', with its noise level and
     whether it ended in a fall.

python -m uwm.collect_noisy --env hopper --steps 500000 --out $SCRATCH/final_data/hopper_noisy.npz
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .data import load_source
from .envs import make_env, set_state

LEVELS = (0.5, 1.0, 2.0)
S_GRID = (0.25, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0)
LO, HI, TARGET = 0.30, 0.60, 0.45


def fit_bc(eps, iters, seed):
    o = np.concatenate([e["obs"][:-1] for e in eps]).astype(np.float32)
    a = np.clip(np.concatenate([e["act"] for e in eps]), -1, 1).astype(np.float32)
    mean, std = o.mean(0), np.maximum(o.std(0), 1e-3)
    O, A = torch.from_numpy((o - mean) / std), torch.from_numpy(a)
    torch.manual_seed(seed)
    D, Ad = O.shape[1], A.shape[1]
    net = nn.Sequential(nn.Linear(D, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(),
                        nn.Linear(256, Ad), nn.Tanh())
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
    g = torch.Generator().manual_seed(seed)
    for it in range(iters):
        i = torch.randint(0, len(O), (1024,), generator=g)
        loss = ((net(O[i]) - A[i]) ** 2).mean()
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
    net.eval()
    W = [(l.weight.detach().numpy().T.copy(), l.bias.detach().numpy().copy()) for l in net if isinstance(l, nn.Linear)]

    def pi(x):                      # numpy forward pass: fast for one observation at a time
        h = (x - mean) / std
        for k, (w, b) in enumerate(W):
            h = h @ w + b
            h = np.maximum(h, 0) if k < len(W) - 1 else np.tanh(h)
        return h
    return pi, float(loss.item())


STARTS: list = []          # (episode, step) of recorded medium states episodes start from (filled in main)
MED: list = []
KIND = ""
PRE = 31


def episode(env, pi, s, m, rng, seed, max_steps=1000):
    o, _ = env.reset(seed=seed)
    A = env.action_space.shape[0]
    obs, act, rew, burst, term, branch = [o], [], [], 0, False, 0
    if STARTS:
        i, t0 = STARTS[rng.integers(len(STARTS))]; e = MED[i]
        o = set_state(env, KIND, e["obs"][t0])
        obs = list(e["obs"][t0 - PRE:t0]) + [o]; act = list(np.clip(e["act"][t0 - PRE:t0], -1, 1)); rew = list(e["rew"][t0 - PRE:t0])
        branch = PRE
    for t in range(max_steps):
        if burst == 0 and s > 0 and rng.random() < 0.005 * s * m:
            burst = int(rng.integers(5, 21))
        if burst > 0:
            a = rng.uniform(-1, 1, A); burst -= 1
        else:
            a = pi(o) + 0.1 * s * m * rng.standard_normal(A)
        a = np.clip(a, -1, 1).astype(np.float32)
        o, r, term, trunc, _ = env.step(a)
        obs.append(o); act.append(a); rew.append(r)
        if term or trunc:
            break
    return dict(obs=np.asarray(obs, np.float32), act=np.asarray(act, np.float32), rew=np.asarray(rew, np.float32),
                term=bool(term), src="noisy", level=float(m), scale=float(s), branch=branch)


def fall_rate(env, pi, s, rng, n_per_level, seed0, max_steps):
    eps = [episode(env, pi, s, m, rng, seed0 + 31 * i + j, max_steps) for j, m in enumerate(LEVELS) for i in range(n_per_level)]
    return float(np.mean([e["term"] for e in eps])), float(np.mean([e["rew"][e["branch"]:].sum() for e in eps]))


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--env", required=True)
    p.add_argument("--medium", default=None, help="dataset spec of the medium data (default: Minari medium-v0)")
    p.add_argument("--steps", type=int, default=500_000)
    p.add_argument("--bc-iters", type=int, default=30_000)
    p.add_argument("--pilot", type=int, default=8, help="pilot episodes per noise level when tuning")
    p.add_argument("--max-steps", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--scale", type=float, default=None,
                   help="fixed noise scale, no tuning (halfcheetah: it never falls, so there is nothing to tune on)")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    torch.set_num_threads(4)
    rng = np.random.default_rng(a.seed)
    med = load_source(a.medium or f"minari:mujoco/{a.env}/medium-v0")
    pi, bc_loss = fit_bc(med, a.bc_iters, a.seed)
    env = make_env(a.env)
    global KIND
    KIND = a.env
    reset_fall, reset_ret = fall_rate(env, pi, 0.0, rng, 4, 800_000, a.max_steps)     # BC from the env's reset
    MED.extend(med)
    STARTS.extend((i, t) for i, e in enumerate(med) for t in range(PRE, len(e["act"]), 10))
    clean_fall, clean_ret = fall_rate(env, pi, 0.0, rng, 4, 900_000, a.max_steps)
    med_ret = float(np.mean([e["rew"].sum() for e in med]))
    print(f"[noisy] {a.env}: BC loss {bc_loss:.4f}; clean BC from reset: return {reset_ret:.0f} (medium data "
          f"{med_ret:.0f}), falls {reset_fall:.0%}; clean BC from recorded medium states: falls {clean_fall:.0%}", flush=True)

    # tune the noise scale: smallest s on the grid with >= 30% falls, then one bisection step if it overshoots 60%
    pilots, s_pick, prev = [], a.scale, None
    for s in (S_GRID if a.scale is None else ()):
        fr, rt = fall_rate(env, pi, s, rng, a.pilot, 100_000 + len(pilots) * 1000, a.max_steps)
        pilots.append(dict(scale=s, fall_rate=fr, ret=rt)); print(f"[noisy] pilot s={s}: falls {fr:.0%}, return {rt:.0f}", flush=True)
        if fr >= LO:
            s_pick = s
            if fr > HI and prev is not None:
                lo, hi = prev, s
                for _ in range(3):
                    mid = 0.5 * (lo + hi)
                    fm, rm = fall_rate(env, pi, mid, rng, a.pilot, 200_000 + len(pilots) * 1000, a.max_steps)
                    pilots.append(dict(scale=mid, fall_rate=fm, ret=rm)); print(f"[noisy] pilot s={mid:.2f}: falls {fm:.0%}", flush=True)
                    if LO <= fm <= HI:
                        s_pick = mid; break
                    lo, hi = (mid, hi) if fm < LO else (lo, mid)
                    s_pick = hi
            break
        prev = s
    if s_pick is None:
        s_pick = S_GRID[-1]
        print(f"[noisy] even s={s_pick} gives < {LO:.0%} falls; using it (see report)", flush=True)

    eps, n, k = [], 0, 0
    while n < a.steps:
        m = LEVELS[k % len(LEVELS)]
        e = episode(env, pi, s_pick, m, rng, 1_000_000 + k, a.max_steps)
        eps.append(e); n += len(e["act"]) - e["branch"]; k += 1
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, episodes=np.array(eps, dtype=object))
    rep = dict(env=a.env, bc_loss=bc_loss, bc_from_reset_return=reset_ret, bc_from_reset_fall_rate=reset_fall,
               clean_bc_return=clean_ret, clean_bc_fall_rate=clean_fall,
               medium_return=med_ret, scale=s_pick, pilots=pilots, episodes=len(eps), steps=n,
               fall_rate=float(np.mean([e["term"] for e in eps])),
               fall_rate_per_level={str(m): float(np.mean([e["term"] for e in eps if e["level"] == m])) for m in LEVELS},
               mean_return_after_branch=float(np.mean([e["rew"][e["branch"]:].sum() for e in eps])),
               mean_steps_after_branch=float(np.mean([len(e["act"]) - e["branch"] for e in eps])))
    out.with_suffix(".json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep), flush=True)


if __name__ == "__main__":
    main()
