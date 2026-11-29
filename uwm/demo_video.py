"""Demo videos: what the policy *thinks* happens (inside the world model) vs. what really happens.

  imag-vs-real   one policy. It acts in the real env for `hist` steps, then the run branches:
                 left  = the policy keeps acting inside the world model (its states are rendered by
                         setting the MuJoCo state from the model's predicted observations),
                 right = the policy keeps acting in the real env.
  real-vs-real   two policies side by side in the real env (e.g. no penalty vs. action penalty).

MUJOCO_GL=egl python -m uwm.demo_video imag-vs-real --policy RUN --wm WM --out hc.mp4 --title "..."
MUJOCO_GL=egl python -m uwm.demo_video real-vs-real --policy RUN_A RUN_B --labels "A" "B" --out x.mp4
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import gymnasium as gym
import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from .data import Normalizer
from .model import EnsembleWorldModel
from .policy import OBS_CLIP, ActorCritic, Imagination, terminated

ENV_IDS = {"halfcheetah": "HalfCheetah-v5", "hopper": "Hopper-v5", "walker2d": "Walker2d-v5"}
NQ_SKIP = {"halfcheetah": 8, "hopper": 5, "walker2d": 8}
W, H = 480, 360
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def font(size, bold=False):
    try:
        return ImageFont.truetype(FONT_B if bold else FONT, size)
    except OSError:
        return ImageFont.load_default()


def load_policy(run: Path):
    r = json.loads((run / "result.json").read_text())
    ck = torch.load(run / "policy.pt", map_location="cpu", weights_only=False)
    ac = ActorCritic(ck["D"], ck["A"]); ac.load_state_dict(ck["state"]); ac.eval()
    return ac, r


def load_wm(wm: Path):
    ck = torch.load(wm / "model.pt", map_location="cpu", weights_only=False)
    a = ck["args"]
    m = EnsembleWorldModel(ck["D"], ck["A"], a["members"], a["trunk"], a["feedback"])
    m.load_state_dict(ck["state"]); m.eval()
    with open(wm / "norm.pkl", "rb") as f:
        norm = Normalizer.from_state(pickle.load(f))
    return m, norm, a


def kind_of(train_spec: str) -> str:
    return next(k for k in ENV_IDS if k in train_spec.lower())


def act(ac, norm, o):
    x = torch.as_tensor(np.clip(norm.obs(o), -OBS_CLIP, OBS_CLIP), dtype=torch.float32)
    with torch.no_grad():
        return ac.pi(x).clamp(-1, 1).numpy()


def caption(frame, title, lines, color=(25, 25, 25), banner=None):
    img = Image.fromarray(frame)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W, 30], fill=(255, 255, 255))
    d.text((10, 6), title, fill=color, font=font(17, bold=True))
    y = H - 22 * len(lines) - 8
    d.rectangle([0, y - 4, W, H], fill=(255, 255, 255))
    for i, s in enumerate(lines):
        d.text((10, y + 22 * i), s, fill=(25, 25, 25), font=font(15))
    if banner:
        d.rectangle([W // 2 - 90, H // 2 - 22, W // 2 + 90, H // 2 + 22], fill=(236, 70, 71))
        d.text((W // 2, H // 2), banner, fill="white", font=font(22, bold=True), anchor="mm")
    return np.asarray(img)


def title_card(text, sub, n_frames, width):
    img = Image.new("RGB", (width, H), (255, 255, 255))
    d = ImageDraw.Draw(img)
    d.text((width // 2, H // 2 - 22), text, fill=(25, 25, 25), font=font(26, bold=True), anchor="mm")
    for i, s in enumerate(sub.split("\n")):
        d.text((width // 2, H // 2 + 20 + 24 * i), s, fill=(90, 90, 90), font=font(17), anchor="mm")
    return [np.asarray(img)] * n_frames


def real_rollout(ac, norm, kind, seed, steps, warm=None):
    """Run a policy in the real env; returns frames, per-step rewards and the fall step (or None)."""
    env = gym.make(ENV_IDS[kind], render_mode="rgb_array", width=W, height=H)
    o, _ = env.reset(seed=seed)
    if warm is not None:
        env.unwrapped.set_state(*warm); o = env.unwrapped._get_obs()
    frames, rews, fell = [], [], None
    for t in range(steps):
        if fell is None:
            o, r, term, _, _ = env.step(act(ac, norm, o)); rews.append(r)
            if term:
                fell = t
        frames.append(env.render())
    return frames, rews, fell


def cmd_imag_vs_real(a):
    ac, r = load_policy(Path(a.policy[0]))
    model, norm, wa = load_wm(Path(a.wm))
    kind, M = kind_of(wa["train"]), wa["hist"]
    env = gym.make(ENV_IDS[kind], render_mode="rgb_array", width=W, height=H)
    u = env.unwrapped
    o, _ = env.reset(seed=a.seed)
    obs, acts = [o], []
    for _ in range(M - 1):                                    # shared real warm-up (history for the model)
        ac_t = act(ac, norm, o); o, *_ = env.step(ac_t); obs.append(o); acts.append(ac_t)
    branch = (u.data.qpos.copy(), u.data.qvel.copy())

    real_frames, real_r, real_fell = real_rollout(ac, norm, kind, a.seed, a.steps, warm=branch)

    # imagination: same policy, acting on the model's predicted states
    img = Imagination(model)
    on = lambda x: torch.as_tensor(np.clip(norm.obs(np.asarray(x)), -OBS_CLIP, OBS_CLIP), dtype=torch.float32)
    img.reset(on(obs)[None], torch.as_tensor(np.asarray(acts), dtype=torch.float32)[None])
    rend = gym.make(ENV_IDS[kind], render_mode="rgb_array", width=W, height=H); rend.reset(seed=a.seed)
    x, n = float(branch[0][0]), NQ_SKIP[kind]
    mean, std = torch.as_tensor(norm.mean), torch.as_tensor(norm.std)
    imag_frames, imag_r, imag_u, imag_fell = [], [], [], None
    for t in range(a.steps):
        with torch.no_grad():
            at = ac.pi(img.cur).clamp(-1, 1)
            mu, ls, rr = img.step(at)
        o_real_units = (img.cur[0] * std + mean).numpy().astype(np.float64)
        imag_r.append(float(rr.mean(0)[0] * norm.r_std + norm.r_mean))
        imag_u.append(float(mu.var(0, unbiased=False).sum(-1)[0]))
        if imag_fell is None and terminated(kind, torch.as_tensor(o_real_units)[None])[0]:
            imag_fell = t
        x += float(o_real_units[n]) * u.dt                    # obs omits x; integrate forward velocity
        rend.unwrapped.set_state(np.concatenate([[x], o_real_units[:n]]), o_real_units[n:n + u.model.nv])
        imag_frames.append(rend.render())

    sec = lambda t: f"{t * u.dt:4.1f}s"
    frames = title_card(a.title or "Imagination vs. reality", a.subtitle, 45, 2 * W)
    for t in range(a.steps):
        li = [f"predicted reward so far: {sum(imag_r[:t + 1]):7.0f}",
              f"model uncertainty: {imag_u[t]:.3f}   t = {sec(t)}"]
        k = min(t + 1, len(real_r))
        lr = [f"real reward so far: {sum(real_r[:k]):7.0f}", f"t = {sec(t)}"]
        left = caption(imag_frames[t], "What the policy thinks happens", li, color=(37, 125, 224),
                       banner="model: fell" if imag_fell is not None and t >= imag_fell else None)
        right = caption(real_frames[t], "What really happens", lr, color=(244, 114, 48),
                        banner="FELL" if real_fell is not None and t >= real_fell else None)
        frames.append(np.concatenate([left, np.full((H, 4, 3), 255, np.uint8), right], 1)[:, :2 * W])
    write(frames, a.out)


def cmd_real_vs_real(a):
    panels, last = [], None
    for run, label in zip(a.policy, a.labels):
        ac, r = load_policy(Path(run))
        _, norm, wa = load_wm(Path(a.wm_root) / Path(r["args"]["wm"]).name)
        kind = kind_of(wa["train"])
        fr, rw, fell = real_rollout(ac, norm, kind, a.seed, a.steps)
        panels.append((label, fr, rw, fell)); last = gym.make(ENV_IDS[kind]).unwrapped.dt
    frames = title_card(a.title or "Real robot, two policies", a.subtitle, 45, 2 * W)
    colors = [(140, 140, 140), (0, 138, 23)]
    for t in range(a.steps):
        out = []
        for (label, fr, rw, fell), c in zip(panels, colors):
            k = min(t + 1, len(rw))
            out.append(caption(fr[t], label, [f"real reward so far: {sum(rw[:k]):7.0f}", f"t = {t * last:4.1f}s"],
                               color=c, banner="FELL" if fell is not None and t >= fell else None))
        frames.append(np.concatenate([out[0], np.full((H, 4, 3), 255, np.uint8), out[1]], 1)[:, :2 * W])
    write(frames, a.out)


def write(frames, out):
    out = Path(out); out.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(out, frames, fps=30, codec="libx264", quality=8, macro_block_size=8)
    gif = out.with_suffix(".gif")                              # small GIF for slides
    imageio.mimwrite(gif, [Image.fromarray(f).resize((f.shape[1] // 2, f.shape[0] // 2)) for f in frames[::2]],
                     duration=1 / 15, loop=0)
    print("wrote", out, gif)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["imag-vs-real", "real-vs-real"])
    p.add_argument("--policy", nargs="+", required=True)
    p.add_argument("--wm", help="world-model run dir (imag-vs-real)")
    p.add_argument("--wm-root", help="dir holding the world models (real-vs-real)")
    p.add_argument("--labels", nargs="*", default=["policy A", "policy B"])
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--title", default="")
    p.add_argument("--subtitle", default="")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    (cmd_imag_vs_real if a.mode == "imag-vs-real" else cmd_real_vs_real)(a)


if __name__ == "__main__":
    main()
