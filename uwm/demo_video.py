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


TOP, BOT = 34, 54


def caption(frame, title, lines, color=(25, 25, 25), banner=None):
    """Frame with a title strip above and text lines below (text never covers the robot)."""
    img = Image.new("RGB", (W, TOP + H + BOT), (255, 255, 255))
    img.paste(Image.fromarray(frame), (0, TOP))
    d = ImageDraw.Draw(img)
    d.text((10, 8), title, fill=color, font=font(17, bold=True))
    for i, s in enumerate(lines):
        d.text((10, TOP + H + 6 + 22 * i), s, fill=(25, 25, 25), font=font(15))
    if banner:
        cy = TOP + 34
        d.rectangle([W // 2 - 90, cy - 22, W // 2 + 90, cy + 22], fill=(236, 70, 71))
        d.text((W // 2, cy), banner, fill="white", font=font(22, bold=True), anchor="mm")
    return np.asarray(img)


def title_card(text, sub, n_frames, width):
    img = Image.new("RGB", (width, TOP + H + BOT), (255, 255, 255))
    d = ImageDraw.Draw(img)
    d.text((width // 2, (TOP + H + BOT) // 2 - 22), text, fill=(25, 25, 25), font=font(26, bold=True), anchor="mm")
    for i, s in enumerate(sub.split("\n")):
        d.text((width // 2, (TOP + H + BOT) // 2 + 20 + 24 * i), s, fill=(90, 90, 90), font=font(17), anchor="mm")
    return [np.asarray(img)] * n_frames


def make_env(kind, seed):
    """Render env whose camera follows the robot's torso."""
    import mujoco
    env = gym.make(ENV_IDS[kind], render_mode="rgb_array", width=W, height=H)
    env.reset(seed=seed); env.render()
    cam = env.unwrapped.mujoco_renderer._get_viewer("rgb_array").cam
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance = 4.0 if kind == "halfcheetah" else 3.5
    cam.elevation = -15.0
    cam.azimuth = 90.0
    return env


def render(env):
    """Render with the camera centred on the torso (set by hand every frame)."""
    u = env.unwrapped
    cam = u.mujoco_renderer._get_viewer("rgb_array").cam
    p = u.data.body("torso").xpos
    cam.lookat[:] = [p[0], 0.0, 0.6 if p[2] < 2 else p[2]]
    return env.render()


def real_rollout(ac, norm, kind, seed, steps, warm=None):
    """Run a policy in the real env; returns frames, per-step rewards and the fall step (or None)."""
    env = make_env(kind, seed)
    o, _ = env.reset(seed=seed)
    if warm is not None:
        env.unwrapped.set_state(*warm); o = env.unwrapped._get_obs()
    frames, rews, fell = [], [], None
    for t in range(steps):
        if fell is None:
            o, r, term, _, _ = env.step(act(ac, norm, o)); rews.append(r)
            if term:
                fell = t
        frames.append(render(env))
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
    rend = make_env(kind, a.seed)
    x, n = float(branch[0][0]), NQ_SKIP[kind]
    import mujoco
    mm = rend.unwrapped.model
    g = mujoco.mj_name2id(mm, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    L = 12 * 2 * mm.geom_size[g][0] / mm.mat_texrepeat[mm.geom_matid[g]][0]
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
        xw = (x + L / 2) % L - L / 2                          # wrap by whole floor-texture periods: stays on the floor, looks seamless
        rend.unwrapped.set_state(np.concatenate([[xw], o_real_units[:n]]), o_real_units[n:n + u.model.nv])
        imag_frames.append(render(rend))

    if a.clean:
        return write_clean([imag_frames, real_frames], ["imagination", "reality"], a.out)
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
        frames.append(np.concatenate([left, np.full((TOP + H + BOT, 4, 3), 255, np.uint8), right], 1)[:, :2 * W])
    write(frames, a.out)


def cmd_real_vs_real(a):
    panels, last = [], None
    for run, label in zip(a.policy, a.labels):
        ac, r = load_policy(Path(run))
        _, norm, wa = load_wm(Path(a.wm_root) / Path(r["args"]["wm"]).name)
        kind = kind_of(wa["train"])
        fr, rw, fell = real_rollout(ac, norm, kind, a.seed, a.steps)
        panels.append((label, fr, rw, fell)); last = gym.make(ENV_IDS[kind]).unwrapped.dt
    if a.clean:
        return write_clean([pn[1] for pn in panels], ["left", "right"], a.out)
    frames = title_card(a.title or "Real robot, two policies", a.subtitle, 45, 2 * W)
    colors = [(140, 140, 140), (0, 138, 23)]
    for t in range(a.steps):
        out = []
        for (label, fr, rw, fell), c in zip(panels, colors):
            k = min(t + 1, len(rw))
            out.append(caption(fr[t], label, [f"real reward so far: {sum(rw[:k]):7.0f}", f"t = {t * last:4.1f}s"],
                               color=c, banner="FELL" if fell is not None and t >= fell else None))
        frames.append(np.concatenate([out[0], np.full((TOP + H + BOT, 4, 3), 255, np.uint8), out[1]], 1)[:, :2 * W])
    write(frames, a.out)


def write_clean(panels, names, out):
    """No text at all: one video per panel plus a side-by-side version (and a GIF of it)."""
    out = Path(out); out.parent.mkdir(parents=True, exist_ok=True)
    for fr, nm in zip(panels, names):
        imageio.mimwrite(out.with_name(f"{out.stem}_{nm}.mp4"), fr, fps=30, codec="libx264", quality=8,
                         macro_block_size=8)
    gap = np.full((H, 6, 3), 255, np.uint8)
    both = [np.concatenate([panels[0][t], gap, panels[1][t]], 1) for t in range(len(panels[0]))]
    imageio.mimwrite(out.with_name(f"{out.stem}_side_by_side.mp4"), both, fps=30, codec="libx264", quality=8,
                     macro_block_size=2)
    imageio.mimwrite(out.with_name(f"{out.stem}_side_by_side.gif"),
                     [Image.fromarray(f).resize((f.shape[1] // 2, f.shape[0] // 2)) for f in both[::2]],
                     duration=1 / 15, loop=0)
    print("wrote", out.parent)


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
    p.add_argument("--clean", action="store_true", help="no text: separate panel videos + side-by-side")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    (cmd_imag_vs_real if a.mode == "imag-vs-real" else cmd_real_vs_real)(a)


if __name__ == "__main__":
    main()
