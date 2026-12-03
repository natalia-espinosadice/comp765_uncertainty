"""Demo: the 5 heads' predictions drawn as overlapping 'ghosts' (left) vs the real robot (right).

Paper-style rollout: every head predicts from the ensemble-mean state; each ghost is one head's prediction
of the next state. Tightly overlapping ghosts = low uncertainty. Same policy, same start, real env on the right.
"""
import argparse
from pathlib import Path

import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw

from .demo_video import (BOT, H, NQ_SKIP, TOP, W, act, font, kind_of, load_policy, load_wm, make_env, real_rollout,
                         render, title_card, write)
from .policy import OBS_CLIP, Imagination


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--policy", required=True); p.add_argument("--wm", required=True)
    p.add_argument("--steps", type=int, default=300); p.add_argument("--seed", type=int, default=2)
    p.add_argument("--title", default=""); p.add_argument("--subtitle", default=""); p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    ac, _ = load_policy(Path(a.policy)); model, norm, wa = load_wm(Path(a.wm))
    kind, M = kind_of(wa["train"]), wa["hist"]
    env = make_env(kind, a.seed); u = env.unwrapped
    o, _ = env.reset(seed=a.seed); obs, acts = [o], []
    for _ in range(M - 1):
        at = act(ac, norm, o); o, *_ = env.step(at); obs.append(o); acts.append(at)
    branch = (u.data.qpos.copy(), u.data.qvel.copy())
    real_frames, real_r, real_fell = real_rollout(ac, norm, kind, a.seed, a.steps, warm=branch)
    img = Imagination(model)
    on = lambda x: torch.as_tensor(np.clip(norm.obs(np.asarray(x)), -OBS_CLIP, OBS_CLIP), dtype=torch.float32)
    img.reset(on(obs)[None], torch.as_tensor(np.asarray(acts), dtype=torch.float32)[None])
    rend = make_env(kind, a.seed); n = NQ_SKIP[kind]; mm = rend.unwrapped.model
    g = mujoco.mj_name2id(mm, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    L = 12 * 2 * mm.geom_size[g][0] / mm.mat_texrepeat[mm.geom_matid[g]][0]
    mean, std = torch.as_tensor(norm.mean), torch.as_tensor(norm.std)
    x = float(branch[0][0]); frames_g, imag_r = [], []
    for t in range(a.steps):
        with torch.no_grad():
            mu, _, rr = img.step(ac.pi(img.cur).clamp(-1, 1))
        imag_r.append(float(rr.mean(0)[0] * norm.r_std + norm.r_mean))
        om = (img.cur[0] * std + mean).numpy().astype(np.float64)
        x += float(om[n]) * u.dt; xw = (x + L / 2) % L - L / 2
        acc = None
        for e in range(mu.shape[0]):                       # one render per head, averaged -> ghosts
            oe = (mu[e, 0].clamp(-OBS_CLIP, OBS_CLIP) * std + mean).numpy().astype(np.float64)
            rend.unwrapped.set_state(np.concatenate([[xw], oe[:n]]), oe[n:n + u.model.nv])
            fr = render(rend).astype(np.float32); acc = fr if acc is None else acc + fr
        frames_g.append((acc / mu.shape[0]).astype(np.uint8))
    dt = u.dt; frames = title_card(a.title, a.subtitle, 60, 2 * W)
    for t in range(a.steps):
        k = min(t + 1, len(real_r)); panels = []
        for fr, ttl, col, lines, fell in [
            (frames_g[t], "Model: 5 heads' predictions (overlaid)", (37, 125, 224),
             [f"predicted reward so far: {sum(imag_r[:t + 1]):7.0f}", f"t = {t * dt:4.1f}s"], None),
            (real_frames[t], "Real robot, same policy", (230, 100, 30),
             [f"real reward so far: {sum(real_r[:k]):7.0f}", f"t = {t * dt:4.1f}s"], real_fell)]:
            im = Image.new("RGB", (W, TOP + H + BOT), (255, 255, 255)); im.paste(Image.fromarray(fr), (0, TOP))
            d = ImageDraw.Draw(im); d.text((10, 8), ttl, fill=col, font=font(16, bold=True))
            for i, s in enumerate(lines): d.text((10, TOP + H + 6 + 22 * i), s, fill=(25, 25, 25), font=font(15))
            if fell is not None and t >= fell:
                d.rectangle([W // 2 - 70, TOP + 12, W // 2 + 70, TOP + 52], fill=(236, 70, 71))
                d.text((W // 2, TOP + 32), "FELL", fill="white", font=font(22, bold=True), anchor="mm")
            panels.append(np.asarray(im))
        frames.append(np.concatenate([panels[0], np.full((TOP + H + BOT, 4, 3), 255, np.uint8), panels[1]], 1)[:, :2 * W])
    write(frames, a.out)


if __name__ == "__main__":
    main()
