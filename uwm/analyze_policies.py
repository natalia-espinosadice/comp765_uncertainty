"""Mechanism analysis for every trained policy (CPU).

For each run it measures, with the run's own world model:
  real_*      the policy in the real env from reset (return per step, episode length, actions at limit)
  data_start  the policy in the real env started from mid-episode dataset states (reward per step)
  replay_*    the policy's real trajectories fed back through the model with the real actions:
              predicted vs real reward per step, epistemic disagreement relative to dataset trajectories
  img_*       the policy acting inside the model from dataset start states, as in training:
              predicted reward per step, disagreement relative to dataset, actions at limit, and the
              size of the reward term and of the penalty term exactly as they enter the PPO reward
  sens_*      (once per world model) predicted vs real reward when the actions are replaced by
              the dataset's, zeros, random, or random +-1 -- does the model's reward depend on actions?

python -m uwm.analyze_policies --runs $SCRATCH/uwm_policy --wm-root $SCRATCH/uwm_runs \
    --out $SCRATCH/uwm_analysis --chunk 0 --nchunks 24
python -m uwm.analyze_policies --summarize $SCRATCH/uwm_analysis --csv analysis.csv
"""
from __future__ import annotations

import argparse
import json
import pickle
import re
from pathlib import Path

import numpy as np
import torch

from .data import Normalizer, WindowSet, load_source, split_episodes
from .model import EnsembleWorldModel
from .envs import Track, env_kind, make_env, medium_eps, state_reward
from .envs import set_state as _set_state
from .policy import OBS_CLIP, ActorCritic, Imagination, penalty, terminated

H = 50


class WM:
    """A world model with everything needed to analyse policies trained in it."""

    def __init__(self, path: Path):
        ck = torch.load(path / "model.pt", map_location="cpu", weights_only=False)
        self.args = wa = ck["args"]
        self.M = wa["hist"]
        self.model = EnsembleWorldModel(ck["D"], ck["A"], wa["members"], wa["trunk"], wa["feedback"])
        self.model.load_state_dict(ck["state"]); self.model.eval()
        self.norm = Normalizer.from_state(pickle.load(open(path / "norm.pkl", "rb")))
        self.kind = env_kind(wa["train"])
        eps = load_source(wa["train"], None, seed=wa["seed"])
        tr, _ = split_episodes(eps, wa["test_frac"], seed=12345)
        self.train_eps = tr
        self.track = Track(medium_eps(tr), self.kind)
        self.W = WindowSet(tr, self.norm, self.M, H, stride=97)
        self.ids = np.random.default_rng(0).choice(len(self.W), min(256, len(self.W)), replace=False)
        o, a, r = self.W.get(self.ids)
        self.o, self.a, self.r = torch.from_numpy(o), torch.from_numpy(a), torch.from_numpy(r)
        with torch.no_grad():
            mu, _, rr = self.model.rollout(self.o[:, :self.M], self.a, H)
        self.u_data = float(mu.var(0, unbiased=False).sum(-1).mean())       # dataset reference, 50-step
        self.data_pred = float(self.rs(rr.mean(0)).mean())
        self.data_real = float(self.rs(self.r[:, self.M - 1:self.M - 1 + H]).mean())
        self.env = make_env(self.kind)
        self.sens = None
        self.o_std, self.o_mean = torch.as_tensor(self.norm.std), torch.as_tensor(self.norm.mean)

    @torch.no_grad()
    def u_data_mode(self, fb):
        """Paper's uncertainty on recorded trajectories (50 steps, recorded actions) in rollout mode fb, so a
        policy's uncertainty is always compared with the data's in the SAME mode."""
        if not hasattr(self, "_ud"):
            self._ud = {}
        if fb not in self._ud:
            mu, _, _ = self.model.rollout(self.o[:, :self.M], self.a, H, feedback=fb)
            self._ud[fb] = float(mu.var(0, unbiased=False).sum(-1).mean())
        return self._ud[fb]

    def raw(self, x):
        return x * self.o_std + self.o_mean

    def pred_reward(self, reward, o_prev, o_next, rp, a):
        """Model's reward under the run's reward function (normalised states in, real units out)."""
        if reward == "track":
            return self.track.torch(self.raw(o_next))
        if reward == "state":
            return state_reward(self.kind, self.raw(o_prev), self.raw(o_next), a)
        return self.rs(rp.mean(0))

    def real_reward(self, reward, o_next_raw, r_env):
        return float(self.track.np(o_next_raw)) if reward == "track" else float(r_env)

    def rs(self, x):
        return x * self.norm.r_std + self.norm.r_mean

    def on(self, x):
        return torch.as_tensor(np.clip(self.norm.obs(np.asarray(x)), -OBS_CLIP, OBS_CLIP), dtype=torch.float32)

    def set_state(self, raw_obs):
        return _set_state(self.env, self.kind, raw_obs)

    def raw_start(self, i):
        return (self.o[i, self.M - 1].numpy() * self.norm.std + self.norm.mean).astype(np.float64)

    @torch.no_grad()
    def sensitivity(self, n=48):
        """Predicted vs real reward per step under different action sequences from dataset states."""
        if self.sens is not None:
            return self.sens
        M, A = self.M, self.a.shape[-1]
        rng = np.random.default_rng(1)
        base = self.a[:n, :M - 1]
        seqs = {"dataset": self.a[:n],
                "zero": torch.cat([base, torch.zeros(n, H + 1, A)], 1),
                "random": torch.cat([base, torch.from_numpy(rng.uniform(-1, 1, (n, H + 1, A)).astype(np.float32))], 1),
                "max": torch.cat([base, torch.from_numpy(rng.choice([-1., 1.], (n, H + 1, A)).astype(np.float32))], 1)}
        out = {}
        for name, acts in seqs.items():
            _, _, rr = self.model.rollout(self.o[:n, :M], acts, H)
            real = []
            for i in range(n):
                self.env.reset(seed=i); self.set_state(self.raw_start(i)); R = 0.0
                for k in range(H):
                    _, r, term, _, _ = self.env.step(acts[i, M - 1 + k].numpy()); R += r
                    if term:
                        break
                real.append(R / H)
            out[f"sens_{name}_pred"] = float(self.rs(rr.mean(0)).mean()); out[f"sens_{name}_real"] = float(np.mean(real))
        self.sens = out
        return out


@torch.no_grad()
def analyse(run: Path, wm: WM):
    r = json.loads((run / "result.json").read_text())
    pa = r["args"]
    ck = torch.load(run / "policy.pt", map_location="cpu", weights_only=False)
    ac = ActorCritic(ck["D"], ck["A"]); ac.load_state_dict(ck["state"]); ac.eval()
    M, env, kind = wm.M, wm.env, wm.kind
    wm.model.feedback = pa.get("rollout", "model") if pa.get("rollout", "model") != "model" else wm.args["feedback"]
    u_data = wm.u_data_mode(wm.model.feedback)
    act = lambda o: ac.pi(wm.on(o)).clamp(-1, 1).numpy()
    rk = pa.get("reward", "env")
    out = dict(run=run.name, env=kind, wm=Path(pa["wm"]).name, penalty=pa["penalty"], lam=pa["lam"], reward=rk,
               rollout=pa.get("rollout", "model"), horizon=pa.get("horizon", 50), step_ref=pa.get("step_ref", False),
               fall_fix=pa.get("fall_fix", "none"), seq_k=pa.get("seq_k", 4),
               raw=pa.get("raw", False), bc_coef=pa.get("bc_coef", 0.0), init_bc=pa.get("init_bc", False),
               bc_loss_coef=pa.get("bc_loss_coef", 0.0), seed=pa["seed"],
               dataset_return=r["dataset_return"], data_pred=wm.data_pred, data_real=wm.data_real)

    # real runs from reset, and windows for replay
    rets, lens, sats, wins = [], [], [], []
    for ep in range(4):
        o, _ = env.reset(seed=100 + ep); obs, acts, rews = [o], [], []
        for t in range(1000):
            a = act(o); o, rw, term, trunc, _ = env.step(a)
            obs.append(o); acts.append(a); rews.append(wm.real_reward(rk, o, rw))
            if term or trunc:
                break
        rets.append(sum(rews)); lens.append(len(rews)); sats.append(float((np.abs(np.array(acts)) > 0.99).mean()))
        for s in range(0, len(rews) - M - 5, 60):
            h = min(H, len(rews) - s - M)
            if h >= 5:
                wins.append((obs[s:s + M + h + 1], acts[s:s + M + h], rews[s + M - 1:s + M - 1 + h]))
    out.update(real_return=float(np.mean(rets)), real_len=float(np.mean(lens)),
               real_per_step=float(np.sum(rets) / np.sum(lens)), real_act_limit=float(np.mean(sats)),
               real_pct_dataset=100 * float(np.mean(rets)) / r["dataset_return"])

    # replay the real trajectories through the model
    pr, rr_, uu = [], [], []
    for ob, ac_, rw in wins[:12]:
        h = len(rw)
        acts_t = torch.as_tensor(np.array(ac_), dtype=torch.float32)[None]
        mu, _, rp = wm.model.rollout(wm.on(ob)[None, :M], acts_t, h)
        mm = mu.mean(0)[0]; prevs = torch.cat([wm.on(ob)[M - 1:M], mm[:-1]], 0)
        pr.append(float(wm.pred_reward(rk, prevs, mm, rp[:, 0], acts_t[0, M - 1:M - 1 + h]).mean())); rr_.append(float(np.mean(rw)))
        uu.append(float(mu.var(0, unbiased=False).sum(-1).mean()))
    out.update(replay_n=len(pr), replay_pred=float(np.mean(pr)) if pr else np.nan,
               replay_real=float(np.mean(rr_)) if rr_ else np.nan,
               replay_u_rel=float(np.mean(uu)) / u_data if uu else np.nan)

    # real env from mid-episode dataset states
    ds, dl = [], []
    for i in range(6):
        env.reset(seed=i); o = wm.set_state(wm.raw_start(i)); R, T = 0.0, 0
        for t in range(200):
            o, rw, term, _, _ = env.step(act(o)); R += wm.real_reward(rk, o, rw); T += 1
            if term:
                break
        ds.append(R / T); dl.append(T)
    out.update(data_start_real_per_step=float(np.mean(ds)), data_start_len=float(np.mean(dl)))

    # PAIRED: same 32 dataset start states, same policy, same 50 steps -- in the model vs in reality
    K = 32
    img = Imagination(wm.model); img.reset(wm.o[:K, :M], wm.a[:K, :M - 1])
    o_std = torch.as_tensor(wm.norm.std); o_mean = torch.as_tensor(wm.norm.mean)
    alive = torch.ones(K); prew = torch.zeros(K); pfall = torch.zeros(K); pu = torch.zeros(K)
    for k in range(H):
        prev = img.cur; a_ = ac.pi(prev).clamp(-1, 1)
        mu, _, rp = img.step(a_)
        prew += wm.pred_reward(rk, prev, img.cur, rp, a_) * alive; pu += mu.var(0, unbiased=False).sum(-1) * alive
        term = terminated(kind, img.cur * o_std + o_mean).float() * alive
        pfall += term; alive = alive * (1 - term)
    rrew, rfall = [], []
    for i in range(K):
        env.reset(seed=i); o = wm.set_state(wm.raw_start(i)); R, fell = 0.0, 0
        for k in range(H):
            o, rw, term, _, _ = env.step(act(o)); R += wm.real_reward(rk, o, rw)
            if term:
                fell = 1; break
        rrew.append(R / H); rfall.append(fell)
    out.update(paired_pred=float(prew.mean()) / H, paired_real=float(np.mean(rrew)),
               paired_model_fall=float(pfall.mean()), paired_real_fall=float(np.mean(rfall)),
               paired_u_rel=float(pu.mean()) / H / u_data, u_data=u_data)

    # the policy acting inside the model from dataset starts, as in training
    img = Imagination(wm.model); img.reset(wm.o[:, :M], wm.a[:, :M - 1])
    alive = torch.ones(len(wm.ids)); prs, us, pens, rterms, satsi, n = 0., 0., 0., 0., 0., 0.
    o_std = torch.as_tensor(wm.norm.std); o_mean = torch.as_tensor(wm.norm.mean)
    u_ref = r["u_ref"]; scale = 1.0 if (pa.get("raw") or pa["penalty"] == "none") else 1.0 / u_ref[pa["penalty"]]
    lam = 0.0 if pa["penalty"] == "none" else pa["lam"]
    for k in range(H):
        prev = img.cur; a_raw = ac.pi(prev); a = a_raw.clamp(-1, 1)
        mu, ls, rp = img.step(a)
        r_real = wm.pred_reward(rk, prev, img.cur, rp, a)
        prs += float((r_real * alive).sum()); rterms += float((r_real / (wm.track.r_std if rk == "track" else wm.norm.r_std) * alive).sum())
        pens += float((lam * scale * penalty(pa["penalty"], mu, ls) * alive).sum()) if pa["penalty"] not in ("knn", "knn_seq", "rew") else 0.0
        us += float((mu.var(0, unbiased=False).sum(-1) * alive).sum())
        satsi += float(((a_raw.abs() > 0.99).float().mean(-1) * alive).sum()); n += float(alive.sum())
        alive = alive * (1 - terminated(kind, img.cur * o_std + o_mean).float())
    if pa.get("step_ref"):
        pens = np.nan * n          # trained with a per-step scale; the 1-step scale used here would misstate it
    out.update(img_pred=prs / n, img_u_rel=(us / n) / u_data, img_act_limit=satsi / n,
               img_reward_term=rterms / n, img_penalty_term=pens / n, img_alive=n / (H * len(wm.ids)))
    out.update(wm.sensitivity())
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--runs"); p.add_argument("--wm-root"); p.add_argument("--out")
    p.add_argument("--chunk", type=int, default=0); p.add_argument("--nchunks", type=int, default=1)
    p.add_argument("--tag", default="", help="prefix of this submission's chunk files"); p.add_argument("--filter", default="")
    p.add_argument("--no-sens", action="store_true")
    p.add_argument("--summarize"); p.add_argument("--csv", default="analysis.csv")
    a = p.parse_args(argv)
    if a.summarize:
        import pandas as pd
        rows = [json.loads(l) for f in sorted(Path(a.summarize).glob("*.jsonl")) for l in f.read_text().splitlines() if l]
        df = pd.DataFrame(rows).drop_duplicates("run", keep="last"); df.to_csv(a.csv, index=False); print(len(df), "runs ->", a.csv); return
    runs = sorted(d for d in Path(a.runs).iterdir() if (d / "result.json").exists() and re.search(a.filter, d.name))
    runs = sorted(runs, key=lambda d: json.loads((d / "result.json").read_text())["args"]["wm"])
    per = -(-len(runs) // a.nchunks)                                   # contiguous blocks: one model load per block
    mine = runs[a.chunk * per:(a.chunk + 1) * per]
    outdir = Path(a.out); outdir.mkdir(parents=True, exist_ok=True)
    fout = outdir / f"{a.tag}chunk{a.chunk:03d}.jsonl"
    done = {json.loads(l)["run"] for g in outdir.glob("*.jsonl") for l in g.read_text().splitlines() if l}  # any chunk
    cache = {}
    with open(fout, "a") as f:
        for run in mine:
            if run.name in done:
                continue
            wmname = Path(json.loads((run / "result.json").read_text())["args"]["wm"]).name
            if wmname not in cache:
                cache.clear(); cache[wmname] = WM(Path(a.wm_root) / wmname)
            try:
                row = analyse(run, cache[wmname])
            except Exception as ex:                                     # keep going; record the failure
                row = dict(run=run.name, error=repr(ex))
            f.write(json.dumps(row) + "\n"); f.flush()
            print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()
                              if k in ("run", "real_pct_dataset", "replay_pred", "replay_real", "replay_u_rel",
                                       "img_pred", "img_u_rel", "img_penalty_term", "img_reward_term", "error")}),
                  flush=True)


if __name__ == "__main__":
    main()
