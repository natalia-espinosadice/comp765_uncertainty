"""Stretch goal: MOPO-style PPO inside a trained world-model ensemble, with uncertainty penalties.

Question: given that the ensemble's uncertainty is overconfident in absolute terms but ranks
errors reasonably (Idea 1), which way of turning it into a reward penalty actually helps a policy
trained purely in imagination when it is deployed in the real MuJoCo env?

Reward used for PPO at each imagined step (per rollout b):
    r_train = r_hat / r_std  -  lam * u / u_ref          (--norm, default)
    r_train = r_hat / r_std  -  lam * u                  (--raw)
where r_hat is the ensemble-mean predicted reward in real units, r_std is the dataset reward std,
and u_ref is the mean of u over one-step predictions on training data. Normalising by u_ref puts
the three penalties on the same scale, so one lam means the same thing for each of them.

Penalties u (all in normalised observation units):
    epi   sum_d Var_e[mu_e,d]                  ensemble variance of the means (RWM-U, Eq. 4)
    ale   max_e ||sigma_e||_2                  MOPO's max aleatoric std (Yu et al. 2020)
    pair  max_{i,j} ||mu_i - mu_j||_2           max pairwise disagreement (MOReL-style)
    none  0                                    no penalty (lam ignored)

Imagined rollouts start from 32-step true histories sampled from the training split, run for
--horizon steps with the world model's own feedback mode, and stop early when the hand-coded
Hopper/Walker2d health check fails (the model does not predict termination). Policies are then
evaluated in the real environment.

python -m uwm.policy --wm $SCRATCH/uwm_runs/halfcheetah_shared_none_s0 \
    --penalty epi --lam 1 --seed 0 --out $SCRATCH/uwm_policy/hc_epi_s0
"""
from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .data import Normalizer, WindowSet, load_source, split_episodes
from .model import EnsembleWorldModel

OBS_CLIP = 10.0          # normalised-units clamp on imagined states (stops rare blow-ups)
PENALTIES = ("none", "epi", "ale", "pair", "knn", "knn_seq", "rew")   # rew: variance of the heads' predicted reward
VX = {"halfcheetah": 8, "hopper": 5, "walker2d": 8}   # index of forward velocity in the observation


# --------------------------------------------------------------------------- env helpers

def env_kind(train_spec: str) -> str:
    s = train_spec.lower()
    for k in ("halfcheetah", "hopper", "walker2d"):
        if k in s:
            return k
    raise ValueError(f"cannot tell env from {train_spec!r}")


def terminated(kind: str, obs: torch.Tensor) -> torch.Tensor:
    """Gymnasium v5 health checks on REAL-unit observations [B, D] -> bool [B]."""
    if kind == "halfcheetah":
        return torch.zeros(obs.shape[0], dtype=torch.bool, device=obs.device)
    z, ang = obs[:, 0], obs[:, 1]
    finite = torch.isfinite(obs).all(-1)
    if kind == "hopper":
        healthy = finite & (obs[:, 1:].abs() < 100).all(-1) & (z > 0.7) & (ang.abs() < 0.2)
    else:  # walker2d
        healthy = finite & (z > 0.8) & (z < 2.0) & (ang > -1.0) & (ang < 1.0)
    return ~healthy


def make_real_env(train_spec: str):
    import gymnasium as gym
    kind, rest = train_spec.split(":", 1)
    if kind == "minari":
        import minari
        try:
            return minari.load_dataset(rest.split("+")[0]).recover_environment(eval_env=True)
        except Exception as ex:  # older minari / no eval env stored
            print(f"[env] recover_environment failed ({ex}); falling back to gym.make", flush=True)
    name = {"halfcheetah": "HalfCheetah-v5", "hopper": "Hopper-v5", "walker2d": "Walker2d-v5"}
    return gym.make(name[env_kind(train_spec)])


# --------------------------------------------------------------------------- imagination

class Imagination:
    """Step-wise version of EnsembleWorldModel.rollout (identical maths; see test in __main__)."""

    def __init__(self, model: EnsembleWorldModel):
        self.m = model
        self.E = model.E
        self.single = model.trunk_mode == "shared" and model.feedback == "mean"

    @torch.no_grad()
    def reset(self, obs_hist: torch.Tensor, act_hist: torch.Tensor):
        """obs_hist [B, M, D]; act_hist [B, M-1, A] (actions between the history observations)."""
        M = obs_hist.shape[1]
        n = 1 if self.m.trunk_mode == "shared" else self.E
        if M > 1:
            x = torch.cat([obs_hist[:, :M - 1], act_hist], -1)
            hs = [self.m._trunk(e)(x)[1] for e in range(n)]
        else:
            hs = [None] * n
        if self.m.trunk_mode == "shared" and not self.single:
            hs = hs * self.E                 # members diverge after the first step
        self.h = hs
        self.cur = obs_hist[:, -1]
        self.cur_m = [self.cur] * self.E
        self.t = 0

    @torch.no_grad()
    def step(self, a: torch.Tensor):
        """a [B, A] -> mu, logstd [E, B, D], r [E, B] (normalised units)."""
        fb = self.m.feedback
        mean_fb = fb == "mean"
        sync = int(fb[4:]) if fb.startswith("sync") else 0      # own predictions, re-synced to the mean every K steps
        mus, lss, rs = [], [], []
        if self.single:
            z, self.h[0] = self.m.trunks[0](torch.cat([self.cur, a], -1).unsqueeze(1), self.h[0])
            z = z[:, 0]
        for e in range(self.E):
            base = self.cur if mean_fb else self.cur_m[e]
            if not self.single:
                ze, self.h[e] = self.m._trunk(e)(torch.cat([base, a], -1).unsqueeze(1), self.h[e])
                ze = ze[:, 0]
            else:
                ze = z
            d, ls, r = self.m.heads[e](ze)
            mus.append(base + d); lss.append(ls); rs.append(r)
        mu, ls, r = torch.stack(mus), torch.stack(lss), torch.stack(rs)
        self.cur = mu.mean(0).clamp(-OBS_CLIP, OBS_CLIP)
        self.cur_m = list(mu.clamp(-OBS_CLIP, OBS_CLIP))
        self.t += 1
        if sync and self.t % sync == 0:
            self.cur_m = [self.cur] * self.E
        return mu, ls, r


def penalty(kind: str, mu: torch.Tensor, ls: torch.Tensor) -> torch.Tensor:
    """mu, ls [E, B, D] -> u [B]."""
    if kind == "none":
        return torch.zeros(mu.shape[1], device=mu.device)
    if kind == "epi":
        return mu.var(0, unbiased=False).sum(-1)
    if kind == "ale":
        return ls.exp().norm(dim=-1).max(0).values
    if kind == "pair":
        m = mu.transpose(0, 1)                               # [B, E, D]
        return torch.cdist(m, m).flatten(1).max(-1).values
    raise ValueError(kind)


class KnnSupport:
    """Distance-aware epistemic signal: distance of the model's input (state, action) to the nearest
    (state, action) in the training data, in normalised units. A fixed random subsample keeps it cheap."""

    def __init__(self, train_eps, norm, dev, n=20000, seed=0):
        o = np.concatenate([np.clip(norm.obs(e["obs"][:-1]), -OBS_CLIP, OBS_CLIP) for e in train_eps])
        a = np.clip(np.concatenate([e["act"] for e in train_eps]), -1, 1)
        perm = np.random.default_rng(seed).permutation(len(o))
        j, h = perm[:min(n, len(o) // 2)], perm[min(n, len(o) // 2):][:8192]       # h: held out, never in X
        self.X = torch.as_tensor(np.concatenate([o[j], a[j]], 1), dtype=torch.float32, device=dev)
        self.H = torch.as_tensor(np.concatenate([o[h], a[h]], 1), dtype=torch.float32, device=dev)
        self.D = o.shape[1]

    def reference(self):
        """Mean distance of held-out dataset (state, action) pairs: the value 'on data'."""
        return float(self(self.H[:, :self.D], self.H[:, self.D:]).mean())

    @torch.no_grad()
    def __call__(self, o, a=None):
        x = o if a is None else torch.cat([o, a], -1)
        X = self.X[:, :self.D] if a is None else self.X
        return torch.cat([torch.cdist(x[i:i + 512], X).min(-1).values for i in range(0, len(x), 512)])


class KnnSeq:
    """Sequence version of KnnSupport: distance of the last k (state, action) pairs, taken together,
    to the nearest k-step stretch of the training data. Catches familiar steps in an unfamiliar order."""

    def __init__(self, train_eps, norm, dev, k=4, n=4096, seed=0):
        wins = []
        for e in train_eps:
            x = np.concatenate([np.clip(norm.obs(e["obs"][:-1]), -OBS_CLIP, OBS_CLIP), np.clip(e["act"], -1, 1)], 1)
            if len(x) >= k:
                wins.append(np.lib.stride_tricks.sliding_window_view(x, k, axis=0).transpose(0, 2, 1).reshape(len(x) - k + 1, -1))
        w = np.concatenate(wins)
        perm = np.random.default_rng(seed).permutation(len(w))
        self.X = torch.as_tensor(w[perm[:n]], dtype=torch.float32, device=dev)
        self.H = torch.as_tensor(w[perm[n:n + 8192]], dtype=torch.float32, device=dev)
        self.k = k

    @torch.no_grad()
    def __call__(self, win):
        """win [B, k, D+A] -> [B]"""
        x = win.flatten(1)
        return torch.cat([torch.cdist(x[i:i + 512], self.X).min(-1).values for i in range(0, len(x), 512)])

    def reference(self):
        return float(self(self.H.view(len(self.H), self.k, -1)).mean())

    @staticmethod
    def init_buffer(oh, ah, k):
        """Last k-1 (state, action) pairs of the dataset history: oh [B, M, D], ah [B, M-1, A]."""
        M = oh.shape[1]
        return torch.cat([oh[:, M - k:M - 1], ah[:, M - k:M - 1]], -1)


class Track:
    """ANYmal-style velocity-tracking reward: exp(-((v - v_cmd) / sigma)^2), v = forward velocity of the
    next state, v_cmd = mean forward velocity in the dataset, sigma = 25% of v_cmd. Over-predicting speed
    does not pay, unlike the standard 'run as fast as possible' reward."""

    def __init__(self, train_eps, kind):
        self.i = VX[kind]
        v = np.concatenate([e["obs"][1:, self.i] for e in train_eps])
        self.v_cmd = float(v.mean()); self.sigma = max(0.25 * abs(self.v_cmd), 0.1)
        r = self.np(np.concatenate([e["obs"][1:] for e in train_eps]))
        self.r_mean, self.r_std = float(r.mean()), float(r.std() + 1e-6)
        self.data_ret = float(np.mean([self.np(e["obs"][1:]).sum() for e in train_eps]))

    def np(self, obs):
        return np.exp(-((obs[..., self.i] - self.v_cmd) / self.sigma) ** 2)

    def torch(self, obs):
        return torch.exp(-((obs[..., self.i] - self.v_cmd) / self.sigma) ** 2)


# --------------------------------------------------------------------------- policy

def mlp(i, o, w=256):
    return nn.Sequential(nn.Linear(i, w), nn.Tanh(), nn.Linear(w, w), nn.Tanh(), nn.Linear(w, o))


class ActorCritic(nn.Module):
    def __init__(self, D, A):
        super().__init__()
        self.pi, self.v = mlp(D, A), mlp(D, 1)
        self.log_std = nn.Parameter(torch.full((A,), -0.5))
        nn.init.zeros_(self.pi[-1].bias); self.pi[-1].weight.data.mul_(0.01)

    def dist(self, o):
        return torch.distributions.Normal(self.pi(o), self.log_std.exp())

    def value(self, o):
        return self.v(o).squeeze(-1)


@torch.no_grad()
def evaluate_real(ac, env, norm, dev, episodes, seed, track=None):
    rets, lens = [], []
    for i in range(episodes):
        o, _ = env.reset(seed=seed * 1000 + i)
        R, T, done = 0.0, 0, False
        while not done:
            x = torch.as_tensor(np.clip(norm.obs(o), -OBS_CLIP, OBS_CLIP), dtype=torch.float32, device=dev)
            a = ac.pi(x).clamp(-1, 1).cpu().numpy()
            o, r, term, trunc, _ = env.step(a)
            R += float(r) if track is None else float(track.np(o)); T += 1; done = term or trunc
        rets.append(R); lens.append(T)
    return dict(ret_mean=float(np.mean(rets)), ret_std=float(np.std(rets)), len_mean=float(np.mean(lens)),
                rets=rets, per_step=float(np.sum(rets) / np.sum(lens)))


# --------------------------------------------------------------------------- action-support penalty

class BCGaussian(nn.Module):
    """Behaviour-cloning Gaussian pi_b(a|o) fitted to the dataset (state-dependent mean and std)."""

    def __init__(self, D, A, w=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(D, w), nn.ReLU(), nn.Linear(w, w), nn.ReLU(), nn.Linear(w, 2 * A))
        self.A = A

    def forward(self, o):
        out = self.net(o)
        return out[..., :self.A], out[..., self.A:].clamp(-5, 1)

    def dist2(self, o, a):
        """Mean over action dims of the squared z-score of a under pi_b(.|o); ~1 on dataset actions."""
        mu, ls = self(o)
        return (((a - mu) / ls.exp()) ** 2).mean(-1)


def fit_bc(train_eps, norm, dev, iters=5000, batch=2048, seed=0):
    o = np.concatenate([np.clip(norm.obs(e["obs"][:-1]), -OBS_CLIP, OBS_CLIP) for e in train_eps]).astype(np.float32)
    a = np.concatenate([e["act"] for e in train_eps]).astype(np.float32)
    o, a = torch.from_numpy(o).to(dev), torch.from_numpy(a).to(dev)
    g = torch.Generator(device="cpu").manual_seed(seed)
    bc = BCGaussian(o.shape[1], a.shape[1]).to(dev)
    opt = torch.optim.Adam(bc.parameters(), lr=1e-3)
    for _ in range(iters):
        i = torch.randint(0, len(o), (batch,), generator=g).to(dev)
        mu, ls = bc(o[i])
        loss = (0.5 * ((a[i] - mu) / ls.exp()) ** 2 + ls).mean()
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    bc.eval()
    for q in bc.parameters():
        q.requires_grad_(False)
    with torch.no_grad():
        ref = float(bc.dist2(o[:50_000], a[:50_000]).mean())
    return bc, ref


# --------------------------------------------------------------------------- main

def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--wm", required=True, help="world-model run dir (model.pt, norm.pkl)")
    p.add_argument("--penalty", choices=PENALTIES, default="epi")
    p.add_argument("--lam", type=float, default=1.0)
    p.add_argument("--raw", action="store_true", help="do not normalise u by its training-data mean")
    p.add_argument("--iters", type=int, default=1000)
    p.add_argument("--batch", type=int, default=2048, help="parallel imagined rollouts per iteration")
    p.add_argument("--horizon", type=int, default=50)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--minibatch", type=int, default=8192)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--eval-episodes", type=int, default=5)
    p.add_argument("--final-episodes", type=int, default=10)
    p.add_argument("--max-episodes", type=int, default=None, help="cap dataset size (smoke tests)")
    p.add_argument("--bc-coef", type=float, default=0.0,
                   help="weight of the action-support penalty (squared z-score under a BC fit of the data)")
    p.add_argument("--init-bc", action="store_true",
                   help="initialise the actor by behaviour cloning on the dataset before PPO")
    p.add_argument("--bc-pretrain-iters", type=int, default=5000)
    p.add_argument("--init-log-std", type=float, default=-0.5, help="initial log std of the policy")
    p.add_argument("--critic-warmup", type=int, default=0,
                   help="first N iterations update only the value function (keeps a BC-initialised actor intact)")
    p.add_argument("--bc-loss-coef", type=float, default=0.0,
                   help="weight of a TD3+BC-style behaviour-cloning loss added to the PPO actor loss")
    p.add_argument("--rollout", default="model",   # model | mean | member | syncK
                   help="imagination feedback: 'mean' (RWM-U: every head is fed the ensemble mean), "
                        "'member' (each head rolls out on its own predictions, so disagreement compounds), "
                        "'model' (whatever the world model was trained with)")
    p.add_argument("--reward", choices=["env", "track"], default="env",
                   help="env: the benchmark reward; track: ANYmal-style forward-velocity tracking (see Track)")
    p.add_argument("--seq-k", type=int, default=4, help="window length of the knn_seq penalty")
    p.add_argument("--step-ref", action="store_true",
                   help="normalise the penalty per rollout step by its value on recorded data at that step")
    p.add_argument("--reset-frac", type=float, default=0.0,
                   help="fraction of imagined rollouts started from episode-initial states (see starts())")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ck = torch.load(Path(a.wm) / "model.pt", map_location=dev, weights_only=False)
    wa = ck["args"]
    model = EnsembleWorldModel(ck["D"], ck["A"], wa["members"], wa["trunk"], wa["feedback"]).to(dev)
    model.load_state_dict(ck["state"]); model.eval()
    for q in model.parameters():
        q.requires_grad_(False)
    with open(Path(a.wm) / "norm.pkl", "rb") as f:
        norm = Normalizer.from_state(pickle.load(f))
    kind = env_kind(wa["train"])
    M = wa["hist"]

    # same episode split as the world model saw (fixed seed in train.py)
    eps = load_source(wa["train"], a.max_episodes or wa.get("max_episodes"), seed=wa["seed"])
    train_eps, _ = split_episodes(eps, wa["test_frac"], seed=12345)
    W = WindowSet(train_eps, norm, M, 1)
    data_ret = float(np.mean([e["rew"].sum() for e in train_eps]))
    data_len = float(np.mean([len(e["rew"]) for e in train_eps]))
    r_mean = torch.tensor(norm.r_mean, device=dev); r_std = torch.tensor(norm.r_std, device=dev)
    track = Track(train_eps, kind) if a.reward == "track" else None
    if track is not None:          # all returns (dataset, real, imagined) are tracking returns from here on
        data_ret = track.data_ret; r_std = torch.tensor(track.r_std, device=dev)
        print(f"[policy] tracking reward: v_cmd={track.v_cmd:.2f} sigma={track.sigma:.2f} "
              f"dataset tracking return={data_ret:.1f}", flush=True)
    o_mean = torch.as_tensor(norm.mean, device=dev); o_std = torch.as_tensor(norm.std, device=dev)
    if a.rollout != "model":
        model.feedback = a.rollout
    img = Imagination(model)
    bc, bc_ref = (fit_bc(train_eps, norm, dev, seed=a.seed) if a.bc_coef > 0 else (None, float("nan")))

    knn = KnnSupport(train_eps, norm, dev, seed=a.seed) if a.penalty == "knn" else None
    kseq = KnnSeq(train_eps, norm, dev, k=a.seq_k, seed=a.seed) if a.penalty == "knn_seq" else None

    # episode-initial states: with a 32-step history, dataset windows can only start an imagined rollout at
    # step >= M-1, so the first M-1 steps of every episode (incl. the reset state) are never trained on.
    # --reset-frac starts that fraction of rollouts from an episode's first state, history padded with that
    # state and zero actions ("standing still before t=0").
    init_obs = np.stack([norm.obs(e["obs"][0]) for e in train_eps]).astype(np.float32)

    def starts(n, reset_frac=0.0):
        o, ac, _ = W.get(rng.integers(0, len(W), n))
        oh, ah, an = o[:, :M].copy(), ac[:, :M - 1].copy(), ac[:, M - 1].copy()
        nr = int(round(reset_frac * n))
        if nr:
            oh[:nr] = init_obs[rng.integers(0, len(init_obs), nr)][:, None, :]
            ah[:nr] = 0.0; an[:nr] = 0.0
        return torch.from_numpy(oh).to(dev), torch.from_numpy(ah).to(dev), torch.from_numpy(an).to(dev)

    # reference scale of each penalty: mean u for one-step predictions on training data
    u_ref = {}
    with torch.no_grad():
        oh, ah, a_data = starts(8192)
        img.reset(oh, ah)
        mu, ls, r0 = img.step(a_data)
        for k in PENALTIES[1:4]:
            u_ref[k] = float(penalty(k, mu, ls).mean())
        u_ref["rew"] = float(r0.var(0, unbiased=False).mean())
        if a.penalty == "knn":
            u_ref["knn"] = knn.reference()
        if a.penalty == "knn_seq":
            u_ref["knn_seq"] = kseq.reference()
    scale = 1.0 if (a.raw or a.penalty == "none") else 1.0 / u_ref[a.penalty]
    # --step-ref: divide u at rollout step t by the mean u at the SAME step t when the recorded actions are
    # replayed through the model in the same rollout mode, so the penalty means "more uncertain than the
    # model normally is this far into a rollout" (removes growth that every rollout shares).
    scale_t = None
    if a.step_ref and a.penalty in ("epi", "ale", "pair", "rew") and not a.raw:
        H = a.horizon
        rs = np.random.default_rng(a.seed + 7)
        long_eps = [e for e in train_eps if len(e["act"]) >= M + H + 1]
        oo, aa = [], []
        for _ in range(2048):
            e = long_eps[rs.integers(len(long_eps))]; st = rs.integers(0, len(e["act"]) - (M + H) + 1)
            oo.append(np.clip(norm.obs(e["obs"][st:st + M]), -OBS_CLIP, OBS_CLIP)); aa.append(np.clip(e["act"][st:st + M - 1 + H], -1, 1))
        oo = torch.as_tensor(np.stack(oo), dtype=torch.float32, device=dev); aa = torch.as_tensor(np.stack(aa), dtype=torch.float32, device=dev)
        with torch.no_grad():
            img.reset(oo, aa[:, :M - 1]); ref = []
            for t in range(H):
                mu, ls, rr = img.step(aa[:, M - 1 + t])
                ref.append(float(rr.var(0, unbiased=False).mean() if a.penalty == "rew" else penalty(a.penalty, mu, ls).mean()))
        scale_t = torch.tensor([1.0 / max(v, 1e-8) for v in ref], device=dev)
        print(f"[policy] step-ref: u_ref step 1 / {H//2} / {H} = {ref[0]:.3g} / {ref[H//2-1]:.3g} / {ref[-1]:.3g}", flush=True)
    lam = 0.0 if a.penalty == "none" else a.lam
    print(f"[policy] env={kind} wm={a.wm} penalty={a.penalty} lam={lam} raw={a.raw} bc={a.bc_coef} "
          f"bc_ref={bc_ref:.2f} u_ref={u_ref} "
          f"dataset return={data_ret:.1f} (len {data_len:.0f}) dev={dev}", flush=True)

    D, A = ck["D"], ck["A"]
    ac = ActorCritic(D, A).to(dev)
    with torch.no_grad():
        ac.log_std.fill_(a.init_log_std)
    need_data = a.init_bc or a.bc_loss_coef > 0
    if need_data:
        data_o = torch.from_numpy(np.concatenate(
            [np.clip(norm.obs(e["obs"][:-1]), -OBS_CLIP, OBS_CLIP) for e in train_eps]).astype(np.float32)).to(dev)
        data_a = torch.from_numpy(np.clip(np.concatenate([e["act"] for e in train_eps]), -1, 1).astype(np.float32)).to(dev)
    if a.init_bc:
        bopt = torch.optim.Adam(ac.pi.parameters(), lr=1e-3)
        for _ in range(a.bc_pretrain_iters):
            j = torch.randint(0, len(data_o), (2048,), device=dev)
            bl = ((ac.pi(data_o[j]) - data_a[j]) ** 2).mean()
            bopt.zero_grad(set_to_none=True); bl.backward(); bopt.step()
        print(f"[policy] behaviour-cloning init done, final MSE {bl.item():.4f}", flush=True)
    opt = torch.optim.Adam(ac.parameters(), lr=a.lr)
    env = make_real_env(wa["train"])
    log, evals, t0 = [], [], time.time()
    H, B = a.horizon, a.batch

    n_it = max(a.iters, 1)            # iters=0: no training, just evaluate the (BC) initial policy
    for it in range(1, n_it + 1):
        # ---------------- imagined rollouts
        obs_b = torch.zeros(H, B, D, device=dev); act_b = torch.zeros(H, B, A, device=dev)
        logp_b = torch.zeros(H, B, device=dev); rew_b = torch.zeros(H, B, device=dev)
        val_b = torch.zeros(H + 1, B, device=dev); alive_b = torch.zeros(H, B, device=dev)
        done_b = torch.zeros(H, B, device=dev)
        r_model_sum = torch.zeros(B, device=dev); u_sum = 0.0; n_alive = 0.0; sat = 0.0; ue_sum = 0.0; bc_sum = 0.0
        rterm = 0.0; pterm = 0.0; bterm = 0.0
        with torch.no_grad():
            oh, ah, _ = starts(B, a.reset_frac)
            img.reset(oh, ah)
            buf = KnnSeq.init_buffer(oh, ah, a.seq_k) if kseq is not None else None
            o = img.cur.clamp(-OBS_CLIP, OBS_CLIP)
            alive = torch.ones(B, device=dev)
            for t in range(H):
                d = ac.dist(o); act = d.sample()
                obs_b[t], act_b[t], logp_b[t] = o, act, d.log_prob(act).sum(-1)
                val_b[t] = ac.value(o); alive_b[t] = alive
                mu, ls, r = img.step(act.clamp(-1, 1))
                r_real = r.mean(0) * r_std + r_mean if track is None else track.torch(img.cur * o_std + o_mean)
                ab = act.clamp(-1, 1)
                if a.penalty == "knn":
                    u = knn(o, ab)
                elif a.penalty == "knn_seq":
                    win = torch.cat([buf, torch.cat([o, ab], -1)[:, None]], 1); u = kseq(win); buf = win[:, 1:]
                elif a.penalty == "rew":
                    u = r.var(0, unbiased=False)
                else:
                    u = penalty(a.penalty, mu, ls)
                d_bc = bc.dist2(o, ab) / bc_ref if bc is not None else torch.zeros_like(u)
                sc = scale if scale_t is None else scale_t[t]
                rew_b[t] = (r_real / r_std - lam * sc * u - a.bc_coef * d_bc) * alive
                bc_sum += float((d_bc * alive).sum())
                rterm += float((r_real / r_std * alive).sum())
                pterm += float((lam * scale * u * alive).sum())
                bterm += float((a.bc_coef * d_bc * alive).sum())
                r_model_sum += r_real * alive
                u_sum += float((u * alive).sum()); n_alive += float(alive.sum())
                ue_sum += float((penalty("epi", mu, ls) * alive).sum())   # logged for every run
                sat += float(((ac.pi(o).abs() > 1).float().mean(-1) * alive).sum())
                term = terminated(kind, img.cur * o_std + o_mean).float()
                done_b[t] = term * alive
                alive = alive * (1 - term)
                o = img.cur
            val_b[H] = ac.value(o) * alive

            # GAE; steps after termination have alive=0 and are dropped from the loss
            adv = torch.zeros(H, B, device=dev); last = torch.zeros(B, device=dev)
            for t in reversed(range(H)):
                nonterm = 1 - done_b[t]
                delta = rew_b[t] + a.gamma * val_b[t + 1] * nonterm - val_b[t]
                last = delta + a.gamma * a.gae * nonterm * last
                adv[t] = last * alive_b[t]
            ret = adv + val_b[:H]

        # ---------------- PPO update
        m = alive_b.flatten() > 0
        O, Ac, LP, AD, RT = (x.flatten(0, 1)[m] for x in (obs_b, act_b, logp_b, adv, ret))
        AD = (AD - AD.mean()) / (AD.std() + 1e-8)
        N = O.shape[0]
        pol_w = 0.0 if it <= a.critic_warmup else 1.0
        for _ in range(a.epochs if a.iters > 0 else 0):
            perm = torch.randperm(N, device=dev)
            for s in range(0, N, a.minibatch):
                idx = perm[s:s + a.minibatch]
                d = ac.dist(O[idx]); lp = d.log_prob(Ac[idx]).sum(-1)
                ratio = (lp - LP[idx]).exp()
                pl = -torch.min(ratio * AD[idx], ratio.clamp(1 - a.clip, 1 + a.clip) * AD[idx]).mean()
                vl = ((ac.value(O[idx]) - RT[idx]) ** 2).mean()
                loss = pol_w * pl + 0.5 * vl
                if a.bc_loss_coef > 0 and pol_w > 0:
                    j = torch.randint(0, len(data_o), (len(idx),), device=dev)
                    loss = loss + a.bc_loss_coef * ((ac.pi(data_o[j]) - data_a[j]) ** 2).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(ac.parameters(), 1.0)
                opt.step()

        row = dict(it=it, img_reward_per_step=float(r_model_sum.sum() / n_alive),
                   img_alive_frac=float(alive_b.mean()), u_mean=u_sum / n_alive,
                   u_mean_rel=(u_sum / n_alive) / u_ref[a.penalty] if a.penalty != "none" else 0.0,
                   pi_std=float(ac.log_std.exp().mean()), act_saturated=sat / n_alive,
                   u_epi_rel=(ue_sum / n_alive) / u_ref["epi"], bc_d_rel=bc_sum / n_alive,
                   reward_term=rterm / n_alive, penalty_term=pterm / n_alive, bc_term=bterm / n_alive,
                   sec=time.time() - t0)
        if it % a.eval_every == 0 or it == n_it:
            ev = evaluate_real(ac, env, norm, dev, a.final_episodes if it == n_it else a.eval_episodes,
                               seed=10_000 + it, track=track)
            row.update(real_return=ev["ret_mean"], real_len=ev["len_mean"], real_reward_per_step=ev["per_step"])
            evals.append(dict(it=it, **ev))
        log.append(row)
        if it % 10 == 0 or "real_return" in row:
            print(json.dumps(row), flush=True)

    torch.save(dict(state=ac.state_dict(), args=vars(a), D=D, A=A), out / "policy.pt")
    (out / "policy_log.json").write_text(json.dumps(log))
    final = evals[-1]
    # u for the penalty kinds, measured on the final policy's imagined rollouts (diagnostic)
    result = dict(args=vars(a), wm_args=wa, env=kind, u_ref=u_ref, dataset_return=data_ret,
                  dataset_len=data_len, final_real=final, evals=evals,
                  final_img_reward_per_step=log[-1]["img_reward_per_step"], final_u_mean_rel=log[-1]["u_mean_rel"],
                  final_act_saturated=log[-1]["act_saturated"], final_u_epi_rel=log[-1]["u_epi_rel"], final_bc_d_rel=log[-1]["bc_d_rel"],
                  final_reward_term=log[-1]["reward_term"], final_penalty_term=log[-1]["penalty_term"],
                  final_bc_term=log[-1]["bc_term"],
                  exploitation_gap=log[-1]["img_reward_per_step"] - final["per_step"])
    (out / "result.json").write_text(json.dumps(result, indent=1))
    print(f"[done] real return {final['ret_mean']:.1f} ± {final['ret_std']:.1f} (dataset {data_ret:.1f}); "
          f"imagined/real reward per step {log[-1]['img_reward_per_step']:.3f}/{final['per_step']:.3f}",
          flush=True)


if __name__ == "__main__":
    main()
