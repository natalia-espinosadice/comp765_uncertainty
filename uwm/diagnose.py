"""What does the uncertainty miss? Long paired rollouts of trained policies (CPU).

From 32 recorded mid-episode states, each policy runs T steps (default 300) inside the world model and in the
real simulator from the same state. Per policy it records

  falls        real fall rate and step, model-predicted fall rate and step, and how many real falls the model
               predicts within +-20 steps ("does the model see the fall coming?")
  u_before     uncertainty (paper's signal) in the 20 steps before each real fall vs the first 20 steps of the
               same imagined rollout and vs recorded data ("does the uncertainty rise before the fall?")
  reward       predicted vs real reward per step over steps 1-50 (training horizon) and 51-T (beyond it),
               under the run's own reward function
  dim_err      the imagined rollout's error per observation dimension at steps 10 / 25 / 50

and, by replaying the policy's REAL trajectories through the model with the real actions (so model and
reality see the same actions; only the model's prediction differs):

  cov_*        coverage on the policy's own trajectories: share of per-dimension errors inside +-1 sigma
               (epistemic only, and epistemic + aleatoric), at k = 1, 10, 25, 50 steps ahead. Honest = 68%.
  rho_err      Spearman correlation between the paper's uncertainty and the squared error, across windows
               at a fixed step k (does u rank WHICH predictions are wrong, on the policy's own states?)
  dim_err_rep / dim_sig_rep   per-dimension |error| and epistemic std at k = 10 / 25 / 50 (which dimensions are
               wrong, and does the uncertainty point at them?)
  fall_auroc   can the uncertainty warn before a real fall? AUROC of a score computed at real state t for the
               label "the robot falls within the next w steps" (w = 10, 20, 50). Scores: epi1 (paper's u,
               one step ahead), epi10 (mean over 10 steps ahead), knn (distance of (state, action) to the data)
  step_rank    riskier vs safer action at the same state: at 16 real states, 8 actions (the policy's, plus
               perturbations of growing size) are each run for 10 steps in reality and in the model; Spearman
               between the model's uncertainty and its error across the 8 actions, averaged over states
               (for epi and knn)

It also stores visited states (real and imagined, every 5th step, with a 'within 50 steps of a fall' flag)
for the coverage map (uwm.coverage_map).

python -m uwm.diagnose --runs $SCRATCH/final/policies --wm-root $SCRATCH/uwm_runs --out $SCRATCH/final/diag \
    --chunk 0 --nchunks 12
python -m uwm.diagnose --summarize $SCRATCH/final/diag
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from .analyze_policies import WM
from .envs import names
from .model import uncertainty
from .policy import ActorCritic, Imagination, KnnSupport, terminated

KEEP = r"_s\d$"
K, CHECK = 32, (10, 25, 50)
COV_K = (1, 10, 25, 50)
FALL_W = (10, 20, 50)


def _auroc(y, s):
    y = np.asarray(y); s = np.asarray(s)
    ok = np.isfinite(s)
    y, s = y[ok], s[ok]
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else np.nan


@torch.no_grad()
def replay_windows(wm, seqs, H, stride):
    """seqs: list of (obs_norm [M+L+1, D], act [M-1+L, A]) = recorded history + real trajectory of length L.
    Windows start at real step t (t = 0, stride, ...) with t + H <= L. Returns per-window arrays."""
    M = wm.M
    O, A_, meta = [], [], []
    for i, (o, a) in enumerate(seqs):
        L = len(o) - M
        for t in range(0, L - H + 1, stride):
            O.append(o[t:t + M + H]); A_.append(a[t:t + M - 1 + H]); meta.append((i, t))
    if not O:
        return None
    O, A_ = torch.as_tensor(np.stack(O)), torch.as_tensor(np.stack(A_))
    out = dict(err=[], epi=[], ale=[], u=[])
    for s in range(0, len(O), 512):
        o, a = O[s:s + 512], A_[s:s + 512]
        mu, ls, _ = wm.model.rollout(o[:, :M], a, H)
        y = o[:, M:M + H]; m = mu.mean(0)
        epi, ale = uncertainty(mu, ls)
        out["err"].append((y - m).numpy()); out["epi"].append(epi.numpy()); out["ale"].append(ale.numpy())
        out["u"].append(epi.sum(-1).numpy())
    out = {k: np.concatenate(v) for k, v in out.items()}
    out["meta"] = np.array(meta)
    return out


@torch.no_grad()
def diagnose(run: Path, wm: WM, T: int, knn: KnnSupport, state_dir: Path | None):
    r = json.loads((run / "result.json").read_text()); pa = r["args"]
    ck = torch.load(run / "policy.pt", map_location="cpu", weights_only=False)
    ac = ActorCritic(ck["D"], ck["A"]); ac.load_state_dict(ck["state"]); ac.eval()
    fb = pa.get("rollout", "model"); wm.model.feedback = fb if fb != "model" else wm.args["feedback"]
    rk = pa.get("reward", "env")
    M, kind = wm.M, wm.kind
    std, mean = wm.o_std, wm.o_mean
    pol = lambda o: ac.pi(o).clamp(-1, 1)
    u_data = wm.u_data_mode(wm.model.feedback)
    # ---------------- model
    img = Imagination(wm.model); img.reset(wm.o[:K, :M], wm.a[:K, :M - 1])
    p_obs = torch.zeros(T, K, std.shape[0]); p_rew = torch.zeros(T, K); p_u = torch.zeros(T, K)
    m_fall = np.full(K, -1); alive = torch.ones(K, dtype=torch.bool)
    for t in range(T):
        prev = img.cur; a_ = pol(prev)
        mu, _, rp = img.step(a_)
        p_obs[t] = img.cur; p_rew[t] = wm.pred_reward(rk, prev, img.cur, rp, a_); p_u[t] = mu.var(0, unbiased=False).sum(-1)
        term = terminated(kind, img.cur * std + mean) & alive
        m_fall[term.numpy()] = t; alive &= ~term
    # ---------------- reality (also keep the full simulator state for the step-ranking test)
    D = std.shape[0]
    r_obs = np.full((T, K, D), np.nan, np.float32); r_rew = np.zeros((T, K)); r_fall = np.full(K, -1)
    seqs, sim_states = [], []
    for i in range(K):
        wm.env.reset(seed=i); o = wm.set_state(wm.raw_start(i))
        on, acts, sims = [], [], []
        for t in range(T):
            u_ = wm.env.unwrapped
            sims.append((u_.data.qpos.copy(), u_.data.qvel.copy(), o.copy()))
            a = pol(wm.on(o)).numpy()
            o, rw, term, _, _ = wm.env.step(a)
            r_obs[t, i] = wm.on(o).numpy(); r_rew[t, i] = wm.real_reward(rk, o, rw)
            on.append(r_obs[t, i]); acts.append(a)
            if term:
                r_fall[i] = t; break
        hist_o = wm.o[i, :M].numpy(); hist_a = wm.a[i, :M - 1].numpy()
        seqs.append((np.concatenate([hist_o, np.array(on)]), np.concatenate([hist_a, np.array(acts, np.float32)])))
        sim_states.append(sims)
    rf = r_fall >= 0
    seen = [(m_fall[i] >= 0 and abs(m_fall[i] - r_fall[i]) <= 20) for i in np.where(rf)[0]]
    u_before, u_early = [], []
    for i in np.where(rf & (r_fall >= 40))[0]:
        f = r_fall[i]; u_before.append(float(p_u[f - 20:f, i].mean())); u_early.append(float(p_u[:20, i].mean()))
    ralive = np.array([[t < (r_fall[i] if r_fall[i] >= 0 else T) for i in range(K)] for t in range(T)])

    def per_step(x, a, b):
        m = ralive[a:b]; return float((x[a:b] * m).sum() / max(m.sum(), 1))
    dim_err = {}
    for k in CHECK:
        if k > T:
            continue
        ok = ralive[k - 1] & ~((m_fall >= 0) & (m_fall < k))
        if ok.sum():
            dim_err[str(k)] = np.abs(p_obs[k - 1].numpy()[ok] - r_obs[k - 1][ok]).mean(0).tolist()

    out = dict(run=run.name, env=kind, wm=Path(pa["wm"]).name, penalty=pa["penalty"], lam=pa["lam"], raw=pa.get("raw", False),
               rollout=pa.get("rollout", "model"), reward=rk, horizon=pa.get("horizon", 50), iters=pa.get("iters"),
               init_bc=pa.get("init_bc", False), seed=pa["seed"], T=T,
               real_fall_rate=float(rf.mean()), model_fall_rate=float((m_fall >= 0).mean()),
               real_fall_step=float(r_fall[rf].mean()) if rf.any() else np.nan,
               model_fall_step=float(m_fall[m_fall >= 0].mean()) if (m_fall >= 0).any() else np.nan,
               falls_seen=float(np.mean(seen)) if seen else np.nan,
               u_before_fall_vs_early=float(np.mean(u_before) / max(np.mean(u_early), 1e-12)) if u_before else np.nan,
               u_before_fall_vs_data=float(np.mean(u_before) / u_data) if u_before else np.nan,
               pred_1_50=per_step(p_rew.numpy(), 0, 50), real_1_50=per_step(r_rew, 0, 50),
               pred_51_T=per_step(p_rew.numpy(), 50, T), real_51_T=per_step(r_rew, 50, T),
               dim_err=dim_err)

    # ---------------- replay of the real trajectories: coverage and ranking on the policy's own states
    rep = replay_windows(wm, seqs, 50, 25)
    if rep is not None:
        sd_epi = np.sqrt(np.maximum(rep["epi"], 1e-12)); sd_tot = np.sqrt(rep["epi"] + rep["ale"])
        ae = np.abs(rep["err"])
        for k in COV_K:
            out[f"cov_epi@{k}"] = float((ae[:, k - 1] <= sd_epi[:, k - 1]).mean())
            out[f"cov_tot@{k}"] = float((ae[:, k - 1] <= sd_tot[:, k - 1]).mean())
            e2 = (rep["err"][:, k - 1] ** 2).mean(-1)
            out[f"rho_err@{k}"] = float(spearmanr(rep["u"][:, k - 1], e2)[0]) if len(e2) > 3 else np.nan
            out[f"rmse@{k}"] = float(np.sqrt(e2.mean()))
            out[f"sd_epi@{k}"] = float(np.sqrt(rep["epi"][:, k - 1].mean(-1)).mean())
        out["n_rep_windows"] = int(len(ae))
        out["dim_err_rep"] = {str(k): ae[:, k - 1].mean(0).tolist() for k in CHECK}
        out["dim_sig_rep"] = {str(k): sd_epi[:, k - 1].mean(0).tolist() for k in CHECK}
    # ---------------- fall warning
    fw = replay_windows(wm, seqs, 10, 5)
    if fw is not None and rf.any():
        i_, t_ = fw["meta"][:, 0], fw["meta"][:, 1]
        st = torch.as_tensor(np.stack([seqs[i][0][M - 1 + t] for i, t in zip(i_, t_)]))
        at = torch.as_tensor(np.stack([seqs[i][1][M - 1 + t] for i, t in zip(i_, t_)]))
        score = dict(epi1=fw["u"][:, 0], epi10=fw["u"].mean(1), knn=knn(st, at).numpy())
        for w in FALL_W:
            y = np.array([(r_fall[i] >= 0) and (r_fall[i] - t <= w) for i, t in zip(i_, t_)])
            out[f"fall_pos@{w}"] = float(y.mean())
            for s_, v in score.items():
                out[f"fall_auroc_{s_}@{w}"] = _auroc(y, v)
    # ---------------- riskier vs safer action at the same state
    rs = np.random.default_rng(0); rho_e, rho_k = [], []
    cand_ok = [(i, t) for i in range(K) for t in range(M, len(sim_states[i]) - 12, 40)]
    for (i, t) in [cand_ok[j] for j in rs.permutation(len(cand_ok))[:16]]:
        qpos, qvel, o0 = sim_states[i][t]
        A = wm.a.shape[-1]; dirs = rs.standard_normal(A); dirs /= np.linalg.norm(dirs) / np.sqrt(A)
        errs, us, ks = [], [], []
        for mag in (0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5):
            wm.env.unwrapped.set_state(qpos, qvel); o = o0.copy(); ob, ab = [], []
            for k in range(10):
                a = np.clip(pol(wm.on(o)).numpy() + mag * dirs, -1, 1).astype(np.float32)   # same push every step
                o, _, term, _, _ = wm.env.step(a); ob.append(wm.on(o).numpy()); ab.append(a)
                if term:
                    break
            if len(ob) < 10:
                continue
            ho, ha = seqs[i]
            o_in = torch.as_tensor(np.concatenate([ho[t:t + M], np.array(ob)]))[None]
            a_in = torch.as_tensor(np.concatenate([ha[t:t + M - 1], np.array(ab)]))[None]
            mu, ls, _ = wm.model.rollout(o_in[:, :M], a_in, 10)
            errs.append(float(((mu.mean(0)[0, -1] - o_in[0, M + 9]) ** 2).mean()))
            us.append(float(mu.var(0, unbiased=False).sum(-1).mean()))
            ks.append(float(knn(o_in[:, M - 1], a_in[:, M - 1])[0]))
        if len(errs) >= 4:
            rho_e.append(spearmanr(us, errs)[0]); rho_k.append(spearmanr(ks, errs)[0])
    out["step_rank_epi"] = float(np.nanmean(rho_e)) if rho_e else np.nan
    out["step_rank_knn"] = float(np.nanmean(rho_k)) if rho_k else np.nan
    out["step_rank_n"] = len(rho_e)
    # ---------------- visited states for the coverage map
    if state_dir is not None:
        real, pre = [], []
        for i in range(K):
            L = len(seqs[i][0]) - M
            for t in range(0, L, 5):
                real.append(seqs[i][0][M + t]); pre.append(bool(rf[i] and r_fall[i] - t <= 50))
        imag = p_obs[::5].reshape(-1, D).numpy()
        np.savez_compressed(state_dir / f"{run.name}.npz", real=np.array(real, np.float32), real_prefall=np.array(pre),
                            imag=imag.astype(np.float32))
    return out


def summarize(d: Path, csv: str = "diagnose.csv"):
    import pandas as pd
    rows = [json.loads(l) for f in sorted(d.glob("*.jsonl")) for l in f.read_text().splitlines() if l]
    rows = [r for r in rows if "error" not in r]
    df = pd.DataFrame(rows).drop_duplicates("run")
    df["setting"] = np.where(df.penalty == "none", "no penalty",
                             np.where(df.raw, "paper (unscaled)", df.penalty + " λ=" + df.lam.astype(str)))
    cols = ["real_fall_rate", "model_fall_rate", "real_fall_step", "model_fall_step", "falls_seen",
            "u_before_fall_vs_early", "u_before_fall_vs_data", "pred_1_50", "real_1_50", "pred_51_T", "real_51_T"]
    new = [c for c in df.columns if c.startswith(("cov_", "rho_err", "fall_auroc", "step_rank_")) and c != "step_rank_n"]
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 80)
    print(f"{len(df)} policies, {df['T'].iloc[0]}-step paired rollouts from 32 recorded states each\n")
    print(df.groupby(["env", "setting"])[cols].mean().round(2).to_string())
    if new:
        print("\nOn the policies' own real trajectories (coverage: honest = 0.68; AUROC: 0.5 = no warning):")
        print(df.groupby("env")[sorted(new)].mean().round(2).T.to_string())
    print("\nWhich part of the state is the model wrong about? Mean |error| (normalised units), top 5 dims")
    for env, g in df.groupby("env"):
        D = len(next(iter(g.dim_err.iloc[0].values()))) if g.dim_err.iloc[0] else 0
        nm = names(env, D)
        for k in ("10", "25", "50"):
            e = [r[k] for r in g.dim_err if k in r]
            if not e:
                continue
            e = np.nanmean(e, 0); top = np.argsort(e)[::-1][:5]
            line = f"  {env:12s} step {k:>2}: " + ", ".join(f"{nm[j]} {e[j]:.2f}" for j in top)
            if "dim_sig_rep" in g:
                er = np.nanmean([r[k] for r in g.dim_err_rep if isinstance(r, dict)], 0)
                sg = np.nanmean([r[k] for r in g.dim_sig_rep if isinstance(r, dict)], 0)
                ratio = er / np.maximum(sg, 1e-9); worst = np.argsort(ratio)[::-1][:3]
                line += " | error / epistemic std worst: " + ", ".join(f"{nm[j]} x{ratio[j]:.0f}" for j in worst)
            print(line)
    df.drop(columns=[c for c in ("dim_err", "dim_err_rep", "dim_sig_rep") if c in df]).to_csv(csv, index=False)
    dims = df[["run", "env"] + [c for c in ("dim_err", "dim_err_rep", "dim_sig_rep") if c in df]]
    dims.to_json(csv.replace(".csv", "_dims.json"), orient="records")
    print(f"\n-> {csv}")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--runs"); p.add_argument("--wm-root"); p.add_argument("--out")
    p.add_argument("--T", type=int, default=300); p.add_argument("--tag", default="", help="prefix of this submission's chunk files"); p.add_argument("--filter", default=KEEP)
    p.add_argument("--chunk", type=int, default=0); p.add_argument("--nchunks", type=int, default=1)
    p.add_argument("--no-states", action="store_true")
    p.add_argument("--list", default="", help="file with run names (one per line): only these")
    p.add_argument("--summarize"); p.add_argument("--csv", default="diagnose.csv")
    a = p.parse_args(argv)
    if a.summarize:
        return summarize(Path(a.summarize), a.csv)
    runs = sorted((d for root in a.runs.split(",") for d in Path(root).iterdir()
                   if (d / "policy.pt").exists() and re.search(a.filter, d.name)),
                  key=lambda d: (json.loads((d / "result.json").read_text())["args"]["wm"], d.name))
    if a.list:
        keep = set(Path(a.list).read_text().split())
        runs = [d for d in runs if d.name in keep]
    per = -(-len(runs) // a.nchunks); mine = runs[a.chunk * per:(a.chunk + 1) * per]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); fout = out / f"{a.tag}chunk{a.chunk:03d}.jsonl"
    sdir = None if a.no_states else out / "states"
    if sdir is not None:
        sdir.mkdir(exist_ok=True)
    done = {json.loads(l)["run"] for g in out.glob("*.jsonl") for l in g.read_text().splitlines() if l}  # any chunk
    cache = {}
    with open(fout, "a") as f:
        for run in mine:
            if run.name in done:
                continue
            wmname = Path(json.loads((run / "result.json").read_text())["args"]["wm"]).name
            if wmname not in cache:
                cache.clear(); w = WM(Path(a.wm_root) / wmname)
                cache[wmname] = (w, KnnSupport(w.train_eps, w.norm, torch.device("cpu")))
            w, knn = cache[wmname]
            try:
                row = diagnose(run, w, a.T, knn, sdir)
            except Exception as ex:
                import traceback; traceback.print_exc()
                row = dict(run=run.name, error=repr(ex))
            f.write(json.dumps(row) + "\n"); f.flush()
            print({k: v for k, v in row.items() if not k.startswith("dim_")}, flush=True)


if __name__ == "__main__":
    main()
