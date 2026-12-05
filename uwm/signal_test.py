"""Which uncertainty signal actually tracks the model's error on trained policies? (CPU)

For every trained policy and 32 dataset start states it runs the policy for H steps
  * in the world model (as in training) -> predicted reward, and candidate uncertainty signals
  * in the real env from the same state -> real reward
and records, per start, the model's over-prediction (pred - real reward per step) next to:
  epi     paper: variance of the heads' means (mean feedback, as trained)
  pair    largest distance between two heads
  ale     largest predicted std (MOPO)
  member  variance of the heads when each head rolls out on its own predictions
  knn     distance of the model's input (state, action) to the nearest dataset (state, action)
  knn_s   same, state only
  seq4    distance of the last 4 (state, action) pairs, together, to the nearest 4-step stretch of data
  seq8    same with 8 steps
  rew_epi variance of the heads' predicted reward (per step)
  ret_mem variance across heads of the H-step predicted return, each head rolling out on its own
          predictions (trajectory-level: one number per start)
All signals are averaged over the H steps and divided by their value on dataset trajectories.

python -m uwm.signal_test --runs $SCRATCH/uwm_policy,$SCRATCH/uwm_policy_bconly --wm-root $SCRATCH/uwm_runs \
    --out $SCRATCH/uwm_signal --chunk 0 --nchunks 24
python -m uwm.signal_test --summarize $SCRATCH/uwm_signal
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch

from .analyze_policies import H, WM
from .data import load_source, split_episodes
from .policy import OBS_CLIP, ActorCritic, Imagination, KnnSeq, KnnSupport, penalty, terminated

SIGNALS = ("epi", "pair", "ale", "member", "knn", "knn_s", "seq4", "seq8", "rew_epi", "ret_mem", "oracle")
# oracle: the model's TRUE error (imagined vs real state, same start, same policy) -- the best any uncertainty
# signal could do; computed after the real rollout, not available during training
PAPER = "epi"
K = 32


class WMS(WM):
    def __init__(self, path):
        super().__init__(path)
        eps = load_source(self.args["train"], None, seed=self.args["seed"])
        tr, _ = split_episodes(eps, self.args["test_frac"], seed=12345)
        self.knn = KnnSupport(tr, self.norm, torch.device("cpu"))
        self.seq = {k: KnnSeq(tr, self.norm, torch.device("cpu"), k=k) for k in (4, 8)}
        self.ref = None
        self.ref = self.signals(lambda o: None)      # dataset actions -> reference values

    @torch.no_grad()
    def signals(self, pol, reward="env"):
        """pol(o_norm) -> action [K, A], or None to replay the dataset actions. Returns per-start arrays."""
        M = self.M
        out = {s: torch.zeros(K) for s in SIGNALS}
        pred = torch.zeros(K); alive = torch.ones(K); n = torch.zeros(K)
        o_std = torch.as_tensor(self.norm.std); o_mean = torch.as_tensor(self.norm.mean)
        fb0 = self.model.feedback
        img = Imagination(self.model); img.reset(self.o[:K, :M], self.a[:K, :M - 1])
        self.model.feedback = "member"
        imm = Imagination(self.model); imm.reset(self.o[:K, :M], self.a[:K, :M - 1])
        self.model.feedback = fb0
        buf = {k: KnnSeq.init_buffer(self.o[:K, :M], self.a[:K, :M - 1], k) for k in self.seq}
        rm = torch.zeros(self.model.E, K)
        traj = torch.zeros(H, K, self.o.shape[-1]); alive_t = torch.zeros(H, K)
        for k in range(H):
            o = img.cur
            a = self.a[:K, M - 1 + k] if pol(o) is None else pol(o)
            mu, ls, rp = img.step(a)
            traj[k] = img.cur; alive_t[k] = alive
            self.model.feedback = "member"; mm, _, rm_k = imm.step(a); self.model.feedback = fb0
            rm += rm_k * alive
            seqv = {}
            for kk in self.seq:
                win = torch.cat([buf[kk], torch.cat([o, a], -1)[:, None]], 1)
                seqv[kk] = self.seq[kk](win); buf[kk] = win[:, 1:]
            vals = dict(epi=penalty("epi", mu, ls), pair=penalty("pair", mu, ls), ale=penalty("ale", mu, ls),
                        member=mm.var(0, unbiased=False).sum(-1),
                        knn=self.knn(o, a), knn_s=self.knn(o, None), seq4=seqv[4], seq8=seqv[8],
                        rew_epi=rp.var(0, unbiased=False), ret_mem=torch.zeros(K), oracle=torch.zeros(K))
            for s in SIGNALS:
                out[s] += vals[s] * alive
            pred += self.pred_reward(reward, o, img.cur, rp, a) * alive; n += alive
            alive = alive * (1 - terminated(self.kind, img.cur * o_std + o_mean).float())
        out["ret_mem"] = rm.var(0, unbiased=False) * n       # trajectory-level; the / n below undoes * n
        if self.ref is None:                                  # dataset pass: oracle = error vs the recorded states
            y = self.o[:K, M:M + H].transpose(0, 1)
            out["oracle"] = (((traj - y) ** 2).mean(-1) * alive_t).sum(0)
        res = {s: (out[s] / n).numpy() for s in SIGNALS}
        if self.ref is not None:
            res = {s: res[s] / self.ref[s] for s in SIGNALS if s != "oracle"}
        else:
            res = {s: float(res[s].mean()) for s in SIGNALS}
        res["pred"] = (pred / H).numpy() if self.ref is not None else None
        res["traj"], res["alive"] = traj, alive_t
        return res


@torch.no_grad()
def analyse(run: Path, wm: WMS):
    r = json.loads((run / "result.json").read_text()); pa = r["args"]
    ck = torch.load(run / "policy.pt", map_location="cpu", weights_only=False)
    ac = ActorCritic(ck["D"], ck["A"]); ac.load_state_dict(ck["state"]); ac.eval()
    wm.model.feedback = wm.args["feedback"]
    rk = pa.get("reward", "env")
    pol = lambda o: ac.pi(o).clamp(-1, 1)
    sig = wm.signals(pol, rk)
    real, orc = [], []
    for i in range(K):
        wm.env.reset(seed=i); o = wm.set_state(wm.raw_start(i)); R = 0.0; e2 = []
        for k in range(H):
            o, rw, term, _, _ = wm.env.step(pol(wm.on(o)).numpy()); R += wm.real_reward(rk, o, rw)
            if sig["alive"][k, i] > 0:
                e2.append(float(((sig["traj"][k, i] - wm.on(o)) ** 2).mean()))
            if term:
                break
        real.append(R / H); orc.append(np.mean(e2) / wm.ref["oracle"] if e2 else np.nan)
    real = np.array(real); sig["oracle"] = np.array(orc)
    row = dict(run=run.name, env=wm.kind, wm=Path(pa["wm"]).name, penalty=pa["penalty"], lam=pa["lam"], reward=rk,
               rollout=pa.get("rollout", "model"), real_pct=100 * r["final_real"]["ret_mean"] / r["dataset_return"],
               raw=pa.get("raw", False), bc_coef=pa.get("bc_coef", 0.0), init_bc=pa.get("init_bc", False),
               iters=pa.get("iters"), seed=pa["seed"], real_return=r["final_real"]["ret_mean"],
               dataset_return=r["dataset_return"], pred=sig["pred"].tolist(), real=real.tolist())
    for s in SIGNALS:
        row[s] = sig[s].tolist()
    return row


def _rank(x):
    from scipy.stats import rankdata
    return rankdata(x)


def _rho(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float); ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return np.nan
    rx, ry = _rank(x[ok]), _rank(y[ok])
    return float(np.corrcoef(rx, ry)[0, 1])


def summarize(d: Path, n_boot: int = 1000, prefix: str = "signal"):
    """Correlation of each signal with the model's over-prediction, with 95% bootstrap intervals
    (resampling whole policies), and the difference to the paper's signal (same resamples)."""
    import pandas as pd
    rows = [json.loads(l) for f in sorted(d.glob("*.jsonl")) for l in f.read_text().splitlines() if l]
    rows = [r for r in rows if "error" not in r]
    df = pd.DataFrame(rows).drop_duplicates("run", keep="last").reset_index(drop=True)
    df["over"] = [float(np.mean(np.array(p) - np.array(q))) for p, q in zip(df.pred, df.real)]
    for s_ in SIGNALS:
        df[s_ + "_mean"] = [float(np.nanmean(x)) for x in df[s_]]
    print(f"{len(df)} policies, {n_boot} bootstrap resamples of policies\n")
    rng = np.random.default_rng(0)
    lines = []
    for env, g in df.groupby("env"):
        g = g.reset_index(drop=True); P = len(g)
        over_s = [np.array(p) - np.array(q) for p, q in zip(g.pred, g.real)]
        sig_s = {s_: [np.array(x) for x in g[s_]] for s_ in SIGNALS}
        pol_over = g.over.values
        idxs = [rng.integers(0, P, P) for _ in range(n_boot)]
        def stats(s_, idx):
            pv = g[s_ + "_mean"].values[idx]
            vs = np.concatenate([sig_s[s_][i] for i in idx]); os_ = np.concatenate([over_s[i] for i in idx])
            return _rho(pv, pol_over[idx]), _rho(vs, os_)
        full = {s_: stats(s_, np.arange(P)) for s_ in SIGNALS}
        boot = {s_: np.array([stats(s_, i) for i in idxs]) for s_ in SIGNALS}
        bc = (g.iters == 0).values; knn_tr = (g.penalty == "knn").values
        worst = pol_over >= np.quantile(pol_over, 0.9)
        for s_ in SIGNALS:
            dpol = boot[s_][:, 0] - boot[PAPER][:, 0]; dst = boot[s_][:, 1] - boot[PAPER][:, 1]
            pv = g[s_ + "_mean"].values
            lines.append(dict(
                env=env, signal=s_, n_policies=P,
                rho_pol=full[s_][0], rho_pol_lo=np.quantile(boot[s_][:, 0], .025), rho_pol_hi=np.quantile(boot[s_][:, 0], .975),
                rho_start=full[s_][1], rho_start_lo=np.quantile(boot[s_][:, 1], .025), rho_start_hi=np.quantile(boot[s_][:, 1], .975),
                d_pol_vs_paper=full[s_][0] - full[PAPER][0], d_pol_lo=np.quantile(dpol, .025), d_pol_hi=np.quantile(dpol, .975),
                p_pol_better=float((dpol > 0).mean()),
                d_start_vs_paper=full[s_][1] - full[PAPER][1], d_start_lo=np.quantile(dst, .025), d_start_hi=np.quantile(dst, .975),
                p_start_better=float((dst > 0).mean()),
                u_bc_copy=pv[bc].mean() if bc.any() else np.nan, u_trained_median=np.median(pv[~bc]),
                u_worst10pct=pv[worst].mean(), u_knn_trained=pv[knn_tr].mean() if knn_tr.any() else np.nan,
                rho_score=_rho(pv, g.real_pct.values) if "real_pct" in g else np.nan,
                over_bc_copy=pol_over[bc].mean() if bc.any() else np.nan, over_worst10pct=pol_over[worst].mean(),
                over_knn_trained=pol_over[knn_tr].mean() if knn_tr.any() else np.nan))
    out = pd.DataFrame(lines)
    pd.set_option("display.width", 250)
    show = out[["env", "signal", "rho_pol", "rho_pol_lo", "rho_pol_hi", "d_pol_vs_paper", "p_pol_better",
                "rho_start", "rho_start_lo", "rho_start_hi", "p_start_better", "rho_score",
                "u_bc_copy", "u_trained_median", "u_knn_trained", "u_worst10pct"]]
    print("rho = Spearman correlation of the signal with the model's over-prediction (predicted - real reward/step)")
    print("_pol: per-policy means; _start: every (policy, start) pair; [lo, hi] 95% bootstrap interval;")
    print("p_better: fraction of resamples where the signal beats the paper's (epi); u_*: signal / its value on data")
    print("rho_score: Spearman of the policy's mean signal with its real score (negative = lower signal, better robot)")
    print("oracle = the model's true state error (upper bound for any signal)\n")
    print(show.round(2).to_string(index=False))
    print("\nover-prediction (reward/step): copy, knn-trained, worst 10%:")
    print(out.drop_duplicates("env")[["env", "over_bc_copy", "over_knn_trained", "over_worst10pct"]].round(2).to_string(index=False))
    out.to_csv(f"{prefix}_test.csv", index=False)
    df.drop(columns=["pred", "real", *SIGNALS]).to_csv(f"{prefix}_runs.csv", index=False)
    print(f"\n-> {prefix}_test.csv (all columns), {prefix}_runs.csv (one row per policy)")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--runs"); p.add_argument("--wm-root"); p.add_argument("--out")
    p.add_argument("--chunk", type=int, default=0); p.add_argument("--nchunks", type=int, default=1)
    p.add_argument("--tag", default="", help="prefix of this submission's chunk files"); p.add_argument("--filter", default=""); p.add_argument("--summarize"); p.add_argument("--prefix", default="signal")
    a = p.parse_args(argv)
    if a.summarize:
        return summarize(Path(a.summarize), prefix=a.prefix)
    runs = [d for root in a.runs.split(",") for d in Path(root).iterdir()
            if (d / "result.json").exists() and (d / "policy.pt").exists() and re.search(a.filter, d.name)]
    runs = sorted(runs, key=lambda d: (json.loads((d / "result.json").read_text())["args"]["wm"], d.name))
    per = -(-len(runs) // a.nchunks)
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
                cache.clear(); cache[wmname] = WMS(Path(a.wm_root) / wmname)
            try:
                row = analyse(run, cache[wmname])
            except Exception as ex:
                row = dict(run=run.name, error=repr(ex))
            f.write(json.dumps(row) + "\n"); f.flush()
            if "error" in row:
                print(row, flush=True)
            else:
                ov = np.mean(np.array(row["pred"]) - np.array(row["real"]))
                print(run.name, "over-pred", round(ov, 2), {s: round(float(np.mean(row[s])), 2) for s in SIGNALS}, flush=True)


if __name__ == "__main__":
    main()
