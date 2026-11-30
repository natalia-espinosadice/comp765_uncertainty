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
from .policy import OBS_CLIP, ActorCritic, Imagination, KnnSupport, penalty, terminated

SIGNALS = ("epi", "pair", "ale", "member", "knn", "knn_s")
K = 32


class WMS(WM):
    def __init__(self, path):
        super().__init__(path)
        eps = load_source(self.args["train"], None, seed=self.args["seed"])
        tr, _ = split_episodes(eps, self.args["test_frac"], seed=12345)
        self.knn = KnnSupport(tr, self.norm, torch.device("cpu"))
        self.ref = None
        self.ref = self.signals(lambda o: None)      # dataset actions -> reference values

    @torch.no_grad()
    def signals(self, pol):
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
        acts = []
        for k in range(H):
            o = img.cur
            a = self.a[:K, M - 1 + k] if pol(o) is None else pol(o)
            acts.append(a)
            mu, ls, rp = img.step(a)
            self.model.feedback = "member"; mm, _, _ = imm.step(a); self.model.feedback = fb0
            vals = dict(epi=penalty("epi", mu, ls), pair=penalty("pair", mu, ls), ale=penalty("ale", mu, ls),
                        member=mm.var(0, unbiased=False).sum(-1),
                        knn=self.knn(o, a), knn_s=self.knn(o, None))
            for s in SIGNALS:
                out[s] += vals[s] * alive
            pred += self.rs(rp.mean(0)) * alive; n += alive
            alive = alive * (1 - terminated(self.kind, img.cur * o_std + o_mean).float())
        res = {s: (out[s] / n).numpy() for s in SIGNALS}
        if self.ref is not None:
            res = {s: res[s] / self.ref[s] for s in SIGNALS}
        else:
            res = {s: float(res[s].mean()) for s in SIGNALS}
        res["pred"] = (pred / H).numpy() if self.ref is not None else None
        return res


@torch.no_grad()
def analyse(run: Path, wm: WMS):
    r = json.loads((run / "result.json").read_text()); pa = r["args"]
    ck = torch.load(run / "policy.pt", map_location="cpu", weights_only=False)
    ac = ActorCritic(ck["D"], ck["A"]); ac.load_state_dict(ck["state"]); ac.eval()
    wm.model.feedback = wm.args["feedback"]
    pol = lambda o: ac.pi(o).clamp(-1, 1)
    sig = wm.signals(pol)
    real = []
    for i in range(K):
        wm.env.reset(seed=i); o = wm.set_state(wm.raw_start(i)); R = 0.0
        for k in range(H):
            o, rw, term, _, _ = wm.env.step(pol(wm.on(o)).numpy()); R += rw
            if term:
                break
        real.append(R / H)
    real = np.array(real)
    row = dict(run=run.name, env=wm.kind, wm=Path(pa["wm"]).name, penalty=pa["penalty"], lam=pa["lam"],
               raw=pa.get("raw", False), bc_coef=pa.get("bc_coef", 0.0), init_bc=pa.get("init_bc", False),
               iters=pa.get("iters"), seed=pa["seed"], real_return=r["final_real"]["ret_mean"],
               dataset_return=r["dataset_return"], pred=sig["pred"].tolist(), real=real.tolist())
    for s in SIGNALS:
        row[s] = sig[s].tolist()
    return row


def summarize(d: Path):
    import pandas as pd
    from scipy.stats import spearmanr
    rows = [json.loads(l) for f in sorted(d.glob("*.jsonl")) for l in f.read_text().splitlines() if l]
    rows = [r for r in rows if "error" not in r]
    df = pd.DataFrame(rows).drop_duplicates("run", keep="last")
    print(f"{len(df)} policies\n")
    print("Spearman correlation between signal and the model's over-prediction (pred - real reward/step)")
    print("  'starts': all (policy, start) pairs;  'policies': per-policy means\n")
    lines = []
    for env, g in df.groupby("env"):
        over = np.concatenate([np.array(p) - np.array(q) for p, q in zip(g.pred, g.real)])
        pol_over = np.array([np.mean(np.array(p) - np.array(q)) for p, q in zip(g.pred, g.real)])
        for s in SIGNALS:
            v = np.concatenate([np.array(x) for x in g[s]]); pv = np.array([np.mean(x) for x in g[s]])
            bc = g.iters == 0
            lines.append(dict(env=env, signal=s, rho_starts=spearmanr(v, over)[0], rho_policies=spearmanr(pv, pol_over)[0],
                              u_bc_copy=pv[bc.values].mean() if bc.any() else np.nan,
                              u_trained_median=np.median(pv[~bc.values]),
                              u_worst10pct=np.mean(pv[pol_over >= np.quantile(pol_over, 0.9)])))
    out = pd.DataFrame(lines)
    print(out.round(2).to_string(index=False))
    out.to_csv("signal_test.csv", index=False); df.drop(columns=["pred", "real", *SIGNALS]).to_csv("signal_runs.csv", index=False)
    print("\n-> signal_test.csv, signal_runs.csv")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--runs"); p.add_argument("--wm-root"); p.add_argument("--out")
    p.add_argument("--chunk", type=int, default=0); p.add_argument("--nchunks", type=int, default=1)
    p.add_argument("--filter", default=""); p.add_argument("--summarize")
    a = p.parse_args(argv)
    if a.summarize:
        return summarize(Path(a.summarize))
    runs = [d for root in a.runs.split(",") for d in Path(root).iterdir()
            if (d / "result.json").exists() and (d / "policy.pt").exists() and re.search(a.filter, d.name)]
    runs = sorted(runs, key=lambda d: (json.loads((d / "result.json").read_text())["args"]["wm"], d.name))
    per = -(-len(runs) // a.nchunks)
    mine = runs[a.chunk * per:(a.chunk + 1) * per]
    outdir = Path(a.out); outdir.mkdir(parents=True, exist_ok=True)
    fout = outdir / f"chunk{a.chunk:03d}.jsonl"
    done = {json.loads(l)["run"] for l in fout.read_text().splitlines() if l} if fout.exists() else set()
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
