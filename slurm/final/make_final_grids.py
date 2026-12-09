"""Write every grid of the final study (run on the Mila login node from the repo root):

  python slurm/final/make_final_grids.py

Data: one dataset per robot, medium + PPO replay buffer + noisy-medium (uwm.build_final).
Robots: hopper, walker2d, ant (ant uses ANYmal-style velocity tracking, with contact forces, as its reward).

  wm.txt      world models  NAME|TRAIN|EXTRA|EVAL_FEEDBACKS        (train + uncertainty evaluation in one job)
  sweep.txt   policies, lambda sweep on seeds 0-1, plus behaviour cloning on seeds 0-4   NAME|WM|EXTRA|KEY
  final5.txt  policies, best lambda on seeds 2-4 (@LAM@ is filled in from best_lambda.txt by KEY)
"""
import os
from pathlib import Path

HERE = Path(__file__).parent
ENVS = os.environ.get("STUDY_ENVS", "hopper walker2d ant halfcheetah antnc").split()   # antnc = ant without contact forces
WM_X = os.environ.get("WM_EXTRA", "")       # appended to every world model (e.g. --pad-starts)
POL_X = os.environ.get("POL_EXTRA", "")     # appended to every policy (e.g. --reset-frac 0.25)
OUTDIR = Path(os.environ.get("GRID_DIR", HERE))
NEW = os.environ.get("NEW_ENVS", "").split()                   # also write *_new.txt with only these robots
NEW_RX = os.environ.get("NEW_RX", "")                           # ... or only rows whose name matches this regex
LAMS = ["0.03", "0.1", "0.3", "1", "3", "10", "30", "100"]
SWEEP_SEEDS, FINAL_SEEDS = [0, 1], [2, 3, 4]
DATA = "final:SCRATCH/final_data/{env}.npz"

# ---------------------------------------------------------------- world models
WM_MAIN = "--trunk shared --bootstrap none --members 5"
WM_ABL = {                      # ensemble-design ablations (3 seeds each)
    "indep": "--trunk independent --bootstrap none --members 5",
    "h2": "--trunk shared --bootstrap none --members 2",
    "h10": "--trunk shared --bootstrap none --members 10",
    "boot": "--trunk shared --bootstrap poisson --members 5",
    "fbmember": "--trunk shared --bootstrap none --members 5 --feedback member",   # heads trained on own predictions
    "fbsync4": "--trunk shared --bootstrap none --members 5 --feedback sync4",     # ... re-synced every 4 steps
}
WM_DATA = {"medium": "medium", "medrep": "medium,replay", "mednoisy": "medium,noisy"}   # data ablation (3 seeds)
MODES = "mean,sync5,sync10,sync25,member"


def wm_rows():
    rows = []
    for env in ENVS:
        spec = DATA.format(env=env)
        for s in range(5):
            rows.append(f"{env}_main_s{s}|{spec}|{WM_MAIN} --seed {s}{WM_X and ' ' + WM_X}|{MODES}")
        for v, extra in WM_ABL.items():
            fb = "mean" if "feedback" not in extra else "mean," + extra.split("--feedback ")[1]
            for s in range(3):
                rows.append(f"{env}_{v}_s{s}|{spec}|{extra} --seed {s}{WM_X and ' ' + WM_X}|{fb}")
        for v, srcs in WM_DATA.items():
            for s in range(3):
                rows.append(f"{env}_data{v}_s{s}|{spec}@{srcs}|{WM_MAIN} --seed {s}{WM_X and ' ' + WM_X}|mean")
    return rows


# ---------------------------------------------------------------- policies
# method -> (world-model variant, extra args with @L@ for lambda or None if no lambda, robots or None for all)
def methods(env):
    track = env in ("ant", "antnc")
    M = {
        "none": ("main", "--penalty none", None),
        "paper": ("main", "--penalty epi --lam 1 --raw", None),               # the paper's exact penalty
        "epi": ("main", "--penalty epi --lam @L@", True),                     # paper's signal, calibrated
        "pair": ("main", "--penalty pair --lam @L@", True),
        "ale": ("main", "--penalty ale --lam @L@", True),
        "knn": ("main", "--penalty knn --lam @L@", True),                     # distance to data
        "seq8": ("main", "--penalty knn_seq --seq-k 8 --lam @L@", True),     # sequence distance to data
        "rew": ("main", "--penalty rew --lam @L@", True),                     # reward disagreement
        "act": ("main", "--penalty none --bc-coef @L@", True),               # action penalty (not uncertainty)
        "epih100": ("main", "--penalty epi --lam @L@ --horizon 100", True),   # paper's rollout length
        "nonesync10": ("main", "--penalty none --rollout sync10", None),
        "nonemember": ("main", "--penalty none --rollout member", None),
        "chargefall": ("main", "--penalty epi --lam @L@ --fall-fix charge", True),
        "notermfall": ("main", "--penalty epi --lam @L@ --fall-fix noterm", True),
        "nonestate": ("main", "--penalty none --reward state", None),
        "epistate": ("main", "--penalty epi --lam @L@ --reward state", True),  # reward computed from predicted state
    }
    for m in ["mean", "sync5", "sync10", "sync25", "member"]:              # rollout modes, step-matched penalty
        M[f"mode{m}"] = ("main", f"--penalty epi --lam @L@ --rollout {m} --step-ref", True)
    for h in [200, 300]:                                                    # long imagined rollouts
        M[f"noneh{h}"] = ("main", f"--penalty none --horizon {h}", None)
        M[f"epih{h}"] = ("main", f"--penalty epi --lam @L@ --horizon {h}", True)
        M[f"sync10h{h}"] = ("main", f"--penalty epi --lam @L@ --horizon {h} --rollout sync10 --step-ref", True)
    if not track:                                                           # velocity tracking (ant: always on)
        M["nonetrack"] = ("main", "--penalty none --reward track", None)
        M["epitrack"] = ("main", "--penalty epi --lam @L@ --reward track", True)
    for v in WM_ABL:                                                        # policies on the ablation models
        M[f"wm{v}none"] = (v, "--penalty none", None)
        M[f"wm{v}epi"] = (v, "--penalty epi --lam @L@", True)
    for v in WM_DATA:                                                       # data ablation
        M[f"data{v}none"] = (f"data{v}", "--penalty none", None)
        M[f"data{v}epi"] = (f"data{v}", "--penalty epi --lam @L@", True)
        M[f"data{v}knn"] = (f"data{v}", "--penalty knn --lam @L@", True)   # distance to data, per data mix
    if track:
        M = {k: (w, e + ("" if "--reward" in e else " --reward track"), l) for k, (w, e, l) in M.items()}
    return M


BC = {"bc": ("main", "--iters 0 --init-bc --bc-pretrain-iters 20000 --penalty none"),       # BC on the final data
      "bcmedium": ("datamedium", "--iters 0 --init-bc --bc-pretrain-iters 20000 --penalty none")}  # BC on medium only


def wm_name(env, v, seed):
    return f"{env}_{v}_s{seed if v == 'main' else seed % 3}"


def policy_rows(seeds, final):
    PX = POL_X and ' ' + POL_X
    rows = []
    for env in ENVS:
        for m, (v, extra, has_lam) in methods(env).items():
            for s in seeds:
                if has_lam and not final:
                    for lam in LAMS:
                        rows.append(f"{env}_{m}_lam{lam}_s{s}|{wm_name(env, v, s)}|{extra.replace('@L@', lam)} --seed {s}{PX}|")
                elif has_lam:
                    rows.append(f"{env}_{m}_lam@LAM@_s{s}|{wm_name(env, v, s)}|{extra.replace('@L@', '@LAM@')} --seed {s}{PX}|{env}|{m}")
                else:
                    rows.append(f"{env}_{m}_s{s}|{wm_name(env, v, s)}|{extra} --seed {s}{PX}|")
    return rows


if __name__ == "__main__":
    OUTDIR.mkdir(parents=True, exist_ok=True)
    wm = wm_rows()
    sweep = policy_rows(SWEEP_SEEDS, final=False)
    PX = POL_X and ' ' + POL_X
    sweep += [f"{env}_{m}_s{s}|{wm_name(env, v, s)}|{e}{' --reward track' if env in ('ant', 'antnc') else ''} --seed {s}{PX}|"
              for env in ENVS for m, (v, e) in BC.items() for s in range(5)]
    sweep = [r.replace(" --reward track --reward track", " --reward track") for r in sweep]
    final5 = policy_rows(FINAL_SEEDS, final=True)
    for name, rows in [("wm.txt", wm), ("sweep.txt", sweep), ("final5.txt", final5)]:
        (OUTDIR / name).write_text("\n".join(rows) + "\n")
        print(f"{name:12s} {len(rows):5d} rows")
        if NEW or NEW_RX:
            import re
            new = [r for r in rows if (r.split("_")[0] in NEW if NEW else True)
                   and (re.search(NEW_RX, r.split("|")[0]) if NEW_RX else True)]
            (OUTDIR / name.replace(".txt", "_new.txt")).write_text("\n".join(new) + "\n")
            print(f"{name.replace('.txt', '_new.txt'):12s} {len(new):5d} rows ({' '.join(NEW)} {NEW_RX})")
    assert len({r.split('|')[0] for r in sweep}) == len(sweep), "duplicate run names"
