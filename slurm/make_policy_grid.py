"""Write slurm/policy_grid.txt: 'NAME|WM_RUN|EXTRA_ARGS' per line (stretch goal, MOPO-PPO).

3 envs x 2 world models (paper's shared trunk, independent trunks) x 3 seeds x 7 penalty settings.
Policy seed s uses world-model seed s, so model-to-model variance is included in the error bars.
"""
from pathlib import Path

rows = []
PEN = [("none", "--penalty none")]
for pen in ["epi", "ale", "pair"]:
    PEN += [(f"{pen}_norm", f"--penalty {pen} --lam 1"), (f"{pen}_raw", f"--penalty {pen} --lam 1 --raw")]
for env in ["halfcheetah", "hopper", "walker2d"]:
    for wm in ["shared_none", "independent_none"]:
        for s in [0, 1, 2]:
            for tag, extra in PEN:
                rows.append(f"{env}_{wm}_{tag}_s{s}|{env}_{wm}_s{s}|{extra} --seed {s}")
# Penalty-strength sweep (rescaled penalties only): lam=1 turned out far too weak (see README).
lam_rows = []
for env in ["halfcheetah", "hopper", "walker2d"]:
    for wm in ["shared_none", "independent_none"]:
        for s in [0, 1, 2]:
            for pen in ["epi", "ale", "pair"]:
                for lam in [3, 10, 30, 100]:
                    lam_rows.append(f"{env}_{wm}_{pen}_norm_lam{lam}_s{s}|{env}_{wm}_s{s}|--penalty {pen} --lam {lam} --seed {s}")
Path(__file__).with_name("policy_grid_lam.txt").write_text("\n".join(lam_rows) + "\n")
print(len(lam_rows), "lam-sweep jobs")
# Re-run of the unpenalised baseline with the imagined epistemic u logged (first batch lacked it).
none_rows = [f"{env}_{wm}_none_v2_s{s}|{env}_{wm}_s{s}|--penalty none --seed {s}"
             for env in ["halfcheetah", "hopper", "walker2d"] for wm in ["shared_none", "independent_none"]
             for s in [0, 1, 2]]
Path(__file__).with_name("policy_grid_none.txt").write_text("\n".join(none_rows) + "\n")
print(len(none_rows), "baseline re-runs")
# Proposed fix: action-support penalty (squared z-score of the action under a BC fit of the data),
# alone and combined with the paper's epistemic penalty (rescaled, lam=10).
bc_rows = []
for env in ["halfcheetah", "hopper", "walker2d"]:
    for wm in ["shared_none", "independent_none"]:
        for s in [0, 1, 2]:
            for b in ["0.1", "0.3", "1", "3"]:
                bc_rows.append(f"{env}_{wm}_bc{b}_s{s}|{env}_{wm}_s{s}|--penalty none --bc-coef {b} --seed {s}")
                bc_rows.append(f"{env}_{wm}_epi_norm_bc{b}_lam10_s{s}|{env}_{wm}_s{s}|"
                               f"--penalty epi --lam 10 --bc-coef {b} --seed {s}")
Path(__file__).with_name("policy_grid_bc.txt").write_text("\n".join(bc_rows) + "\n")
print(len(bc_rows), "action-penalty jobs")
# Fix candidates: behaviour-cloning baseline, BC-initialised PPO, and PPO with a BC loss.
BCI = "--init-bc --init-log-std -1.6 --critic-warmup 50"
FIX = [("bc_only", "--iters 0 --init-bc --penalty none"),
       ("bcinit_none", f"{BCI} --penalty none"),
       ("bcinit_paper", f"{BCI} --penalty epi --lam 1 --raw"),
       ("bcinit_act0.3", f"{BCI} --penalty none --bc-coef 0.3"),
       ("bcinit_act1", f"{BCI} --penalty none --bc-coef 1"),
       ("bcloss0.1", f"{BCI} --penalty none --bc-loss-coef 0.1"),
       ("bcloss1", f"{BCI} --penalty none --bc-loss-coef 1"),
       ("bcloss1_paper", f"{BCI} --penalty epi --lam 1 --raw --bc-loss-coef 1")]
fix_rows = [f"{env}_{wm}_fix_{tag}_s{s}|{env}_{wm}_s{s}|{extra} --seed {s}"
            for env in ["halfcheetah", "hopper", "walker2d"] for wm in ["shared_none", "independent_none"]
            for s in [0, 1, 2] for tag, extra in FIX]
Path(__file__).with_name("policy_grid_fix.txt").write_text("\n".join(fix_rows) + "\n")
print(len(fix_rows), "fix jobs")
# Uncertainty-based fix: paper's horizon (100 steps) and member-wise imagination, in which each head
# rolls out on its own predictions so its disagreement compounds along the rollout (Finding 1).
UNC = [("mean_h100_lam1", "--rollout mean --horizon 100 --penalty epi --lam 1"),
       ("mean_h100_lam3", "--rollout mean --horizon 100 --penalty epi --lam 3"),
       ("mean_h100_lam10", "--rollout mean --horizon 100 --penalty epi --lam 10"),
       ("member_h100_none", "--rollout member --horizon 100 --penalty none"),
       ("member_h100_lam1", "--rollout member --horizon 100 --penalty epi --lam 1"),
       ("member_h100_lam3", "--rollout member --horizon 100 --penalty epi --lam 3"),
       ("member_h100_lam10", "--rollout member --horizon 100 --penalty epi --lam 10"),
       ("member_h100_lam30", "--rollout member --horizon 100 --penalty epi --lam 30")]
unc_rows = [f"{env}_{wm}_unc_{tag}_s{s}|{env}_{wm}_s{s}|{extra} --batch 1024 --seed {s}"
            for env in ["halfcheetah", "hopper", "walker2d"] for wm in ["shared_none", "independent_none"]
            for s in [0, 1, 2] for tag, extra in UNC]
Path(__file__).with_name("policy_grid_unc.txt").write_text("\n".join(unc_rows) + "\n")
print(len(unc_rows), "uncertainty-fix jobs")
# ---- Paper-faithful horizon: every policy setting again with 100-step imagined rollouts (batch halved
# so each update sees the same number of transitions), and the same settings with member-wise rollouts.
H100 = "--horizon 100 --batch 1024"
BASE = [("none", "--penalty none"), ("epi_raw", "--penalty epi --lam 1 --raw"),
        ("ale_raw", "--penalty ale --lam 1 --raw"), ("pair_raw", "--penalty pair --lam 1 --raw")]
BASE += [(f"{p}_norm_lam{l}", f"--penalty {p} --lam {l}") for p in ["epi", "ale", "pair"] for l in [1, 3, 10, 30, 100]]
BASE += [(f"bc{b}", f"--penalty none --bc-coef {b}") for b in ["0.1", "0.3", "1", "3"]]
BASE += [(f"epi_norm_bc{b}_lam10", f"--penalty epi --lam 10 --bc-coef {b}") for b in ["0.1", "0.3", "1", "3"]]
MEMBER_TAGS = {"none", "epi_raw"} | {f"{p}_norm_lam{l}" for p in ["epi", "pair"] for l in [1, 3, 10, 30, 100]}
def rows_for(configs, extra_all):
    return [f"{env}_{wm}_{tag}_s{s}|{env}_{wm}_s{s}|{extra} {extra_all} --seed {s}"
            for env in ["halfcheetah", "hopper", "walker2d"] for wm in ["shared_none", "independent_none"]
            for s in [0, 1, 2] for tag, extra in configs]
h100 = rows_for(BASE, H100)
member = rows_for([c for c in BASE if c[0] in MEMBER_TAGS], H100 + " --rollout member")
Path(__file__).with_name("policy_grid_h100.txt").write_text("\n".join(h100) + "\n")
Path(__file__).with_name("policy_grid_member.txt").write_text("\n".join(member) + "\n")
print(len(h100), "h100 jobs;", len(member), "member-rollout jobs")
# ---- Anchored fix: start from a behaviour-cloned copy of the dataset policy, then improve it in the
# model with the epistemic penalty deciding how far it may move away (100-step rollouts).
ANC_BCI = "--init-bc --init-log-std -1.6 --critic-warmup 50 --horizon 100 --batch 1024"
ANCHOR = [("bc_only", "--iters 0 --init-bc --penalty none"),
          ("anchor_none", f"{ANC_BCI} --penalty none"),
          ("anchor_epi_raw", f"{ANC_BCI} --penalty epi --lam 1 --raw"),
          ("anchor_epi_lam3", f"{ANC_BCI} --penalty epi --lam 3"),
          ("anchor_epi_lam10", f"{ANC_BCI} --penalty epi --lam 10"),
          ("anchor_epi_lam30", f"{ANC_BCI} --penalty epi --lam 30")]
anchor = [f"{env}_{wm}_{tag}_s{s}|{env}_{wm}_s{s}|{extra} --seed {s}"
          for env in ["halfcheetah", "hopper", "walker2d"] for wm in ["shared_none", "independent_none"]
          for s in [0, 1, 2] for tag, extra in ANCHOR]
Path(__file__).with_name("policy_grid_anchor.txt").write_text("\n".join(anchor) + "\n")
print(len(anchor), "anchored-fix jobs")
Path(__file__).with_name("policy_grid.txt").write_text("\n".join(rows) + "\n")
print(len(rows), "jobs")

# ---- Distance-aware uncertainty fix: penalise the distance of the model's input (state, action) to the
# nearest dataset (state, action), instead of the heads' disagreement. Same settings as the paper-penalty grid.
knn_rows = [f"{env}_{wm}_knn_norm_lam{L}_s{s}|{env}_{wm}_s{s}|--penalty knn --lam {L} --seed {s}"
            for env in ["halfcheetah", "hopper", "walker2d"] for wm in ["shared_none", "independent_none"]
            for L in [1, 3, 10, 30, 100] for s in [0, 1, 2]]
Path(__file__).with_name("policy_grid_knn.txt").write_text("\n".join(knn_rows) + "\n")
print(len(knn_rows), "knn-penalty jobs")

# ---- Multi-step uncertainty: distance of the last 4 (state, action) pairs, together, to the data.
seq_rows = [f"{env}_{wm}_knn_seq_norm_lam{L}_s{s}|{env}_{wm}_s{s}|--penalty knn_seq --seq-k 4 --lam {L} --seed {s}"
            for env in ["halfcheetah", "hopper", "walker2d"] for wm in ["shared_none", "independent_none"]
            for L in [1, 3, 10] for s in [0, 1, 2]]
Path(__file__).with_name("policy_grid_seq.txt").write_text("\n".join(seq_rows) + "\n")
print(len(seq_rows), "sequence-penalty jobs")

# ---- ANYmal-style task: same robots, same world models, velocity-tracking reward (see policy.Track).
TRACK = [("bc_only", "--iters 0 --init-bc --penalty none"), ("none", "--penalty none"),
         ("epi_raw", "--penalty epi --lam 1 --raw"),
         ("epi_norm_lam3", "--penalty epi --lam 3"), ("epi_norm_lam10", "--penalty epi --lam 10"),
         ("knn_norm_lam3", "--penalty knn --lam 3"), ("knn_norm_lam10", "--penalty knn --lam 10")]
track_rows = [f"{env}_{wm}_track_{tag}_s{s}|{env}_{wm}_s{s}|{extra} --reward track --seed {s}"
              for env in ["halfcheetah", "hopper", "walker2d"] for wm in ["shared_none", "independent_none"]
              for s in [0, 1, 2] for tag, extra in TRACK]
Path(__file__).with_name("policy_grid_track.txt").write_text("\n".join(track_rows) + "\n")
print(len(track_rows), "velocity-tracking jobs")

# ---- Start-state gap: imagined rollouts can only start at step >= 31 (32-step history), so episode
# starts are never trained on. Start 25% (or 50%) of rollouts from the episode's first state.
RESET = [("reset25_none", "--penalty none --reset-frac 0.25"),
         ("reset25_epi_raw", "--penalty epi --lam 1 --raw --reset-frac 0.25"),
         ("reset25_epi_norm_lam3", "--penalty epi --lam 3 --reset-frac 0.25"),
         ("reset25_knn_norm_lam3", "--penalty knn --lam 3 --reset-frac 0.25"),
         ("reset50_epi_raw", "--penalty epi --lam 1 --raw --reset-frac 0.5")]
reset_rows = [f"{env}_{wm}_{tag}_s{s}|{env}_{wm}_s{s}|{extra} --seed {s}"
              for env in ["halfcheetah", "hopper", "walker2d"] for wm in ["shared_none", "independent_none"]
              for s in [0, 1, 2] for tag, extra in RESET]
Path(__file__).with_name("policy_grid_reset.txt").write_text("\n".join(reset_rows) + "\n")
print(len(reset_rows), "start-state jobs")

# ---- Broader data (closest to the paper's mixed datasets): world models trained on simple+medium+expert.
mixed_wm = []
for env in ["halfcheetah", "hopper", "walker2d"]:
    spec = "minari:" + "+".join(f"mujoco/{env}/{q}-v0" for q in ["simple", "medium", "expert"])
    for s in [0, 1, 2]:
        mixed_wm.append(f"{env}_mixed_shared_none_s{s}|{spec}|--trunk shared --bootstrap none --seed {s}")
Path(__file__).with_name("grid_mixed_wm.txt").write_text("\n".join(mixed_wm) + "\n")
MIXED = [("bc_only", "--iters 0 --init-bc --penalty none"), ("none", "--penalty none"),
         ("epi_raw", "--penalty epi --lam 1 --raw"), ("epi_norm_lam3", "--penalty epi --lam 3"),
         ("epi_norm_lam10", "--penalty epi --lam 10"), ("knn_norm_lam3", "--penalty knn --lam 3")]
mixed_rows = [f"{env}_shared_none_mixed_{tag}_s{s}|{env}_mixed_shared_none_s{s}|{extra} --seed {s}"
              for env in ["halfcheetah", "hopper", "walker2d"] for s in [0, 1, 2] for tag, extra in MIXED]
Path(__file__).with_name("policy_grid_mixed.txt").write_text("\n".join(mixed_rows) + "\n")
print(len(mixed_wm), "mixed-data world models;", len(mixed_rows), "mixed-data policy jobs")

# ---- Episode starts: world models also trained on each episode's first 31 steps (history padded with the
# first state), and 25% of imagined rollouts started from an episode's first state.
pad_wm = [f"{env}_padded_shared_none_s{s}|minari:mujoco/{env}/medium-v0|--trunk shared --bootstrap none --pad-starts --seed {s}"
          for env in ["halfcheetah", "hopper", "walker2d"] for s in [0, 1, 2]]
Path(__file__).with_name("grid_padded_wm.txt").write_text("\n".join(pad_wm) + "\n")
PADDED = [("none", "--penalty none"), ("epi_raw", "--penalty epi --lam 1 --raw"),
          ("epi_norm_lam3", "--penalty epi --lam 3"), ("epi_norm_lam10", "--penalty epi --lam 10"),
          ("knn_norm_lam3", "--penalty knn --lam 3")]
pad_rows = [f"{env}_shared_none_padded_{tag}_s{s}|{env}_padded_shared_none_s{s}|{extra} --reset-frac 0.25 --seed {s}"
            for env in ["halfcheetah", "hopper", "walker2d"] for s in [0, 1, 2] for tag, extra in PADDED]
Path(__file__).with_name("policy_grid_padded.txt").write_text("\n".join(pad_rows) + "\n")
print(len(pad_wm), "padded world models;", len(pad_rows), "padded policy jobs")

# ---- In-between rollouts: each head rolls out on its own predictions, re-synced to the ensemble mean every
# K steps ('member' never re-syncs). 50-step setup, shared trunk. Lambda swept incl. small values, because
# per-head disagreement is much larger than the paper's, so the best lambda is smaller.
SYNC_LAMS = [("0p1", 0.1), ("0p3", 0.3), ("1", 1), ("3", 3), ("10", 10)]
sync_rows = [f"{env}_shared_none_{fb}_epi_norm_lam{t}_s{s}|{env}_shared_none_s{s}|--penalty epi --lam {L} --rollout {fb} --seed {s}"
             for env in ["halfcheetah", "hopper", "walker2d"] for s in [0, 1, 2]
             for fb in ["sync5", "sync10", "member"] for t, L in SYNC_LAMS]
Path(__file__).with_name("policy_grid_sync2.txt").write_text("\n".join(sync_rows) + "\n")
print(len(sync_rows), "re-synced rollout policy jobs (policy_grid_sync2.txt)")

# ---- Fair comparison across rollout modes: penalty normalised per rollout step by its value on recorded
# data at the same step (--step-ref), so the same lambda means the same strength in every mode.
step_rows = [f"{env}_shared_none_stepref_{fb}_epi_norm_lam{L}_s{s}|{env}_shared_none_s{s}|--penalty epi --lam {L} --step-ref --rollout {fb} --seed {s}"
             for env in ["halfcheetah", "hopper", "walker2d"] for s in [0, 1, 2]
             for fb in ["mean", "sync10", "sync25", "member"] for L in [1, 3, 10, 30]]
Path(__file__).with_name("policy_grid_stepref.txt").write_text("\n".join(step_rows) + "\n")
print(len(step_rows), "step-normalised penalty jobs (policy_grid_stepref.txt)")

ENVS3 = ["halfcheetah", "hopper", "walker2d"]
BEST_LAM = {"halfcheetah": 100, "hopper": 10, "walker2d": 3}   # paper's penalty, best lambda (shared trunk, 50-step)

# ---- (2) Confirm the middle ground with more seeds: 2 extra policy seeds per world model (6 runs per setting).
conf = []
for env in ENVS3:
    for w in [0, 1, 2]:
        for k in [0, 1]:
            s = 100 + 10 * w + k
            wm = f"{env}_shared_none_s{w}"
            conf.append(f"{env}_shared_none_confirm_paper_lam{BEST_LAM[env]}_s{s}|{wm}|--penalty epi --lam {BEST_LAM[env]} --seed {s}")
            for L in [5, 10, 20]:
                conf.append(f"{env}_shared_none_confirm_sync10_lam{L}_s{s}|{wm}|--penalty epi --lam {L} --step-ref --rollout sync10 --seed {s}")
Path(__file__).with_name("policy_grid_confirm.txt").write_text("\n".join(conf) + "\n")

# ---- (3) Reward disagreement as the penalty (variance of the heads' predicted reward).
rew = [f"{env}_shared_none_rew_{tag}_s{w}|{env}_shared_none_s{w}|{extra} --seed {w}"
       for env in ENVS3 for w in [0, 1, 2]
       for tag, extra in [(f"lam{L}", f"--penalty rew --lam {L}") for L in [1, 3, 10, 30]]
                        + [(f"sync10_lam{L}", f"--penalty rew --lam {L} --step-ref --rollout sync10") for L in [3, 10]]]
Path(__file__).with_name("policy_grid_rew.txt").write_text("\n".join(rew) + "\n")

# ---- (4) Replay-buffer data like the paper's Mixed set: world models on all of PPO's training transitions.
rwm = [f"{env}_replay_shared_none_s{w}|npz:SCRATCH/replay/{env}_replay.npz|--trunk shared --bootstrap none --seed {w}"
       for env in ENVS3 for w in [0, 1, 2]]
Path(__file__).with_name("grid_replay_wm.txt").write_text("\n".join(rwm) + "\n")
REPLAY = [("none", "--penalty none"), ("epi_raw", "--penalty epi --lam 1 --raw")] \
    + [(f"epi_norm_lam{L}", f"--penalty epi --lam {L}") for L in [1, 3, 10, 30]] \
    + [("sync10_lam10", "--penalty epi --lam 10 --step-ref --rollout sync10"), ("rew_lam3", "--penalty rew --lam 3")]
rpol = [f"{env}_shared_none_replay_{tag}_s{w}|{env}_replay_shared_none_s{w}|{extra} --seed {w}"
        for env in ENVS3 for w in [0, 1, 2] for tag, extra in REPLAY]
Path(__file__).with_name("policy_grid_replay.txt").write_text("\n".join(rpol) + "\n")
print(len(conf), "confirm;", len(rew), "reward-penalty;", len(rwm), "replay world models;", len(rpol), "replay policies")

# ---- Longer imagined rollouts so training sees later falls: re-sync every 10 steps, step-matched penalty.
longr = [f"{env}_shared_none_long_h{Hh}_lam10_s{w}|{env}_shared_none_s{w}|--penalty epi --lam 10 --step-ref --rollout sync10 --horizon {Hh} --seed {w}"
         for env in ENVS3 for w in [0, 1, 2] for Hh in [100, 200, 300]]
Path(__file__).with_name("policy_grid_long.txt").write_text("\n".join(longr) + "\n")
print(len(longr), "long-rollout jobs")
