# %% [markdown]
# # Graph Reinforcement Learning for Job-Shop Scheduling
# **Undergraduate project — Graph Neural Networks + Reinforcement Learning (Project 2)**
#
# This notebook is the complete, executable source for the project. It:
#
# 1. generates job-shop scheduling (JSSP) instances (random Taillard-style + Taillard's ta01–ta10 benchmarks),
# 2. implements a JSSP simulator as a Gymnasium environment over the **disjunctive graph**, with action masking,
# 3. implements baselines: priority dispatching rules (FIFO, SPT, MWKR, MOR, random) and the OR-Tools CP-SAT solver,
# 4. trains a **GIN encoder + PPO** dispatching policy (the proposed method, following Zhang et al., NeurIPS 2020),
# 5. trains comparison models: **MLP + PPO** (RL without a GNN), **GIN + behaviour cloning** (GNN without RL), and an
#    **ablation** (GIN + PPO without machine edges),
# 6. evaluates everything over 5 seeds on unseen sizes (6×6 → 20×15), Taillard benchmarks and machine-unavailability
#    scenarios, and writes every table/figure used in the report to `results/` and `figures/`.
#
# **How to run.** `pip install -r requirements.txt`, then *Run All*. Set `QUICK_MODE = True` (or the environment
# variable `JSSP_QUICK=1`) for a ~5-minute smoke test with tiny budgets. Trained models and solver results are cached
# in `checkpoints/` and `results/`, so re-running skips work that is already done (the cache key includes the
# configuration). On Google Colab: upload the repository (or `git clone` it), `%pip install -r requirements.txt`, run all.

# %% [markdown]
# ### Contents
# 0. Setup · 1. Problem instances · 2. Environment (MDP on the disjunctive graph) · 3. Baselines (rules, CP-SAT) ·
# 4. Models (GIN, MLP) · 5. Training code (PPO, behaviour cloning) · 6. Experimental configuration ·
# 7. Training all methods (5 seeds) · 8. Results on unseen test sets · 9. Robustness (machine unavailability) ·
# 10. Figures · 11. Key findings & discussion · 12. Reproducibility record

# %% [markdown]
# ## 0. Setup

# %%
import os, json, time, hashlib, dataclasses, pathlib, warnings
import numpy as np
import pandas as pd
import torch
import matplotlib
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=UserWarning)
try:
    display  # defined inside Jupyter
except NameError:  # plain-python execution
    display = print
QUICK_MODE = os.environ.get("JSSP_QUICK", "0") == "1"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ROOT = pathlib.Path(".").resolve()
RES, FIG, CKPT = ROOT / "results", ROOT / "figures", ROOT / "checkpoints"
if QUICK_MODE:  # never overwrite full results with smoke-test numbers
    RES, FIG, CKPT = ROOT / "_quick" / "results", ROOT / "_quick" / "figures", ROOT / "_quick" / "checkpoints"
for p in (RES, FIG, CKPT):
    p.mkdir(parents=True, exist_ok=True)
print("QUICK_MODE:", QUICK_MODE, "| device:", DEVICE,
      "|", torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "")
print("torch", torch.__version__, "| numpy", np.__version__)

# %% [markdown]
# ## 1. Problem instances
# A JSSP instance has $J$ jobs and $M$ machines. Job $j$ is a chain of $M$ operations $O_{j1}\to\dots\to O_{jM}$;
# operation $O_{jk}$ needs machine `mch[j,k]` for `dur[j,k]` time units. Each machine handles one operation at a time
# and operations are not interrupted. Objective: minimise the **makespan** $C_{\max}$ (completion time of the last
# operation).
#
# * **Random instances** (Taillard-style): durations $U[1,99]$, random machine order per job. Training uses fresh
#   instances from a dedicated seed stream; validation/test sets use fixed, disjoint seeds (no leakage).
# * **Taillard ta01–ta10** (15×15): regenerated with Taillard's published random generator and seeds (no download);
#   the first job of ta01 is checked against the published instance below, and the optimal makespans are known.

# %% lib:instances

# %%
# Sanity check: the generator reproduces the published ta01 instance.
_d, _m = taillard(1)
assert _d[0].tolist() == [94, 66, 10, 53, 26, 15, 65, 82, 10, 27, 93, 92, 96, 70, 83]
assert _m[0].tolist() == [6, 12, 4, 7, 3, 2, 10, 11, 8, 14, 9, 13, 5, 0, 1]
print("ta01 job 0 durations:", _d[0].tolist())

# %% [markdown]
# ## 2. Environment: the disjunctive graph as an MDP
#
# | Element | Definition |
# |---|---|
# | **Graph** | One node per operation ($N=J\cdot M$). Undirected **precedence edges** between consecutive operations of a job (static) + **machine edges** between consecutive operations already scheduled on the same machine (added as decisions are made → the graph changes over time). |
# | **Node features** | (1) lower bound of the operation's completion time $C_{LB}$ /1000, (2) scheduled flag, (3) duration/99. |
# | **State** | The current graph + features, the candidate set (next unscheduled operation of every job) and the mask. |
# | **Action** | Pick a job $j$; its next operation is placed on its machine at the earliest time $\ge \max(\text{job ready}, \text{machine ready})$ that avoids machine-unavailability windows. |
# | **Mask** | Finished jobs are masked (logit $=-\infty$), so infeasible actions are impossible. Precedence and machine capacity hold by construction. |
# | **Reward** | $r_t = \max C_{LB}(s_t) - \max C_{LB}(s_{t+1})$. With $\gamma=1$ the return is $C_{LB}(s_0) - C_{\max}$, i.e. maximising return = minimising makespan. |
# | **Episode** | Exactly $N$ steps (one per operation). |
#
# Dispatching operations in the start-time order of any optimal schedule reproduces it in this environment, so the
# optimum is reachable (verified in Section 3). The environment is a synthetic simulator: it is exact for the
# deterministic JSSP model, which is the problem being studied.

# %% lib:env

# %%
# Sanity checks: random dispatching always yields a feasible schedule, and the rewards telescope to LB0 - makespan.
_rng = np.random.default_rng(0)
_env = JSSPEnv()
for _inst in make_set(6, 6, 20, seed=5):
    _obs, _ = _env.reset(options=dict(instance=_inst))
    _lb0, _ret, _done = _env.lb_max, 0.0, False
    while not _done:
        _obs, _r, _done, _, _ = _env.step(int(_rng.choice(np.flatnonzero(_obs["mask"]))))
        _ret += _r
    assert check_schedule(*_inst, _env.start) and np.isclose(_ret, _lb0 - _env.makespan)
assert earliest_start([(10, 20), (30, 40)], 0, 15) == 40
print("environment checks passed")

# %% [markdown]
# ### Plot style and a graph example

# %%
# Colours: fixed categorical order (colour follows the method, never its rank); text in neutral ink.
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight", "font.size": 10,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "axes.titlecolor": INK, "axes.titleweight": "bold",
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "axes.axisbelow": True,
})


def draw_disjunctive_graph(inst, n_steps, rng_seed=0, ax=None):
    """Draw the state graph after `n_steps` SPT decisions: rows = jobs, columns = operation index."""
    env = JSSPEnv()
    env.reset(options=dict(instance=inst))
    for _ in range(n_steps):
        valid = np.flatnonzero(env.next_op < env.n_m)
        env.step(int(valid[np.argmin(env.dur[valid, env.next_op[valid]])]))
    J, M = env.n_j, env.n_m
    pos = {j * M + k: (k * 1.6, -j * 1.2) for j in range(J) for k in range(M)}
    ax = ax or plt.gca()
    ax.set_axis_off()
    n = J * M
    for a in range(n):
        for b in range(a + 1, n):
            if env.adj[a, b]:
                same_job = a // M == b // M
                (x1, y1), (x2, y2) = pos[a], pos[b]
                ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(
                    arrowstyle="-|>" if same_job else "-", color=INK2 if same_job else SERIES[1],
                    lw=1.4, ls="-" if same_job else "--", shrinkA=13, shrinkB=13,
                    connectionstyle="arc3,rad=0" if same_job else "arc3,rad=0.25"))
    for op, (x, y) in pos.items():
        j, k = divmod(op, M)
        done = env.start[j, k] >= 0
        ax.scatter(x, y, s=650, color=SERIES[0] if done else "white", edgecolors=SERIES[0], lw=2, zorder=3)
        ax.text(x, y, f"M{env.mch[j, k]}", ha="center", va="center", fontsize=8,
                color="white" if done else INK, zorder=4, fontweight="bold")
        ax.text(x + 0.32, y + 0.3, f"p={env.dur[j, k]}", ha="left", fontsize=7, color=INK2)
    for j in range(J):
        ax.text(-1.1, -j * 1.2, f"Job {j}", ha="right", va="center", color=INK)
    ax.plot([], [], color=INK2, lw=1.4, label="precedence edge (same job)")
    ax.plot([], [], color=SERIES[1], lw=1.4, ls="--", label="machine edge (scheduled order)")
    ax.scatter([], [], s=80, color=SERIES[0], label="scheduled operation")
    ax.scatter([], [], s=80, color="white", edgecolors=SERIES[0], label="unscheduled operation")
    ax.set_ylim(-(J - 1) * 1.2 - 0.6, 0.7)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2)
    return env


fig, ax = plt.subplots(figsize=(7.5, 4.2))
draw_disjunctive_graph(make_set(3, 4, 1, seed=7)[0], n_steps=6, ax=ax)
ax.set_title("Disjunctive-graph state of a 3×4 instance after 6 dispatching decisions")
fig.savefig(FIG / "fig_graph_example.png")
plt.show()

# %% [markdown]
# ## 3. Baselines
# * **Priority dispatching rules** — use the same environment and action space: FIFO (earliest available operation),
#   SPT (shortest processing time), MWKR (most work remaining), MOR (most operations remaining), RANDOM.
#   (Critical-ratio rules need due dates, which the makespan JSSP does not have.)
# * **OR-Tools CP-SAT** — exact constraint-programming model (interval variables + no-overlap). Proves optimality on
#   small instances; on large ones it returns the best schedule found within a time limit (`optimal=False`).
#   It is the reference for optimality gaps, not a competitor in speed.

# %% lib:baselines

# %%
for _inst in make_set(6, 6, 5, seed=12):
    _sol = solve_cpsat(_inst, 10)
    assert _sol["optimal"] and check_schedule(*_inst, _sol["start"])
    assert replay_order(_inst, _sol["start"]) == _sol["makespan"]  # optimum reachable in our action space
    assert _sol["makespan"] <= min(run_rule(r, _inst)[0] for r in RULES)
print("baseline checks passed")

# %% [markdown]
# ## 4. Models
# **Proposed — GIN + PPO.** Three Graph Isomorphism Network layers (`DenseGINConv` from PyTorch Geometric, sum
# aggregation, learnable $\epsilon$, hidden size 64) embed every operation:
# $h_v^{(l+1)} = \mathrm{ReLU}\big(\mathrm{MLP}^{(l)}((1+\epsilon^{(l)})h_v^{(l)} + \sum_{u\in\mathcal N(v)} h_u^{(l)})\big)$.
# The graph embedding $g$ is the mean of the node embeddings. The **actor** scores each candidate operation $v$ with
# $\mathrm{MLP}([h_v \Vert g])$ followed by a masked softmax over jobs; the **critic** estimates $V(s)=\mathrm{MLP}(g)$.
# Because all weights are shared across nodes, a policy trained on 6×6 runs unchanged on 20×15 instances.
#
# **MLP + PPO (no GNN).** Same actor–critic and training, but no message passing: each candidate is scored from its
# own raw features, its job's remaining work and remaining operations, and the mean raw feature vector.
#
# **GIN + BC (no RL).** Same GIN network, trained by supervised behaviour cloning to imitate the dispatch order of
# CP-SAT optimal schedules.
#
# **Ablation — GIN + PPO without machine edges.** The graph keeps only the static precedence edges, so the encoder
# cannot see which operations have been sequenced on the same machine.
#
# **Feature normalisation (v1 → final).** Our first version (v1, kept in all tables) used L2D-style features with a
# *fixed* time scale (completion-time bounds / 1000). It worked on 6×6 but collapsed on larger instances, because the
# feature values grow with instance size and sum aggregation amplifies the shift. The final models therefore divide
# all times by the instance's own trivial makespan lower bound (max job length, max machine load) and durations by the
# largest duration — making features size- and scale-invariant (unit-tested) — and the actor additionally receives
# each job's remaining work and remaining operations (which a 3-layer GIN cannot aggregate along a 15-operation job).

# %% lib:models

# %%
# Architecture diagram of the proposed GIN + PPO policy
from matplotlib.patches import FancyBboxPatch

fig, ax = plt.subplots(figsize=(12, 4.8))
ax.set_xlim(0, 12.2); ax.set_ylim(0, 4.8); ax.set_axis_off(); ax.grid(False)
BLUE, ORANGE, AQUA, YELLOW = SERIES[0], SERIES[1], SERIES[2], SERIES[3]


def _box(x, y, w, h, text, color, sub=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=color + "22", ec=color, lw=1.8))
    ax.text(x + w / 2, y + h / 2 + (0.13 if sub else 0), text, ha="center", va="center", fontsize=10,
            fontweight="bold", color=INK)
    if sub:
        ax.text(x + w / 2, y + h / 2 - 0.2, sub, ha="center", va="center", fontsize=8, color=INK2)


def _arrow(x1, y1, x2, y2, color=INK2, style="arc3,rad=0"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.5, connectionstyle=style))


_box(0.1, 2.3, 2.1, 1.3, "State graph", BLUE, "N = J·M operation nodes\nfeatures [C_LB, done, p]")
_box(2.65, 2.3, 1.9, 1.3, "GIN × 3", BLUE, "DenseGINConv\nsum aggr., H = 64")
_box(5.0, 3.15, 1.9, 0.9, "Candidate\nembeddings h_v", AQUA)
_box(5.0, 1.8, 1.9, 0.9, "Graph emb. g\n(mean pool)", AQUA)
_box(7.35, 3.15, 2.0, 0.9, "Actor MLP\n[h_v ‖ g] → score", ORANGE)
_box(7.35, 1.8, 2.0, 0.9, "Critic MLP\ng → V(s)", ORANGE)
_box(9.8, 3.15, 2.2, 0.9, "Masked softmax\nπ(job | s)", ORANGE)
_box(9.8, 1.8, 2.2, 0.9, "PPO update\nclip · GAE · entropy", YELLOW)
_box(3.0, 0.15, 5.6, 1.0, "JSSP environment (Gymnasium)", INK2,
     "earliest feasible start · add machine edge · reward = decrease of max C_LB")
for a in [(2.2, 2.95, 2.65, 2.95), (4.55, 3.15, 5.0, 3.6), (4.55, 2.75, 5.0, 2.25), (6.9, 3.6, 7.35, 3.6),
          (6.9, 2.25, 7.35, 3.3), (6.9, 2.25, 7.35, 2.25), (9.35, 3.6, 9.8, 3.6), (9.35, 2.25, 9.8, 2.25),
          (10.9, 3.15, 10.9, 2.7)]:
    _arrow(*a)
ax.plot([12.0, 12.15], [3.6, 3.6], color=ORANGE, lw=1.5)
_arrow(12.15, 3.6, 8.6, 0.65, ORANGE, "angle,angleA=90,angleB=0,rad=10")
ax.text(10.4, 0.85, "action: job j", fontsize=9, color=INK2)
_arrow(3.0, 0.65, 1.15, 2.3, BLUE, "angle,angleA=180,angleB=90,rad=10")
ax.text(1.3, 1.45, "next state s_{t+1}\n(graph changes)", fontsize=9, color=INK2)
ax.text(6.1, 4.6, "Proposed GIN + PPO dispatching policy", ha="center", fontsize=12, fontweight="bold", color=INK)
fig.savefig(FIG / "fig_architecture.png")
plt.show()

# %% [markdown]
# ## 5. Training and evaluation code
# PPO with clipped objective, generalised advantage estimation (GAE), entropy bonus and action masking. Each iteration
# samples `n_envs` fresh random 6×6 instances and rolls out complete episodes. Every `eval_every` iterations the greedy
# policy is evaluated on a fixed validation set and the best checkpoint is kept (model selection uses validation
# data only — never test data). Evaluation is greedy (arg-max action).

# %% lib:train

# %% [markdown]
# ## 6. Experimental configuration

# %%
SEEDS = [0, 1] if QUICK_MODE else [0, 1, 2, 3, 4]
CFG = TrainConfig()
if QUICK_MODE:
    CFG = dataclasses.replace(CFG, iters=30, eval_every=10, bc_instances=60, bc_epochs=5)
CFG_HASH = hashlib.md5(json.dumps(dataclasses.asdict(CFG), sort_keys=True).encode()).hexdigest()[:8]

n_small = 20 if QUICK_MODE else 100
n_large = 5 if QUICK_MODE else 50
VAL = make_set(6, 6, n_small, seed=10_000)
TEST_SETS = {
    "6x6": make_set(6, 6, n_small, seed=20_000),
    "10x10": make_set(10, 10, n_small, seed=30_000),
    "15x15": make_set(15, 15, n_large, seed=40_000),
    "20x15": make_set(20, 15, n_large, seed=50_000),
    "Taillard 15x15": [taillard(i) for i in range(1, 3 if QUICK_MODE else 11)],
}
CPSAT_LIMIT = {"6x6": 10, "10x10": 10, "15x15": 20, "20x15": 20, "Taillard 15x15": 60}
if QUICK_MODE:
    CPSAT_LIMIT = {k: 2 for k in CPSAT_LIMIT}

V2 = dict(use_job_feat=True, norm="instance")  # final features: instance-normalised + job features
METHODS = {  # key -> (display name, training kind, policy constructor)
    "GIN-PPO": ("GIN + PPO (proposed)", "ppo", lambda: GINPolicy(**V2)),
    "MLP-PPO": ("MLP + PPO (no GNN)", "ppo", lambda: MLPPolicy()),
    "GIN-BC": ("GIN + BC (no RL)", "bc", lambda: GINPolicy(**V2)),
    "GIN-PPO-noME": ("GIN + PPO w/o machine edges", "ppo", lambda: GINPolicy(use_machine_edges=False, **V2)),
    # first-iteration variants with fixed-scale features (kept: they document the generalisation failure)
    "GIN-PPO-v1": ("GIN + PPO v1 (fixed-scale features)", "ppo", lambda: GINPolicy()),
    "GIN-BC-v1": ("GIN + BC v1", "bc", lambda: GINPolicy()),
    "GIN-PPO-noME-v1": ("GIN + PPO v1 w/o machine edges", "ppo", lambda: GINPolicy(use_machine_edges=False)),
}
COLOR = {"GIN-PPO": SERIES[0], "MLP-PPO": SERIES[1], "GIN-BC": SERIES[2], "GIN-PPO-noME": SERIES[3],
         "GIN-PPO-v1": SERIES[6], "MOR": SERIES[4], "MWKR": SERIES[5], "SPT": SERIES[7], "FIFO": INK2,
         "CP-SAT": INK2}
print(json.dumps(dataclasses.asdict(CFG), indent=1), "\nconfig hash:", CFG_HASH)
print({k: len(v) for k, v in TEST_SETS.items()})

# %% [markdown]
# ### 6.1 Reference solutions (CP-SAT), cached
# For Taillard instances the proven optimal makespans from the literature are used as the reference; CP-SAT is still
# run (60 s) to report what a general-purpose solver achieves in a fixed time.

# %%
def cpsat_reference(name, insts):
    path = RES / f"cpsat_{name.replace(' ', '_')}.csv"
    if path.exists():
        df = pd.read_csv(path)
        if len(df) == len(insts) and df["time_limit"].iloc[0] == CPSAT_LIMIT[name]:
            return df
    rows = []
    for i, inst in enumerate(insts):
        sol = solve_cpsat(inst, CPSAT_LIMIT[name])
        assert check_schedule(*inst, sol["start"])
        rows.append(dict(instance=i, makespan=sol["makespan"], optimal=sol["optimal"], bound=sol["bound"],
                         seconds=sol["seconds"], time_limit=CPSAT_LIMIT[name]))
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    return df


t0 = time.time()
CPSAT = {name: cpsat_reference(name, insts) for name, insts in TEST_SETS.items()}
REF = {name: df["makespan"].to_numpy(float) for name, df in CPSAT.items()}
n_ta = len(TEST_SETS["Taillard 15x15"])
REF["Taillard 15x15"] = np.array(TAILLARD_OPT[:n_ta], float)
assert (CPSAT["Taillard 15x15"]["makespan"].to_numpy() >= REF["Taillard 15x15"]).all()  # generator sanity check
print(f"CP-SAT references ready ({time.time() - t0:.0f}s)")
pd.DataFrame({n: dict(instances=len(d), proven_optimal=int(d.optimal.sum()), mean_makespan=d.makespan.mean(),
                      mean_seconds=d.seconds.mean()) for n, d in CPSAT.items()}).T

# %% [markdown]
# ## 7. Training all learned methods (5 seeds each)
# All PPO methods get the same budget (`iters × n_envs` training instances); behaviour cloning uses `bc_instances`
# solved instances. Checkpoints and training curves are cached in `checkpoints/`.

# %%
def get_trained(key, seed):
    name, kind, ctor = METHODS[key]
    stem = CKPT / f"{key}_s{seed}_{CFG_HASH}"
    policy = ctor()
    if stem.with_suffix(".pt").exists():
        policy.load_state_dict(torch.load(stem.with_suffix(".pt"), map_location=DEVICE))
        meta = json.loads(stem.with_suffix(".json").read_text())
        print(f"  loaded {key} seed {seed} (trained in {meta['train_seconds'] / 60:.1f} min on {meta['device']}, "
              f"best val makespan {min(h['val_makespan'] for h in meta['history']):.1f})")
        return policy.to(DEVICE), meta
    t0 = time.time()
    trainer = train_ppo if kind == "ppo" else train_bc
    hist = trainer(policy, CFG, seed=seed, val_insts=VAL, device=DEVICE)
    meta = dict(history=hist, train_seconds=time.time() - t0, device=str(DEVICE))
    torch.save(policy.state_dict(), stem.with_suffix(".pt"))
    stem.with_suffix(".json").write_text(json.dumps(meta))
    print(f"  trained {key} seed {seed} in {meta['train_seconds'] / 60:.1f} min "
          f"(best val makespan {min(h['val_makespan'] for h in hist):.1f})")
    return policy.to(DEVICE), meta


POLICIES, META = {}, {}
for key in METHODS:
    for seed in SEEDS:
        POLICIES[key, seed], META[key, seed] = get_trained(key, seed)
pd.DataFrame([dict(method=k, seed=s, train_minutes=m["train_seconds"] / 60,
                   best_val_makespan=min(h["val_makespan"] for h in m["history"]))
              for (k, s), m in META.items()]).groupby("method")[["train_minutes", "best_val_makespan"]].agg(["mean", "std"]).round(2)

# %% [markdown]
# ## 8. Evaluation on unseen test sets
# Every learned policy (each seed) and every rule is run on every test set. The **gap** is
# $100\cdot(C_{\max}/C_{\max}^{ref}-1)$ where the reference is CP-SAT's schedule (proven optimal on 6×6 and 10×10, best
# found within the limit otherwise) or the known optimum for Taillard. For learned methods we compute the mean gap per
# seed and report **mean ± standard deviation across seeds**.

# %%
def evaluation_table():
    path = RES / f"eval_raw_{CFG_HASH}.csv"
    if path.exists():
        return pd.read_csv(path)
    rows = []
    for set_name, insts in TEST_SETS.items():
        for rule in RULES:
            for i, inst in enumerate(insts):
                ms, secs = run_rule(rule, inst, seed=i)
                rows.append(dict(set=set_name, method=rule, seed=0, instance=i, makespan=ms, seconds=secs))
        for (key, seed), pol in POLICIES.items():
            ms, secs = evaluate(pol, insts, DEVICE)
            rows += [dict(set=set_name, method=key, seed=seed, instance=i, makespan=m, seconds=secs)
                     for i, m in enumerate(ms)]
        for i, r in CPSAT[set_name].iterrows():
            rows.append(dict(set=set_name, method="CP-SAT", seed=0, instance=i, makespan=r.makespan, seconds=r.seconds))
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    return df


RAW = evaluation_table()
RAW["gap"] = [100 * (m / REF[s][i] - 1) for s, i, m in zip(RAW["set"], RAW["instance"], RAW["makespan"])]
SET_ORDER = list(TEST_SETS)
METHOD_ORDER = ["GIN-PPO", "MLP-PPO", "GIN-BC", "GIN-PPO-noME", "GIN-PPO-v1", "GIN-BC-v1", "GIN-PPO-noME-v1",
                "FIFO", "SPT", "MWKR", "MOR", "RANDOM", "CP-SAT"]


def summarize(raw):
    per_seed = raw.groupby(["set", "method", "seed"]).agg(gap=("gap", "mean"), makespan=("makespan", "mean"),
                                                          ms_per_inst=("seconds", "mean")).reset_index()
    out = per_seed.groupby(["set", "method"]).agg(
        gap_mean=("gap", "mean"), gap_std=("gap", "std"), makespan=("makespan", "mean"),
        ms_per_inst=("ms_per_inst", "mean"), seeds=("seed", "nunique")).reset_index()
    out["ms_per_inst"] *= 1000
    out["gap_std"] = out["gap_std"].fillna(0.0)
    return out


SUMMARY = summarize(RAW)
SUMMARY.to_csv(RES / "summary.csv", index=False)
main = SUMMARY.assign(cell=lambda d: d.gap_mean.map("{:.1f}".format) + " ± " + d.gap_std.map("{:.1f}".format))
MAIN_TABLE = main.pivot(index="method", columns="set", values="cell").reindex(METHOD_ORDER)[SET_ORDER]
MAIN_TABLE.to_csv(RES / "main_table_gap.csv")
print("Optimality gap (%) — mean ± std over seeds (lower is better)")
MAIN_TABLE

# %%
MAKESPAN_TABLE = SUMMARY.pivot(index="method", columns="set", values="makespan").reindex(METHOD_ORDER)[SET_ORDER].round(1)
MAKESPAN_TABLE.to_csv(RES / "main_table_makespan.csv")
RUNTIME_TABLE = SUMMARY.pivot(index="method", columns="set", values="ms_per_inst").reindex(METHOD_ORDER)[SET_ORDER].round(2)
RUNTIME_TABLE.to_csv(RES / "runtime_ms_per_instance.csv")
print("Mean makespan"); display(MAKESPAN_TABLE)
print("Wall-clock time per instance (ms; learned methods = batched greedy inference on", DEVICE, ")"); display(RUNTIME_TABLE)

# %% [markdown]
# ### 8.1 Statistical comparison: proposed vs. best rule and vs. no-GNN
# Paired comparison on the same instances: the proposed method's makespan averaged over seeds vs. the alternative,
# Wilcoxon signed-rank test (two-sided) per test set, plus the fraction of instances where GIN + PPO is strictly better.

# %%
from scipy.stats import wilcoxon


def paired(set_name, other):
    a = RAW[(RAW.set == set_name) & (RAW.method == "GIN-PPO")].groupby("instance").makespan.mean()
    b = RAW[(RAW.set == set_name) & (RAW.method == other)].groupby("instance").makespan.mean()
    p = wilcoxon(a, b).pvalue if (a != b).any() and len(a) > 5 else float("nan")
    return dict(set=set_name, versus=other, win_rate=float((a < b).mean()), tie_rate=float((a == b).mean()),
                mean_diff=float((a - b).mean()), wilcoxon_p=p)


best_rule = {s: SUMMARY[(SUMMARY.set == s) & SUMMARY.method.isin(RULES)].sort_values("gap_mean").method.iloc[0]
             for s in SET_ORDER}
STATS = pd.DataFrame([paired(s, o) for s in SET_ORDER
                      for o in (best_rule[s], "MLP-PPO", "GIN-BC", "GIN-PPO-noME", "GIN-PPO-v1")])
STATS.to_csv(RES / "paired_tests.csv", index=False)
STATS.round(4)

# %% [markdown]
# ## 9. Robustness: machine-unavailability windows (not seen in training)
# On the first 50 10×10 test instances we add $k\in\{0,1,3,5\}$ random unavailability windows (machine uniform,
# start $U[0,600]$, length $U[50,150]$; overlapping windows on a machine are merged). Policies were trained without
# any windows. The environment exposes their effect only through the completion-time lower bounds. The CP-SAT
# reference knows all windows in advance (offline, clairvoyant), so the gaps are an upper bound on the true loss.

# %%
def gen_breakdowns(k, n_m, rng):
    raw = sorted((int(rng.integers(n_m)), int(s), int(s + rng.integers(50, 151)))
                 for s in rng.integers(0, 601, size=k))
    merged = []
    for m, a, b in raw:
        if merged and merged[-1][0] == m and a <= merged[-1][2]:
            merged[-1] = (m, merged[-1][1], max(b, merged[-1][2]))
        else:
            merged.append((m, a, b))
    return merged


def robustness_table():
    path = RES / f"robustness_raw_{CFG_HASH}.csv"
    if path.exists():
        return pd.read_csv(path)
    insts = TEST_SETS["10x10"][: (10 if QUICK_MODE else 50)]
    rows = []
    for k in (0, 1, 3, 5):
        rng = np.random.default_rng(60_000 + k)
        bds = [gen_breakdowns(k, 10, rng) for _ in insts]
        refs = [solve_cpsat(i, CPSAT_LIMIT["10x10"], breakdowns=b)["makespan"] for i, b in zip(insts, bds)]
        for rule in ("FIFO", "SPT", "MWKR", "MOR"):
            for i, (inst, bd) in enumerate(zip(insts, bds)):
                rows.append(dict(k=k, method=rule, seed=0, instance=i, ref=refs[i],
                                 makespan=run_rule(rule, inst, breakdowns=bd)[0]))
        for (key, seed), pol in POLICIES.items():
            ms, _, starts = evaluate(pol, insts, DEVICE, breakdowns=bds, return_starts=True)
            assert all(check_schedule(*i, s, b) for i, s, b in zip(insts, starts, bds))
            rows += [dict(k=k, method=key, seed=seed, instance=i, ref=refs[i], makespan=m) for i, m in enumerate(ms)]
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    return df


ROB = robustness_table()
ROB["gap"] = 100 * (ROB.makespan / ROB.ref - 1)
rob_seed = ROB.groupby(["k", "method", "seed"]).gap.mean().reset_index()
ROB_SUMMARY = rob_seed.groupby(["k", "method"]).gap.agg(["mean", "std"]).fillna(0).reset_index()
ROB_SUMMARY.to_csv(RES / "robustness_summary.csv", index=False)
ROB_TABLE = (ROB_SUMMARY.assign(cell=lambda d: d["mean"].map("{:.1f}".format) + " ± " + d["std"].map("{:.1f}".format))
             .pivot(index="method", columns="k", values="cell")
             .reindex([m for m in METHOD_ORDER if m in ROB_SUMMARY.method.unique()]))
ROB_TABLE.columns = [f"{k} windows" for k in ROB_TABLE.columns]
ROB_TABLE.to_csv(RES / "robustness_table.csv")
print("Gap (%) to clairvoyant CP-SAT on 10x10 with k unavailability windows")
ROB_TABLE

# %% [markdown]
# ## 10. Figures

# %%
# Learning curves (validation makespan on 6x6, mean ± std over seeds)
fig, ax = plt.subplots(figsize=(7, 4))
for key in ("GIN-PPO", "MLP-PPO", "GIN-PPO-noME", "GIN-PPO-v1"):
    curves = [pd.DataFrame(META[key, s]["history"]) for s in SEEDS]
    it = curves[0]["iter"].to_numpy() * CFG.n_envs
    vals = np.stack([c["val_makespan"].to_numpy() for c in curves])
    m, sd = vals.mean(0), vals.std(0)
    ax.plot(it, m, color=COLOR[key], lw=2, label=METHODS[key][0])
    ax.fill_between(it, m - sd, m + sd, color=COLOR[key], alpha=0.15, lw=0)
for rule in ("SPT", "MWKR"):
    ax.axhline(RAW[(RAW.set == "6x6") & (RAW.method == rule)].makespan.mean(), color=COLOR[rule], lw=1.2,
               ls=":", label=f"{rule} (test 6×6)")
ax.axhline(REF["6x6"].mean(), color=INK2, lw=1.2, ls="--", label="CP-SAT optimum (test 6×6)")
ax.set_xlabel("training instances seen"); ax.set_ylabel("mean makespan (validation 6×6)")
ax.set_title("Learning curves")
ax.legend(loc="upper right", fontsize=8)
fig.savefig(FIG / "fig_learning_curves.png"); plt.show()

# %%
# Optimality gap by test-set size
show = ["GIN-PPO", "MLP-PPO", "GIN-BC", "GIN-PPO-noME", "GIN-PPO-v1", "MWKR", "MOR"]
fig, ax = plt.subplots(figsize=(9, 4.2))
w = 0.8 / len(show)
x = np.arange(len(SET_ORDER))
for i, key in enumerate(show):
    d = SUMMARY[SUMMARY.method == key].set_index("set").reindex(SET_ORDER)
    label = METHODS[key][0] if key in METHODS else key
    ax.bar(x + (i - (len(show) - 1) / 2) * w, d.gap_mean, w * 0.92, yerr=d.gap_std, color=COLOR[key],
           label=label, error_kw=dict(lw=0.8, ecolor=INK2, capsize=2))
ax.set_xticks(x, SET_ORDER); ax.set_ylabel("optimality gap (%)  ↓ better")
ax.set_title("Gap to reference by test set (trained on 6×6 only)")
ax.legend(ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12))
fig.savefig(FIG / "fig_gap_by_size.png"); plt.show()

# %%
# Robustness plot
fig, ax = plt.subplots(figsize=(6.5, 4))
for key in ("GIN-PPO", "MLP-PPO", "GIN-BC", "GIN-PPO-noME", "SPT", "MWKR", "MOR"):
    d = ROB_SUMMARY[ROB_SUMMARY.method == key]
    ax.errorbar(d.k, d["mean"], yerr=d["std"], color=COLOR[key], lw=2, marker="o", ms=6, capsize=3,
                label=METHODS[key][0] if key in METHODS else key)
ax.set_xlabel("number of machine-unavailability windows"); ax.set_ylabel("gap to clairvoyant CP-SAT (%)")
ax.set_xticks([0, 1, 3, 5]); ax.set_title("Robustness on 10×10 instances")
ax.legend(fontsize=8, ncol=2)
fig.savefig(FIG / "fig_robustness.png"); plt.show()

# %%
# Gantt charts on one 6x6 test instance: best rule vs. proposed vs. CP-SAT
def gantt(ax, inst, start, title):
    dur, mch = inst
    J, M = dur.shape
    for j in range(J):
        for k in range(M):
            ax.barh(mch[j, k], dur[j, k], left=start[j, k], height=0.7, color=SERIES[j % len(SERIES)],
                    edgecolor="white", lw=1.5)
    ms = int((start + dur).max())
    ax.axvline(ms, color=INK, lw=1.2, ls="--")
    ax.set_yticks(range(M), [f"M{m}" for m in range(M)]); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
    ax.set_title(f"{title} — makespan {ms}", loc="left", fontsize=10)


g_inst = TEST_SETS["6x6"][0]
rule6 = best_rule["6x6"]
_e = JSSPEnv(); run_rule(rule6, g_inst, env=_e); rule_start = _e.start.copy()
_, _, (gin_start,) = evaluate(POLICIES["GIN-PPO", 0], [g_inst], DEVICE, return_starts=True)
cp_start = solve_cpsat(g_inst, 10)["start"]
fig, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
for ax, (s, t) in zip(axes, [(rule_start, f"Best rule ({rule6})"), (gin_start, "GIN + PPO (seed 0)"),
                             (cp_start, "CP-SAT (optimal)")]):
    gantt(ax, g_inst, s, t)
axes[-1].set_xlabel("time")
from matplotlib.patches import Patch
axes[0].legend(handles=[Patch(color=SERIES[j], label=f"Job {j}") for j in range(g_inst[0].shape[0])],
               ncol=6, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.18))
fig.savefig(FIG / "fig_gantt.png"); plt.show()

# %% [markdown]
# ## 11. Key findings & discussion
# The table below is computed from the results above (optimality gap in %, mean over seeds; lower is better).

# %%
def _gap(s, m):
    r = SUMMARY[(SUMMARY.set == s) & (SUMMARY.method == m)].iloc[0]
    return r.gap_mean


HEADLINE = pd.DataFrame([{
    "test set": s,
    "GIN + PPO (proposed)": round(_gap(s, "GIN-PPO"), 1),
    "MLP + PPO": round(_gap(s, "MLP-PPO"), 1),
    "GIN + BC": round(_gap(s, "GIN-BC"), 1),
    "w/o machine edges": round(_gap(s, "GIN-PPO-noME"), 1),
    "v1 (fixed-scale)": round(_gap(s, "GIN-PPO-v1"), 1),
    f"best rule": f"{_gap(s, best_rule[s]):.1f} ({best_rule[s]})",
    "GIN+PPO ms/inst": round(SUMMARY[(SUMMARY.set == s) & (SUMMARY.method == 'GIN-PPO')].ms_per_inst.iloc[0], 1),
    "CP-SAT s/inst": round(CPSAT[s].seconds.mean(), 1),
} for s in SET_ORDER]).set_index("test set")
HEADLINE.to_csv(RES / "headline.csv")
HEADLINE

# %% [markdown]
# ### Findings (all numbers from the tables above; 5 seeds; policies trained on 6×6 only)
#
# **RQ1 — GIN + PPO vs. dispatching rules.** The proposed policy beats the best rule clearly where it was trained and one
# size above: 8.7 % vs. 14.2 % gap on 6×6 (wins on 66 % of instances, Wilcoxon p < 0.001) and 17.0 % vs. 21.6 % on 10×10
# (76 % wins, p < 0.001). On 15×15 and 20×15 it falls slightly behind the best rule (28.0 % vs. 26.0 %, 33.4 % vs. 27.8 %);
# on the Taillard benchmarks the difference is not significant (27.6 % vs. 26.8 %, p = 0.70).
#
# **RQ2 — what each component contributes.**
# * *RL vs. imitation:* GIN + PPO beats the same network trained by behaviour cloning of optimal schedules on every size
#   (e.g. 28.0 % vs. 37.1 % on 15×15, 98 % wins) — imitating optimal dispatch orders generalises worse than learning from
#   the makespan reward (compounding errors once the policy leaves the expert's states).
# * *GNN vs. no GNN:* **the MLP + PPO baseline is the best learned method everywhere** (6.7 % → 19.7 % gap) and beats the
#   GIN on every test set. With good job-level features (remaining work and operations), message passing over the
#   disjunctive graph did not add value in this setting — a negative result we report as is.
# * *Machine edges (ablation):* removing them changes little on small instances (8.6 % vs. 8.7 %) and costs 1–4 points on
#   large ones (29.4 % vs. 28.0 % on 15×15, 37.6 % vs. 33.4 % on 20×15).
# * *Feature normalisation:* the first version (v1, fixed time scale) collapsed outside the training size (126 % gap on 15×15
#   with huge seed variance). Instance-normalised features + job features fixed this (28.0 %). An exploratory single-seed
#   check (`results/exploratory_feature_check.txt`) shows the job features account for most of the gain.
#
# **RQ3 — size generalisation.** All final learned policies degrade gracefully from 6×6 to 20×15; the MLP stays within 20 %
# of the reference on every size, beating the best rule by 6–8 points on large instances.
#
# **RQ4 — robustness and cost.** Under 1–5 unseen machine-unavailability windows the ranking is unchanged and no method
# degrades (gaps to the clairvoyant CP-SAT stay 12–17 % for the PPO policies vs. 18–21 % for the best rules).
# Learned policies need 3–180 ms per instance (batched, GPU) vs. 15–43 s for CP-SAT on 15×15 instances; rules are 2–35 ms.
#
# **Limitations.** Synthetic uniform instances only; single training size (6×6); a simplified environment (append-only
# placement, no left-shift insertion); hyper-parameters tuned only for GIN + PPO and on one seed; CP-SAT references on
# 15×15/20×15 are near-optimal (1.5–3.7 % from its bound), not proven optimal. The GIN + PPO combination itself is not new
# (Zhang et al., NeurIPS 2020).
#
# **Next steps.** Deeper GNNs or virtual nodes to aggregate whole job chains; training on mixed sizes; Giffler–Thompson
# action masking for the agent (+~1 % in our tuning); flexible job shops and stochastic processing times.

# %% [markdown]
# ## 12. Reproducibility record

# %%
import platform, sys
env_info = dict(python=sys.version.split()[0], platform=platform.platform(), torch=torch.__version__,
                cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                numpy=np.__version__, pandas=pd.__version__, quick_mode=QUICK_MODE, seeds=SEEDS,
                config=dataclasses.asdict(CFG), config_hash=CFG_HASH,
                test_sets={k: len(v) for k, v in TEST_SETS.items()}, cpsat_limits=CPSAT_LIMIT)
(RES / "environment.json").write_text(json.dumps(env_info, indent=1))
print(json.dumps(env_info, indent=1))
