# JSSP GNN+RL Notebook Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** One executable notebook `JSSP_GNN_RL.ipynb` that builds a job-shop simulator, trains a GIN+PPO dispatcher, compares it with rules / MLP+PPO / GIN behaviour cloning / OR-Tools, and produces all tables and figures for the report.

**Architecture:** The notebook is authored as a jupytext "percent" script `_dev/JSSP_GNN_RL.py` (git-ignored build input) and converted to `.ipynb`. Each section is a cell group; a `QUICK_MODE` flag (env var `JSSP_QUICK=1`) shrinks every budget so the whole file runs in a few minutes as an end-to-end test. Sanity-check cells use plain `assert` and run in every mode. Every expensive artefact (solver results, checkpoints, result tables) is cached under `results/` and `checkpoints/`.

**Tech Stack:** Python 3.12 venv (`.venv`), PyTorch (CUDA), PyTorch Geometric (`DenseGINConv`), Gymnasium, OR-Tools CP-SAT, NumPy, pandas, Matplotlib, jupytext, nbconvert.

**Spec:** `docs/design.md`

## Global Constraints
- Single notebook deliverable; repo also has README.md, requirements.txt, results/, figures/, checkpoints/, report/.
- Durations U[1,99], machine order = random permutation (Taillard style). Train on 6x6.
- Learned methods: 5 seeds each (0–4), same training-instance budget for PPO methods.
- Report mean ± std over seeds; runtime per instance for every method.
- Device: `cuda` if available else `cpu`; the notebook must run on Colab unchanged.
- No fabricated numbers: every number in the report comes from a `results/*.csv` written by the notebook.

## Review Focus
- Breakdown windows overlapping an operation → the operation must start after the window (no preemption). Test in Task 2.
- Instances bigger than training size (20x15) → policy must run without shape errors (size-agnostic model). Test in Task 4.
- All jobs but one finished → mask has a single valid action, policy must pick it. Test in Task 4.
- CP-SAT hitting its time limit → result marked `optimal=False`, gap reported against best found, not called "optimal". Test in Task 3.
- Rerunning the notebook → cached results reused, not silently mixed with a different config (cache key includes config hash). Task 5.

---

### Task 1: Environment setup
**Files:** Create `.venv/`, `requirements.txt`, `.gitignore`
- [ ] Create venv with `/usr/bin/python3.12 -m venv .venv`; install torch (CUDA wheels), torch_geometric, gymnasium, ortools, numpy, pandas, matplotlib, jupyter, nbconvert, jupytext, ipykernel.
- [ ] Verify: `.venv/bin/python -c "import torch;print(torch.cuda.is_available())"` → `True`; `import torch_geometric, ortools, gymnasium` succeed.
- [ ] Freeze pinned versions of the direct dependencies into `requirements.txt`.

### Task 2: Instances + simulator (notebook sections 1–3)
**Interfaces — Produces:**
- `gen_instance(n_j:int, n_m:int, rng) -> (dur: int[n_j,n_m], mch: int[n_j,n_m])` (machine ids 0..n_m-1)
- `taillard(n:int) -> (dur, mch)` for ta01–ta10 via Taillard's LCG generator (a=16807, m=2^31−1) with published seeds.
- `make_set(n_j, n_m, count, seed) -> list[(dur,mch)]`
- `class JSSPEnv(gymnasium.Env)`: `reset(instance, breakdowns=None)`, `step(job:int) -> obs, reward, done, trunc, info`, `obs = dict(adj: float32[N,N], feat: float32[N,2], cand: int[n_j], mask: bool[n_j])`, `env.makespan`, `env.start: int[n_j,n_m]`
- `breakdowns`: list of `(machine, t_start, t_end)`.
- `check_schedule(dur, mch, start, breakdowns=None) -> bool` (precedence, no machine overlap, no breakdown overlap).
- [ ] Assert cell: ta01 first-row durations == `[94,66,10,53,26,15,65,82,10,27,93,92,96,70,83]`.
- [ ] Assert cell: random policy on 20 random 6x6 instances → `check_schedule` True; sum of rewards == `LB0 - makespan` (LB0 = initial max lower bound).
- [ ] Assert cell: operation with ready time inside a breakdown window starts at `t_end`; one that would overlap the window start is pushed after it.
- [ ] Implement; run `JSSP_QUICK=1 .venv/bin/python _dev/JSSP_GNN_RL.py` → all asserts pass.

### Task 3: Baselines (section 4)
**Produces:** `run_rule(name, inst, breakdowns=None) -> (makespan, seconds)` for `FIFO, SPT, MWKR, MOR, RANDOM`; `solve_cpsat(inst, time_limit) -> dict(makespan, optimal:bool, seconds, start)`.
- [ ] Assert: every rule schedule passes `check_schedule`; CP-SAT makespan ≤ min rule makespan on 10 6x6 instances; all 10 `optimal=True`.
- [ ] Assert: replaying CP-SAT operations in start-time order through `JSSPEnv` reproduces the CP-SAT makespan (optimum reachable in our action space).
- [ ] Assert: CP-SAT with `time_limit=0.01` on a 15x15 instance returns `optimal=False` and a feasible schedule.

### Task 4: Models + training (sections 5–6)
**Produces:**
- `GINPolicy(hidden=64, layers=2, use_machine_edges=True)`, `MLPPolicy(hidden=64)`; both `forward(batch_obs) -> (logits[B,n_j] masked to -inf, value[B])`; size-agnostic.
- `train_ppo(policy, cfg, seed) -> history` (vectorised envs, GAE, clip 0.2, entropy 0.01, Adam 1e-4..3e-4; logs val makespan every k iterations; keeps best-on-validation checkpoint).
- `train_bc(policy, cfg, seed) -> history` (cross-entropy on CP-SAT dispatch order of 6x6 training instances).
- `evaluate(policy, insts, breakdowns=None) -> (makespans, seconds)` greedy decoding.
- [ ] Assert: masked logits are `-inf` exactly where mask is False; single-valid-action state → that action chosen.
- [ ] Assert: GIN trained 6x6 evaluates on a 20x15 instance without error and returns a valid schedule.
- [ ] Assert (QUICK mode): after a short PPO run, GIN policy mean val makespan < RANDOM rule mean.
- [ ] Time one FULL iteration; set FULL budgets so 20 training runs fit in ≈3–4 h on the RTX 3050.

### Task 5: Experiments + figures (sections 7–9)
- [ ] Test sets: 6x6 (100, seed 20000), 10x10 (100, seed 30000), 15x15 (50, seed 40000), 20x15 (50, seed 50000), ta01–ta10; val 6x6 (100, seed 10000); training seeds ≥ 1_000_000 (disjoint).
- [ ] CP-SAT references cached in `results/cpsat_<set>.csv` (limits 10s/10s/20s/20s/60s).
- [ ] Main table `results/main.csv`: method × test set → mean makespan, gap % to CP-SAT, mean ± std over seeds, ms per instance.
- [ ] Ablation table (`use_machine_edges=False`), breakdown robustness table (10x10 with 0/1/3 random breakdowns of length U[10,50]% of mean op time… fixed seeds), learning curves, Gantt chart (rule vs GIN vs CP-SAT, same 6x6 instance), bar charts → `figures/*.png`.
- [ ] Cache files keyed by config hash; rerun reuses them.
- [ ] Full run: convert with jupytext, execute with `jupyter nbconvert --execute --ExecutePreprocessor.timeout=-1` in background; notebook saved with outputs.

### Task 6: Documentation + deliverables
- [ ] README (title, team placeholders, requirements, install, exact run commands, Colab note, data provenance, AI-assistance statement, results summary table copied from `results/main.csv`).
- [ ] Word report (8–15 pages, required section structure) in `report/`; PowerPoint (10 slides) in `report/`. Numbers only from `results/`.

### Task 7: Publish
- [ ] `git init`, commit, `gh repo create` (public), push. Verify repo page lists notebook, README renders.
