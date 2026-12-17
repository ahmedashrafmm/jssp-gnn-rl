# Design — Project 2: Graph RL for (Dynamic) Job-Shop Scheduling

## Intent
Undergraduate GNN+RL assignment (Project 2). Deliver one organized, executable Jupyter notebook
(plus README, requirements, results, Word report, PowerPoint), published on GitHub.
Priority: a method that reliably works, is easy to implement, and gives a clear, honest story.

## Goals
- A transparent JSSP simulator with a Gymnasium interface and action masking (never infeasible).
- GNN (GIN over the disjunctive graph) + PPO dispatching policy that beats classic dispatching rules.
- Required comparisons: heuristic rules (FIFO, SPT, MWKR, MOR, random), RL without GNN (MLP+PPO),
  GNN without RL (behaviour cloning of optimal schedules), proposed GNN+PPO, OR-Tools CP-SAT (optimal/near-optimal reference).
- Ablation: GNN+PPO with the machine-order (disjunctive) edges removed (precedence-only graph).
- Robustness/generalisation: train on 6x6, test on unseen 10x10, 15x15, 20x15; Taillard ta01–ta10;
  random machine breakdowns (dynamic disruption) not seen during training.
- 5 seeds per learned method; mean ± std; runtime per instance reported.

## Non-goals / anti-goals
- No claim of novelty for "GIN + PPO" (it follows Zhang et al., NeurIPS 2020, L2D). The contribution is a
  clean reproduction + controlled study (ablation, BC vs RL, breakdown robustness).
- No large external datasets. No fabricated or cherry-picked numbers.

## Key design decisions
- **Instances:** random Taillard-style (durations U[1,99], random machine permutation); fixed seeded
  validation/test sets disjoint from training seeds. Taillard ta01–ta10 regenerated with Taillard's published
  generator and seeds (no download), verified against known values.
- **Environment:** action = pick a job (its next unscheduled operation); start = max(job ready, machine ready)
  (+ breakdown windows when enabled). Dispatching operations in start-time order of any semi-active schedule
  reproduces it, so the optimum is reachable. Mask = jobs with unscheduled operations.
- **Graph:** node = operation. Edges: job precedence (conjunctive) + machine order of already scheduled
  operations (disjunctive edges fixed as decisions are made), self-loops. Node features: estimated completion
  time lower bound (normalised) and scheduled flag.
- **Reward:** decrease of the makespan lower bound, r_t = LB_max(s_t) − LB_max(s_{t+1}); undiscounted (γ=1)
  return = −makespan + const.
- **GNN:** dense GIN (PyG `DenseGINConv`), 2 layers, hidden 64, mean-pooled graph embedding; actor scores the
  candidate operation embeddings (+ graph embedding); critic on graph embedding.
- **RL:** own PPO with action masking, GAE, batched vectorised environments, on GPU if available.
- **Stack:** Python 3.12 venv, PyTorch (CUDA), PyTorch Geometric, Gymnasium, OR-Tools, NumPy, Matplotlib.
- **Notebook:** QUICK_MODE switch; every trained model and result is cached to disk so cells can be rerun.

## Left to the builder
Hyper-parameters (tuned lightly on the validation set, same budget for all learned methods), plot styling.
Team names / course in title page are placeholders until the user provides them.
