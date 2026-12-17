"""Report text. Numbers are taken from the Results object (results/ folder) — nothing is typed in by hand."""
from common import NAMES, SETS, METHOD_ORDER, RULES

REFS = [
    "M. R. Garey, D. S. Johnson and R. Sethi, “The complexity of flowshop and jobshop scheduling,” *Mathematics of Operations Research*, vol. 1, no. 2, pp. 117–129, 1976.",
    "B. Roy and B. Sussmann, “Les problèmes d’ordonnancement avec contraintes disjonctives,” Note DS no. 9 bis, SEMA, Paris, 1964.",
    "B. Giffler and G. L. Thompson, “Algorithms for solving production-scheduling problems,” *Operations Research*, vol. 8, no. 4, pp. 487–503, 1960.",
    "R. Haupt, “A survey of priority rule-based scheduling,” *OR Spektrum*, vol. 11, no. 1, pp. 3–16, 1989.",
    "E. Taillard, “Benchmarks for basic scheduling problems,” *European Journal of Operational Research*, vol. 64, no. 2, pp. 278–285, 1993.",
    "J. Błażewicz, W. Domschke and E. Pesch, “The job shop scheduling problem: Conventional and new solution techniques,” *European Journal of Operational Research*, vol. 93, no. 1, pp. 1–33, 1996.",
    "C. Zhang, W. Song, Z. Cao, J. Zhang, P. S. Tan and C. Xu, “Learning to dispatch for job shop scheduling via deep reinforcement learning,” in *Advances in Neural Information Processing Systems 33 (NeurIPS)*, pp. 1621–1632, 2020.",
    "J. Park, J. Chun, S. H. Kim, Y. Kim and J. Park, “Learning to schedule job-shop problems: representation and policy learning using graph neural network and reinforcement learning,” *International Journal of Production Research*, vol. 59, no. 11, pp. 3360–3377, 2021.",
    "W. Song, X. Chen, Q. Li and Z. Cao, “Flexible job-shop scheduling via graph neural network and deep reinforcement learning,” *IEEE Transactions on Industrial Informatics*, vol. 19, no. 2, pp. 1600–1610, 2023.",
    "K. Xu, W. Hu, J. Leskovec and S. Jegelka, “How powerful are graph neural networks?,” in *International Conference on Learning Representations (ICLR)*, 2019.",
    "J. Schulman, F. Wolski, P. Dhariwal, A. Radford and O. Klimov, “Proximal policy optimization algorithms,” arXiv:1707.06347, 2017.",
    "J. Schulman, P. Moritz, S. Levine, M. Jordan and P. Abbeel, “High-dimensional continuous control using generalized advantage estimation,” in *ICLR*, 2016.",
    "E. Khalil, H. Dai, Y. Zhang, B. Dilkina and L. Song, “Learning combinatorial optimization algorithms over graphs,” in *Advances in Neural Information Processing Systems 30 (NIPS)*, 2017.",
    "W. Kool, H. van Hoof and M. Welling, “Attention, learn to solve routing problems!,” in *ICLR*, 2019.",
    "N. Mazyavkina, S. Sviridov, S. Ivanov and E. Burnaev, “Reinforcement learning for combinatorial optimization: A survey,” *Computers & Operations Research*, vol. 134, 105400, 2021.",
    "M. Fey and J. E. Lenssen, “Fast graph representation learning with PyTorch Geometric,” ICLR Workshop on Representation Learning on Graphs and Manifolds, 2019.",
    "M. Towers et al., “Gymnasium: A standard interface for reinforcement learning environments,” arXiv:2407.17032, 2024.",
    "Google, “OR-Tools: CP-SAT solver,” version 9.15, https://developers.google.com/optimization, 2026.",
    "R. S. Sutton and A. G. Barto, *Reinforcement Learning: An Introduction*, 2nd ed., MIT Press, 2018.",
    "O. Vinyals, M. Fortunato and N. Jaitly, “Pointer networks,” in *Advances in Neural Information Processing Systems 28 (NIPS)*, 2015.",
    "P. Tassel, M. Gebser and K. Schekotihin, “A reinforcement learning environment for job-shop scheduling,” arXiv:2104.03760, 2021.",
]


def NARRATIVE(R):
    from results_text import abstract, results_blocks, discussion_blocks, conclusion_blocks
    env = R.env
    cfg = env["config"]
    ts = env["test_sets"]
    B = []
    # ------------------------------------------------------------------ abstract
    B += [("h1", "Abstract"), ("p", abstract(R))]
    # ------------------------------------------------------------------ 1 intro
    B += [("h1", "1. Introduction and problem definition"),
          ("p", "The job-shop scheduling problem (JSSP) asks how to sequence the operations of J jobs on M machines so that "
                "all jobs finish as early as possible. Every job visits the machines in its own fixed order, each machine "
                "processes one operation at a time and operations cannot be interrupted. The problem is strongly NP-hard "
                "[1], and it is at the core of manufacturing, semiconductor fabrication, logistics and cloud batch processing. "
                "Exact solvers prove optimality on small instances, but their run time grows quickly with size, so in practice "
                "factories use *priority dispatching rules* (PDRs) such as shortest-processing-time (SPT) or most-work-remaining "
                "(MWKR) [4]: they are instantaneous and easy to explain, but they are myopic and their quality varies between "
                "instance types."),
          ("p", "Dispatching is a sequential decision process — at every step a scheduler picks which waiting operation to "
                "start next — and the state of a partial schedule is naturally a graph: the *disjunctive graph* [2] whose nodes "
                "are operations and whose edges encode job precedence and machine sequencing. This makes JSSP a natural "
                "testbed for combining graph neural networks (GNNs), which can read such states regardless of their size, "
                "with reinforcement learning (RL), which can learn a dispatching policy from the scheduling objective itself "
                "without labelled examples [7, 8]."),
          ("p", "**Objective.** Implement and evaluate a GNN + RL dispatcher for the deterministic JSSP with makespan "
                "objective, and measure — under a fair, controlled protocol — what the graph encoder and the RL training each "
                "contribute, how far the learned policy generalises beyond its training distribution, and how it behaves when "
                "machines become temporarily unavailable."),
          ("p", "**Research questions.**"),
          ("numbered", [
              "RQ1 — Does a GIN + PPO dispatching policy produce shorter schedules than classical dispatching rules on unseen instances of the training size?",
              "RQ2 — What does each component contribute? (a) GNN vs. no message passing (MLP + PPO); (b) RL vs. imitation of optimal schedules (behaviour cloning); (c) machine-sequencing edges in the graph (ablation).",
              "RQ3 — Does a policy trained only on 6×6 instances generalise to larger instances (10×10 to 20×15) and to the Taillard benchmarks?",
              "RQ4 — How robust are the learned policies to machine-unavailability windows that were never seen during training, and what does each method cost in run time?"]),
          ("p", "**Scope.** Deterministic processing times and the makespan objective; dynamic disruption is studied as "
                "machine-unavailability windows at test time. Flexible job shops, stochastic durations, due-date objectives "
                "and online job arrivals are out of scope (Section 7). We do not claim the GIN + PPO combination as a new "
                "method — it follows Zhang et al. [7]. The contribution of this project is a clean, from-scratch, fully "
                "reproducible implementation and a controlled study: a GNN-without-RL baseline trained on optimal schedules, a "
                "machine-edge ablation, rules applied in the standard Giffler–Thompson manner, statistical testing over five "
                "seeds, and a robustness test with unavailability windows.")]
    # ------------------------------------------------------------------ 2 related work
    B += [("h1", "2. Related work"),
          ("h2", "2.1 Classical job-shop scheduling"),
          ("p", "JSSP has been studied for more than sixty years; Błażewicz et al. [6] survey exact (branch and bound, "
                "constraint programming) and heuristic methods (dispatching rules, shifting bottleneck, tabu search, genetic "
                "algorithms). Giffler and Thompson [3] showed how to generate all *active* schedules, which contain an optimal "
                "one; applying a priority rule inside their conflict set is the standard way PDRs are used [4]. Taillard [5] "
                "published a portable instance generator and benchmark instances (ta01–ta80) that remain the reference test "
                "set. Modern constraint-programming solvers such as Google OR-Tools CP-SAT [18] solve small instances to "
                "optimality within seconds but need minutes to hours on larger ones."),
          ("h2", "2.2 Learning for combinatorial optimisation"),
          ("p", "Pointer networks [20] and attention models trained with RL [14] showed that neural networks can construct "
                "solutions to routing problems; Khalil et al. [13] combined graph embeddings with Q-learning for graph "
                "problems. Mazyavkina et al. [15] survey RL for combinatorial optimisation. These methods learn constructive "
                "heuristics that are fast at inference time, trading some optimality for speed and generality."),
          ("h2", "2.3 GNN + RL for scheduling"),
          ("p", "Zhang et al. [7] (L2D) encode the disjunctive graph with a Graph Isomorphism Network (GIN) [10] and train a "
                "size-agnostic dispatching policy with PPO [11]; their learned rules outperform classical PDRs and transfer to "
                "larger instances. Park et al. [8] use a GNN with different edge types for precedence and machine relations, "
                "also trained with PPO. Song et al. [9] extend the idea to flexible job shops with a heterogeneous graph of "
                "operations and machines. Tassel et al. [21] provide an RL environment for JSSP with a non-graph state. Our "
                "implementation follows L2D (GIN, PPO, lower-bound reward, size-agnostic actor) with two simplifications — "
                "operations are appended at the earliest feasible time on their machine instead of being inserted into idle "
                "gaps, and node features are the completion-time lower bound, a scheduled flag and the duration — and adds "
                "the controlled comparisons listed in Section 1.")]
    # ------------------------------------------------------------------ 3 data & graph
    n_ta = ts["Taillard 15x15"]
    B += [("h1", "3. Dataset and graph construction"),
          ("h2", "3.1 Instances and splits"),
          ("p", "No external dataset is needed: JSSP instances are fully described by processing times and machine orders, "
                "and the standard practice in this literature is to generate them [5, 7]. **Random instances** follow "
                "Taillard’s distribution: processing times are drawn uniformly from {1, …, 99} and each job visits the machines "
                "in a random permutation. The **Taillard benchmarks** ta01–ta10 (15 jobs × 15 machines) are regenerated in the "
                "notebook with Taillard’s published random-number generator and seeds [5] — no download is required; the "
                "notebook verifies job 0 of ta01 against the published instance and uses the known optimal makespans "
                "(1175–1274) as references. All instances are free of licence restrictions."),
          ("table", ["Split", "Size (J×M)", "Instances", "Seed", "Use"],
           [["Training", "6×6", f"{cfg['iters'] * cfg['n_envs']:,} (fresh each iteration)", "≥ 1 000 000", "PPO training"],
            ["Training (BC)", "6×6", f"{cfg['bc_instances']:,} solved by CP-SAT", "≥ 2 000 000", "behaviour cloning"],
            ["Validation", "6×6", "100", "10 000", "model selection only"],
            ["Test", "6×6", str(ts["6x6"]), "20 000", "in-distribution"],
            ["Test", "10×10", str(ts["10x10"]), "30 000", "generalisation"],
            ["Test", "15×15", str(ts["15x15"]), "40 000", "generalisation"],
            ["Test", "20×15", str(ts["20x15"]), "50 000", "generalisation"],
            ["Test", "15×15 (Taillard)", str(n_ta), "ta01–ta10", "benchmark"]],
           "Instance sets. Seed streams are disjoint, so no test instance can appear in training or validation.",
           [1.1, 1.2, 1.9, 1.0, 1.3]),
          ("h2", "3.2 Graph definition"),
          ("p", "The state of a partial schedule is a **dynamic, undirected, homogeneous graph** G_t = (V, E_t) with one node "
                "per operation (N = J·M nodes). Two edge types are used (Figure 1):"),
          ("bullets", ["**Precedence edges** connect consecutive operations of the same job (static: they never change).",
                       "**Machine edges** connect consecutive operations that have already been *scheduled* on the same "
                       "machine. They are added as decisions are taken, so the graph changes at every step and, at the end "
                       "of the episode, it encodes the complete machine sequence of the solution."]),
          ("p", "Each node v = O_jk carries three features: (1) the lower bound of its completion time C_LB(v)/1000 — the "
                "actual completion time if it is scheduled, otherwise the earliest feasible start of the job’s next "
                "operation plus the durations up to v; (2) a binary *scheduled* flag; (3) its processing time /99. There are "
                "no edge features. Both directions of each edge are used for message passing (symmetric adjacency) so that "
                "information about both predecessors and successors reaches every operation; self-loops are added by the "
                "GIN update."),
          ("figure", "fig_graph_example.png",
           "State graph of a 3×4 instance after six decisions. Rows are jobs, columns operation positions; filled nodes "
           "are scheduled; labels give the machine (M) and processing time (p). Dashed edges were added by the decisions."),
          ("p", "**Limitations of the data.** Random uniform instances are a standard but idealised benchmark: real shops "
                "have correlated processing times, machine flexibility, set-ups and release/due dates. Taillard ta01–ta10 are "
                "drawn from the same distribution, so they test benchmark comparability rather than distribution shift; the "
                "size-generalisation and unavailability experiments are the distribution-shift tests.")]
    # ------------------------------------------------------------------ 4 method
    B += [("h1", "4. Methodology"),
          ("h2", "4.1 Markov decision process"),
          ("table", ["Element", "Definition"],
           [["State s_t", "Graph G_t with node features, the candidate set (next unscheduled operation of every job) and the mask."],
            ["Action a_t", "A job j. Its next operation is placed on its machine at the earliest time ≥ max(job ready, machine ready) that does not overlap any unavailability window of that machine."],
            ["Mask", "Jobs whose operations are all scheduled are masked (logit −∞). Precedence and machine capacity are satisfied by construction, so infeasible actions are impossible."],
            ["Transition", "Deterministic: update start time, job/machine ready times, machine edge and lower bounds."],
            ["Reward", "r_t = max_v C_LB(s_t) − max_v C_LB(s_{t+1}) ≤ 0. The return telescopes to C_LB(s_0) − C_max, so maximising it minimises the makespan."],
            ["Discount, horizon", "γ = 1; every episode has exactly N = J·M steps (one per operation)."],
            ["Environment type", "Synthetic, exact simulator of the deterministic JSSP (Gymnasium API [17])."]],
           "MDP formulation.", [1.4, 5.0]),
          ("p", "Dispatching operations in the start-time order of any feasible schedule reproduces a schedule that is at "
                "least as good, so an optimal schedule is reachable in this action space; the notebook checks this by "
                "replaying CP-SAT optimal solutions, and checks that random dispatching always yields feasible schedules and "
                "that the rewards telescope exactly."),
          ("h2", "4.2 Proposed model: GIN encoder + actor–critic"),
          ("p", f"A three-layer Graph Isomorphism Network [10] (PyTorch Geometric `DenseGINConv` [16], hidden size 64, sum "
                "aggregation, learnable ε) computes h_v^(l+1) = ReLU(MLP^(l)((1+ε^(l)) h_v^(l) + Σ_{u∈N(v)} h_u^(l))). The "
                "graph embedding g is the mean of the final node embeddings. The **actor** scores each candidate operation "
                "with a two-hidden-layer MLP on [h_v ‖ g]; a softmax over unmasked jobs gives π(a|s). The **critic** estimates "
                "V(s) from g with a separate MLP. All weights are shared across nodes, so the same network runs on any "
                "instance size (Figure 2)."),
          ("figure", "fig_architecture.png", "Architecture of the proposed GIN + PPO dispatching policy and its interaction with the environment."),
          ("h2", "4.3 Training: PPO"),
          ("p", f"PPO [11] with the clipped surrogate objective, generalised advantage estimation [12] (λ = {cfg['lam']}), "
                f"value-loss weight {cfg['vf_coef']}, entropy bonus {cfg['ent_coef']}, Adam (learning rate {cfg['lr']}), "
                f"gradient clipping {cfg['grad_clip']} and reward scaling {cfg['reward_scale']}. Each of the {cfg['iters']} "
                f"iterations samples {cfg['n_envs']} new 6×6 instances, rolls out complete episodes with the stochastic "
                f"policy and performs {cfg['epochs']} epochs of minibatch updates (minibatch {cfg['minibatch']} transitions). "
                f"Every {cfg['eval_every']} iterations the greedy policy is evaluated on the validation set and the best "
                "parameters are kept. At test time the policy acts greedily."),
          ("p", "**Pseudocode.**"),
          ("numbered", ["Initialise actor–critic θ; best ← ∞.",
                        "For iteration = 1 … K: sample B random 6×6 instances; reset B environments.",
                        "For t = 1 … N: build the batched graph observation; sample a_t ~ π_θ(·|s_t) with masking; step all environments; store (s_t, a_t, log π, V, r_t).",
                        "Compute GAE advantages and returns (γ = 1, terminal value 0); normalise advantages.",
                        "For E epochs over shuffled minibatches: minimise −L_clip + c_v·(V − R)² − c_e·H(π).",
                        "Every k iterations: greedy validation makespan; if better than best, save θ.",
                        "Return the best θ."]),
          ("h2", "4.4 Comparison methods"),
          ("bullets", [
              "**Dispatching rules (heuristic baselines)** — FIFO (earliest possible start), SPT (shortest processing time), MWKR (most work remaining), MOR (most operations remaining) and Random. Following standard practice [3, 4] each rule chooses only within the Giffler–Thompson conflict set (the operations that compete for the machine that can finish an operation first), which makes them generate active schedules. (Our first implementation let the rules choose any job; SPT then produced schedules more than twice the optimum, so the standard, stronger variant is used.)",
              "**MLP + PPO (RL without a GNN encoder)** — identical PPO training and budget; each candidate is scored by an MLP from its own raw features, its job’s remaining work and remaining operations, and the mean feature vector of all operations. No message passing.",
              "**GIN + BC (GNN without RL)** — the same GIN network trained by supervised behaviour cloning (cross-entropy) to reproduce the dispatch order of CP-SAT optimal schedules of 2 000 training instances; model selection on the validation set.",
              "**Ablation: GIN + PPO without machine edges** — the graph keeps only the static precedence edges, so the encoder cannot see machine sequencing decisions.",
              "**OR-Tools CP-SAT [18]** — exact model with interval variables and no-overlap constraints, run with a time limit; it is the optimality reference, not a speed competitor."])]
    # ------------------------------------------------------------------ 5 setup
    hw = env.get("gpu") or "CPU"
    B += [("h1", "5. Experimental setup"),
          ("bullets", [
              f"**Hardware/software.** {hw} (6 GB) with CUDA {env.get('cuda')}, 12-thread Intel CPU, 7.6 GB RAM; Python {env['python']}, PyTorch {env['torch']}, PyTorch Geometric 2.8.1, Gymnasium 1.4.0, OR-Tools 9.15, NumPy {env['numpy']}, pandas {env['pandas']}.",
              f"**Seeds.** Every learned method is trained with {len(env['seeds'])} independent seeds ({', '.join(map(str, env['seeds']))}); seeds control network initialisation, training instances and sampling.",
              "**Budgets.** All PPO methods use the same number of iterations, environments and updates; the hyper-parameters were tuned lightly for GIN + PPO on the validation set (2 vs. 3 GIN layers, learning rate 3·10⁻⁴ vs. 10⁻⁴, single seed) and then used unchanged for the MLP and ablation variants. The feature design was revised once after the first full run (v1 → final, Section 6.2); both versions are reported. BC uses its own budget (2 000 solved instances, 30 epochs).",
              "**Metrics.** Makespan; optimality gap 100·(C_max/C_ref − 1) where C_ref is the CP-SAT schedule (proven optimal on all 6×6 and 10×10 test instances, best found within 20 s on 15×15/20×15) or the known optimum for Taillard; wall-clock time per instance; training time.",
              "**Statistics.** For each learned method the mean gap is computed per seed and reported as mean ± standard deviation across seeds. Paired two-sided Wilcoxon signed-rank tests compare GIN + PPO (makespan averaged over seeds) with each alternative on the same instances; win rates are also reported.",
              f"**CP-SAT limits.** {', '.join(f'{k}: {v} s' for k, v in env['cpsat_limits'].items())}, 8 worker threads."])]
    B += results_blocks(R)
    B += discussion_blocks(R)
    B += conclusion_blocks(R)
    B += [("h1", "9. References"), ("refs", REFS),
          ("h1", "Appendix B. First-iteration (v1) variants"),
          ("p", "All runs are reported. The v1 models use fixed-scale features (times / 1000) and no job-level features."),
          ("table", ["Method"] + [s.replace("Taillard 15x15", "Taillard") for s in SETS],
           [[NAMES[m]] + [R.gap(s, m) for s in SETS] for m in ["GIN-PPO-v1", "GIN-BC-v1", "GIN-PPO-noME-v1"]],
           "Optimality gap (%) of the v1 variants, mean ± std over 5 seeds.", [2.3] + [0.83] * 5, (), 8.5),
          ("h1", "Appendix A. Reproducibility details"),
          ("bullets", [
              "Repository: https://github.com/ahmedashrafmm/jssp-gnn-rl — the single notebook `JSSP_GNN_RL.ipynb` (saved with outputs) reproduces every table and figure; `README.md` gives the exact commands.",
              f"Configuration hash {env['config_hash']}; full configuration and library versions in `results/environment.json`; raw per-instance results in `results/eval_raw_{env['config_hash']}.csv`.",
              "Trained models for all methods and seeds are in `checkpoints/`; re-running the notebook re-uses them (delete the folder to retrain).",
              "Unit tests (27) in `_dev/tests` check simulator feasibility, the Taillard generator, reward telescoping, rule and solver correctness, action masking, size-agnostic inference and learning progress.",
              "AI assistance: the implementation, experiments and this report were produced with the help of an AI coding assistant (Anthropic Claude via Claude Code); the team reviewed the work and is responsible for it. Libraries used: PyTorch, PyTorch Geometric, Gymnasium, OR-Tools, NumPy, pandas, SciPy, Matplotlib. No pretrained models or third-party code were reused."])]
    return B
