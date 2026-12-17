"""Slide text — numbers read from results/ via the Results object."""
from pptx.dml.color import RGBColor


def TEXT(R):
    g = R.g
    br = R.best_rule
    B = lambda t: (t, {"bold": True})
    rt = R.summary.set_index(["set", "method"]).ms_per_inst
    return {
        "problem_bullets": [
            [B("Job-shop scheduling: "), ("J jobs, M machines, each job visits the machines in its own order; minimise the makespan.", {})],
            [B("Exact solvers "), ("(CP-SAT) need 15–40 s per 15×15 instance and do not scale.", {})],
            [B("Dispatching rules "), ("(SPT, MWKR, MOR…) are instant but myopic: the best rule is 14–28 % above optimal.", {})],
            [B("Idea: "), ("learn the dispatching rule with RL, reading the schedule as a graph with a GNN.", {})],
            [("Right: the same 6×6 instance scheduled by the best rule, our policy and the optimal solver.", {"color": RGBColor(0x77, 0x77, 0x77)})],
        ],
        "questions": [
            ("RQ1 · Beat the rules?", "Does GIN + PPO produce shorter schedules than classical dispatching rules on unseen instances?"),
            ("RQ2 · What helps?", "GNN vs. no GNN (MLP), RL vs. imitation of optimal schedules, machine edges, feature design."),
            ("RQ3 · Generalise?", "Trained on 6×6 only — does it work on 10×10, 15×15, 20×15 and the Taillard benchmarks?"),
            ("RQ4 · Robust & fast?", "Unseen machine-unavailability windows; run time against the CP-SAT solver."),
        ],
        "graph_bullets": [
            [B("Nodes: "), ("one per operation (N = J·M).", {})],
            [B("Precedence edges: "), ("consecutive operations of a job (static).", {})],
            [B("Machine edges: "), ("added when an operation is scheduled after another on the same machine — the graph changes every step.", {})],
            [B("Node features: "), ("completion-time lower bound, scheduled flag, duration — normalised by the instance's own makespan bound.", {})],
            [B("Data: "), ("random Taillard-style instances (no download) + Taillard ta01–ta10 regenerated from the published generator.", {})],
        ],
        "mdp_cards": [
            ("State", "The current graph with features, plus the next unscheduled operation of every job (candidates)."),
            ("Action", "Choose a job; its next operation starts at the earliest feasible time on its machine."),
            ("Mask", "Finished jobs get logit −∞, so infeasible actions are impossible; precedence and capacity hold by construction."),
            ("Reward", "Decrease of the max completion-time lower bound. Return = LB₀ − makespan, so maximising return minimises makespan."),
            ("Episode", "Exactly J·M steps, γ = 1. Deterministic transitions; Gymnasium interface."),
            ("Checks", "27 unit tests: feasibility, reward telescoping, optimum reachable, Taillard generator, scale invariance."),
        ],
        "arch_note": "3 GIN layers (PyTorch Geometric DenseGINConv), hidden 64. The actor also receives each job's remaining work and "
                     "remaining operations. PPO: clip 0.2, GAE λ 0.95, 2 000 iterations × 32 fresh 6×6 instances; best "
                     "validation checkpoint kept.",
        "methods": [
            [B("GIN + PPO "), ("— proposed", {})],
            [B("MLP + PPO "), ("— RL without a GNN (same features)", {})],
            [B("GIN + BC "), ("— GNN without RL (imitates CP-SAT optimal schedules)", {})],
            [B("Ablations "), ("— no machine edges; v1 fixed-scale features", {})],
            [B("Rules "), ("— FIFO, SPT, MWKR, MOR, Random (Giffler–Thompson)", {})],
            [B("CP-SAT "), ("— exact solver, optimality reference", {})],
        ],
        "protocol": [
            "Train on 6×6 only; 5 seeds per learned method",
            "Test: 100 × 6×6, 100 × 10×10, 50 × 15×15, 50 × 20×15, Taillard ta01–ta10 (disjoint seeds)",
            "Metric: optimality gap to CP-SAT (proven optimal on 6×6/10×10) or known optimum",
            "Mean ± std over seeds; paired Wilcoxon tests",
            "Robustness: 0–5 unseen machine-unavailability windows",
        ],
        "main_title": "Learned policies beat the rules; the MLP does best",
        "main_sub": "Optimality gap (%), lower is better; mean over 5 seeds; trained on 6×6 only",
        "main_stats": [
            (f"{g('6x6', br('6x6')) - g('6x6', 'GIN-PPO'):.1f} pts", f"GIN + PPO better than the best rule on 6×6 ({g('6x6', 'GIN-PPO'):.1f} % vs. {g('6x6', br('6x6')):.1f} %, p < 0.001)"),
            (f"{g('20x15', 'GIN-BC') - g('20x15', 'GIN-PPO'):.0f} pts", f"RL beats imitation of optimal schedules on 20×15"),
            (f"{g('20x15', 'MLP-PPO'):.1f} %", "MLP + PPO on 20×15 — best learned method on every test set"),
        ],
        "abl_title": "Feature design mattered more than machine edges",
        "abl_sub": "Optimality gap (%) of GIN + PPO variants, mean over 5 seeds",
        "abl_bullets": [
            [B("v1 collapsed "), (f"outside the training size: {g('15x15', 'GIN-PPO-v1'):.0f} % on 15×15 (times / 1000 grow with instance size).", {})],
            [B("Fix: "), (f"normalise by the instance's makespan bound + job-level features → {g('15x15', 'GIN-PPO'):.1f} %.", {})],
            [B("Job features "), ("gave most of the gain (exploratory single-seed check).", {})],
            [B("Machine edges "), (f"help on large instances: +{g('20x15', 'GIN-PPO-noME') - g('20x15', 'GIN-PPO'):.1f} pts on 20×15 without them.", {})],
        ],
        "rob_title": "Robust to unseen machine breakdowns, and fast",
        "rob_sub": "10×10, gap (%) to a clairvoyant CP-SAT that knows all windows in advance",
        "runtime_rows": [
            ["GIN + PPO", f"{rt[('15x15', 'GIN-PPO')]:.0f} ms", f"{rt[('20x15', 'GIN-PPO')]:.0f} ms"],
            ["MLP + PPO", f"{rt[('15x15', 'MLP-PPO')]:.0f} ms", f"{rt[('20x15', 'MLP-PPO')]:.0f} ms"],
            ["MOR rule", f"{rt[('15x15', 'MOR')]:.0f} ms", f"{rt[('20x15', 'MOR')]:.0f} ms"],
            ["CP-SAT", f"{rt[('15x15', 'CP-SAT')] / 1000:.1f} s", f"{rt[('20x15', 'CP-SAT')] / 1000:.1f} s"],
        ],
        "runtime_note": "The ranking does not change with 1–5 windows the policies never saw in training. Learned "
                        "dispatchers are ~200× faster than CP-SAT on 15×15.",
        "conclusions": [
            f"GIN + PPO beats the best rule on 6×6 and 10×10; on par on Taillard",
            "RL clearly beats imitation of optimal schedules",
            "Fixed-scale features broke generalisation; normalisation fixed it",
            "An MLP with job features was the best learned dispatcher",
        ],
        "limitations": [
            "Synthetic uniform instances, one training size",
            "Light tuning (one seed, GIN only)",
            "CP-SAT reference near-optimal on 15×15/20×15",
            "GIN + PPO itself is not new (Zhang et al., 2020)",
        ],
        "future": [
            "Heterogeneous / deeper GNNs with machine nodes",
            "Training on mixed instance sizes",
            "Giffler–Thompson action mask for the agent",
            "Flexible job shops, stochastic durations",
        ],
        "repro": [
            "github.com/ahmedashrafmm/jssp-gnn-rl",
            "One executed notebook: JSSP_GNN_RL.ipynb",
            "35 trained models, raw results, 27 unit tests",
            "Python 3.14, PyTorch 2.13, PyG 2.8, OR-Tools 9.15",
            "AI-assisted (Claude Code); reviewed by the team",
        ],
        "refs": [
            "Zhang et al., Learning to dispatch for JSSP via deep RL, NeurIPS 2020",
            "Park et al., Learning to schedule job-shop problems, IJPR 59(11), 2021",
            "Song et al., Flexible job-shop scheduling via GNN and DRL, IEEE TII 19(2), 2023",
            "Xu et al., How powerful are graph neural networks?, ICLR 2019",
            "Schulman et al., Proximal policy optimization algorithms, 2017",
            "Taillard, Benchmarks for basic scheduling problems, EJOR 64, 1993",
            "Giffler & Thompson, Operations Research 8(4), 1960",
        ],
    }
