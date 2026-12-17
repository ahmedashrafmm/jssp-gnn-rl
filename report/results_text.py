"""Results, discussion and conclusion sections of the report — all numbers read from results/."""
from common import NAMES, SETS, METHOD_ORDER, RULES


def _p(v):
    return "< 0.001" if v < 0.001 else f"{v:.3f}"


def _stat(R, s, other):
    d = R.stats[(R.stats.set == s) & (R.stats.versus == other)].iloc[0]
    return d


def abstract(R):
    g = R.g
    return (
        "Job-shop scheduling (JSSP) is a strongly NP-hard sequential decision problem that factories usually solve with "
        "simple priority dispatching rules. We formulate dispatching as a Markov decision process on the disjunctive graph "
        "and train a Graph Isomorphism Network (GIN) actor–critic with proximal policy optimisation (PPO) on random 6×6 "
        "instances, following Zhang et al. (NeurIPS 2020). Under a controlled protocol (5 seeds, disjoint splits, "
        "statistical tests) we compare it with five dispatching rules, an MLP + PPO agent without message passing, the "
        "same GIN trained by behaviour cloning of optimal schedules, two ablations and the OR-Tools CP-SAT solver, on "
        "unseen instances up to 20×15, the Taillard ta01–ta10 benchmarks and scenarios with machine-unavailability "
        f"windows. The proposed policy reduces the optimality gap of the best rule from {g('6x6', R.best_rule('6x6')):.1f} % to "
        f"{g('6x6', 'GIN-PPO'):.1f} % on 6×6 and from {g('10x10', R.best_rule('10x10')):.1f} % to {g('10x10', 'GIN-PPO'):.1f} % "
        f"on 10×10 (p < 0.001), is on par with the best rule on Taillard ({g('Taillard 15x15', 'GIN-PPO'):.1f} % vs. "
        f"{g('Taillard 15x15', R.best_rule('Taillard 15x15')):.1f} %, not significant) and slightly behind it on 20×15, while "
        "running in milliseconds instead of the tens of seconds CP-SAT needs. RL clearly outperforms imitation of optimal "
        "schedules. Our first version with fixed-scale features collapsed on larger instances "
        f"({g('15x15', 'GIN-PPO-v1'):.0f} % gap on 15×15); instance-normalised and job-level features fixed this. "
        f"However, an MLP + PPO baseline with the same job-level features was the best learned method on every test set "
        f"({g('6x6', 'MLP-PPO'):.1f}–{g('20x15', 'MLP-PPO'):.1f} %), so in this setting graph message passing did not add "
        "value — a negative result we report and analyse.")


def _gap_table(R, methods, caption):
    header = ["Method"] + [s.replace("Taillard 15x15", "Taillard") for s in SETS]
    rows = [[NAMES[m]] + [R.gap(s, m) for s in SETS] for m in methods]
    return ("table", header, rows, caption, [2.3] + [0.83] * len(SETS), (0,), 8.5)


def results_blocks(R):
    g = R.g
    B = [("h1", "6. Results and analysis")]
    # main table
    main = ["GIN-PPO", "MLP-PPO", "GIN-BC", "GIN-PPO-noME", "GIN-PPO-v1", "FIFO", "SPT", "MWKR", "MOR", "RANDOM", "CP-SAT"]
    B += [("h2", "6.1 Main comparison (RQ1, RQ2)"),
          ("p", "Table 3 reports the optimality gap of every method on every test set. Learned methods are trained on 6×6 "
                "only; values are the mean ± standard deviation over five seeds (rules are deterministic, Random uses a "
                "fixed seed). Figure 3 visualises the main methods."),
          _gap_table(R, main, "Optimality gap (%) on the test sets, mean ± std over 5 seeds (lower is better)."),
          ("figure", "fig_gap_by_size.png", "Optimality gap by test set; error bars show the standard deviation over seeds.")]
    b6, b10 = R.best_rule("6x6"), R.best_rule("10x10")
    s6, s10, s15, s20, sta = (_stat(R, s, R.best_rule(s)) for s in SETS)
    B += [("p", f"**RQ1 — versus dispatching rules.** On the training size the proposed GIN + PPO reaches "
                f"{g('6x6', 'GIN-PPO'):.1f} % against {g('6x6', b6):.1f} % for the best rule ({b6}); it produces a shorter "
                f"schedule on {s6.win_rate * 100:.0f} % of the instances (Wilcoxon p {_p(s6.wilcoxon_p)}). The advantage "
                f"holds on 10×10 ({g('10x10', 'GIN-PPO'):.1f} % vs. {g('10x10', b10):.1f} % for {b10}; "
                f"{s10.win_rate * 100:.0f} % wins, p {_p(s10.wilcoxon_p)}). On the larger sizes the learned policy falls "
                f"slightly behind the best rule: {g('15x15', 'GIN-PPO'):.1f} % vs. {g('15x15', R.best_rule('15x15')):.1f} % "
                f"on 15×15 and {g('20x15', 'GIN-PPO'):.1f} % vs. {g('20x15', R.best_rule('20x15')):.1f} % on 20×15; on the "
                f"Taillard benchmarks the difference ({g('Taillard 15x15', 'GIN-PPO'):.1f} % vs. "
                f"{g('Taillard 15x15', R.best_rule('Taillard 15x15')):.1f} %) is not significant (p {_p(sta.wilcoxon_p)}). "
                "SPT, which targets flow time, is the weakest rule for makespan, as reported in the literature."),
          ("p", f"**RQ2a — GNN vs. no GNN.** The MLP + PPO agent is the best learned method on every test set "
                f"({g('6x6', 'MLP-PPO'):.1f} %, {g('10x10', 'MLP-PPO'):.1f} %, {g('15x15', 'MLP-PPO'):.1f} %, "
                f"{g('20x15', 'MLP-PPO'):.1f} %, {g('Taillard 15x15', 'MLP-PPO'):.1f} %) and beats GIN + PPO on "
                f"{(1 - _stat(R, '15x15', 'MLP-PPO').win_rate) * 100:.0f} % of the 15×15 instances. It is also the only "
                "learned method that beats the best rule on every size. Its input — each candidate's completion-time bound, "
                "duration, its job's remaining work and remaining operations — summarises exactly the information the "
                "classical MWKR/MOR rules use, and a small MLP learns to combine it well. In this setting, message passing "
                "over the disjunctive graph did not add information the policy could exploit; Section 7 discusses why."),
          ("p", f"**RQ2b — RL vs. imitation.** With the same network and features, PPO beats behaviour cloning of CP-SAT "
                f"optimal dispatch orders on every size, and the gap widens with size ({g('6x6', 'GIN-BC'):.1f} % → "
                f"{g('20x15', 'GIN-BC'):.1f} % for BC vs. {g('6x6', 'GIN-PPO'):.1f} % → {g('20x15', 'GIN-PPO'):.1f} % for "
                f"PPO; {_stat(R, '20x15', 'GIN-BC').win_rate * 100:.0f} % wins on 20×15). Imitation suffers from "
                "compounding errors: once the policy deviates from the expert it reaches states never seen in the "
                "demonstrations, whereas PPO learns from its own state distribution and directly from the makespan.")]
    # ablations
    B += [("h2", "6.2 Ablations"),
          ("p", f"**Machine edges.** Removing the machine-sequencing edges changes little on 6×6 "
                f"({g('6x6', 'GIN-PPO-noME'):.1f} % vs. {g('6x6', 'GIN-PPO'):.1f} %) but costs "
                f"{g('15x15', 'GIN-PPO-noME') - g('15x15', 'GIN-PPO'):.1f} and {g('20x15', 'GIN-PPO-noME') - g('20x15', 'GIN-PPO'):.1f} "
                "points on 15×15 and 20×15: the machine edges help most where machines are more congested."),
          ("p", f"**Feature normalisation (v1 → final).** Our first implementation (v1) followed L2D and divided all times "
                f"by a constant (1000). It worked on 6×6 ({g('6x6', 'GIN-PPO-v1'):.1f} %) but collapsed on larger instances "
                f"({g('15x15', 'GIN-PPO-v1'):.1f} ± {R.row('15x15', 'GIN-PPO-v1').gap_std:.0f} % on 15×15, "
                f"{g('20x15', 'GIN-PPO-v1'):.1f} % on 20×15), with very large variance across seeds. The completion-time "
                "features of a 15×15 instance are about three times larger than anything seen in training, and sum "
                "aggregation over three GIN layers amplifies the shift. The final models divide times by the instance’s own "
                "makespan lower bound and give the actor each job’s remaining work and operations; this reduced the 15×15 gap "
                f"to {g('15x15', 'GIN-PPO'):.1f} % and the seed variance to ±{R.row('15x15', 'GIN-PPO').gap_std:.1f}. An "
                "exploratory single-seed check (`results/exploratory_feature_check.txt`) indicates that most of the gain comes "
                "from the job-level features (normalisation alone: 1803 vs. 1490 mean makespan on 15×15). All v1 runs are "
                "kept in the results (Appendix B)."),
          ("figure", "fig_learning_curves.png",
           "Validation makespan during training (mean ± std over 5 seeds) with the best rules and the optimum on 6×6.")]
    # robustness
    ks = sorted(R.rob.k.unique())
    rob_methods = ["GIN-PPO", "MLP-PPO", "GIN-BC", "GIN-PPO-noME", "GIN-PPO-v1", "MWKR", "MOR", "FIFO", "SPT"]
    B += [("h2", "6.3 Generalisation and robustness (RQ3, RQ4)"),
          ("p", "**Size generalisation.** All final learned policies run unchanged on instances with up to 300 operations "
                "(8× the training graph) and degrade gracefully; the MLP stays within 20 % of the reference everywhere. "
                "Gaps grow for every method with size because larger instances are harder for any constructive heuristic."),
          ("p", f"**Machine-unavailability windows.** On 50 10×10 instances with k ∈ {{{', '.join(map(str, ks))}}} random "
                "unavailability windows that no policy saw during training (Table 4, Figure 5), the ranking of methods is "
                "unchanged and no learned policy degrades: their gap to a clairvoyant CP-SAT that knows all windows in "
                "advance stays essentially constant. The policies observe the windows only through the completion-time "
                "lower bounds, which already account for them."),
          ("table", ["Method"] + [f"k = {k}" for k in ks],
           [[NAMES[m]] + [R.rob_cell(k, m) for k in ks] for m in rob_methods],
           "Gap (%) to clairvoyant CP-SAT on 10×10 instances with k unavailability windows (mean ± std over seeds).",
           [2.6] + [0.95] * len(ks), (0,), 9),
          ("figure", "fig_robustness.png", "Robustness to machine-unavailability windows (10×10).", 5.6)]
    # runtime
    rt = R.summary.set_index(["set", "method"]).ms_per_inst
    tr = {k: R.train_minutes(k) for k in ["GIN-PPO", "MLP-PPO", "GIN-BC"]}
    B += [("h2", "6.4 Computational cost"),
          ("table", ["Method", "6×6", "10×10", "15×15", "20×15", "Taillard"],
           [[NAMES[m]] + [f"{rt[(s, m)]:.1f} ms" if m != "CP-SAT" else f"{rt[(s, m)] / 1000:.1f} s" for s in SETS]
            for m in ["GIN-PPO", "MLP-PPO", "MOR", "CP-SAT"]],
           "Wall-clock time per instance. Learned policies: batched greedy inference (GPU); CP-SAT: 8 threads, time-limited.",
           [2.3, 0.83, 0.83, 0.83, 0.83, 0.83], (0,), 9),
          ("p", f"Training one GIN + PPO model took {tr['GIN-PPO'][0]:.0f} ± {tr['GIN-PPO'][1]:.0f} min "
                f"(2 000 iterations; GPU and CPU workers), MLP + PPO {tr['MLP-PPO'][0]:.0f} min and behaviour cloning "
                f"{tr['GIN-BC'][0]:.0f} min (including solving 2 000 instances with CP-SAT). The environment step is "
                "single-threaded Python, so training is CPU-bound (GPU utilisation ≈ 10 %); the 35 models were trained by "
                "running several worker processes in parallel. At inference the learned dispatchers are 2–3 orders of "
                "magnitude faster than CP-SAT on 15×15 instances, but still slower than the rules (Python overhead)."),
          ("figure", "fig_gantt.png", "Schedules for one 6×6 test instance: best rule, GIN + PPO and the CP-SAT optimum.", 5.8)]
    return B


def discussion_blocks(R):
    g = R.g
    return [
        ("h1", "7. Discussion and limitations"),
        ("p", "**Why did the GNN not beat the MLP?** Three factors are likely. (i) *Receptive field:* a three-layer GIN only "
              "aggregates information from three hops, but the quantities that drive good dispatching — remaining work of a "
              "job, load of a machine — depend on chains of up to 15 operations; the MLP receives the job-level aggregates "
              "directly. (ii) *Weak graph signal:* the machine edges only exist for operations that are already scheduled, "
              "so the encoder sees little about future machine contention. (iii) *Budget:* both agents got the same "
              "64 000 training instances; graph models usually need more data and tuning, and we tuned only lightly. "
              "Richer graph designs — heterogeneous operation/machine graphs [9], separate edge types [8], deeper networks "
              "or virtual nodes — address exactly these points."),
        ("p", "**Failure cases.** Without normalisation the GIN policies are unstable across seeds on large instances "
              f"(v1: ±{R.row('20x15', 'GIN-PPO-v1').gap_std:.0f} points on 20×15). Behaviour cloning degrades fastest with "
              "size. All learned policies are slower than rules at inference because of Python overhead."),
        ("p", "**Threats to validity.** Instances are random uniform (Taillard-style); real shops have correlated durations, "
              "set-ups and due dates. Only one training size was used. Hyper-parameters were tuned for GIN + PPO on one seed "
              "and reused for the other variants. The CP-SAT references for 15×15 and 20×15 are near-optimal (on average "
              "1.5 % and 3.7 % above the solver's lower bound), so true gaps there are slightly larger. The environment "
              "appends operations instead of inserting them into idle gaps, which restricts the schedules a policy can "
              "build compared with L2D, although the optimum remains reachable. Training used both GPU and CPU processes; "
              "the device of every model is recorded."),
        ("p", "**Ethics and safety.** The work uses synthetic data only. Automated schedulers affect workloads and "
              "deadlines in real factories, so learned dispatchers should be deployed with human oversight and fall-back "
              "rules, and validated on the target shop's own data."),
    ]


def conclusion_blocks(R):
    g = R.g
    return [
        ("h1", "8. Conclusion and future work"),
        ("p", "We implemented a complete, tested and reproducible GNN + RL pipeline for job-shop scheduling and evaluated it "
              f"under a controlled protocol. The GIN + PPO dispatcher learns rules that beat classical dispatching rules on "
              f"the training size and one size larger ({g('6x6', 'GIN-PPO'):.1f} % and {g('10x10', 'GIN-PPO'):.1f} % gap vs. "
              f"{g('6x6', R.best_rule('6x6')):.1f} % and {g('10x10', R.best_rule('10x10')):.1f} %), RL clearly beats imitation "
              "of optimal schedules, and all learned policies are robust to unseen machine-unavailability windows. We also "
              "found — and fixed — a generalisation failure caused by fixed-scale features, and observed that a simple MLP "
              "with job-level features was the strongest learned dispatcher, so the graph encoder did not provide an "
              "advantage in this setting."),
        ("p", "**Future work:** heterogeneous or deeper graph encoders with machine nodes; training on mixed instance sizes; "
              "Giffler–Thompson action masking for the agent (about 1 % better in our tuning); left-shift insertion; "
              "flexible job shops, stochastic durations and online job arrivals; and comparison with improvement-based "
              "neural methods and metaheuristics."),
    ]
