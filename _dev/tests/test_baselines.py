import numpy as np

from lib.instances import make_set
from lib.env import JSSPEnv, check_schedule
from lib.baselines import RULES, run_rule, solve_cpsat, replay_order, expert_actions


def test_rules_give_valid_schedules():
    env = JSSPEnv()
    for inst in make_set(6, 6, 5, seed=11):
        for name in RULES:
            ms, secs = run_rule(name, inst, env=env)
            assert check_schedule(inst[0], inst[1], env.start)
            assert ms == env.makespan and secs >= 0


def test_rules_differ():
    inst = make_set(10, 10, 1, seed=3)[0]
    results = {name: run_rule(name, inst)[0] for name in RULES}
    assert len(set(results.values())) > 1


def test_cpsat_optimal_on_small_and_beats_rules():
    for inst in make_set(6, 6, 10, seed=12):
        res = solve_cpsat(inst, time_limit=10)
        assert res["optimal"]
        assert check_schedule(inst[0], inst[1], res["start"])
        assert res["makespan"] <= min(run_rule(n, inst)[0] for n in RULES)


def test_replaying_cpsat_order_reaches_optimum():
    env = JSSPEnv()
    for inst in make_set(6, 6, 5, seed=13):
        res = solve_cpsat(inst, time_limit=10)
        assert replay_order(inst, res["start"], env=env) == res["makespan"]
        assert len(expert_actions(inst, res["start"])) == 36


def test_cpsat_time_limit_reports_not_optimal():
    inst = make_set(15, 15, 1, seed=14)[0]
    res = solve_cpsat(inst, time_limit=0.05)
    assert res["optimal"] is False
    assert res["makespan"] is not None
    assert check_schedule(inst[0], inst[1], res["start"])


def test_cpsat_with_breakdowns_respects_windows():
    inst = make_set(5, 5, 1, seed=15)[0]
    bd = [(0, 10, 50), (3, 0, 40)]
    res = solve_cpsat(inst, time_limit=10, breakdowns=bd)
    assert check_schedule(inst[0], inst[1], res["start"], bd)
    assert res["makespan"] >= solve_cpsat(inst, time_limit=10)["makespan"]
