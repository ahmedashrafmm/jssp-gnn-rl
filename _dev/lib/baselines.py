"""Baselines: priority dispatching rules and the OR-Tools CP-SAT solver (reference optimum)."""
import time
import numpy as np
from ortools.sat.python import cp_model

from .env import JSSPEnv  # nb:skip


def _rule_action(name, env, rng):
    valid = np.flatnonzero(env.next_op < env.n_m)
    nxt = env.next_op[valid]
    if name == "FIFO":    # earliest-available operation first
        key = np.maximum(env.job_ready[valid], env.mach_ready[env.mch[valid, nxt]])
    elif name == "SPT":   # shortest processing time
        key = env.dur[valid, nxt]
    elif name == "MWKR":  # most work remaining
        key = -np.array([env.dur[j, env.next_op[j]:].sum() for j in valid])
    elif name == "MOR":   # most operations remaining
        key = -(env.n_m - nxt)
    elif name == "RANDOM":
        return int(rng.choice(valid))
    else:
        raise ValueError(name)
    return int(valid[np.argmin(key)])  # ties -> lowest job index


RULES = ["FIFO", "SPT", "MWKR", "MOR", "RANDOM"]


def run_rule(name, inst, breakdowns=None, env=None, seed=0):
    """Dispatch an instance with a priority rule. Returns (makespan, seconds)."""
    env = env or JSSPEnv()
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    env.reset(options=dict(instance=inst, breakdowns=breakdowns))
    done = False
    while not done:
        _, _, done, _, _ = env.step(_rule_action(name, env, rng))
    return env.makespan, time.perf_counter() - t0


def solve_cpsat(inst, time_limit=10.0, breakdowns=None, workers=8):
    """Minimum-makespan schedule with CP-SAT. optimal=True only if proven optimal within the limit."""
    dur, mch = inst
    n_j, n_m = dur.shape
    horizon = int(dur.sum()) + sum(b for _, _, b in breakdowns or [])
    model = cp_model.CpModel()
    starts = [[model.NewIntVar(0, horizon, "") for _ in range(n_m)] for _ in range(n_j)]
    per_machine = [[] for _ in range(n_m)]
    for j in range(n_j):
        for k in range(n_m):
            d = int(dur[j, k])
            iv = model.NewIntervalVar(starts[j][k], d, starts[j][k] + d, "")
            per_machine[mch[j, k]].append(iv)
            if k > 0:
                model.Add(starts[j][k] >= starts[j][k - 1] + int(dur[j, k - 1]))
    for m, a, b in breakdowns or []:
        per_machine[m].append(model.NewIntervalVar(int(a), int(b - a), int(b), ""))
    for ivs in per_machine:
        model.AddNoOverlap(ivs)
    cmax = model.NewIntVar(0, horizon, "cmax")
    for j in range(n_j):
        model.Add(cmax >= starts[j][n_m - 1] + int(dur[j, n_m - 1]))
    model.Minimize(cmax)
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit)
    solver.parameters.num_workers = workers
    t0 = time.perf_counter()
    status = solver.Solve(model)
    secs = time.perf_counter() - t0
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return dict(makespan=None, optimal=False, seconds=secs, start=None)
    start = np.array([[solver.Value(starts[j][k]) for k in range(n_m)] for j in range(n_j)])
    return dict(makespan=int(solver.Value(cmax)), optimal=status == cp_model.OPTIMAL,
                seconds=secs, start=start, bound=int(solver.BestObjectiveBound()))


def expert_actions(inst, start):
    """Job sequence that dispatches operations in order of their start times in `start`."""
    dur, _ = inst
    n_j, n_m = dur.shape
    order = sorted(((start[j, k], j, k) for j in range(n_j) for k in range(n_m)))
    return [j for _, j, _ in order]


def replay_order(inst, start, env=None, breakdowns=None):
    """Makespan obtained by dispatching in the start-time order of a given schedule."""
    env = env or JSSPEnv()
    env.reset(options=dict(instance=inst, breakdowns=breakdowns))
    for j in expert_actions(inst, start):
        env.step(j)
    return env.makespan
