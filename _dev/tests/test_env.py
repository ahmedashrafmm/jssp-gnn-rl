import numpy as np

from lib.instances import gen_instance, make_set, taillard
from lib.env import JSSPEnv, check_schedule, earliest_start


def test_random_instance_shape_and_ranges():
    dur, mch = gen_instance(6, 5, np.random.default_rng(0))
    assert dur.shape == (6, 5) and mch.shape == (6, 5)
    assert dur.min() >= 1 and dur.max() <= 99
    for row in mch:  # every job visits every machine exactly once
        assert sorted(row.tolist()) == list(range(5))


def test_make_set_is_deterministic_and_seed_dependent():
    a = make_set(6, 6, 3, seed=1)
    b = make_set(6, 6, 3, seed=1)
    c = make_set(6, 6, 3, seed=2)
    assert all((x[0] == y[0]).all() and (x[1] == y[1]).all() for x, y in zip(a, b))
    assert not (a[0][0] == c[0][0]).all()


def test_taillard_ta01_matches_published_instance():
    dur, mch = taillard(1)
    assert dur.shape == (15, 15)
    assert dur[0].tolist() == [94, 66, 10, 53, 26, 15, 65, 82, 10, 27, 93, 92, 96, 70, 83]
    assert mch[0].tolist() == [6, 12, 4, 7, 3, 2, 10, 11, 8, 14, 9, 13, 5, 0, 1]


def _run_random(env, inst, rng, breakdowns=None):
    obs, _ = env.reset(options=dict(instance=inst, breakdowns=breakdowns))
    total, done = 0.0, False
    while not done:
        a = rng.choice(np.flatnonzero(obs["mask"]))
        obs, r, done, trunc, info = env.step(int(a))
        total += r
    return total


def test_random_policy_gives_valid_schedule_and_reward_telescopes():
    rng = np.random.default_rng(0)
    env = JSSPEnv()
    for inst in make_set(6, 6, 20, seed=5):
        env.reset(options=dict(instance=inst))
        lb0 = env.lb_max
        total = _run_random(env, inst, rng)
        assert check_schedule(inst[0], inst[1], env.start)
        assert np.isclose(total, lb0 - env.makespan)


def test_observation_contents():
    env = JSSPEnv()
    inst = make_set(3, 3, 1, seed=0)[0]
    obs, _ = env.reset(options=dict(instance=inst))
    assert obs["adj"].shape == (9, 9) and obs["feat"].shape[0] == 9
    assert obs["cand"].tolist() == [0, 3, 6] and obs["mask"].all()
    # only precedence edges before any decision, symmetric
    assert obs["adj"].sum() == 2 * 3 * 2 and (obs["adj"] == obs["adj"].T).all()
    obs, *_ = env.step(0)
    assert obs["cand"].tolist() == [1, 3, 6]


def test_machine_edges_added_only_when_enabled():
    inst = make_set(4, 4, 1, seed=3)[0]
    rng = np.random.default_rng(0)
    on, off = JSSPEnv(machine_edges=True), JSSPEnv(machine_edges=False)
    _run_random(on, inst, np.random.default_rng(1))
    _run_random(off, inst, np.random.default_rng(1))
    conj = 2 * 4 * 3
    assert off.adj.sum() == conj
    assert on.adj.sum() == conj + 2 * 4 * 3  # each machine: 3 consecutive pairs


def test_finished_job_is_masked():
    env = JSSPEnv()
    inst = make_set(2, 2, 1, seed=0)[0]
    env.reset(options=dict(instance=inst))
    env.step(0)
    obs, *_ = env.step(0)
    assert obs["mask"].tolist() == [False, True]


def test_earliest_start_respects_windows():
    w = [(10, 20), (30, 40)]
    assert earliest_start(w, 0, 5) == 0      # fits before first window
    assert earliest_start(w, 0, 15) == 40    # 0..15 overlaps, 20..35 overlaps -> 40
    assert earliest_start(w, 12, 3) == 20    # ready inside a window
    assert earliest_start(w, 20, 10) == 20   # fits exactly between windows


def test_breakdowns_respected_by_env_and_checker():
    rng = np.random.default_rng(0)
    env = JSSPEnv()
    for inst in make_set(5, 5, 10, seed=9):
        bd = [(0, 20, 60), (2, 0, 30), (0, 100, 140)]
        _run_random(env, inst, rng, breakdowns=bd)
        assert check_schedule(inst[0], inst[1], env.start, bd)
        assert env.makespan >= 1


def test_checker_rejects_overlap():
    dur = np.array([[5], [5]]); mch = np.array([[0], [0]])
    assert not check_schedule(dur, mch, np.array([[0], [3]]))
    assert check_schedule(dur, mch, np.array([[0], [5]]))
    assert not check_schedule(dur, mch, np.array([[0], [5]]), [(0, 6, 8)])


def test_instance_normalised_features_are_scale_invariant():
    dur, mch = make_set(6, 6, 1, seed=4)[0]
    a, b = JSSPEnv(norm="instance"), JSSPEnv(norm="instance")
    oa, _ = a.reset(options=dict(instance=(dur, mch)))
    ob, _ = b.reset(options=dict(instance=(dur * 3, mch)))
    assert np.allclose(oa["feat"][:, 0], ob["feat"][:, 0])        # completion-time bounds, relative
    assert np.allclose(oa["job_feat"][:, 0], ob["job_feat"][:, 0])  # remaining work, relative
    assert oa["feat"][:, 0].max() <= 1.0 + 1e-6                     # bounded by the instance lower bound at t=0


def test_instance_normalised_features_stay_bounded_on_large_instances():
    env = JSSPEnv(norm="instance")
    obs, _ = env.reset(options=dict(instance=make_set(20, 15, 1, seed=8)[0]))
    assert obs["feat"][:, 0].max() <= 1.0 + 1e-6
    inst = make_set(20, 15, 1, seed=8)[0]
    fixed, rel = JSSPEnv(), JSSPEnv(norm="instance")
    _run_random(fixed, inst, np.random.default_rng(0))
    _run_random(rel, inst, np.random.default_rng(0))
    assert fixed._obs()["feat"][:, 0].max() > 1.2                   # fixed /1000 scale drifts with instance size
    assert rel._obs()["feat"][:, 0].max() == fixed.makespan / rel.t_scale  # relative to the instance bound
