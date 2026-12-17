import numpy as np
import torch

from lib.instances import make_set
from lib.env import JSSPEnv, check_schedule
from lib.baselines import run_rule
from lib.models import GINPolicy, MLPPolicy, batch_obs
from lib.train import evaluate, train_ppo, train_bc, TrainConfig

DEV = torch.device("cpu")


def _obs_batch(insts, step_first=0):
    envs = [JSSPEnv() for _ in insts]
    obs = [e.reset(options=dict(instance=i))[0] for e, i in zip(envs, insts)]
    for _ in range(step_first):
        obs = [e.step(0)[0] for e in envs]
    return batch_obs(obs, DEV)


def test_masked_logits_are_minus_inf_exactly_where_invalid():
    insts = make_set(2, 3, 4, seed=0)
    b = _obs_batch(insts, step_first=3)  # job 0 finished in every env
    for pol in (GINPolicy(), MLPPolicy()):
        logits, value = pol(b)
        assert logits.shape == (4, 2) and value.shape == (4,)
        assert torch.isinf(logits[:, 0]).all() and torch.isfinite(logits[:, 1]).all()


def test_single_valid_action_is_chosen_greedily():
    inst = make_set(2, 3, 1, seed=1)
    ms, _ = evaluate(GINPolicy(), inst, DEV)  # would raise if an invalid action were chosen
    assert ms.shape == (1,)


def test_policies_are_size_agnostic():
    pol = GINPolicy()
    insts = make_set(20, 15, 2, seed=2)
    ms, secs = evaluate(pol, insts, DEV, return_starts=False)
    assert ms.shape == (2,) and (ms > 0).all() and secs > 0
    ms2, _ = evaluate(MLPPolicy(), insts, DEV)
    assert ms2.shape == (2,)


def test_evaluate_returns_valid_schedules_with_breakdowns():
    insts = make_set(5, 5, 3, seed=4)
    bds = [[(0, 10, 40)], [], [(1, 0, 25), (2, 30, 60)]]
    ms, _, starts = evaluate(GINPolicy(), insts, DEV, breakdowns=bds, return_starts=True)
    for inst, s, bd in zip(insts, starts, bds):
        assert check_schedule(inst[0], inst[1], s, bd)


def test_short_ppo_run_improves_on_untrained_policy():
    cfg = TrainConfig(iters=40, n_envs=16, eval_every=10, n_j=6, n_m=6, lr=3e-4)
    val = make_set(6, 6, 30, seed=10_000)
    torch.manual_seed(0)
    pol = GINPolicy()
    before = evaluate(pol, val, DEV)[0].mean()
    hist = train_ppo(pol, cfg, seed=0, val_insts=val, device=DEV)
    assert len(hist) >= 4
    assert evaluate(pol, val, DEV)[0].mean() < before


def test_short_bc_run_beats_random_rule():
    cfg = TrainConfig(n_j=6, n_m=6, bc_instances=60, bc_epochs=15, lr=1e-3)
    val = make_set(6, 6, 30, seed=10_000)
    torch.manual_seed(0)
    pol = GINPolicy()
    train_bc(pol, cfg, seed=0, val_insts=val, device=DEV)
    ms, _ = evaluate(pol, val, DEV)
    rand = np.mean([run_rule("RANDOM", i)[0] for i in val])
    assert ms.mean() < rand


def test_gin_with_job_features_and_instance_norm_runs_on_any_size():
    pol = GINPolicy(use_job_feat=True, norm="instance")
    assert pol.norm == "instance"
    for n in [(6, 6), (20, 15)]:
        ms, _ = evaluate(pol, make_set(*n, 2, seed=1), DEV)
        assert ms.shape == (2,) and (ms > 0).all()
