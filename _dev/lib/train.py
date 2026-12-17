"""Training (PPO, behaviour cloning) and greedy evaluation."""
import copy
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Categorical

from .instances import gen_instance  # nb:skip
from .env import JSSPEnv  # nb:skip
from .models import batch_obs  # nb:skip
from .baselines import solve_cpsat, expert_actions  # nb:skip


@dataclass
class TrainConfig:
    n_j: int = 6
    n_m: int = 6
    # PPO
    iters: int = 2000
    n_envs: int = 32
    lr: float = 3e-4
    epochs: int = 4
    minibatch: int = 1024
    clip: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    gamma: float = 1.0
    lam: float = 0.95
    reward_scale: float = 0.01
    grad_clip: float = 0.5
    eval_every: int = 25
    # behaviour cloning
    bc_instances: int = 2000
    bc_epochs: int = 30
    bc_batch: int = 256
    bc_time_limit: float = 5.0


def make_env(policy):
    """Environment matching the policy's graph (machine edges) and feature normalisation."""
    return JSSPEnv(policy.use_machine_edges, norm=getattr(policy, "norm", "fixed"))


@torch.no_grad()
def evaluate(policy, insts, device, breakdowns=None, return_starts=False, chunk=100):
    """Greedy rollout of `policy` on same-size instances. Returns (makespans, seconds per instance[, starts])."""
    policy.eval().to(device)
    breakdowns = breakdowns or [None] * len(insts)
    ms, starts = [], []
    t0 = time.perf_counter()
    for c in range(0, len(insts), chunk):
        envs = [make_env(policy) for _ in insts[c:c + chunk]]
        obs = [e.reset(options=dict(instance=i, breakdowns=bd))[0]
               for e, i, bd in zip(envs, insts[c:c + chunk], breakdowns[c:c + chunk])]
        for _ in range(envs[0].n_j * envs[0].n_m):
            logits, _ = policy(batch_obs(obs, device))
            acts = logits.argmax(-1).cpu().numpy()
            obs = [e.step(int(a))[0] for e, a in zip(envs, acts)]
        ms += [e.makespan for e in envs]
        starts += [e.start.copy() for e in envs]
    secs = (time.perf_counter() - t0) / len(insts)
    ms = np.array(ms)
    return (ms, secs, starts) if return_starts else (ms, secs)


def _cat(dicts):
    return {k: torch.cat([d[k] for d in dicts]) for k in dicts[0]}


def train_ppo(policy, cfg, seed, val_insts, device, log=None):
    """PPO with action masking and GAE on freshly sampled random instances each iteration.
    Keeps the parameters with the best validation makespan. Returns a list of log dicts."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(1_000_000 + 100_000 * seed)  # disjoint from val/test seeds
    policy.to(device)
    opt = torch.optim.Adam(policy.parameters(), lr=cfg.lr)
    n_steps = cfg.n_j * cfg.n_m
    envs = [make_env(policy) for _ in range(cfg.n_envs)]
    best, best_state, hist, t_start = np.inf, None, [], time.perf_counter()
    for it in range(1, cfg.iters + 1):
        policy.train()
        obs = [e.reset(options=dict(instance=gen_instance(cfg.n_j, cfg.n_m, rng)))[0] for e in envs]
        bufs, acts, logps, vals, rews = [], [], [], [], []
        with torch.no_grad():
            for _ in range(n_steps):
                b = batch_obs(obs, device)
                logits, v = policy(b)
                dist = Categorical(logits=logits)
                a = dist.sample()
                bufs.append(b); acts.append(a); logps.append(dist.log_prob(a)); vals.append(v)
                res = [e.step(int(x)) for e, x in zip(envs, a.cpu().numpy())]
                obs = [r[0] for r in res]
                rews.append(torch.tensor([r[1] for r in res], device=device) * cfg.reward_scale)
        vals, rews = torch.stack(vals), torch.stack(rews)
        adv, last = torch.zeros_like(rews), torch.zeros(cfg.n_envs, device=device)
        for t in reversed(range(n_steps)):  # GAE; episode ends after n_steps (terminal value 0)
            nv = vals[t + 1] if t + 1 < n_steps else torch.zeros_like(vals[0])
            delta = rews[t] + cfg.gamma * nv - vals[t]
            last = delta + cfg.gamma * cfg.lam * last
            adv[t] = last
        ret = (adv + vals).flatten()
        adv = adv.flatten()
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        data, acts, logps = _cat(bufs), torch.cat(acts), torch.cat(logps)
        n = acts.numel()
        for _ in range(cfg.epochs):
            perm = torch.randperm(n, device=device)
            for s in range(0, n, cfg.minibatch):
                idx = perm[s:s + cfg.minibatch]
                logits, v = policy({k: x[idx] for k, x in data.items()})
                dist = Categorical(logits=logits)
                ratio = torch.exp(dist.log_prob(acts[idx]) - logps[idx])
                pg = -torch.min(ratio * adv[idx], ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * adv[idx]).mean()
                loss = pg + cfg.vf_coef * F.mse_loss(v, ret[idx]) - cfg.ent_coef * dist.entropy().mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg.grad_clip)
                opt.step()
        if it % cfg.eval_every == 0 or it == cfg.iters:
            val_ms = evaluate(policy, val_insts, device)[0].mean()
            rec = dict(iter=it, train_makespan=float(np.mean([e.makespan for e in envs])),
                       val_makespan=float(val_ms), seconds=time.perf_counter() - t_start)
            hist.append(rec)
            if val_ms < best:
                best, best_state = val_ms, copy.deepcopy(policy.state_dict())
            if log:
                log(rec)
    policy.load_state_dict(best_state)
    return hist


def train_bc(policy, cfg, seed, val_insts, device, log=None):
    """Behaviour cloning: imitate the dispatch order of CP-SAT solutions (supervised, no RL)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(2_000_000 + 100_000 * seed)
    env = make_env(policy)
    obs_buf, act_buf, t_start = [], [], time.perf_counter()
    for _ in range(cfg.bc_instances):
        inst = gen_instance(cfg.n_j, cfg.n_m, rng)
        sol = solve_cpsat(inst, cfg.bc_time_limit)
        obs, _ = env.reset(options=dict(instance=inst))
        for j in expert_actions(inst, sol["start"]):
            obs_buf.append({**obs, "adj": obs["adj"].astype(np.uint8)})
            act_buf.append(j)
            obs, *_ = env.step(j)
    acts = torch.tensor(act_buf, device=device)
    policy.to(device)
    opt = torch.optim.Adam(policy.parameters(), lr=cfg.lr)
    best, best_state, hist = np.inf, None, []
    for ep in range(1, cfg.bc_epochs + 1):
        policy.train()
        perm = np.random.default_rng(seed + ep).permutation(len(act_buf))
        losses = []
        for s in range(0, len(perm), cfg.bc_batch):
            idx = perm[s:s + cfg.bc_batch]
            logits, _ = policy(batch_obs([obs_buf[i] for i in idx], device))
            loss = F.cross_entropy(logits, acts[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        val_ms = evaluate(policy, val_insts, device)[0].mean()
        rec = dict(epoch=ep, loss=float(np.mean(losses)), val_makespan=float(val_ms),
                   seconds=time.perf_counter() - t_start)
        hist.append(rec)
        if val_ms < best:
            best, best_state = val_ms, copy.deepcopy(policy.state_dict())
        if log:
            log(rec)
    policy.load_state_dict(best_state)
    return hist
