"""Job-shop scheduling environment (Gymnasium) built on the disjunctive graph."""
import numpy as np
import gymnasium as gym
from gymnasium import spaces

LB_SCALE = 1000.0  # time normalisation for node features
DUR_SCALE = 99.0


def earliest_start(windows, t, d):
    """Earliest time >= t at which an operation of length d fits between sorted unavailability windows."""
    for a, b in windows:
        if t < b and t + d > a:
            t = b
    return t


def check_schedule(dur, mch, start, breakdowns=None):
    """True iff `start` is a complete, feasible schedule (precedence, machine capacity, unavailability)."""
    dur, mch, start = np.asarray(dur), np.asarray(mch), np.asarray(start)
    n_j, n_m = dur.shape
    if (start < 0).any():
        return False
    end = start + dur
    if (start[:, 1:] < end[:, :-1]).any():
        return False
    for m in range(n_m):
        js, ks = np.nonzero(mch == m)
        iv = sorted(zip(start[js, ks], end[js, ks]))
        if any(iv[i + 1][0] < iv[i][1] for i in range(len(iv) - 1)):
            return False
        for bm, a, b in breakdowns or []:
            if bm == m and any(s < b and e > a for s, e in iv):
                return False
    return True


class JSSPEnv(gym.Env):
    """One decision = choose a job; its next unscheduled operation is appended to its machine.

    start time = earliest feasible time >= max(job ready, machine ready) outside unavailability windows.
    Graph: node per operation, undirected job-precedence edges + (optionally) edges between consecutive
    operations already scheduled on the same machine. Node features: [completion-time lower bound,
    scheduled flag, duration]. Reward = decrease of the max lower bound, so the return = LB0 - makespan.
    """

    metadata = {"render_modes": []}

    def __init__(self, machine_edges=True, norm="fixed"):
        """norm="fixed": times divided by the constant LB_SCALE (L2D-style);
        norm="instance": times divided by the instance's trivial makespan lower bound (max job / machine load),
        durations by the instance's largest duration -> features are scale- and size-invariant."""
        assert norm in ("fixed", "instance")
        self.machine_edges, self.norm = machine_edges, norm

    # ------------------------------------------------------------------ gym API
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        dur, mch = options["instance"]
        self.dur, self.mch = np.asarray(dur), np.asarray(mch)
        self.n_j, self.n_m = self.dur.shape
        n = self.n_j * self.n_m
        self.windows = [[] for _ in range(self.n_m)]
        for m, a, b in options.get("breakdowns") or []:
            self.windows[m].append((a, b))
        for w in self.windows:
            w.sort()
        self.start = -np.ones((self.n_j, self.n_m), dtype=np.int64)
        self.next_op = np.zeros(self.n_j, dtype=np.int64)
        self.job_ready = np.zeros(self.n_j, dtype=np.int64)
        self.mach_ready = np.zeros(self.n_m, dtype=np.int64)
        self.last_on_mach = -np.ones(self.n_m, dtype=np.int64)
        self.adj = np.zeros((n, n), dtype=np.float32)
        ids = np.arange(n).reshape(self.n_j, self.n_m)
        a, b = ids[:, :-1].ravel(), ids[:, 1:].ravel()
        self.adj[a, b] = self.adj[b, a] = 1.0
        if self.norm == "fixed":
            self.t_scale, self.d_scale = LB_SCALE, DUR_SCALE
        else:
            loads = np.bincount(self.mch.ravel(), weights=self.dur.ravel(), minlength=self.n_m)
            self.t_scale = float(max(self.dur.sum(1).max(), loads.max()))
            self.d_scale = float(self.dur.max())
        self.lb = np.zeros((self.n_j, self.n_m), dtype=np.float64)
        self._update_lb()
        self.lb_max = self.lb.max()
        self.action_space = spaces.Discrete(self.n_j)
        self.observation_space = spaces.Dict({
            "adj": spaces.Box(0, 1, (n, n), np.float32),
            "feat": spaces.Box(0, np.inf, (n, 3), np.float32),
            "job_feat": spaces.Box(0, np.inf, (self.n_j, 2), np.float32),
            "cand": spaces.Box(0, n - 1, (self.n_j,), np.int64),
            "mask": spaces.MultiBinary(self.n_j),
        })
        return self._obs(), {}

    def step(self, job):
        k = self.next_op[job]
        if k >= self.n_m:
            raise ValueError(f"job {job} is already finished")
        m, d = self.mch[job, k], self.dur[job, k]
        s = earliest_start(self.windows[m], max(self.job_ready[job], self.mach_ready[m]), d)
        self.start[job, k] = s
        self.job_ready[job] = self.mach_ready[m] = s + d
        op = job * self.n_m + k
        prev = self.last_on_mach[m]
        if self.machine_edges and prev >= 0:
            self.adj[op, prev] = self.adj[prev, op] = 1.0
        self.last_on_mach[m] = op
        self.next_op[job] += 1
        self._update_lb()
        new_max = self.lb.max()
        reward = float(self.lb_max - new_max)
        self.lb_max = new_max
        done = bool((self.next_op == self.n_m).all())
        return self._obs(), reward, done, False, {}

    # ------------------------------------------------------------------ helpers
    @property
    def makespan(self):
        return int((self.start + self.dur).max()) if (self.start >= 0).all() else None

    def _update_lb(self):
        for j in range(self.n_j):
            k0 = self.next_op[j]
            if k0 < self.n_m:
                m, d = self.mch[j, k0], self.dur[j, k0]
                s = earliest_start(self.windows[m], max(self.job_ready[j], self.mach_ready[m]), d)
                self.lb[j, k0:] = s + np.cumsum(self.dur[j, k0:])
            if k0 > 0:
                self.lb[j, :k0] = self.start[j, :k0] + self.dur[j, :k0]

    def _obs(self):
        done_flag = (self.start >= 0).astype(np.float32)
        feat = np.stack([self.lb / self.t_scale, done_flag, self.dur / self.d_scale], -1).reshape(-1, 3)
        remaining = self.n_m - self.next_op
        rem_work = np.array([self.dur[j, self.next_op[j]:].sum() for j in range(self.n_j)])
        job_feat = np.stack([rem_work / self.t_scale, remaining / self.n_m], -1)
        cand = np.arange(self.n_j) * self.n_m + np.minimum(self.next_op, self.n_m - 1)
        return {
            "adj": self.adj,
            "feat": feat.astype(np.float32),
            "job_feat": job_feat.astype(np.float32),
            "cand": cand,
            "mask": remaining > 0,
        }
