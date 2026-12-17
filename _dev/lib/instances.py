"""Problem instances: random Taillard-style JSSP instances and the Taillard (1993) benchmarks ta01-ta10."""
import numpy as np


def gen_instance(n_j, n_m, rng, low=1, high=99):
    """Random instance: durations U[low, high], each job visits every machine once in random order."""
    dur = rng.integers(low, high + 1, size=(n_j, n_m))
    mch = np.stack([rng.permutation(n_m) for _ in range(n_j)])
    return dur.astype(np.int64), mch.astype(np.int64)


def make_set(n_j, n_m, count, seed):
    """A reproducible list of `count` instances generated from `seed`."""
    rng = np.random.default_rng(seed)
    return [gen_instance(n_j, n_m, rng) for _ in range(count)]


# Taillard (1993), "Benchmarks for basic scheduling problems", EJOR 64:278-285.
# 15x15 instances ta01-ta10: (time seed, machine seed) and best known (optimal) makespans.
TAILLARD_SEEDS = [
    (840612802, 398197754), (1314640371, 386720536), (1227221349, 316176388),
    (342269428, 1806358582), (1603221416, 1501949241), (1357584978, 1734077082),
    (44531661, 1374316395), (302545136, 2092186050), (1153780144, 1393392374),
    (73896786, 1544979948),
]
TAILLARD_OPT = [1231, 1244, 1218, 1175, 1224, 1238, 1227, 1217, 1274, 1241]


class _TaillardLCG:
    """Taillard's portable random number generator (Lehmer, a=16807, m=2^31-1)."""

    def __init__(self, seed):
        self.seed = seed

    def unif(self, low, high):
        a, b, c, m = 16807, 127773, 2836, 2**31 - 1
        k = self.seed // b
        self.seed = a * (self.seed % b) - k * c
        if self.seed < 0:
            self.seed += m
        return low + int(self.seed / m * (high - low + 1))


def taillard(idx, n_j=15, n_m=15):
    """Regenerate Taillard instance ta<idx> (1..10) with the published generator and seeds."""
    t_seed, m_seed = TAILLARD_SEEDS[idx - 1]
    gt, gm = _TaillardLCG(t_seed), _TaillardLCG(m_seed)
    dur = np.array([[gt.unif(1, 99) for _ in range(n_m)] for _ in range(n_j)], dtype=np.int64)
    mch = np.zeros((n_j, n_m), dtype=np.int64)
    for i in range(n_j):
        row = list(range(1, n_m + 1))
        for j in range(n_m):  # 1-based swap as in the paper
            k = gm.unif(j + 1, n_m)
            row[j], row[k - 1] = row[k - 1], row[j]
        mch[i] = np.array(row) - 1
    return dur, mch
