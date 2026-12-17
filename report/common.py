"""Shared access to the experiment results for the report and slide builders (numbers come only from results/)."""
import json
import pathlib

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"

NAMES = {
    "GIN-PPO": "GIN + PPO (proposed)", "MLP-PPO": "MLP + PPO (no GNN)", "GIN-BC": "GIN + BC (no RL)",
    "GIN-PPO-noME": "GIN + PPO w/o machine edges", "GIN-PPO-v1": "GIN + PPO v1 (fixed-scale features)",
    "GIN-BC-v1": "GIN + BC v1", "GIN-PPO-noME-v1": "GIN + PPO v1 w/o machine edges", "FIFO": "FIFO rule", "SPT": "SPT rule",
    "MWKR": "MWKR rule", "MOR": "MOR rule", "RANDOM": "Random (active)", "CP-SAT": "CP-SAT solver",
}
SETS = ["6x6", "10x10", "15x15", "20x15", "Taillard 15x15"]
METHOD_ORDER = ["GIN-PPO", "MLP-PPO", "GIN-BC", "GIN-PPO-noME", "GIN-PPO-v1", "GIN-BC-v1", "GIN-PPO-noME-v1",
                "FIFO", "SPT", "MWKR", "MOR", "RANDOM", "CP-SAT"]
RULES = ["FIFO", "SPT", "MWKR", "MOR", "RANDOM"]


class Results:
    def __init__(self):
        self.summary = pd.read_csv(RES / "summary.csv")
        self.env = json.loads((RES / "environment.json").read_text())
        self.stats = pd.read_csv(RES / "paired_tests.csv")
        self.rob = pd.read_csv(RES / "robustness_summary.csv")
        self.cpsat = {s: pd.read_csv(RES / f"cpsat_{s.replace(' ', '_')}.csv") for s in SETS}
        h = self.env["config_hash"]
        self.raw = pd.read_csv(RES / f"eval_raw_{h}.csv")
        self.train = {}
        for f in sorted((ROOT / "checkpoints").glob(f"*_{h}.json")):
            key, seed = f.stem.rsplit("_", 1)[0].rsplit("_s", 1)
            self.train[key, int(seed)] = json.loads(f.read_text())

    def row(self, s, m):
        return self.summary[(self.summary.set == s) & (self.summary.method == m)].iloc[0]

    def gap(self, s, m, std=True):
        r = self.row(s, m)
        return f"{r.gap_mean:.1f} ± {r.gap_std:.1f}" if std and m not in RULES + ["CP-SAT"] else f"{r.gap_mean:.1f}"

    def g(self, s, m):
        return float(self.row(s, m).gap_mean)

    def best_rule(self, s):
        d = self.summary[(self.summary.set == s) & self.summary.method.isin(["FIFO", "SPT", "MWKR", "MOR"])]
        return d.sort_values("gap_mean").method.iloc[0]

    def train_minutes(self, key):
        v = [m["train_seconds"] / 60 for (k, _), m in self.train.items() if k == key]
        return float(np.mean(v)), float(np.std(v))

    def rob_cell(self, k, m):
        r = self.rob[(self.rob.k == k) & (self.rob.method == m)].iloc[0]
        return f"{r['mean']:.1f} ± {r['std']:.1f}" if m not in RULES else f"{r['mean']:.1f}"

    def rob_val(self, k, m):
        return float(self.rob[(self.rob.k == k) & (self.rob.method == m)].iloc[0]["mean"])
