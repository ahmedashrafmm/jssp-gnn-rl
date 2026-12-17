import sys, numpy as np, torch
torch.set_num_threads(4)
sys.path.insert(0, "_dev")
import lib.env as E, lib.train as T
from lib.baselines import gt_conflict_set
class GTEnv(E.JSSPEnv):
    def _obs(self):
        o = super()._obs()
        if (self.next_op < self.n_m).any():
            m = np.zeros(self.n_j, bool); m[gt_conflict_set(self)] = True; o["mask"] = m
        return o
T.JSSPEnv = GTEnv
from lib.instances import make_set
from lib.models import GINPolicy
dev = torch.device("cuda")
val = make_set(6, 6, 100, 10_000)
tag, layers = sys.argv[1], int(sys.argv[2])
hist = T.train_ppo(GINPolicy(layers=layers), T.TrainConfig(iters=1000, eval_every=100), 0, val, dev,
                 log=lambda r: print(tag, r["iter"], round(r["val_makespan"], 1), round(r["seconds"]), flush=True))
print(tag, "BEST", min(h["val_makespan"] for h in hist))
big = make_set(15, 15, 20, 40_000)
print(tag, "15x15", T.evaluate(T.GINPolicy(layers=layers).to(dev) if False else None, [], dev) if False else "")
