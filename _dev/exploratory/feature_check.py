import sys, numpy as np, torch
torch.set_num_threads(2)
sys.path.insert(0, "_dev")
from lib.instances import make_set
from lib.models import GINPolicy
from lib.train import TrainConfig, train_ppo, evaluate
tag, jf, dev = sys.argv[1], sys.argv[2] == "1", torch.device(sys.argv[3])
val = make_set(6, 6, 100, 10_000)
pol = GINPolicy(use_job_feat=jf, norm="instance")
train_ppo(pol, TrainConfig(iters=800, eval_every=100), 0, val, dev,
          log=lambda r: print(tag, r["iter"], round(r["val_makespan"], 1), flush=True))
for n, seed in [((10, 10), 30_000), ((15, 15), 40_000), ((20, 15), 50_000)]:
    print(tag, n, evaluate(pol, make_set(*n, 100 if n == (10, 10) else 50, seed), dev)[0].mean(), flush=True)
