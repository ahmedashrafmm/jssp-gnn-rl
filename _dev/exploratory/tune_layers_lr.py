import sys, numpy as np, torch
torch.set_num_threads(4)
sys.path.insert(0, "_dev")
from lib.instances import make_set
from lib.models import GINPolicy
from lib.train import TrainConfig, train_ppo
dev = torch.device("cuda")
val = make_set(6, 6, 100, 10_000)
tag, layers, lr, iters = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
hist = train_ppo(GINPolicy(layers=layers), TrainConfig(iters=iters, eval_every=100, lr=lr), 0, val, dev,
                 log=lambda r: print(tag, r["iter"], round(r["val_makespan"], 1), round(r["seconds"]), flush=True))
print(tag, "BEST", min(h["val_makespan"] for h in hist))
