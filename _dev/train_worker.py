"""Parallel training worker: trains models the notebook has not reached yet, into the same checkpoint cache.

Uses exactly the notebook's code (the tested library), configuration and file format, so the notebook simply loads
these checkpoints when it reaches them. Works from the END of the notebook's training order backwards and stops
when it would collide with the model the notebook is currently training.
Usage (from the repository root):  python _dev/train_worker.py
"""
import dataclasses, hashlib, json, os, pathlib, sys, time

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from lib.instances import make_set
from lib.models import GINPolicy, MLPPolicy
from lib.train import TrainConfig, train_ppo, train_bc

torch.set_num_threads(2)
DEVICE = torch.device(os.environ.get("WORKER_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu"))
CKPT = pathlib.Path("checkpoints")
CFG = TrainConfig()
CFG_HASH = hashlib.md5(json.dumps(dataclasses.asdict(CFG), sort_keys=True).encode()).hexdigest()[:8]
EXPECTED = os.environ.get("EXPECTED_HASH")
assert EXPECTED is None or EXPECTED == CFG_HASH, (CFG_HASH, EXPECTED)
SEEDS = [0, 1, 2, 3, 4]
V2 = dict(use_job_feat=True, norm="instance")  # proposed: instance-normalised features + job features
METHODS = {  # must mirror METHODS in the notebook (same keys, same order)
    "GIN-PPO": ("ppo", lambda: GINPolicy(**V2)),
    "MLP-PPO": ("ppo", lambda: MLPPolicy()),
    "GIN-BC": ("bc", lambda: GINPolicy(**V2)),
    "GIN-PPO-noME": ("ppo", lambda: GINPolicy(use_machine_edges=False, **V2)),
    "GIN-PPO-v1": ("ppo", lambda: GINPolicy()),
    "GIN-BC-v1": ("bc", lambda: GINPolicy()),
    "GIN-PPO-noME-v1": ("ppo", lambda: GINPolicy(use_machine_edges=False)),
}
ORDER = [(k, s) for k in METHODS for s in SEEDS]
VAL = make_set(6, 6, 100, seed=10_000)


def stem(k, s):
    return CKPT / f"{k}_s{s}_{CFG_HASH}"


while True:
    missing = [x for x in ORDER if not stem(*x).with_suffix(".pt").exists()]
    skip = 0 if os.environ.get("NO_NOTEBOOK") else 1  # missing[0] = the model the notebook is training
    free = [x for x in missing[skip:] if not stem(*x).with_suffix(".lock").exists()]
    if not free:
        print("nothing left to take", flush=True)
        break
    key, seed = free[-1]
    lock = stem(key, seed).with_suffix(".lock")
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL)
        os.close(fd)
    except FileExistsError:
        continue
    kind, ctor = METHODS[key]
    print(f"training {key} seed {seed}", flush=True)
    t0 = time.time()
    policy = ctor()
    hist = (train_ppo if kind == "ppo" else train_bc)(policy, CFG, seed=seed, val_insts=VAL, device=DEVICE)
    meta = dict(history=hist, train_seconds=time.time() - t0, device=str(DEVICE))
    st = stem(key, seed)
    if not st.with_suffix(".pt").exists():  # never overwrite a model the notebook already trained
        st.with_suffix(".json").write_text(json.dumps(meta))
        torch.save(policy.state_dict(), st.with_suffix(".pt"))
        print(f"saved {key} seed {seed} ({meta['train_seconds'] / 60:.1f} min, "
              f"best val {min(h['val_makespan'] for h in hist):.1f})", flush=True)
    lock.unlink(missing_ok=True)
