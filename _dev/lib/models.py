"""Policies: GIN encoder over the disjunctive graph (proposed) and a no-GNN MLP baseline."""
import numpy as np
import torch
import torch.nn as nn
from torch_geometric.nn import DenseGINConv


def batch_obs(obs_list, device):
    """Stack a list of same-size observations into a dict of tensors on `device`."""
    st = lambda k: torch.from_numpy(np.stack([o[k] for o in obs_list])).to(device)
    return {"adj": st("adj").float(), "feat": st("feat"), "job_feat": st("job_feat"),
            "cand": st("cand").long(), "mask": st("mask").bool()}


def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, o))


def _masked(logits, mask):
    return logits.masked_fill(~mask, float("-inf"))


class GINPolicy(nn.Module):
    """Graph Isomorphism Network encoder + actor over candidate operations + critic on the graph embedding."""

    def __init__(self, in_dim=3, hidden=64, layers=3, use_machine_edges=True, use_job_feat=False, norm="fixed",
                 job_dim=2):
        super().__init__()
        self.use_machine_edges, self.use_job_feat, self.norm = use_machine_edges, use_job_feat, norm
        dims = [in_dim] + [hidden] * layers
        self.convs = nn.ModuleList(
            DenseGINConv(nn.Sequential(nn.Linear(a, hidden), nn.ReLU(), nn.Linear(hidden, hidden)),
                         train_eps=True)
            for a in dims[:-1])
        self.actor = mlp(2 * hidden + (job_dim if use_job_feat else 0), hidden, 1)
        self.critic = mlp(hidden, hidden, 1)

    def forward(self, b):
        h = b["feat"]
        for conv in self.convs:
            h = torch.relu(conv(h, b["adj"], add_loop=True))
        g = h.mean(1)                                                   # [B, H] graph embedding
        hc = h.gather(1, b["cand"].unsqueeze(-1).expand(-1, -1, h.size(-1)))  # [B, J, H]
        parts = [hc, g.unsqueeze(1).expand_as(hc)] + ([b["job_feat"]] if self.use_job_feat else [])
        x = torch.cat(parts, -1)
        return _masked(self.actor(x).squeeze(-1), b["mask"]), self.critic(g).squeeze(-1)


class MLPPolicy(nn.Module):
    """No message passing: scores each candidate from its own raw features, its job's features
    (remaining work / operations) and the mean raw feature vector of the whole instance."""

    use_machine_edges = True  # adjacency is ignored
    norm = "fixed"

    def __init__(self, in_dim=3, job_dim=2, hidden=64):
        super().__init__()
        self.actor = mlp(2 * in_dim + job_dim, hidden, 1)
        self.critic = mlp(in_dim, hidden, 1)

    def forward(self, b):
        f = b["feat"]
        fc = f.gather(1, b["cand"].unsqueeze(-1).expand(-1, -1, f.size(-1)))
        g = f.mean(1)
        x = torch.cat([fc, b["job_feat"], g.unsqueeze(1).expand_as(fc)], -1)
        return _masked(self.actor(x).squeeze(-1), b["mask"]), self.critic(g).squeeze(-1)
