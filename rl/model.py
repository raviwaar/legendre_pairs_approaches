"""Shift-equivariant Q-network.

Each sequence is processed by the same stack of circular 1-D convolutions, so
the network is equivariant to cyclic shifts (a symmetry of the problem) and
has no dependence on l: a model trained at small lengths runs unchanged at
larger ones. The action value is factored:

    Q(s, (w, i, j)) = plus[w, i] + minus[w, j] + V(s)

for swapping the +1 at i with the -1 at j in sequence w, so the best action
is found in O(l) instead of searching all O(l^2) swaps.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class CircularBlock(nn.Module):
    def __init__(self, ch: int, k: int):
        super().__init__()
        self.conv = nn.Conv1d(ch, ch, k, padding=k // 2, padding_mode="circular")
        self.norm = nn.GroupNorm(1, ch)

    def forward(self, x):
        return x + torch.relu(self.norm(self.conv(x)))


class FactoredQNet(nn.Module):
    def __init__(self, in_ch: int = 3, ch: int = 64, depth: int = 4, k: int = 5):
        super().__init__()
        self.inp = nn.Conv1d(in_ch, ch, k, padding=k // 2, padding_mode="circular")
        self.blocks = nn.Sequential(*[CircularBlock(ch, k) for _ in range(depth)])
        self.heads = nn.Conv1d(ch, 2, 1)          # per-position plus / minus scores
        self.value = nn.Sequential(nn.Linear(2 * ch, ch), nn.ReLU(), nn.Linear(ch, 1))

    def forward(self, obs: torch.Tensor):
        """obs: (batch, 2 seqs, channels, l) -> scores (batch, 2, 2, l), value (batch,)"""
        b, w, c, l = obs.shape
        h = torch.relu(self.inp(obs.reshape(b * w, c, l)))
        h = self.blocks(h)
        scores = self.heads(h).reshape(b, w, 2, l)
        pooled = h.mean(dim=2).reshape(b, w * h.shape[1])
        value = self.value(pooled).squeeze(-1)
        return scores, value


def best_action_value(scores: torch.Tensor, value: torch.Tensor, masks: torch.Tensor):
    """Max over valid actions of the factored Q. masks: bool (batch, 2, 2, l)."""
    neg = torch.finfo(scores.dtype).min / 4
    s = scores.masked_fill(~masks, neg)
    best_plus, arg_plus = s[:, :, 0].max(dim=-1)     # (batch, 2)
    best_minus, arg_minus = s[:, :, 1].max(dim=-1)
    per_seq = best_plus + best_minus                  # (batch, 2)
    q, which = per_seq.max(dim=-1)
    i = arg_plus.gather(1, which[:, None]).squeeze(1)
    j = arg_minus.gather(1, which[:, None]).squeeze(1)
    return q + value, which, i, j


def action_value(scores, value, which, i, j):
    idx = torch.arange(scores.shape[0])
    return scores[idx, which, 0, i] + scores[idx, which, 1, j] + value
