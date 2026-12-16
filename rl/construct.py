"""Constructive RL on 0/1 strings (cross-entropy method, in the style of
Wagner, "Constructions in combinatorics via neural networks", 2021).

Instead of improving a full candidate by swaps, a policy writes A then B one
bit at a time (1 = +1, 0 = -1). Each string must end with exactly k = (l+1)/2
ones, so bits are forced once the count is decided. Every iteration:

  1. sample a batch of complete pairs from the policy,
  2. score them by the defect sum_s (P_A(s) + P_B(s) - k)^2 * 16,
  3. keep the best few percent (elites) and train the policy to imitate them,
  4. carry the very best ("super-elites") into the next batch.

  python -m rl.construct --length 19 --time-limit 300
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch
import torch.nn as nn

from lp import core

from . import solutions


class BitPolicy(nn.Module):
    def __init__(self, l: int, hidden: int = 256):
        super().__init__()
        n = 2 * l
        self.net = nn.Sequential(nn.Linear(2 * n, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden // 2), nn.ReLU(),
                                 nn.Linear(hidden // 2, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def generate(policy: BitPolicy, l: int, n: int, rng: np.random.Generator):
    """Sample n pairs. Returns bits (n, 2l) and per-step inputs (n, 2l, 4l)."""
    k = (l + 1) // 2
    total = 2 * l
    bits = np.zeros((n, total), np.float32)
    inputs = np.zeros((n, total, 2 * total), np.float32)
    ones = np.zeros(n, np.int64)
    with torch.no_grad():
        for t in range(total):
            w, p = divmod(t, l)
            if p == 0:
                ones[:] = 0
            state = np.concatenate([bits, np.zeros((n, total), np.float32)], axis=1)
            state[:, total + t] = 1.0                       # one-hot position
            inputs[:, t] = state
            prob = torch.sigmoid(policy(torch.as_tensor(state))).numpy()
            choice = (rng.random(n) < prob).astype(np.float32)
            need = k - ones
            left = l - p
            choice[need >= left] = 1.0                      # must place a one
            choice[need <= 0] = 0.0                         # quota already met
            bits[:, t] = choice
            ones += choice.astype(np.int64)
    return bits, inputs


def score(bits: np.ndarray, l: int) -> np.ndarray:
    a = 2 * bits[:, :l].astype(np.int64) - 1
    b = 2 * bits[:, l:].astype(np.int64) - 1
    return core.batch_defect(a, b)


def polish(bits_row: np.ndarray, l: int, steps: int, seed: int):
    """Short, cool annealing run started from a generated pair (memetic step)."""
    from lp.fast import anneal_fast
    x = bits_row.astype(np.int64)
    start = (2 * x[:l] - 1, 2 * x[l:] - 1)
    found, a, b, *_ = anneal_fast(l, seed, max_steps=steps, restart_every=steps + 1,
                                  t0=l / 2, t1=0.5, start=start)
    return found, a, b


def run(l: int, batch: int = 1000, elite_frac: float = 0.07, super_frac: float = 0.03,
        lr: float = 1e-3, time_limit: float = 300, seed: int = 0, log: bool = True,
        polish_top: int = 0, polish_steps: int = 20_000):
    """polish_top > 0 turns on the hybrid: each iteration, the best few generated
    pairs are handed to a short annealing run."""
    core.check_length(l)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    policy = BitPolicy(l)
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()
    keep_bits = np.zeros((0, 2 * l), np.float32)
    keep_inputs = np.zeros((0, 2 * l, 4 * l), np.float32)
    began = time.perf_counter()
    it = 0
    best = None
    while time.perf_counter() - began < time_limit:
        it += 1
        bits, inputs = generate(policy, l, batch, rng)
        bits = np.concatenate([bits, keep_bits])
        inputs = np.concatenate([inputs, keep_inputs])
        d = score(bits, l)
        order = np.argsort(d, kind="stable")
        best = int(d[order[0]])
        if best == 0:
            x = bits[order[0]].astype(np.int64)
            a, b = 2 * x[:l] - 1, 2 * x[l:] - 1
            assert core.is_legendre_pair(a, b)
            solutions.save(a, b)
            if log:
                print(f"l={l}: solved at iteration {it}, {time.perf_counter() - began:.1f}s", flush=True)
            return True, it, time.perf_counter() - began, (a, b)
        for r_i, idx in enumerate(order[:polish_top]):
            found, a, b = polish(bits[idx], l, polish_steps, seed * 100_003 + it * 101 + r_i)
            if found:
                assert core.is_legendre_pair(a, b)
                solutions.save(a, b)
                if log:
                    print(f"l={l}: solved by polishing at iteration {it}, "
                          f"{time.perf_counter() - began:.1f}s", flush=True)
                return True, it, time.perf_counter() - began, (a, b)
        n_elite = max(1, int(batch * elite_frac))
        n_super = max(1, int(batch * super_frac))
        elite = order[:n_elite]
        x = torch.as_tensor(inputs[elite].reshape(-1, 4 * l))
        y = torch.as_tensor(bits[elite].reshape(-1))
        for _ in range(4):
            opt.zero_grad()
            loss = loss_fn(policy(x), y)
            loss.backward()
            opt.step()
        keep_bits = bits[order[:n_super]]
        keep_inputs = inputs[order[:n_super]]
        if log and it % 10 == 0:
            print(f"l={l} it={it} best defect={best} median elite={int(np.median(d[elite]))} "
                  f"t={time.perf_counter() - began:.0f}s", flush=True)
    return False, it, time.perf_counter() - began, best


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--length", type=int, required=True)
    p.add_argument("--batch", type=int, default=1000)
    p.add_argument("--time-limit", type=float, default=300)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--polish-top", type=int, default=0, help="hybrid: anneal the best N per iteration")
    p.add_argument("--polish-steps", type=int, default=20_000)
    args = p.parse_args()
    run(args.length, batch=args.batch, time_limit=args.time_limit, seed=args.seed,
        polish_top=args.polish_top, polish_steps=args.polish_steps)


if __name__ == "__main__":
    main()
