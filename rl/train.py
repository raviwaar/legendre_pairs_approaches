"""Train the Q-network with a length curriculum.

  python -m rl.train --lengths 13,15,17,19,21,23,25 --episodes 3000
  mpiexec -n 8 python -m rl.train ...        # synchronous data-parallel

The network is length-agnostic, so it trains on short lengths (fast, dense
rewards) and is promoted to longer ones once it solves the current stage.
"""
from __future__ import annotations

import argparse
import time
from collections import deque
from pathlib import Path

import numpy as np

from lp import core

from . import dist, solutions
from .agent import DQNAgent
from .env import LegendreEnv


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--lengths", default="13,15,17,19,21,23,25")
    p.add_argument("--episodes", type=int, default=3000, help="per rank")
    p.add_argument("--max-steps", type=int, default=150)
    p.add_argument("--promote-at", type=float, default=0.6, help="success rate to unlock next length")
    p.add_argument("--window", type=int, default=50)
    p.add_argument("--eps-start", type=float, default=1.0)
    p.add_argument("--eps-end", type=float, default=0.05)
    p.add_argument("--eps-decay", type=float, default=0.995)
    p.add_argument("--learn-every", type=int, default=2)
    p.add_argument("--warmup", type=int, default=2000)
    p.add_argument("--ch", type=int, default=64)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save", default="models/qnet.pt")
    p.add_argument("--resume", default=None)
    p.add_argument("--no-save-pairs", action="store_true",
                   help="do not add pairs found while training to solutions/ (use for long runs)")
    p.add_argument("--time-limit", type=float, default=None, help="seconds")
    return p.parse_args()


def main():
    args = parse()
    rank = dist.rank()
    lengths = [int(x) for x in args.lengths.split(",")]
    for l in lengths:
        core.check_length(l)
    rng = np.random.default_rng(args.seed + 1000 * rank)
    agent = DQNAgent(device=args.device, lr=args.lr, ch=args.ch, depth=args.depth, seed=args.seed)
    if args.resume:
        agent.load(args.resume)
    dist.broadcast_params(agent.net)
    agent.target.load_state_dict(agent.net.state_dict())

    stage = 0                                  # index of the longest unlocked length
    recent = {l: deque(maxlen=args.window) for l in lengths}
    eps = args.eps_start
    total_steps = 0
    began = time.perf_counter()

    for ep in range(args.episodes):
        # Mostly practise the newest length, revisit easier ones to avoid forgetting.
        l = lengths[stage] if rng.random() < 0.7 else lengths[int(rng.integers(stage + 1))]
        env = LegendreEnv(l, max_steps=args.max_steps, rng=rng)
        obs, masks = env.reset(), env.masks()
        solved = False
        ep_steps = 0
        while True:
            action = agent.act(obs, masks, eps, rng)
            nobs, reward, done, truncated = env.step(action)
            nmasks = env.masks()
            agent.remember(obs, masks, action, reward, nobs, nmasks, done)
            obs, masks = nobs, nmasks
            total_steps += 1
            ep_steps += 1
            if done:
                solved = True
                if rank == 0 and not args.no_save_pairs:
                    solutions.save(*env.state.seqs)
                break
            if truncated:
                break
        # Learning happens between episodes, with the same number of updates on
        # every rank, so MPI gradient averaging never deadlocks.
        global_steps = dist.total(total_steps)
        if global_steps > args.warmup:
            n_updates = dist.maximum(ep_steps) // args.learn_every
            for _ in range(max(1, n_updates)):
                agent.learn(grad_hook=dist.average_gradients)
        recent[l].append(solved)
        eps = max(args.eps_end, eps * args.eps_decay)

        # Promotion is decided collectively so all ranks stay on the same stage.
        rate = dist.mean(float(np.mean(recent[lengths[stage]]))) if len(recent[lengths[stage]]) == args.window else 0.0
        if rate >= args.promote_at and stage + 1 < len(lengths):
            stage += 1
            if rank == 0:
                print(f"[ep {ep}] promoted to l={lengths[stage]} (rate {rate:.2f})", flush=True)

        if rank == 0 and ep % 25 == 0:
            rates = {k: f"{np.mean(v):.2f}" for k, v in recent.items() if v}
            print(f"ep {ep} l={l} eps={eps:.3f} steps={total_steps} success={rates} "
                  f"t={time.perf_counter() - began:.0f}s", flush=True)
            Path(args.save).parent.mkdir(parents=True, exist_ok=True)
            agent.save(args.save)

        if args.time_limit and dist.any_true(time.perf_counter() - began > args.time_limit):
            break

    if rank == 0:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        agent.save(args.save)
        print(f"saved {args.save}", flush=True)


if __name__ == "__main__":
    main()
