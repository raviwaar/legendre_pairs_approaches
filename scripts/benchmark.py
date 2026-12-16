"""Compare time-to-solution: plain annealing vs network-guided annealing.

  python scripts/benchmark.py --length 25 --model models/qnet.pt --seeds 5
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from lp import core
from lp.anneal import anneal, random_swap


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--length", type=int, required=True)
    p.add_argument("--model", default=None)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--time-limit", type=float, default=120)
    p.add_argument("--mix", type=float, default=0.5)
    p.add_argument("--tau", type=float, default=0.5)
    p.add_argument("--refresh", type=int, default=50)
    args = p.parse_args()

    methods = {"anneal": random_swap}
    if args.model:
        from rl.agent import DQNAgent
        from rl.guided import GuidedProposal
        agent = DQNAgent(device="cpu")
        agent.load(args.model)
        methods["guided"] = None

    for name in methods:
        times, steps, solved = [], [], 0
        for seed in range(args.seeds):
            rng = np.random.default_rng(seed)
            prop = random_swap if name == "anneal" else GuidedProposal(
                agent, args.length, tau=args.tau, mix=args.mix, refresh=args.refresh)
            r = anneal(args.length, rng, max_steps=10**9, restart_every=100_000,
                       proposal=prop, time_limit=args.time_limit)
            if r.found:
                assert core.is_legendre_pair(r.a, r.b)
                solved += 1
            if r.found:
                times.append(r.seconds)
                steps.append(r.steps)
        med_t = f"{np.median(times):.2f}s" if times else "-"
        med_s = int(np.median(steps)) if steps else "-"
        print(f"{name:7s} l={args.length} solved {solved}/{args.seeds} within {args.time_limit:.0f}s  "
              f"median (solved runs): {med_t}, {med_s} steps", flush=True)


if __name__ == "__main__":
    main()
