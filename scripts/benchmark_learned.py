"""Learned methods against controls that do not learn, one line per seed.

  python scripts/benchmark_learned.py --method guided --length 21 --model models/qnet.pt
  python scripts/benchmark_learned.py --method plain --length 21
  python scripts/benchmark_learned.py --method hybrid --length 31
  python scripts/benchmark_learned.py --method hybrid --length 31 --frozen

plain / guided   the same Python annealer with random or network-proposed swaps
pure / hybrid    rl.construct without or with polishing; --frozen sets the learning rate
                 to 0, so the run does the same work but the policy never changes
Pairs found here are checked but not added to solutions/.
"""
import argparse
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from lp import core, fast
from lp.anneal import anneal, random_swap
from rl import solutions
from rl.construct import run


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--method", choices=("plain", "guided", "pure", "hybrid"), required=True)
    p.add_argument("--length", type=int, required=True)
    p.add_argument("--model", default="models/qnet.pt", help="guided only")
    p.add_argument("--frozen", action="store_true", help="pure / hybrid: no learning")
    p.add_argument("--first-seed", type=int, default=101)
    p.add_argument("--runs", type=int, default=20)
    p.add_argument("--time-limit", type=float, default=60)
    args = p.parse_args()
    torch.set_num_threads(1)
    l = args.length
    if args.method == "guided":
        from rl.agent import DQNAgent
        from rl.guided import GuidedProposal
        agent = DQNAgent(device="cpu")
        agent.load(args.model)
    fast.anneal_fast(13, 1, max_steps=2000)      # compile before timing anything

    times, total, work = [], 0.0, 0
    with tempfile.TemporaryDirectory() as tmp:
        solutions.ROOT = Path(tmp)
        for seed in range(args.first_seed, args.first_seed + args.runs):
            if args.method in ("plain", "guided"):
                proposal = random_swap if args.method == "plain" else GuidedProposal(agent, l, refresh=50)
                r = anneal(l, np.random.default_rng(seed), max_steps=10**9, restart_every=100_000,
                           proposal=proposal, time_limit=args.time_limit)
                ok, seconds, n = r.found, r.seconds, r.steps
                assert not ok or core.is_legendre_pair(r.a, r.b)
            else:
                ok, n, seconds, _ = run(l, seed=seed, time_limit=args.time_limit, log=False,
                                        polish_top=5 if args.method == "hybrid" else 0,
                                        lr=0.0 if args.frozen else 1e-3)
            total += seconds
            work += n
            if ok:
                times.append(seconds)
            print(f"seed {seed}: {'solved' if ok else 'not solved'} in {seconds:.2f}s, {n} steps or iterations",
                  flush=True)
    name = args.method + (" (frozen)" if args.frozen else "")
    print(f"{name} l={l}: {len(times)}/{args.runs} solved"
          + (f", median {np.median(times):.2f}s for solved runs, {total / len(times):.1f}s and "
             f"{work / len(times):.0f} steps or iterations per solve" if times else ""))


if __name__ == "__main__":
    main()
