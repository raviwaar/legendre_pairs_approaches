"""Success rate and time for the compiled searches, one line per seed.

  python scripts/benchmark_search.py --method compress --length 45 --m 15 --runs 20 --time-limit 160
  python scripts/benchmark_search.py --method anneal --length 35 --runs 20 --time-limit 60

Annealing and tempering take a step limit rather than a time limit, so their limit is
converted to steps using a short speed test and is approximate.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from lp import compress, core, fast


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--method", choices=("anneal", "tempering", "compress"), required=True)
    p.add_argument("--length", type=int, required=True)
    p.add_argument("--m", type=int, default=None, help="compress only: compressed length")
    p.add_argument("--first-seed", type=int, default=101)
    p.add_argument("--runs", type=int, default=20)
    p.add_argument("--time-limit", type=float, default=60)
    args = p.parse_args()
    l = args.length

    if args.method == "compress":
        compress.search(15, 5, time_budget=1)        # compile before timing anything
    else:
        run = fast.anneal_fast if args.method == "anneal" else fast.tempering_fast
        run(13, 1, max_steps=2000)
        speed = run(41, 999, max_steps=2_000_000)    # 41 has never been solved this quickly
        max_steps = int(speed[3] / speed[4] * 41 / l * args.time_limit)

    times, total = [], 0.0
    for seed in range(args.first_seed, args.first_seed + args.runs):
        if args.method == "compress":
            ok, a, b, info = compress.search(l, args.m, seed=seed, time_budget=args.time_limit)
            seconds = info["seconds"]
        else:
            ok, a, b, _, seconds, *_ = run(l, seed, max_steps=max_steps)
        assert not ok or core.is_legendre_pair(a, b)
        total += seconds
        if ok:
            times.append(seconds)
        print(f"seed {seed}: {'solved' if ok else 'not solved'} in {seconds:.2f}s", flush=True)
    print(f"{args.method} l={l}: {len(times)}/{args.runs} solved"
          + (f", median {np.median(times):.2f}s for solved runs, {total / len(times):.2f}s of search per solve"
             if times else ""))


if __name__ == "__main__":
    main()
