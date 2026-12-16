"""Find Legendre pairs at a given length, optionally across MPI ranks.

  python -m rl.search --length 25                        # plain annealing
  python -m rl.search --length 31 --model models/qnet.pt # network-guided
  python -m rl.search --length 45 --method compress --m 15  # compression (composite l)
  python -m rl.search --length 35 --method tempering        # parallel tempering
  python -m rl.search --length 57 --method orbit            # exhaust subgroup-invariant pairs
  mpiexec -n 8 python -m rl.search --length 33 --model models/qnet.pt --count 5

Each rank searches independently with its own seed; ranks check in every
`--sync` seconds, and rank 0 verifies, de-duplicates and saves every pair
found to solutions/ell_<l>.txt.
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from lp import core
from lp.anneal import anneal, random_swap

from . import dist, solutions


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--length", type=int, required=True)
    p.add_argument("--method", choices=("anneal", "tempering", "compress", "orbit"), default="anneal")
    p.add_argument("--m", type=int, default=None,
                   help="compress: compressed length, a proper divisor of --length (default: the largest)")
    p.add_argument("--lift-steps", type=int, default=2_000_000,
                   help="compress: annealing steps spent lifting each compressed pair")
    p.add_argument("--max-orbits", type=int, default=28,
                   help="orbit: skip subgroups with more orbits than this (time doubles per orbit; "
                        "33 takes about half a minute per subgroup)")
    p.add_argument("--replicas", type=int, default=16, help="tempering: number of temperatures")
    p.add_argument("--model", default=None, help="trained Q-network for guided proposals")
    p.add_argument("--count", type=int, default=1, help="stop after this many new pairs")
    p.add_argument("--time-limit", type=float, default=3600)
    p.add_argument("--sync", type=float, default=None,
                   help="approximate seconds between rank check-ins (default 10; 60 for tempering, "
                        "which starts from fresh replicas after each check-in)")
    p.add_argument("--restart-every", type=int, default=500_000)
    p.add_argument("--mix", type=float, default=0.5)
    p.add_argument("--tau", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    core.check_length(args.length)
    if args.sync is None:
        args.sync = 60.0 if args.method == "tempering" else 10.0

    from lp import compress, fast
    if args.model and args.method != "anneal":
        p.error("--model only works with --method anneal")
    if args.method != "anneal" and not fast.AVAILABLE:
        p.error(f"--method {args.method} needs numba (pip install numba)")
    if args.method == "compress":
        options = compress.divisors(args.length)
        if not options:
            p.error(f"{args.length} is prime, so it cannot be compressed")
        if args.m is not None and args.m not in options:
            p.error(f"--m must be one of {options} for length {args.length}")

    rank = dist.rank()
    if args.method == "orbit":
        # Deterministic and complete for each subgroup, so one rank and one pass are enough.
        if rank == 0:
            from lp import orbit
            ok, a, b, info = orbit.search(args.length, args.max_orbits, verbose=True)
            if ok:
                new = solutions.save(a, b)
                print(f"{'new pair' if new else 'already saved'} at l={args.length} (|H|={info['order']}):\n"
                      f"  {core.format_pair(a, b)}", flush=True)
            else:
                print(f"no pair at l={args.length} is fixed by any of the {len(info['exhausted'])} subgroups "
                      f"searched; pairs outside those subspaces are not ruled out", flush=True)
        return
    rng = np.random.default_rng(args.seed + 7919 * rank + int(time.time()) % 100000)
    proposal = random_swap
    if args.model:
        from .agent import DQNAgent
        from .guided import GuidedProposal
        agent = DQNAgent(device="cpu")
        agent.load(args.model)
        proposal = GuidedProposal(agent, args.length, tau=args.tau, mix=args.mix)

    use_fast = fast.AVAILABLE and not args.model
    began = time.perf_counter()
    new_total = 0
    chunk = 0
    while True:
        if args.method == "compress":
            ok, a, b, _ = compress.search(args.length, args.m, seed=int(rng.integers(2**31)),
                                          time_budget=args.sync, lift_steps=args.lift_steps)
            found = (core.format_pair(a, b),) if ok else ()
        elif args.method == "tempering":
            ok, a, b, *_ = fast.tempering_fast(args.length, int(rng.integers(2**31)),
                                               max_steps=int(3_000_000 * args.sync), replicas=args.replicas)
            found = (core.format_pair(a, b),) if ok else ()
        elif use_fast:
            # compiled annealer: roughly 3-4 million moves per second per core
            chunk += 1
            ok, a, b, *_ = fast.anneal_fast(args.length, int(rng.integers(2**31)),
                                            max_steps=int(3_000_000 * args.sync),
                                            restart_every=args.restart_every)
            found = (core.format_pair(a, b),) if ok else ()
        else:
            r = anneal(args.length, rng, max_steps=10**12, restart_every=args.restart_every,
                       proposal=proposal, time_limit=args.sync)
            found = (core.format_pair(r.a, r.b),) if r.found else ()
        batches = dist.gather(found)
        stop = False
        if rank == 0:
            for batch in batches:
                for line in batch:
                    a, b = core.parse_pair(line)
                    if solutions.save(a, b):
                        new_total += 1
                        print(f"[{time.perf_counter() - began:.1f}s] new pair #{new_total} "
                              f"at l={args.length}:\n  {line}", flush=True)
            stop = new_total >= args.count or time.perf_counter() - began > args.time_limit
        if dist.any_true(stop):
            break
    if rank == 0:
        print(f"done: {new_total} new pair(s), {time.perf_counter() - began:.0f}s, "
              f"saved in {solutions.path_for(args.length)}", flush=True)


if __name__ == "__main__":
    main()
