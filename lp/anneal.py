"""Simulated annealing over balanced swaps: the classical baseline that every
RL result in this repo is compared against."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

from .state import PairState


@dataclass
class AnnealResult:
    found: bool
    a: np.ndarray | None
    b: np.ndarray | None
    steps: int
    restarts: int
    seconds: float
    best_defect: int
    history: list = field(default_factory=list)


def random_swap(state: PairState, rng: np.random.Generator) -> tuple[int, int, int]:
    which = int(rng.integers(2))
    x = state.seqs[which]
    while True:
        i, j = rng.integers(state.l, size=2)
        if x[i] != x[j]:
            return which, int(i), int(j)


def anneal(
    l: int,
    rng: np.random.Generator,
    max_steps: int = 2_000_000,
    t0: float | None = None,
    t1: float = 0.5,
    restart_every: int = 200_000,
    proposal=random_swap,
    start: PairState | None = None,
    time_limit: float | None = None,
    log_every: int = 0,
) -> AnnealResult:
    """Metropolis search on the defect with a geometric cooling schedule that
    restarts from a fresh random state every `restart_every` steps."""
    t0 = t0 if t0 is not None else float(4 * l)
    state = start.copy() if start is not None else PairState.random(l, rng)
    best = state.defect
    restarts = 0
    began = time.perf_counter()
    history = []
    for step in range(1, max_steps + 1):
        phase = (step - 1) % restart_every
        if phase == 0 and step > 1:
            state = PairState.random(l, rng)
            restarts += 1
        temp = t0 * (t1 / t0) ** (phase / restart_every)
        which, i, j = proposal(state, rng)
        new_defect, delta = state.swap_cost(which, i, j)
        diff = new_defect - state.defect
        if diff <= 0 or rng.random() < math.exp(-diff / temp):
            state.apply_swap(which, i, j, delta)
            if state.defect < best:
                best = state.defect
            if state.defect == 0:
                return AnnealResult(True, state.seqs[0].copy(), state.seqs[1].copy(), step, restarts,
                                    time.perf_counter() - began, 0, history)
        if log_every and step % log_every == 0:
            history.append((step, state.defect, best))
        if time_limit and step % 1000 == 0 and time.perf_counter() - began > time_limit:
            break
    return AnnealResult(False, None, None, step, restarts, time.perf_counter() - began, best, history)
