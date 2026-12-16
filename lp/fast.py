"""Compiled simulated annealing (Numba). Same algorithm as lp/anneal.py with
O(1) move sampling and O(l) incremental scoring, typically 50-100x faster
than the pure-Python loop. Falls back cleanly when Numba is not installed."""
from __future__ import annotations

import time

import numpy as np

try:
    from numba import njit
    AVAILABLE = True
except Exception:          # pragma: no cover - exercised only without numba
    AVAILABLE = False

    def njit(*args, **kwargs):
        def wrap(f):
            return f
        return wrap(args[0]) if args and callable(args[0]) else wrap


@njit(cache=True)
def _residual(seqs, l, m):
    res = np.empty(m, np.int64)
    for s in range(1, m + 1):
        tot = 2
        for w in range(2):
            for i in range(l):
                tot += seqs[w, i] * seqs[w, (i + s) % l]
        res[s - 1] = tot
    return res


@njit(cache=True)
def _randomise(seqs, pos, plus, minus, l, k):
    for w in range(2):
        perm = np.random.permutation(l)
        for t in range(l):
            i = perm[t]
            if t < k:
                seqs[w, i] = 1
                plus[w, t] = i
                pos[w, i] = t
            else:
                seqs[w, i] = -1
                minus[w, t - k] = i
                pos[w, i] = t - k


@njit(cache=True)
def _anneal(seqs, l, max_steps, restart_every, t0, t1, seed, randomise_first):
    np.random.seed(seed)
    k = (l + 1) // 2
    m = (l - 1) // 2
    pos = np.empty((2, l), np.int64)
    plus = np.empty((2, k), np.int64)
    minus = np.empty((2, l - k), np.int64)
    if randomise_first:
        _randomise(seqs, pos, plus, minus, l, k)
    else:
        for w in range(2):
            cp = 0
            cm = 0
            for i in range(l):
                if seqs[w, i] == 1:
                    plus[w, cp] = i
                    pos[w, i] = cp
                    cp += 1
                else:
                    minus[w, cm] = i
                    pos[w, i] = cm
                    cm += 1
    res = _residual(seqs, l, m)
    defect = 0
    for s in range(m):
        defect += res[s] * res[s]
    delta = np.empty(m, np.int64)
    best = defect
    ratio = t1 / t0
    for step in range(1, max_steps + 1):
        phase = (step - 1) % restart_every
        if phase == 0 and step > 1:
            _randomise(seqs, pos, plus, minus, l, k)
            res = _residual(seqs, l, m)
            defect = 0
            for s in range(m):
                defect += res[s] * res[s]
        temp = t0 * ratio ** (phase / restart_every)
        w = np.random.randint(2)
        pi = np.random.randint(k)
        mj = np.random.randint(l - k)
        i = plus[w, pi]
        j = minus[w, mj]
        x = seqs[w]
        # residual change for flipping x[i] (+1) and x[j] (-1)
        new_defect = 0
        lag = (i - j) % l
        s_star = lag if lag <= m else l - lag
        for s in range(1, m + 1):
            d = -2 * x[i] * (x[(i + s) % l] + x[(i - s) % l]) \
                - 2 * x[j] * (x[(j + s) % l] + x[(j - s) % l])
            if s == s_star:
                d += 4 * x[i] * x[j]
            delta[s - 1] = d
            r = res[s - 1] + d
            new_defect += r * r
        diff = new_defect - defect
        if diff <= 0 or np.random.random() < np.exp(-diff / temp):
            x[i] = -1
            x[j] = 1
            plus[w, pi] = j
            pos[w, j] = pi
            minus[w, mj] = i
            pos[w, i] = mj
            for s in range(m):
                res[s] += delta[s]
            defect = new_defect
            if defect < best:
                best = defect
            if defect == 0:
                return True, step, best
    return False, max_steps, best


def anneal_fast(l: int, seed: int, max_steps: int = 50_000_000, restart_every: int = 500_000,
                t0: float | None = None, t1: float = 0.5, start=None):
    """Returns (found, a, b, steps, seconds, best_defect)."""
    t0 = float(4 * l) if t0 is None else float(t0)
    seqs = np.ones((2, l), np.int64)
    if start is not None:
        seqs[0], seqs[1] = start[0], start[1]
    began = time.perf_counter()
    found, steps, best = _anneal(seqs, l, max_steps, restart_every, t0, t1, seed, start is None)
    return bool(found), seqs[0].copy(), seqs[1].copy(), int(steps), time.perf_counter() - began, int(best)


# ---------------------------------------------------------------------------
# Parallel tempering
# ---------------------------------------------------------------------------
# Plain annealing at l = 41 gets stuck at defect 32: once the temperature is
# low, the walk cannot climb out of that basin, and a restart throws away all
# progress.  Parallel tempering keeps R copies ("replicas") running at fixed
# temperatures from hot to cold and periodically lets neighbours trade
# temperatures.  A cold replica that is stuck can be swapped up, wander, and
# come back down somewhere else, while good states keep drifting to the cold end.

@njit(cache=True)
def _move(x, plus, minus, pos, res, delta, defect, temp, l, k, m):
    """One Metropolis balanced-swap move on sequence x (in place). Returns the new defect."""
    pi = np.random.randint(k)
    mj = np.random.randint(l - k)
    i = plus[pi]
    j = minus[mj]
    new_defect = 0
    lag = (i - j) % l
    s_star = lag if lag <= m else l - lag
    for s in range(1, m + 1):
        d = -2 * x[i] * (x[(i + s) % l] + x[(i - s) % l]) \
            - 2 * x[j] * (x[(j + s) % l] + x[(j - s) % l])
        if s == s_star:
            d += 4 * x[i] * x[j]
        delta[s - 1] = d
        r = res[s - 1] + d
        new_defect += r * r
    diff = new_defect - defect
    if diff <= 0 or np.random.random() < np.exp(-diff / temp):
        x[i] = -1
        x[j] = 1
        plus[pi] = j
        pos[j] = pi
        minus[mj] = i
        pos[i] = mj
        for s in range(m):
            res[s] += delta[s]
        return new_defect
    return defect


@njit(cache=True)
def _tempering(seqs, temps, l, max_steps, sweep, seed):
    """seqs: (R, 2, l) int64, filled in place. temps: (R,) ascending.
    Returns (found, replica_index, steps, best, swap_rate)."""
    np.random.seed(seed)
    R = temps.shape[0]
    k = (l + 1) // 2
    m = (l - 1) // 2
    pos = np.empty((R, 2, l), np.int64)
    plus = np.empty((R, 2, k), np.int64)
    minus = np.empty((R, 2, l - k), np.int64)
    res = np.empty((R, m), np.int64)
    defect = np.empty(R, np.int64)
    delta = np.empty(m, np.int64)
    at_temp = np.arange(R)            # at_temp[t] = replica currently at temps[t]
    for r in range(R):
        _randomise(seqs[r], pos[r], plus[r], minus[r], l, k)
        res[r] = _residual(seqs[r], l, m)
        d = 0
        for s in range(m):
            d += res[r, s] * res[r, s]
        defect[r] = d
    best = defect.min()
    steps = 0
    tried = 0
    accepted = 0
    while steps < max_steps:
        for t in range(R):
            r = at_temp[t]
            temp = temps[t]
            for _ in range(sweep):
                w = np.random.randint(2)
                defect[r] = _move(seqs[r, w], plus[r, w], minus[r, w], pos[r, w],
                                  res[r], delta, defect[r], temp, l, k, m)
                if defect[r] < best:
                    best = defect[r]
                if defect[r] == 0:
                    return True, r, steps + sweep * (t + 1), 0, accepted / max(tried, 1)
            steps += sweep
        # neighbour exchanges, alternating even / odd pairs
        start = (steps // sweep) % 2
        for t in range(start, R - 1, 2):
            a = at_temp[t]
            b = at_temp[t + 1]
            tried += 1
            arg = (defect[a] - defect[b]) * (1.0 / temps[t] - 1.0 / temps[t + 1])
            if arg >= 0 or np.random.random() < np.exp(arg):
                at_temp[t] = b
                at_temp[t + 1] = a
                accepted += 1
    return False, -1, steps, best, accepted / max(tried, 1)


def default_temps(l: int, replicas: int = 16, t_min: float | None = None, t_max: float | None = None):
    t_min = 1.0 if t_min is None else t_min
    t_max = float(2 * l) if t_max is None else t_max
    return np.geomspace(t_min, t_max, replicas)


def tempering_fast(l: int, seed: int, max_steps: int = 500_000_000, replicas: int = 16,
                   sweep: int = 200, t_min: float | None = None, t_max: float | None = None):
    """Parallel tempering. Returns (found, a, b, steps, seconds, best_defect, swap_rate)."""
    temps = default_temps(l, replicas, t_min, t_max)
    seqs = np.ones((replicas, 2, l), np.int64)
    began = time.perf_counter()
    found, r, steps, best, rate = _tempering(seqs, temps, l, max_steps, sweep, seed)
    a = seqs[r, 0].copy() if found else None
    b = seqs[r, 1].copy() if found else None
    return bool(found), a, b, int(steps), time.perf_counter() - began, int(best), float(rate)
