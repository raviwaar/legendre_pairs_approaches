"""Compression: search a small "shadow" of the problem first, then lift.

For l = d * m, the m-compression of a sequence x is
    c[u] = x[u] + x[u + m] + ... + x[u + (d-1) m],   u = 0..m-1.
Its DFT is the DFT of x sampled at every d-th frequency, so if (A, B) is a
Legendre pair then the compressed pair satisfies

    PAF_cA(s) + PAF_cB(s) = -2d     for s = 1..(m-1)/2,

with entries in {-d, -d+2, ..., d} summing to 1.  That gives a two-stage search:

1. Find compressed pairs. The space is tiny (class counts, not bits).
2. Lift: anneal over +-1 sequences whose compression is fixed. A balanced swap
   between two positions in the same residue class mod m keeps the compression,
   so the existing swap move works unchanged; only the partner is restricted.

The lifted space is many orders of magnitude smaller than the full one, but not
every compressed pair lifts, so the driver moves on to a fresh compressed pair
when a lift stalls.  Only works for composite l (prime l has no proper divisor;
for prime l use lp.core.legendre_sequence, which is an explicit construction).
"""
from __future__ import annotations

import time

import numpy as np

from .core import check_length, is_legendre_pair
from .fast import AVAILABLE, _residual, njit  # noqa: F401  (re-export for callers)


def divisors(l: int) -> list[int]:
    """Proper divisors m of l with 1 < m < l (candidate compressed lengths)."""
    return [m for m in range(3, l) if l % m == 0]


def compress(x, m: int) -> np.ndarray:
    """m-compression of a +-1 (or integer) sequence."""
    x = np.asarray(x, dtype=np.int64)
    l = len(x)
    if l % m:
        raise ValueError(f"{m} does not divide {l}")
    return x.reshape(l // m, m).sum(axis=0)


def paf_int(c, s: int) -> int:
    c = np.asarray(c, dtype=np.int64)
    return int(np.dot(c, np.roll(c, -s)))


def is_compressed_pair(ca, cb, d: int) -> bool:
    ca = np.asarray(ca, dtype=np.int64)
    cb = np.asarray(cb, dtype=np.int64)
    m = len(ca)
    if ca.sum() != 1 or cb.sum() != 1:
        return False
    if np.any(np.abs(ca) > d) or np.any((ca + d) % 2) or np.any(np.abs(cb) > d) or np.any((cb + d) % 2):
        return False
    return all(paf_int(ca, s) + paf_int(cb, s) == -2 * d for s in range(1, (m - 1) // 2 + 1))


# ---------------------------------------------------------------------------
# Stage 1: compressed pairs (anneal over class counts)
# ---------------------------------------------------------------------------

@njit(cache=True)
def _cresidual(n, m, d, res):
    """Fill res[s-1] = PAF_cA(s) + PAF_cB(s) + 2d and return the sum of squares."""
    tot = 0
    for s in range(1, (m - 1) // 2 + 1):
        r = 2 * d
        for w in range(2):
            for u in range(m):
                r += (2 * n[w, u] - d) * (2 * n[w, (u + s) % m] - d)
        res[s - 1] = r
        tot += r * r
    return tot


@njit(cache=True)
def _random_counts(n, m, d, k):
    for w in range(2):
        for u in range(m):
            n[w, u] = 0
        placed = 0
        while placed < k:
            u = np.random.randint(m)
            if n[w, u] < d:
                n[w, u] += 1
                placed += 1


@njit(cache=True)
def _find_compressed(n, m, d, k, max_steps, restart_every, t0, t1):
    h = (m - 1) // 2
    res = np.empty(h, np.int64)
    new = np.empty(h, np.int64)
    _random_counts(n, m, d, k)
    e = _cresidual(n, m, d, res)
    ratio = t1 / t0
    for step in range(max_steps):
        phase = step % restart_every
        if phase == 0 and step > 0:
            _random_counts(n, m, d, k)
            e = _cresidual(n, m, d, res)
        temp = t0 * ratio ** (phase / restart_every)
        w = np.random.randint(2)
        u = np.random.randint(m)
        v = np.random.randint(m)
        if u == v or n[w, u] == 0 or n[w, v] == d:
            continue
        # Moving one +1 from class u to class v changes c[u] by -2 and c[v] by +2,
        # so each PAF value updates in O(1) and the whole move costs O(m).
        x = n[w]
        lag = (u - v) % m
        s_star = lag if lag <= h else m - lag
        e2 = 0
        for s in range(1, h + 1):
            # c = 2 * count - d, and the -d terms cancel between u and v
            dd = 4 * (x[(v + s) % m] + x[(v - s) % m] - x[(u + s) % m] - x[(u - s) % m])
            if s == s_star:
                dd -= 4
            new[s - 1] = res[s - 1] + dd
            e2 += new[s - 1] * new[s - 1]
        diff = e2 - e
        if diff <= 0 or np.random.random() < np.exp(-diff / temp):
            x[u] -= 1
            x[v] += 1
            e = e2
            for s in range(h):
                res[s] = new[s]
            if e == 0:
                return True
    return False


def find_compressed_pair(l: int, m: int, seed: int, max_steps: int = 2_000_000):
    """Returns (ca, cb) compressed sequences of length m, or None."""
    check_length(l)
    d, k = l // m, (l + 1) // 2
    np.random.seed(seed)
    _seed(seed)
    n = np.zeros((2, m), np.int64)
    ok = _find_compressed(n, m, d, k, max_steps, 100_000, 20.0, 12.0)
    if not ok:
        return None
    return 2 * n[0] - d, 2 * n[1] - d


@njit(cache=True)
def _seed(s):
    np.random.seed(s)


# ---------------------------------------------------------------------------
# Stage 2: lift (anneal with in-class balanced swaps)
# ---------------------------------------------------------------------------

@njit(cache=True)
def _random_lift(seqs, counts, l, m, d):
    for w in range(2):
        for u in range(m):
            perm = np.random.permutation(d)
            for t in range(d):
                seqs[w, u + perm[t] * m] = 1 if t < counts[w, u] else -1


@njit(cache=True)
def _lift(seqs, counts, l, m, d, max_steps, restart_every, t0, t1):
    mm = (l - 1) // 2
    _random_lift(seqs, counts, l, m, d)
    res = _residual(seqs, l, mm)
    defect = 0
    for s in range(mm):
        defect += res[s] * res[s]
    best = defect
    delta = np.empty(mm, np.int64)
    ratio = t1 / t0
    for step in range(1, max_steps + 1):
        phase = (step - 1) % restart_every
        if phase == 0 and step > 1:
            _random_lift(seqs, counts, l, m, d)
            res = _residual(seqs, l, mm)
            defect = 0
            for s in range(mm):
                defect += res[s] * res[s]
        temp = t0 * ratio ** (phase / restart_every)
        w = np.random.randint(2)
        x = seqs[w]
        i = np.random.randint(l)
        j = (i % m) + np.random.randint(d) * m
        if x[i] != 1 or x[j] != -1:
            continue
        new_defect = 0
        lag = (i - j) % l
        s_star = lag if lag <= mm else l - lag
        for s in range(1, mm + 1):
            dd = -2 * x[i] * (x[(i + s) % l] + x[(i - s) % l]) \
                 - 2 * x[j] * (x[(j + s) % l] + x[(j - s) % l])
            if s == s_star:
                dd += 4 * x[i] * x[j]
            delta[s - 1] = dd
            r = res[s - 1] + dd
            new_defect += r * r
        diff = new_defect - defect
        if diff <= 0 or np.random.random() < np.exp(-diff / temp):
            x[i] = -1
            x[j] = 1
            for s in range(mm):
                res[s] += delta[s]
            defect = new_defect
            if defect < best:
                best = defect
            if defect == 0:
                return True, step, best
    return False, max_steps, best


def lift(l: int, ca, cb, seed: int, max_steps: int = 20_000_000, restart_every: int = 500_000,
         t0: float = 40.0, t1: float = 12.0):
    """Anneal for a pair whose m-compression is (ca, cb). Returns (found, a, b, steps, best).

    The defaults stay warm (40 -> 12) on purpose: small defects come in steps of 32, so
    below a temperature of about 8 the walk is frozen and the remaining steps are wasted."""
    ca = np.asarray(ca, np.int64)
    cb = np.asarray(cb, np.int64)
    m = len(ca)
    d = l // m
    counts = np.stack([(ca + d) // 2, (cb + d) // 2]).astype(np.int64)
    _seed(seed)
    seqs = np.ones((2, l), np.int64)
    found, steps, best = _lift(seqs, counts, l, m, d, max_steps, restart_every, float(t0), float(t1))
    return bool(found), seqs[0].copy(), seqs[1].copy(), int(steps), int(best)


def pick_m(l: int) -> int:
    """Default compressed length: the largest proper divisor, i.e. the smallest d.
    Small d keeps lifting cheap; m large enough keeps the compressed constraint strong."""
    ds = divisors(l)
    if not ds:
        raise ValueError(f"{l} is prime: no compression (use lp.core.legendre_sequence)")
    return max(ds)


def search(l: int, m: int | None = None, seed: int = 0, time_budget: float = 600.0,
           lift_steps: int = 2_000_000, verbose: bool = False):
    """Two-stage compression search. Returns (found, a, b, info)."""
    check_length(l)
    m = pick_m(l) if m is None else m
    began = time.perf_counter()
    tried = 0
    best_seen = None
    rng = np.random.default_rng(seed)
    while time.perf_counter() - began < time_budget:
        cp = find_compressed_pair(l, m, int(rng.integers(2**31)))
        if cp is None:
            continue
        tried += 1
        found, a, b, steps, best = lift(l, cp[0], cp[1], int(rng.integers(2**31)), max_steps=lift_steps)
        best_seen = best if best_seen is None else min(best_seen, best)
        if verbose:
            print(f"  l={l} m={m} compressed pair #{tried}: lift best defect {best}"
                  f"{' SOLVED' if found else ''}  ({time.perf_counter() - began:.1f}s)", flush=True)
        if found and is_legendre_pair(a, b):
            return True, a, b, {"m": m, "compressed_tried": tried, "seconds": time.perf_counter() - began}
    return False, None, None, {"m": m, "compressed_tried": tried, "best": best_seen,
                               "seconds": time.perf_counter() - began}
