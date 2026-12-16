"""Search state with O(l) incremental updates.

Swapping a +1 and a -1 inside one sequence keeps its sum at 1, so the search
never leaves the space of normalised candidates.
"""
from __future__ import annotations

import numpy as np

from . import core


class PairState:
    def __init__(self, a: np.ndarray, b: np.ndarray):
        a = np.asarray(a, dtype=np.int64).copy()
        b = np.asarray(b, dtype=np.int64).copy()
        core.check_length(a.size)
        self.l = a.size
        self.m = core.half(self.l)
        self.seqs = [a, b]
        self.shifts = np.arange(1, self.m + 1)
        self.res = core.residual(a, b)          # PAF_A + PAF_B + 2
        self.defect = int(np.dot(self.res, self.res))

    @classmethod
    def random(cls, l: int, rng: np.random.Generator) -> "PairState":
        return cls(core.random_balanced(l, rng), core.random_balanced(l, rng))

    # -- incremental maths --------------------------------------------------
    def _flip_delta(self, x: np.ndarray, i: int) -> np.ndarray:
        """Change in PAF_x over shifts 1..m when x[i] flips sign."""
        l = self.l
        return -2 * x[i] * (x[(i + self.shifts) % l] + x[(i - self.shifts) % l])

    def swap_delta(self, which: int, i: int, j: int) -> np.ndarray:
        """Residual change if x[i] and x[j] (opposite signs) both flip."""
        x = self.seqs[which]
        d = self._flip_delta(x, i) + self._flip_delta(x, j)
        # The pair (i, j) sits at one lag s*; the naive sum counted its product
        # flipping twice, but flipping both ends leaves it unchanged.
        lag = (i - j) % self.l
        s_star = min(lag, self.l - lag)
        d[s_star - 1] += 4 * x[i] * x[j]
        return d

    def swap_cost(self, which: int, i: int, j: int) -> tuple[int, np.ndarray]:
        """New defect and residual change for a proposed swap, without applying it."""
        d = self.swap_delta(which, i, j)
        new = self.res + d
        return int(np.dot(new, new)), d

    def apply_swap(self, which: int, i: int, j: int, delta: np.ndarray | None = None) -> None:
        x = self.seqs[which]
        if x[i] == x[j]:
            raise ValueError("swap needs one +1 and one -1")
        if delta is None:
            delta = self.swap_delta(which, i, j)
        x[i] = -x[i]
        x[j] = -x[j]
        self.res = self.res + delta
        self.defect = int(np.dot(self.res, self.res))

    # -- helpers --------------------------------------------------------------
    def positions(self, which: int, sign: int) -> np.ndarray:
        return np.flatnonzero(self.seqs[which] == sign)

    def is_solution(self) -> bool:
        return self.defect == 0

    def copy(self) -> "PairState":
        return PairState(self.seqs[0], self.seqs[1])

    def verify(self) -> bool:
        """Recompute from scratch (exact) and compare with the incremental state."""
        res = core.residual(*self.seqs)
        return bool(np.array_equal(res, self.res))
