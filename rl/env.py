"""Environment: two balanced +/-1 sequences; an action swaps a +1 and a -1
inside one of them, so every state keeps sum(A) = sum(B) = 1.

Observation (length-agnostic, so one network works for every odd l):
  per sequence, per position: [value, single-flip gain, global defect scale]
"""
from __future__ import annotations

import numpy as np

from lp.state import PairState


class LegendreEnv:
    def __init__(self, l: int, max_steps: int = 200, solve_bonus: float = 10.0,
                 rng: np.random.Generator | None = None):
        self.l = l
        self.max_steps = max_steps
        self.solve_bonus = solve_bonus
        self.rng = rng or np.random.default_rng()
        self.state: PairState | None = None
        self.steps = 0
        self.scale = float(l * l)

    def reset(self, start: PairState | None = None) -> np.ndarray:
        self.state = start.copy() if start is not None else PairState.random(self.l, self.rng)
        self.steps = 0
        return self.observe()

    def flip_gains(self) -> np.ndarray:
        """For every position of both sequences: defect decrease if that single
        entry flipped (ignores the balance constraint; a cheap local signal)."""
        st = self.state
        out = np.empty((2, st.l))
        idx = np.arange(st.l)[:, None]
        for w, x in enumerate(st.seqs):
            d = -2 * x[:, None] * (x[(idx + st.shifts) % st.l] + x[(idx - st.shifts) % st.l])
            new = st.res[None, :] + d
            out[w] = st.defect - np.einsum("ij,ij->i", new, new)
        return out

    def observe(self) -> np.ndarray:
        st = self.state
        obs = np.zeros((2, 3, st.l), dtype=np.float32)
        gains = self.flip_gains() / self.scale
        for w in range(2):
            obs[w, 0] = st.seqs[w]
            obs[w, 1] = gains[w]
            obs[w, 2] = np.log1p(st.defect) / 10.0
        return obs

    def masks(self) -> np.ndarray:
        """mask[w, 0] = positions holding +1, mask[w, 1] = positions holding -1."""
        st = self.state
        return np.stack([np.stack([st.seqs[w] == 1, st.seqs[w] == -1]) for w in range(2)])

    def step(self, action: tuple[int, int, int]):
        which, i, j = action
        st = self.state
        before = st.defect
        st.apply_swap(which, i, j)
        self.steps += 1
        reward = (before - st.defect) / self.scale
        done = st.is_solution()
        if done:
            reward += self.solve_bonus
        truncated = self.steps >= self.max_steps
        return self.observe(), reward, done, truncated
