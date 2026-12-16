"""Use a trained Q-network as the proposal distribution inside simulated
annealing. The network suggests which swap to try; Metropolis acceptance
keeps the search honest, so a bad network can slow the search down but can
never produce a wrong answer."""
from __future__ import annotations

import numpy as np

from lp.state import PairState

from .env import LegendreEnv


def _softmax(x: np.ndarray, tau: float) -> np.ndarray:
    z = (x - x.max()) / tau
    p = np.exp(z)
    return p / p.sum()


class GuidedProposal:
    def __init__(self, agent, l: int, tau: float = 0.5, refresh: int = 20, mix: float = 0.5):
        """tau: softmax temperature over network scores; refresh: recompute
        scores every N proposals (they drift slowly); mix: probability of using
        the network instead of a uniform random swap."""
        self.agent = agent
        self.env = LegendreEnv(l)
        self.tau = tau
        self.refresh = refresh
        self.mix = mix
        self.calls = 0
        self.scores = None

    def __call__(self, state: PairState, rng: np.random.Generator):
        self.calls += 1
        if rng.random() >= self.mix:
            return _random(state, rng)
        if self.scores is None or self.calls % self.refresh == 0:
            self.env.state = state
            self.scores, _ = self.agent.scores(self.env.observe())
        which = int(rng.integers(2))
        x = state.seqs[which]
        plus = np.flatnonzero(x == 1)
        minus = np.flatnonzero(x == -1)
        i = int(rng.choice(plus, p=_softmax(self.scores[which, 0, plus], self.tau)))
        j = int(rng.choice(minus, p=_softmax(self.scores[which, 1, minus], self.tau)))
        return which, i, j


def _random(state, rng):
    which = int(rng.integers(2))
    x = state.seqs[which]
    return which, int(rng.choice(np.flatnonzero(x == 1))), int(rng.choice(np.flatnonzero(x == -1)))
