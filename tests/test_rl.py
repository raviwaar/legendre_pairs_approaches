import numpy as np
import torch

from lp import core
from lp.state import PairState
from rl.agent import DQNAgent
from rl.env import LegendreEnv
from rl.model import FactoredQNet, action_value, best_action_value


def test_env_keeps_sums_and_rewards_defect_drop():
    rng = np.random.default_rng(1)
    env = LegendreEnv(25, rng=rng)
    env.reset()
    for _ in range(50):
        m = env.masks()
        w = int(rng.integers(2))
        i = int(rng.choice(np.flatnonzero(m[w, 0])))
        j = int(rng.choice(np.flatnonzero(m[w, 1])))
        before = env.state.defect
        _, reward, done, _ = env.step((w, i, j))
        assert env.state.seqs[0].sum() == 1 and env.state.seqs[1].sum() == 1
        assert np.isclose(reward, (before - env.state.defect) / 625 + (10 if done else 0))


def test_env_solved_state_is_done():
    p = 11
    a = core.legendre_sequence(p, 1)
    env = LegendreEnv(p)
    env.reset(PairState(a, a))
    assert env.state.is_solution()


def test_network_is_length_agnostic_and_shift_equivariant():
    torch.manual_seed(0)
    net = FactoredQNet(ch=16, depth=2).eval()
    for l in (13, 25, 61):
        env = LegendreEnv(l, rng=np.random.default_rng(l))
        obs = torch.as_tensor(env.reset())[None]
        s, v = net(obs)
        assert s.shape == (1, 2, 2, l)
        rolled = torch.roll(obs, 3, dims=-1)
        s2, v2 = net(rolled)
        assert torch.allclose(torch.roll(s, 3, dims=-1), s2, atol=1e-5)
        assert torch.allclose(v, v2, atol=1e-5)


def test_best_action_respects_mask_and_matches_value():
    torch.manual_seed(0)
    net = FactoredQNet(ch=16, depth=2).eval()
    env = LegendreEnv(19, rng=np.random.default_rng(0))
    obs = torch.as_tensor(env.reset())[None]
    masks = torch.as_tensor(env.masks())[None]
    s, v = net(obs)
    q, w, i, j = best_action_value(s, v, masks)
    assert masks[0, w, 0, i] and masks[0, w, 1, j]
    assert torch.allclose(q, action_value(s, v, w, i, j))


def test_agent_learns_without_error():
    agent = DQNAgent(device="cpu", ch=16, depth=2, batch=8)
    rng = np.random.default_rng(0)
    env = LegendreEnv(13, rng=rng)
    obs, masks = env.reset(), env.masks()
    for _ in range(20):
        a = agent.act(obs, masks, 0.5, rng)
        nobs, r, done, _ = env.step(a)
        agent.remember(obs, masks, a, r, nobs, env.masks(), done)
        obs, masks = nobs, env.masks()
    assert agent.learn() is not None
