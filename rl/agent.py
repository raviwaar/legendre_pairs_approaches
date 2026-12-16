"""Double DQN with a target network and replay buffer over the factored Q."""
from __future__ import annotations

import copy
import random
from collections import deque

import numpy as np
import torch
import torch.nn.functional as F

from .model import FactoredQNet, action_value, best_action_value


def pick_device(prefer: str = "auto") -> torch.device:
    if prefer != "auto":
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class Replay:
    """Stores transitions grouped by length, since tensors of different l
    cannot share a batch."""

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.by_len: dict[int, deque] = {}

    def add(self, l, *transition):
        self.by_len.setdefault(l, deque(maxlen=self.capacity)).append(transition)

    def __len__(self):
        return sum(len(d) for d in self.by_len.values())

    def sample(self, batch: int):
        lengths = [l for l, d in self.by_len.items() if len(d) >= batch]
        if not lengths:
            return None
        l = random.choice(lengths)
        return random.sample(self.by_len[l], batch)


class DQNAgent:
    def __init__(self, device="auto", lr=3e-4, gamma=0.95, ch=64, depth=4,
                 buffer=200_000, batch=128, target_sync=1000, seed=0):
        torch.manual_seed(seed)
        random.seed(seed)
        self.device = pick_device(device)
        self.arch = {"ch": ch, "depth": depth}
        self.net = FactoredQNet(ch=ch, depth=depth).to(self.device)
        self.target = copy.deepcopy(self.net).eval()
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.gamma = gamma
        self.batch = batch
        self.target_sync = target_sync
        self.replay = Replay(buffer)
        self.updates = 0

    # -- acting ---------------------------------------------------------------
    @torch.no_grad()
    def scores(self, obs: np.ndarray):
        o = torch.as_tensor(obs, device=self.device)[None]
        s, v = self.net(o)
        return s[0].cpu().numpy(), float(v[0])

    @torch.no_grad()
    def act(self, obs, masks, epsilon: float, rng: np.random.Generator):
        if rng.random() < epsilon:
            which = int(rng.integers(2))
            i = int(rng.choice(np.flatnonzero(masks[which, 0])))
            j = int(rng.choice(np.flatnonzero(masks[which, 1])))
            return which, i, j
        o = torch.as_tensor(obs, device=self.device)[None]
        m = torch.as_tensor(masks, device=self.device)[None]
        s, v = self.net(o)
        _, w, i, j = best_action_value(s, v, m)
        return int(w), int(i), int(j)

    def remember(self, obs, masks, action, reward, next_obs, next_masks, done):
        self.replay.add(obs.shape[-1], obs, masks, action, reward, next_obs, next_masks, done)

    # -- learning -------------------------------------------------------------
    def compute_loss(self):
        batch = self.replay.sample(self.batch)
        if batch is None:
            return None
        obs, masks, act, rew, nobs, nmasks, done = zip(*batch)
        dev = self.device
        obs = torch.as_tensor(np.stack(obs), device=dev)
        nobs = torch.as_tensor(np.stack(nobs), device=dev)
        nmasks = torch.as_tensor(np.stack(nmasks), device=dev)
        act = torch.as_tensor(np.array(act), device=dev)
        rew = torch.as_tensor(np.array(rew, dtype=np.float32), device=dev)
        done = torch.as_tensor(np.array(done, dtype=np.float32), device=dev)

        s, v = self.net(obs)
        q = action_value(s, v, act[:, 0], act[:, 1], act[:, 2])
        with torch.no_grad():
            # Double DQN: online net picks the next action, target net scores it.
            ns, nv = self.net(nobs)
            _, w, i, j = best_action_value(ns, nv, nmasks)
            ts, tv = self.target(nobs)
            nq = action_value(ts, tv, w, i, j)
            target = rew + self.gamma * (1 - done) * nq
        return F.smooth_l1_loss(q, target)

    def apply_gradients(self):
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), 10.0)
        self.opt.step()
        self.updates += 1
        if self.updates % self.target_sync == 0:
            self.target.load_state_dict(self.net.state_dict())

    def learn(self, grad_hook=None):
        """One gradient update. With a grad_hook (MPI averaging) every rank must
        call this the same number of times, so a rank whose buffer is still
        too small contributes zero gradients instead of skipping the call."""
        loss = self.compute_loss()
        self.opt.zero_grad()
        if loss is not None:
            loss.backward()
        elif grad_hook is None:
            return None
        else:
            for p in self.net.parameters():
                p.grad = torch.zeros_like(p)
        if grad_hook is not None:
            grad_hook(self.net)      # e.g. MPI gradient averaging
        self.apply_gradients()
        return None if loss is None else float(loss.detach())

    # -- persistence ----------------------------------------------------------
    def save(self, path):
        torch.save({"net": self.net.state_dict(), "arch": self.arch, "updates": self.updates}, path)

    def load(self, path):
        ckpt = torch.load(path, map_location=self.device)
        arch = ckpt.get("arch") or infer_arch(ckpt["net"])
        if arch != self.arch:              # rebuild to match the saved model
            self.arch = arch
            self.net = FactoredQNet(**arch).to(self.device)
            self.target = copy.deepcopy(self.net).eval()
            self.opt = torch.optim.Adam(self.net.parameters(), lr=self.opt.param_groups[0]["lr"])
        self.net.load_state_dict(ckpt["net"])
        self.target.load_state_dict(ckpt["net"])
        self.updates = ckpt.get("updates", 0)


def infer_arch(state_dict) -> dict:
    ch = state_dict["inp.weight"].shape[0]
    depth = len({k.split(".")[1] for k in state_dict if k.startswith("blocks.")})
    return {"ch": int(ch), "depth": depth}
