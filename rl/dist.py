"""Optional MPI support. Everything works single-process if mpi4py is absent.

torch is imported only where weights are exchanged, so plain searches run without it."""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import torch

try:
    from mpi4py import MPI
    COMM = MPI.COMM_WORLD
except Exception:          # mpi4py missing or MPI runtime unavailable
    MPI = None
    COMM = None


def rank() -> int:
    return COMM.Get_rank() if COMM else 0


def size() -> int:
    return COMM.Get_size() if COMM else 1


def broadcast_params(net: torch.nn.Module) -> None:
    """Make every rank start from rank 0's weights."""
    if size() == 1:
        return
    import torch
    for p in net.state_dict().values():
        buf = p.detach().cpu().numpy().copy()
        COMM.Bcast(buf, root=0)
        p.copy_(torch.as_tensor(buf, device=p.device))


def average_gradients(net: torch.nn.Module) -> None:
    """Synchronous data parallelism: sum gradients across ranks, divide by size.
    Every rank must call this the same number of times."""
    if size() == 1:
        return
    import torch
    params = [p for p in net.parameters()]
    flat = np.concatenate([
        (p.grad.detach().cpu().numpy() if p.grad is not None else np.zeros(p.numel(), np.float32)).ravel()
        for p in params
    ]).astype(np.float32)
    out = np.empty_like(flat)
    COMM.Allreduce(flat, out, op=MPI.SUM)
    out /= size()
    offset = 0
    for p in params:
        n = p.numel()
        g = torch.as_tensor(out[offset:offset + n].reshape(p.shape), device=p.device)
        if p.grad is None:
            p.grad = g.clone()
        else:
            p.grad.copy_(g)
        offset += n


def any_true(flag: bool) -> bool:
    if size() == 1:
        return flag
    return bool(COMM.allreduce(int(flag), op=MPI.MAX))


def gather(obj):
    if size() == 1:
        return [obj]
    return COMM.gather(obj, root=0)


def mean(x: float) -> float:
    if size() == 1:
        return x
    return COMM.allreduce(x, op=MPI.SUM) / size()


def total(x: int) -> int:
    if size() == 1:
        return x
    return int(COMM.allreduce(x, op=MPI.SUM))


def maximum(x: int) -> int:
    if size() == 1:
        return x
    return int(COMM.allreduce(x, op=MPI.MAX))
