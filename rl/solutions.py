"""Verified, de-duplicated solution store: solutions/ell_<l>.txt, one pair per line."""
from __future__ import annotations

from pathlib import Path

from lp import core

ROOT = Path(__file__).resolve().parents[1] / "solutions"


def path_for(l: int) -> Path:
    return ROOT / f"ell_{l}.txt"


def load(l: int) -> list[str]:
    p = path_for(l)
    return p.read_text().split("\n") if p.exists() else []


def save(a, b) -> bool:
    """Verify exactly, then append if its equivalence class is new. Returns True if new."""
    if not core.is_legendre_pair(a, b):
        raise ValueError("refusing to save an invalid pair")
    l = len(a)
    ROOT.mkdir(exist_ok=True)
    key = core.canonical(a, b)
    seen = {core.canonical(*core.parse_pair(x)) for x in load(l) if x.strip()}
    if key in seen:
        return False
    with path_for(l).open("a") as f:
        f.write(core.format_pair(a, b) + "\n")
    return True
