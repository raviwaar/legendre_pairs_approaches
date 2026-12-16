"""Orbit search (lp/orbit.py)."""
import sys

import numpy as np
import pytest

from lp import core, fast, orbit
from rl import search, solutions

pytestmark = pytest.mark.skipif(not fast.AVAILABLE, reason="needs numba")


@pytest.mark.parametrize("l", [15, 21, 45, 57])
def test_orbits_partition_and_expand_is_invariant(l):
    rng = np.random.default_rng(l)
    for h in orbit.subgroups(l):
        orbs = orbit.orbits(l, h)
        assert sorted(i for o in orbs for i in o) == list(range(l))
        x = orbit.expand(int(rng.integers(1 << min(len(orbs), 40))), orbs, l)
        for u in h:
            assert np.array_equal(core.decimate(x, u), x)


@pytest.mark.parametrize("l", [9, 13, 15, 21])
def test_exhaust_matches_brute_force(l):
    """Same number of solutions as listing every invariant sequence and every PAF."""
    for h in orbit.subgroups(l):
        orbs = orbit.orbits(l, h)
        if len(orbs) > 11:
            continue
        xs = [orbit.expand(mask, orbs, l) for mask in range(1 << len(orbs))]
        pafs = [tuple(core.paf(x)) for x in xs if x.sum() == 1]
        known = set(pafs)
        expected = sum(tuple(-2 - v for v in p) in known for p in pafs)
        pairs, info = orbit.exhaust(l, h, max_pairs=10**9)
        assert len(pairs) == info["matches"] == expected


@pytest.mark.parametrize("l", [39, 49, 57, 63])
def test_search_finds_valid_composite_pairs(l):
    ok, a, b, info = orbit.search(l, max_orbits=21)
    assert ok and core.is_legendre_pair(a, b)
    for u in info["H"]:
        assert np.array_equal(core.decimate(a, u), a) and np.array_equal(core.decimate(b, u), b)


def test_orbit_limit_is_enforced():
    with pytest.raises(ValueError):
        orbit.exhaust(57, orbit.subgroup(57, (56,)), max_orbits=20)


def test_orbit_cli(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(solutions, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["search", "--length", "39", "--method", "orbit", "--max-orbits", "15"])
    search.main()
    assert (tmp_path / "ell_39.txt").exists()
    monkeypatch.setattr(sys, "argv", ["search", "--length", "27", "--method", "orbit", "--max-orbits", "10"])
    search.main()
    assert "not ruled out" in capsys.readouterr().out
