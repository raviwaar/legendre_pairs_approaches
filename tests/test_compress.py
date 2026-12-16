"""Compression (lp/compress.py), parallel tempering (lp/fast.py) and the saved pairs."""
import sys

import numpy as np
import pytest

from lp import compress as C
from lp import core, fast
from rl import search, solutions

needs_numba = pytest.mark.skipif(not fast.AVAILABLE, reason="needs numba")
SAVED = sorted(int(p.stem.split("_")[1]) for p in solutions.ROOT.glob("ell_*.txt"))


def saved_pairs(l):
    return [core.parse_pair(x) for x in solutions.load(l) if x.strip()]


@pytest.mark.parametrize("l", SAVED)
def test_every_saved_pair_is_valid_and_distinct(l):
    pairs = saved_pairs(l)
    assert pairs
    for a, b in pairs:
        assert len(a) == l and a.sum() == 1 and b.sum() == 1
        assert core.is_legendre_pair(a, b)
    assert len({core.canonical(a, b) for a, b in pairs}) == len(pairs)


@pytest.mark.parametrize("l,m", [(l, m) for l in SAVED for m in C.divisors(l)])
def test_compressing_a_pair_gives_a_compressed_pair(l, m):
    for a, b in saved_pairs(l):
        assert C.is_compressed_pair(C.compress(a, m), C.compress(b, m), l // m)


def test_compressed_dft_is_the_subsampled_dft():
    x = core.random_balanced(45, np.random.default_rng(0))
    for m in C.divisors(45):
        np.testing.assert_allclose(np.fft.fft(C.compress(x, m)), np.fft.fft(x)[::45 // m], atol=1e-9)


def test_compress_and_checker_reject_bad_input():
    with pytest.raises(ValueError):
        C.compress(np.ones(15), 4)
    a, b = saved_pairs(15)[0]
    ca, cb = C.compress(a, 5), C.compress(b, 5)
    assert not C.is_compressed_pair(ca + 2, cb, 3)        # wrong sum
    assert not C.is_compressed_pair(ca, cb, 5)            # wrong d
    bad = np.array([5, -1, -1, -1, -1])                   # sum 1, but 5 > d
    assert not C.is_compressed_pair(bad, cb, 3)


def test_divisors_and_pick_m():
    assert C.divisors(45) == [3, 5, 9, 15]
    assert C.divisors(41) == []
    assert C.pick_m(51) == 17
    with pytest.raises(ValueError):
        C.pick_m(41)


@needs_numba
@pytest.mark.parametrize("l,m", [(15, 5), (25, 5), (35, 7), (45, 15)])
def test_found_compressed_pairs_are_valid(l, m):
    found = [C.find_compressed_pair(l, m, seed) for seed in range(5)]
    found = [f for f in found if f is not None]
    assert found
    for ca, cb in found:
        assert C.is_compressed_pair(ca, cb, l // m)


@needs_numba
def test_lift_keeps_the_compression():
    # Stop long before a solution is likely, so this checks the moves themselves.
    ca, cb = C.find_compressed_pair(35, 7, 1)
    _, a, b, _, _ = C.lift(35, ca, cb, seed=1, max_steps=5_000)
    assert np.array_equal(C.compress(a, 7), ca)
    assert np.array_equal(C.compress(b, 7), cb)


@needs_numba
@pytest.mark.parametrize("l,m", [(15, 5), (25, 5)])
def test_compression_search_solves_short_lengths(l, m):
    found, a, b, info = C.search(l, m, seed=0, time_budget=60, lift_steps=2_000_000)
    assert found and core.is_legendre_pair(a, b)
    assert info["m"] == m and info["compressed_tried"] >= 1


@needs_numba
@pytest.mark.parametrize("l", [13, 19, 25])
def test_tempering_finds_valid_pairs(l):
    found, a, b, _, _, best, _ = fast.tempering_fast(l, seed=1, max_steps=50_000_000)
    assert found and best == 0
    assert core.is_legendre_pair(a, b) and a.sum() == 1 and b.sum() == 1


@needs_numba
def test_tempering_reports_failure_cleanly():
    found, a, b, _, _, best, rate = fast.tempering_fast(41, seed=0, max_steps=10_000)
    assert not found and a is None and b is None
    assert best > 0 and 0 <= rate <= 1


@needs_numba
@pytest.mark.parametrize("method", ["anneal", "tempering", "compress"])
def test_search_cli_saves_a_pair(method, tmp_path, monkeypatch):
    monkeypatch.setattr(solutions, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["search", "--length", "15", "--method", method,
                                      "--time-limit", "60", "--sync", "2"])
    search.main()
    assert len(saved_pairs(15)) == 1


@pytest.mark.parametrize("extra", [["--length", "41"], ["--length", "45", "--m", "7"],
                                   ["--length", "45", "--model", "x.pt"]])
def test_search_cli_rejects_bad_compress_options(extra, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["search", "--method", "compress", *extra])
    with pytest.raises(SystemExit):
        search.main()
