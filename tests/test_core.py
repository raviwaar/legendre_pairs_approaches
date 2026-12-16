import numpy as np
import pytest

from lp import core
from lp.state import PairState

PRIMES_3 = [7, 11, 19, 23, 31, 43]
PRIMES_1 = [5, 13, 17, 29, 37]


def known_pair(p):
    """Classical constructions from Legendre symbol sequences."""
    a = core.legendre_sequence(p, 1)
    if p % 4 == 3:
        return a, a.copy()
    return a, -core.legendre_sequence(p, -1)


@pytest.mark.parametrize("p", PRIMES_3 + PRIMES_1)
def test_known_pairs_are_valid_and_normalised(p):
    a, b = known_pair(p)
    assert core.is_legendre_pair(a, b)
    assert a.sum() == 1 and b.sum() == 1
    assert core.psd_bound_ok(a) and core.psd_bound_ok(b)
    np.testing.assert_allclose(core.psd(a) + core.psd(b), 2 * p + 2, atol=1e-8)


@pytest.mark.parametrize("l", [7, 25, 55, 101])
def test_fft_paf_matches_exact(l):
    rng = np.random.default_rng(l)
    for _ in range(20):
        a = core.random_balanced(l, rng)
        assert np.array_equal(core.paf(a), core.paf_fft(a))


def test_fft_squared_is_not_autocorrelation():
    # ifft(fft(a)**2) is circular convolution, an easy mistake for autocorrelation.
    rng = np.random.default_rng(0)
    a = core.random_balanced(25, rng).astype(float)
    wrong = np.real(np.fft.ifft(np.fft.fft(a) ** 2))[1:13]
    assert not np.allclose(wrong, core.paf(a))


@pytest.mark.parametrize("p", [11, 13, 19])
def test_symmetries_preserve_pairs(p):
    a, b = known_pair(p)
    rng = np.random.default_rng(p)
    for _ in range(10):
        u = int(rng.choice(core.units(p)))
        a2 = np.roll(core.decimate(a, u), int(rng.integers(p)))
        b2 = np.roll(core.decimate(b, u), int(rng.integers(p)))[::-1]
        assert core.is_legendre_pair(a2, b2)
        assert core.canonical(a2, b2) == core.canonical(a, b)


def test_invalid_inputs_rejected():
    assert not core.is_legendre_pair(np.ones(6), np.ones(6))
    assert not core.is_legendre_pair(np.array([1, 0, 1]), np.array([1, 1, -1]))
    with pytest.raises(ValueError):
        core.check_length(24)


@pytest.mark.parametrize("l", [7, 25, 57])
def test_incremental_state_matches_recompute(l):
    rng = np.random.default_rng(l)
    st = PairState.random(l, rng)
    for _ in range(500):
        which = int(rng.integers(2))
        i = int(rng.choice(st.positions(which, 1)))
        j = int(rng.choice(st.positions(which, -1)))
        predicted, _ = st.swap_cost(which, i, j)
        st.apply_swap(which, i, j)
        assert st.defect == predicted
        assert st.verify()
        assert st.seqs[which].sum() == 1


def test_format_roundtrip():
    a, b = known_pair(11)
    a2, b2 = core.parse_pair(core.format_pair(a, b))
    assert np.array_equal(a, a2) and np.array_equal(b, b2)


@pytest.mark.parametrize("p", [7, 11, 13, 19])
def test_01_view_matches_pm1_view(p):
    a, b = known_pair(p)
    k = (p + 1) // 2
    a01, b01 = core.to_01(a), core.to_01(b)
    assert np.array_equal(core.paf01(a01) + core.paf01(b01), np.full(core.half(p), k))
    assert core.is_legendre_pair_01(a01, b01)
    rng = np.random.default_rng(p)
    for _ in range(20):
        x, y = core.random_balanced(p, rng), core.random_balanced(p, rng)
        assert core.is_legendre_pair_01(core.to_01(x), core.to_01(y)) == core.is_legendre_pair(x, y)
        # PAF_x = 4 P - 4k + l
        assert np.array_equal(core.paf(x), 4 * core.paf01(core.to_01(x)) - 4 * k + p)


def test_batch_defect_matches_scalar():
    rng = np.random.default_rng(0)
    a = np.stack([core.random_balanced(31, rng) for _ in range(16)])
    b = np.stack([core.random_balanced(31, rng) for _ in range(16)])
    assert np.array_equal(core.batch_defect(a, b), [core.defect(x, y) for x, y in zip(a, b)])


def test_fast_anneal_finds_valid_pairs():
    from lp.fast import anneal_fast
    for l in (13, 19, 25):
        found, a, b, *_ = anneal_fast(l, seed=1, max_steps=20_000_000)
        assert found and core.is_legendre_pair(a, b) and a.sum() == 1 and b.sum() == 1
