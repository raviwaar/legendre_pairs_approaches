"""Legendre pair mathematics.

A Legendre pair of odd length l is two +/-1 sequences A, B with

    PAF_A(s) + PAF_B(s) = -2    for every shift s = 1 .. (l-1)/2,

where PAF is the periodic autocorrelation function. Equivalently, in the
frequency domain, PSD_A(k) + PSD_B(k) = 2l + 2 for every k = 1 .. l-1.
Summing the PAF condition over all shifts forces sum(A)^2 + sum(B)^2 = 2, so
after a sign flip every pair can be normalised to sum(A) = sum(B) = 1, i.e.
(l+1)/2 entries equal to +1. All code here works in that normalised form.
"""
from __future__ import annotations

import math

import numpy as np


def half(l: int) -> int:
    """Number of independent shifts, (l-1)/2."""
    return (l - 1) // 2


def check_length(l: int) -> None:
    if l < 3 or l % 2 == 0:
        raise ValueError(f"Legendre pairs need an odd length >= 3, got {l}")


def to_pm1(bits) -> np.ndarray:
    """Map a 0/1 sequence to +1/-1 (1 -> +1, 0 -> -1)."""
    b = np.asarray(bits, dtype=np.int64)
    return 2 * b - 1


def paf(a) -> np.ndarray:
    """Exact integer PAF for shifts 1..(l-1)/2 (direct O(l^2), no rounding)."""
    a = np.asarray(a, dtype=np.int64)
    l = a.size
    return np.array([int(np.dot(a, np.roll(a, -s))) for s in range(1, half(l) + 1)], dtype=np.int64)


def paf_fft(a) -> np.ndarray:
    """PAF via FFT: ifft(F * conj(F)). Rounded to integers. O(l log l)."""
    a = np.asarray(a, dtype=np.float64)
    f = np.fft.fft(a)
    full = np.fft.ifft(f * np.conj(f)).real
    return np.rint(full[1:half(a.size) + 1]).astype(np.int64)


def psd(a) -> np.ndarray:
    """Power spectral density |DFT(a)|^2 for frequencies 1..(l-1)/2 (symmetric)."""
    a = np.asarray(a, dtype=np.float64)
    f = np.fft.fft(a)
    return (f.real ** 2 + f.imag ** 2)[1:half(a.size) + 1]


def psd_bound_ok(a, eps: float = 1e-6) -> bool:
    """Necessary condition: a sequence can belong to a Legendre pair only if
    every PSD value is at most 2l + 2 (because PSD_A + PSD_B = 2l + 2, PSD_B >= 0)."""
    a = np.asarray(a)
    return bool(np.all(psd(a) <= 2 * a.size + 2 + eps))


def residual(a, b) -> np.ndarray:
    """PAF_A + PAF_B + 2 for every shift. All zero <=> Legendre pair."""
    return paf(a) + paf(b) + 2


def defect(a, b) -> int:
    """Sum of squared residuals: 0 exactly for a Legendre pair."""
    r = residual(a, b)
    return int(np.dot(r, r))


def is_legendre_pair(a, b) -> bool:
    """Exact integer check, independent of FFT rounding."""
    a = np.asarray(a, dtype=np.int64)
    b = np.asarray(b, dtype=np.int64)
    if a.shape != b.shape or a.ndim != 1:
        return False
    l = a.size
    if l < 3 or l % 2 == 0:
        return False
    if not (np.all(np.abs(a) == 1) and np.all(np.abs(b) == 1)):
        return False
    return bool(np.all(residual(a, b) == 0))


def random_balanced(l: int, rng: np.random.Generator) -> np.ndarray:
    """Random +/-1 sequence with (l+1)/2 entries equal to +1 (sum = 1)."""
    a = -np.ones(l, dtype=np.int64)
    a[rng.choice(l, (l + 1) // 2, replace=False)] = 1
    return a


# --- Symmetries -------------------------------------------------------------
# These maps send Legendre pairs to Legendre pairs and keep sum = 1:
#   * cyclic shift of A, and independently of B
#   * reversal of A, and independently of B
#   * decimation x_i -> x_{u*i mod l} applied to BOTH, for gcd(u, l) = 1
#   * swapping A and B

def units(l: int) -> list[int]:
    return [u for u in range(1, l) if math.gcd(u, l) == 1]


def decimate(a, u: int) -> np.ndarray:
    a = np.asarray(a)
    l = a.size
    return a[(np.arange(l) * u) % l]


def _canonical_single(a: np.ndarray) -> tuple:
    """Lexicographically smallest rotation/reversal of one sequence."""
    best = None
    for seq in (a, a[::-1]):
        for s in range(a.size):
            t = tuple(np.roll(seq, -s).tolist())
            if best is None or t < best:
                best = t
    return best


def canonical(a, b) -> tuple:
    """Canonical representative of the equivalence class of (A, B), used to
    de-duplicate solutions. O(phi(l) * l^2) per pair: fine for reporting."""
    a = np.asarray(a)
    b = np.asarray(b)
    best = None
    for u in units(a.size):
        ca = _canonical_single(decimate(a, u))
        cb = _canonical_single(decimate(b, u))
        key = min((ca, cb), (cb, ca))
        if best is None or key < best:
            best = key
    return best


# --- Known constructions (used in tests) ----------------------------------

def legendre_sequence(p: int, zero: int = 1) -> np.ndarray:
    """Legendre symbol sequence for an odd prime p, with entry 0 set to `zero`."""
    residues = {(x * x) % p for x in range(1, p)}
    return np.array([zero if i == 0 else (1 if i in residues else -1) for i in range(p)], dtype=np.int64)


def format_pair(a, b) -> str:
    def s(x):
        return "".join("+" if v > 0 else "-" for v in x)
    return f"{s(a)} {s(b)}"


def parse_pair(line: str) -> tuple[np.ndarray, np.ndarray]:
    sa, sb = line.split()

    def conv(s):
        return np.array([1 if c == "+" else -1 for c in s], dtype=np.int64)

    return conv(sa), conv(sb)


# --- 0/1 view -----------------------------------------------------------------
# With b = (x + 1) / 2, a normalised sequence has k = (l+1)/2 ones, and
#   PAF_x(s) = 4 * P_b(s) - 4k + l,   P_b(s) = #{i : b_i = b_{i+s} = 1}
# so the Legendre condition becomes P_a(s) + P_b(s) = k for every shift.
# Equivalently, the supports of the ones form a supplementary difference set
# 2-{l; k, k; k}: every non-zero difference appears exactly k times.

def to_01(x) -> np.ndarray:
    return ((np.asarray(x, dtype=np.int64) + 1) // 2).astype(np.int64)


def paf01(b) -> np.ndarray:
    """Number of positions where b_i = b_{i+s} = 1, for shifts 1..(l-1)/2."""
    b = np.asarray(b, dtype=np.int64)
    return np.array([int(np.dot(b, np.roll(b, -s))) for s in range(1, half(b.size) + 1)], dtype=np.int64)


def is_legendre_pair_01(a01, b01) -> bool:
    a01 = np.asarray(a01, dtype=np.int64)
    b01 = np.asarray(b01, dtype=np.int64)
    l = a01.size
    k = (l + 1) // 2
    if l % 2 == 0 or b01.size != l or a01.sum() != k or b01.sum() != k:
        return False
    return bool(np.all(paf01(a01) + paf01(b01) == k))


def batch_defect(a, b) -> np.ndarray:
    """Defects for a batch of +/-1 pairs, shape (n, l) each, via FFT (exact after rounding)."""
    l = a.shape[1]
    m = half(l)

    def paf_rows(x):
        f = np.fft.fft(x.astype(np.float64), axis=1)
        return np.rint(np.fft.ifft(f * np.conj(f), axis=1).real[:, 1:m + 1]).astype(np.int64)

    r = paf_rows(a) + paf_rows(b) + 2
    return (r * r).sum(axis=1)
