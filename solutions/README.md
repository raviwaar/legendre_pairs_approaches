# Saved Legendre pairs

One file per length, `ell_<l>.txt`. Each line is one pair, A then B, with `+` for +1 and
`-` for -1. Every pair has sum(A) = sum(B) = 1 and is checked with exact integers before
it is saved. Pairs equivalent under shifts, reversal, decimation or swapping A and B are
stored once.

```python
from lp import core
from rl import solutions

for line in solutions.load(45):
    if line:
        a, b = core.parse_pair(line)            # +1 / -1 arrays
        a01, b01 = core.to_01(a), core.to_01(b)  # 0 / 1 arrays
        assert core.is_legendre_pair(a, b)
```
