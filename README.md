# Legendre pairs: classical and reinforcement learning approaches

A **Legendre pair** of odd length ℓ is two ±1 sequences A, B with

    PAF_A(s) + PAF_B(s) = −2   for every shift s = 1 … (ℓ−1)/2

where PAF is the periodic autocorrelation. Equivalently, in frequency space,
PSD_A(k) + PSD_B(k) = 2ℓ + 2 for every k ≠ 0. Summing the PAF condition over all
shifts forces sum(A)² + sum(B)² = 2, so every pair can be normalised to
sum(A) = sum(B) = 1, i.e. exactly (ℓ+1)/2 entries equal to +1. Everything in this
repo searches inside that normalised space.

## Results at a glance

Verified pairs are saved for **every odd ℓ from 7 to 67, plus 71, 73, 91, 93, 121, 123 and 143**
(`solutions/`). All of these lengths were already known; see [NEXT_STEPS.md](NEXT_STEPS.md)
for which lengths are open in the literature.

| Method | What it does | How far it got here |
| --- | --- | --- |
| `anneal` | compiled simulated annealing | 20 of 20 at ℓ = 35, mean 12 s; 0 of 10 at 41 |
| `tempering` | parallel tempering | 20 of 20 at ℓ = 35, mean 13 s; 41 not solved in ~10 min |
| `compress` | solve a shorter compressed pair, then lift it (composite ℓ) | 20 of 20 at ℓ = 35, mean 0.7 s; 20 of 20 at 45, 6 of 20 at 51 (160 s limit), none at 55, 57, 63 |
| `orbit` | exhaust the pairs fixed by a multiplier subgroup | most lengths to 65, then 91, 93, 121, 123, 143 |
| learned (DQN, cross-entropy) | network proposes moves or writes the sequences | no gain over controls without learning, tested at ℓ = 19 to 35 |

**The learned methods do not help yet**: with 20 seeds per test, none beat a matching control
that does not learn, and pure constructive RL did worse than its control at ℓ = 19. Also,
the longest pairs come from orbit search, which is classical. Pairs at many prime lengths
are the known Legendre-symbol construction. Full numbers: [docs/RESULTS.md](docs/RESULTS.md).

## Quick start

Needs Python 3.10 or later.

```bash
git clone https://github.com/raviwaar/legendre_pairs_approaches.git
cd legendre_pairs_approaches
pip install -r requirements.txt
python -m pytest -q

# Search (no training needed). New pairs are verified and added to solutions/
python -m rl.search --length 31
python -m rl.search --length 35 --method tempering
python -m rl.search --length 45 --method compress --m 15     # composite ℓ only
python -m rl.search --length 57 --method orbit

# Train the Q-network, then use it to guide the search
python -m rl.train --lengths 7,9,11,13,15,17,19,21,23,25 --time-limit 3600
python -m rl.search --length 25 --model models/qnet.pt
python scripts/benchmark.py --length 25 --model models/qnet.pt --seeds 10

# Constructive RL on 0/1 strings (pure, or hybrid with --polish-top)
python -m rl.construct --length 31 --polish-top 5 --time-limit 300

# Several processes (needs mpi4py and an MPI install)
mpiexec -n 8 python -m rl.search --length 45 --method compress --count 10
mpiexec -n 8 python -m rl.train --lengths 7,9,11,13,15,17,19,21,23,25
```

Trained weights are not included, so run `rl.train` before using `--model`.
Every pair is re-checked with the exact integer test before it is saved, so nothing
invalid can reach `solutions/`, whatever the network does.

## Layout

```
lp/core.py      exact PAF (integer), FFT PAF, PSD, validity check, PSD filter,
                symmetries (shift, reversal, decimation) and canonical form
lp/state.py     search state with O(ℓ) incremental updates for a balanced swap
lp/anneal.py    simulated annealing baseline (every RL result is compared to this)
lp/fast.py      the same annealer compiled with Numba (about 100x faster), plus
                parallel tempering (tempering_fast)
lp/compress.py  composite ℓ: find a compressed pair of length m | ℓ, then lift it
lp/orbit.py     exhaust all pairs fixed by a multiplier subgroup of Z_ℓ*
rl/env.py       environment: action = swap a +1 and a −1 inside A or B
rl/model.py     shift-equivariant, length-agnostic Q-network (circular convs),
                factored Q(s,(w,i,j)) = plus[w,i] + minus[w,j] + V(s)
rl/agent.py     Double DQN, target network, replay buffer, action masking
rl/train.py     curriculum training across lengths, MPI data parallel
rl/guided.py    trained network as the proposal distribution inside annealing
rl/construct.py constructive RL on 0/1 strings (cross-entropy method), with an
                optional hybrid that polishes the best samples with annealing
rl/search.py    MPI search (--method anneal | tempering | compress | orbit):
                every rank searches, rank 0 verifies and saves
rl/solutions.py verified, de-duplicated store: solutions/ell_<ℓ>.txt
scripts/benchmark.py   time-to-solution: annealing vs network-guided annealing
scripts/benchmark_search.py   success rate and time for the compiled searches
scripts/benchmark_learned.py   learned methods against no-learning controls
tests/          maths against known constructions, incremental updates against
                recomputation, compression, tempering, orbit search against brute
                force, every saved pair, equivariance, masking, learning
docs/RESULTS.md all measurements, with run counts and machines
```

## Design choices

* **Balanced swaps, not single bit flips.** Flipping one bit breaks the sum
  condition, so most states along the way could never be a solution.
  Swapping a +1 and a −1 keeps both sums at 1.
* **Exact maths.** Validity uses integer PAF; FFT (F·conj(F)) is only used where
  speed matters and rounding is safe. Note that ifft(fft(a)²) is
  circular convolution, not autocorrelation.
* **Incremental updates.** A swap changes the PAF residual in O(ℓ), so the
  defect of a proposed move is checked without recomputing everything.
* **One network for every length.** Circular convolutions respect the cyclic
  shift symmetry and have no fixed input size, so a model trained on short
  lengths runs unchanged on longer ones. That is what makes the curriculum and
  transfer to larger ℓ possible.
* **RL inside a verifier, not instead of one.** The network proposes moves and
  Metropolis acceptance decides, so a poor network can only slow the search.

## The 0/1 view

Writing b = (x + 1)/2, each normalised sequence has k = (ℓ+1)/2 ones and

    PAF_x(s) = 4·P_b(s) − 4k + ℓ,   P_b(s) = #{i : b_i = b_(i+s) = 1}

so the condition becomes **P_A(s) + P_B(s) = k** for every shift: the positions of
the ones form a supplementary difference set 2-{ℓ; k, k; k}. This is the same
problem in different coordinates (an affine map), so a 0/1 encoding does not
change what local search can do. Where it matters is **construction**:
`rl/construct.py` lets a policy write A then B one bit at a time, forcing the
last bits so each string has exactly k ones, and trains it with the
cross-entropy method on the best samples (the approach of Wagner, 2021).

## Next steps

See [NEXT_STEPS.md](NEXT_STEPS.md).

## License

MIT. See [LICENSE](LICENSE).
