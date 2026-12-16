# Results

Everything here was measured; sample sizes are small, so read success rates as rough.

## Annealing and learned methods (December 2026, 2-core CPU)

**Compiled annealing** (`lp/fast.py`, ~3–4 million moves per second per core),
time to one pair:

| ℓ | Runs | Time per run |
| --- | --- | --- |
| 25 | 4 / 4 | 0.03 s each |
| 31 | 4 / 4 | 1.3 – 15 s |
| 35 | 4 / 4 | 5.5 – 25 s |
| 41 | 0 / 10 | stuck at defect 32 after 70–95 s each, across several schedules |

**Network-guided annealing** (Q-network trained 25 min, reached stage ℓ = 17):
about half the moves of plain annealing at ℓ = 19, but slower in wall-clock time
because each network call costs far more than a random move; slower than plain
annealing at ℓ = 21 and 25.

**Constructive 0/1 RL** (`rl/construct.py`):

| ℓ | Pure (policy only) | Hybrid (best 5 per iteration polished by annealing) |
| --- | --- | --- |
| 13 | solved in the first batch | — |
| 19 | 1 of 2 runs within 120 s (49 iterations) | — |
| 25 | 0 of 2 within 200 s (best defect 32) | 2 / 2, 0.3–1.7 s |
| 31 | — | 3 / 3, 2–19 s (control with no learning: 3 / 3, ~9 s) |
| 35 | — | 1 / 3 within 60 s (control: 0 / 3) |

**Honest reading:** at these lengths the compiled annealer alone is the
strongest method. The learned components help in moves (guided search) and may
help at 35 (hybrid), but the samples are small, and none of them yet beats
plain fast annealing on wall-clock time. ℓ = 41 is the first length where
annealing stalls, which makes it the right test bed for the ideas in [NEXT_STEPS.md](../NEXT_STEPS.md).

## Compression, tempering and orbit search (15 December 2026)

Timings are single-process, on one core of an ARM Linux VM unless noted, so do not
compare them directly with the table above, which came from a different machine.

### Parallel tempering (`lp.fast.tempering_fast`)

Keeps 16 copies at fixed temperatures from hot to cold and lets neighbours trade
places, so a stuck copy can warm up and leave its basin. Earlier measurements: ℓ = 35
in 5–47 s; ℓ = 41 not solved in about 10 minutes. Not re-benchmarked since.

### Compression (`lp/compress.py`)

For ℓ = d·m, adding up the entries in each residue class mod m gives a shorter pair
with PAF sum −2d. Find one of those, then anneal with swaps inside a residue class,
which leave the compression unchanged. Most compressed pairs do not lift, so the
driver keeps drawing new ones.

Two changes were made after measuring:

* **Warmer schedules.** Small defects come in steps of 32, so cooling to 0.5 froze the
  walk. At ℓ = 45 with the same seeds and 2M steps per lift, the old schedule (90 → 0.5)
  solved 1 of 1,569 lifts, 60 → 8 solved 6 of 1,579 and 40 → 12 solved 7 of 1,577.
  40 → 12 is now the default. Its edge over 60 → 8 is within noise.
* **Incremental scoring** when finding compressed pairs: 2–3x faster, with output
  identical to the old code seed for seed.

| ℓ | m | Solved | Time |
| --- | --- | --- | --- |
| 21, 27, 33, 39 | ℓ/3 | 3 / 3 each | under 2 s |
| 45 | 15 | 8 / 8 | 7–40 s, median 19 s |
| 51 | 17 | 1 / 4 | 5.8 s; the others stopped at 160 s with best defect 32 |
| 55 | 11 | 0 / 4 | 3 runs of 165 s and one of 40 min (x86 cloud core); best defect 64 |
| 57 | 19 | 0 / 4 | 3 runs of 165 s and one of 40 min (x86 cloud core); best defect 32 |
| 63 | 21 | 0 / 2 | 165 s each; best defect 96 |

The old defaults also solved ℓ = 51 in 1 of 4 runs of up to 150 s, so the change is
not shown to help there. **Compression stalls after ℓ = 51 in this repo.**

### Orbit search (`lp/orbit.py`)

Restrict both sequences to x[h·i] = x[i] for h in a subgroup H of the units mod ℓ. Each
sequence is then one bit per orbit of H, and the whole subspace can be enumerated
(filtering on PSD ≤ 2ℓ + 2) and matched exactly by PAF. This is a standard restriction in the
literature, not a new idea, and it is not RL.

| ℓ | order of H | Orbits (bits per sequence) | Total time |
| --- | --- | --- | --- |
| 39, 49 | 3 | 15, 17 | < 0.01 s |
| 57 | 3 | 21 | 0.02 s |
| 63 | 6 | 13 | 0.01 s |
| 65 | 3 | 25 | 0.12 s |
| 121, 123 | 5 | 25, 27 | 0.2 s, 0.4 s |
| 143 | 60 | 5 | 0.03 s (143 = 11·13) |
| 91 | 3 | 31 | 10 s |
| 55 | 2 | 33 | 36 s |
| 93 | 3 | 33 | 38 s |

At the primes 23, 29, 37, 41, 43, 47, 53, 59, 61, 67, 71 and 73 it lands on 3 orbits, which is the classical
Legendre-symbol construction. Those files are known constructions, not search results.

No pair was found at 69, 75, 77, 81, 85, 87, 95, 99, 105, 111, 115, 117, 119, 125, 129, 133, 135,
141, 145 or 147, using every subgroup with up to 28 orbits (and some with up to 34).
That only rules out pairs where both sequences are fixed by those subgroups. It does
**not** mean no pair exists: pairs are known for all of them except 115 and 145, and eleven
(69, 75, 81, 95, 99, 105, 111, 119, 125, 135, 141) follow from a classical construction
because 2ℓ + 1 is prime.

Saved, verified pairs now cover every odd ℓ from 7 to 67, plus 71, 73, 91, 93, 121, 123 and 143.
All of these lengths were already known.
