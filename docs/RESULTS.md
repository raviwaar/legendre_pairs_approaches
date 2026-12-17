# Results

Everything here was measured; sample sizes are small, so read success rates as rough.

## Compiled searches compared (16 December 2026)

Seeds 101–120, one process per run, four runs at a time on a 4-core ARM VM, about 60 s
allowed per run. Every run solved. This is the fair comparison between methods; the
annealing and tempering times further down came from other machines.

| ℓ | Method | Solved | Range | Median | Mean |
| --- | --- | --- | --- | --- | --- |
| 31 | annealing | 20 / 20 | 0.1–4.4 s | 0.8 s | 0.9 s |
| 31 | tempering | 20 / 20 | 0.02–4.4 s | 0.8 s | 1.2 s |
| 35 | annealing | 20 / 20 | 0.02–31 s | 10.4 s | 11.8 s |
| 35 | tempering | 20 / 20 | 0.8–46 s | 6.6 s | 12.7 s |
| 35 | compression (m = 7) | 20 / 20 | 0.01–2.5 s | 0.4 s | 0.7 s |

Compression is about 18 times faster than annealing at ℓ = 35 by mean time. Annealing and
tempering are too close to separate with 20 runs. ℓ = 31 is prime, so it has no compression.
Reproduce with `scripts/benchmark_search.py`.

## Does the learning help? (16 December 2026)

Not so far. Same machine and seeds (101–120) as above, 60 s limit. Each learned method is
paired with a control that does the same work without learning. "Per solve" counts the time
and work of failed runs too.

**Network-guided annealing.** Both rows use the Python annealer, so only the proposals differ.
One network was tested, trained for 25 minutes and reaching stage ℓ = 17.

| ℓ | Proposals | Solved | Time per solve | Moves per solve |
| --- | --- | --- | --- | --- |
| 19 | random | 20 / 20 | 0.1 s | 8,600 |
| 19 | network | 20 / 20 | 0.3 s | 8,300 |
| 21 | random | 20 / 20 | 0.4 s | 27,000 |
| 21 | network | 20 / 20 | 0.6 s | 16,000 |
| 25 | random | 20 / 20 | 4.7 s | 313,000 |
| 25 | network | 19 / 20 | 15.9 s | 518,000 |

The network is slower at 19 and 25 (rank test p < 0.01) and not separable at 21 (p = 0.2). It
shows no reliable saving in moves at any length (p > 0.25). The halving of moves at ℓ = 19
reported below did not hold up with 20 seeds.

**Does longer training fix it?** One more network was trained for 4 hours (seed 1, 123,000
updates against 29,000). All three rows per length were then run on the same Mac with seeds
101–120, and every run solved.

| ℓ | Proposals | Mean moves | Moves against random (95% interval) | Mean time |
| --- | --- | --- | --- | --- |
| 19 | random | 8,600 | | 0.10 s |
| 19 | 25-minute network | 8,300 | 0.96 (0.66–1.44) | 0.18 s |
| 19 | 4-hour network | 9,700 | 1.12 (0.72–1.76) | 0.21 s |
| 21 | random | 27,200 | | 0.30 s |
| 21 | 25-minute network | 16,200 | 0.60 (0.34–1.08) | 0.36 s |
| 21 | 4-hour network | 17,900 | 0.66 (0.40–1.15) | 0.41 s |
| 25 | random | 313,000 | | 3.6 s |
| 25 | 25-minute network | 511,000 | 1.63 (0.80–3.01) | 11.6 s |
| 25 | 4-hour network | 255,000 | 0.82 (0.42–1.45) | 6.0 s |

The test set before the run was clearly fewer moves than random at both 21 and 25. It was not
met: every interval includes 1. The averages at 21 and 25 do lean the network's way, so a modest
saving is possible but not shown. A guided move costs about twice as much time as a random one,
so the network would need to more than halve the moves to win on time.

Training stopped improving rather than running out of time. It reached ℓ = 17 early, needed 60%
success there to move on, peaked at 38% and averaged 20% after the first hour. This is one
training seed, so it does not rule out other settings.

**Constructive RL.** The control sets the learning rate to 0, so the policy stays at its random
starting point.

| ℓ | Version | Policy | Solved | Time per solve |
| --- | --- | --- | --- | --- |
| 19 | pure | learning | 12 / 20 | 43 s |
| 19 | pure | frozen | 20 / 20 | 6.9 s |
| 31 | hybrid | learning | 20 / 20 | 15 s |
| 31 | hybrid | frozen | 19 / 20 | 21 s |
| 35 | hybrid | learning | 5 / 20 | 221 s |
| 35 | hybrid | frozen | 7 / 20 | 147 s |

Pure learning does worse than no learning at ℓ = 19 (p = 0.003 on success rate). Its 12
successes all came within 4 s and the other 8 runs never solved, which suggests the policy
settles on one region too early. This was not tested directly. The hybrid shows no detectable
effect of learning at 31 or 35 (p > 0.4), so polishing does the work, and the compiled annealer
alone is far faster (0.9 s and 12 s). Reproduce with `scripts/benchmark_learned.py`.

## Earlier measurements: annealing and learned methods (December 2026, 2-core CPU)

Smaller samples on a different machine. Where they disagree with the sections above, trust
those.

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
in 5–47 s; ℓ = 41 not solved in about 10 minutes. ℓ = 35 was re-benchmarked on 16 December
(see the comparison at the top); ℓ = 41 was not.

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
| 45 | 15 | 20 / 20 | 1–56 s, median 12 s |
| 51 | 17 | 6 / 20 | 12–153 s; the other 14 stopped at 160 s with best defect 32 |
| 55 | 11 | 0 / 4 | 3 runs of 165 s and one of 40 min (x86 cloud core); best defect 64 |
| 57 | 19 | 0 / 4 | 3 runs of 165 s and one of 40 min (x86 cloud core); best defect 32 |
| 63 | 21 | 0 / 2 | 165 s each; best defect 96 |

The rows for 45 and 51 are from 16 December 2026: seeds 101–120, one process per run, four
runs at a time on a 4-core ARM VM (`scripts/benchmark_search.py`). Search time per solve,
counting failed runs, was 17 s at ℓ = 45 and 481 s at ℓ = 51, about 28 times more. Earlier,
smaller batches with the same defaults gave 8 / 8 at 45 and 1 / 4 at 51.

The old defaults solved ℓ = 51 in 1 of 4 runs of up to 150 s, too few to compare. **Compression stalls after ℓ = 51 in this repo.**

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
