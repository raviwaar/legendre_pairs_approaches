# Status and next steps (15 Dec 2026)

Hand-off note so a fresh session can pick up where the last one stopped.
Only write down results that were measured.

## What exists
- `lp/core.py`, `lp/state.py`: exact maths, verification, symmetries, 0/1 view.
- `lp/fast.py`: Numba annealer (`anneal_fast`) and parallel tempering (`tempering_fast`).
- `lp/compress.py`: compressed pair -> lift, for composite l.
- `lp/orbit.py`: complete search of pairs fixed by a multiplier subgroup.
- `rl/`: DQN (factored Q, curriculum, MPI), guided search, CEM constructive RL on 0/1 strings.
- `rl/search.py --method anneal | tempering | compress | orbit`. Searches no longer need torch.
- `solutions/`: verified pairs for every odd l from 7 to 67, plus 71, 73, 91, 93, 121, 123, 143.

## Where each method stops (details in docs/RESULTS.md)
- anneal_fast: solves 35, 0/10 at 41.
- tempering_fast: solves 35, 41 not solved in ~10 min.
- compress: 20/20 at 45, 6/20 at 51 (160 s limit), nothing at 55, 57 (one 40 min run each) or 63.
- orbit: solves most lengths to 65 almost instantly. Not tied to l being composite, but
  limited by orbit count: 33 orbits takes ~30 s per subgroup and time doubles per orbit.

## To do next
1. RL angle: learn which compressed pairs lift. Use l = 45 for data, since about 1 in 200
   two-million-step lifts succeeds there (7 of 1,577), then test the ranking at 51, 55 and 57.
   Compare against random order at equal lift time.
2. Add the classical construction for 2l + 1 a prime power. It was checked numerically for 69, 75,
   81, 95, 99, 105, 111, 119, 125, 135 and 141 but is not in the repo. After that the search
   targets with known answers are 77, 85, 87, 117, 129, 133 and 147.
3. Orbit search beyond ~33 orbits: split the high half across MPI ranks (it is one
   independent loop), and combine it with compression to cut the candidate list.
4. Let A and B be fixed by H only up to a shift, or by different subgroups.
5. Compression at 51: more seeds, and m = 3 as well as 17, before tuning further.

## What is known (literature check, 16 Dec 2026)
- Pairs exist for every odd l up to 75, and for l prime, 2l + 1 a prime power, l + 1 a power of 2,
  or l a product of twin primes.
- 91, 93, 123: first found by Balonin and Djokovic, arXiv:2010.02829 (2020).
- 77: Turner, Kotsireas, Bulutoglu, Geyer, arXiv:2101.10918.
- 117, 129, 133, 147: Kotsireas and Koutschan, arXiv:2101.03116.
- 85, 87: Kotsireas et al., arXiv:2111.02105. That paper lists the open lengths below 200 as
  115, 145, 159, 161, 169, 175, 177, 185, 187, 195. No later pair was found in this check,
  but it was a web search, not an exhaustive review: confirm before claiming anything new.

## Longer-term ideas

1. **Use every core.** The inner loop is now compiled; run `mpiexec -n <cores>
   python -m rl.search` so each core anneals independently. Annealing at ℓ = 41
   stalls at defect 32; parallel tempering (now added) has not solved it either.
2. **Find out why training stalls at ℓ = 17.** Four hours did not get past it (peak 38%
   success, 60% needed), so more time alone is not the answer. Check the 150-step episode
   limit, the learning rate and the reward before another long run, and save the best
   network as well as the last.
3. **Cheaper guidance.** Use the network only to rank candidate moves every few
   hundred steps, or distil it into a tiny linear scorer, so guidance stops
   costing more than it saves.
4. **Imitation first, RL second.** Annealing produces many solved trajectories;
   pre-train the network on those (behaviour cloning), then fine-tune with RL.
5. **Learn which compressed pairs lift.** Compression works to ℓ = 51 but most compressed
   pairs never lift. A model that ranks them is the clearest place for RL to help.
6. **PSD filtering and matching.** Generate many A that pass the PSD bound, then
   look for B whose PSD matches 2ℓ + 2 − PSD_A (sort-and-match), with MPI
   splitting the candidate space.
7. **Symmetry breaking.** Fix canonical rotations and decimations so ranks never
   search equivalent regions twice.
