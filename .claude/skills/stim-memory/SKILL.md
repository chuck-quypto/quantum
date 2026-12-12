---
name: stim-memory
description: Build, sample and decode a quantum error-correction memory experiment with Stim and PyMatching in this repo. Use when writing or reviewing any code that estimates a logical error rate or a threshold.
---

# Memory experiments in this workbench

Use the helpers in `qwb/referees/qec.py` before writing Stim by hand.

1. **Circuit.** `qec.si1000_memory(distance, rounds, p, basis="z")`. The default noise is SI1000 (two-qubit gates at p, single-qubit and idle at p/10, reset at 2p, measurement at 5p). Do not report results under uniform depolarizing noise alone; rankings from it transfer poorly to hardware.
2. **Shots.** `qec.sample(circuit, shots, seed)`. Use different seeds for training data and held-out data, and write both seeds down.
3. **Decode.** `qec.matching_predictions(circuit, detectors)` and the same with `correlated=True`. For anything larger than a quick look, use `sinter.collect` with `max_errors` set so that runs stop on error count, not on shot count.
4. **Report.** Logical error per shot with a Wilson interval (`stats.wilson`), and per round with `stats.per_round_error`. State distance, rounds, basis, p, shots and decoder. Run both bases before claiming anything about a code.
5. **Check the circuit before trusting the number.** `stabilizer.detectors_are_deterministic(circuit)` must be true on the noiseless circuit, and `stabilizer.graphlike_distance(circuit)` should equal the distance you meant to build.

Common mistakes: counting a shot as correct when any one of several observables matches (use `np.any(pred != obs, axis=1)`); comparing error rates at different numbers of rounds without converting to per round; fitting a threshold from fewer than three distances.
