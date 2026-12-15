---
name: stim-memory
description: Build, sample and decode a quantum error-correction memory experiment with Stim and PyMatching in this repo. Use when writing or reviewing any code that estimates a logical error rate or a threshold.
---

# Memory experiments in this workbench

Use the helpers in `qwb/referees/qec.py` before writing Stim by hand.

1. **Circuit.** `qec.si1000_memory(distance, rounds, p, basis="z")`. The default noise is SI1000-like, not full SI1000: every Clifford gate (single-qubit ones included) at p, data qubits at p/10 before each round, reset at 2p, measurement at 5p, and no idle noise during measurement and reset. Call it "SI1000-like" in anything you write, and do not compare its absolute error rates with published SI1000 numbers. Do not report results under uniform depolarizing noise alone; rankings from it transfer poorly to hardware.
2. **Shots.** `qec.sample(circuit, shots, seed)`. Use different seeds for training data and held-out data, and write both seeds down. Samples can differ across platforms and Stim builds, so record the Stim and PyMatching versions and a hash of the held-out detectors in the result file, and check that plain matching gives the same error count as earlier runs before calling two test sets "the same".
3. **Decode.** `qec.matching_predictions(circuit, detectors)` and the same with `correlated=True`. For anything larger than a quick look, use `sinter.collect` with `max_errors` set so that runs stop on error count, not on shot count.
4. **Report.** Logical error per shot with a Wilson interval (`stats.wilson`), and per round with `stats.per_round_error`. State distance, rounds, basis, p, shots and decoder. Run both bases before claiming anything about a code.
5. **Check the circuit before trusting the number.** `stabilizer.detectors_are_deterministic(circuit)` must be true on the noiseless circuit, and `stabilizer.graphlike_distance(circuit)` should equal the distance you meant to build.

Common mistakes: counting a shot as correct when any one of several observables matches (use `np.any(pred != obs, axis=1)`); comparing error rates at different numbers of rounds without converting to per round; fitting a threshold from fewer than three distances.
