# Ten free minutes on a quantum computer

*Article 9 of the series. Built from E9 (quantum kernel concentration on a simulator and on real hardware) and E11 (12-qubit GHZ states, scripted and agent-designed, on real IBM Heron hardware). Every hardware job ran behind `qwb.qpu.BudgetGuard` on 156-qubit `ibm_fez`. Rewritten 15 December 2026 from repeated hardware runs; the first version's claims, and what was wrong with them, are listed at the end.*

IBM's Quantum Open Plan gives anyone **ten free minutes of real quantum processor time every 28 days** on 156-qubit Heron chips (`ibm_fez`, `ibm_marrakesh`, `ibm_kingston`). That is not enough to train a model or claim an advantage. It is enough to learn what real hardware teaches that a simulator does not, if you rehearse locally, interleave the things you compare in the same job, repeat them, and let the provider, not your script, tell you what you spent.

Across both experiments we have now used **150 QPU seconds**, as measured by IBM: 27 in a first round of single jobs on 11 December, then 75 for the GHZ redo and 48 for the kernel repeats on 15 December. The first round taught us mostly how not to do it; the second is what this article reports.

## Experiment 1 (E11): can an agent beat the compiler at making a GHZ state?

The target was a 12-qubit GHZ state, (|0…0⟩ + |1…1⟩)/√2, the standard test of whether a chip can hold many qubits in one coherent superposition. The question was the one E11 was designed to ask: given the device's current calibration data and a fixed allowance, does a coding agent produce a better circuit than Qiskit's own compilation of the textbook ones?

**Measuring it properly.** A GHZ fidelity needs more than two measurement settings. We measured the populations in the Z basis plus 13 parity settings, each measuring every qubit along cos φ X + sin φ Y. The 12th Fourier component of that parity signal is exactly the coherence between |0…0⟩ and |1…1⟩, so F = (P₀ + P₁)/2 + |coherence| is the fidelity itself, not a bound. The estimator is tested against exact simulation, including the product state |+⟩^⊗12, which must score below 0.5.

**Six arms, interleaved, three repeats.** Three scripted arms: a CNOT chain grown from the middle qubit (`linear_mid`), a doubling tree (`tree`), and the same tree with dynamical decoupling padded into idle windows (`tree_dd`), all compiled by Qiskit at optimisation level 3. Three agent arms: independent one-shot attempts by a coding agent (no tools, model `claude-fable-5-2`), each given the calibration snapshot (T1, T2, readout and gate errors for every qubit and coupler), the protocol and the cap, and each returning a circuit, frozen and checked in simulation before anything touched hardware. The agent arm cost $2.35. All six arms ran setting by setting in the same jobs, three jobs of 25 seconds each, 1,024 shots per setting.

| Arm | Noise-model fidelity | **`ibm_fez` fidelity** | 95% interval | Per repeat |
|---|---:|---:|---|---|
| `linear_mid` (Qiskit) | 0.783 | **0.735** | 0.725 to 0.743 | 0.733, 0.739, 0.733 |
| agent 1 | 0.808 | 0.704 | 0.694 to 0.713 | 0.701, 0.698, 0.713 |
| agent 3 | 0.802 | 0.686 | 0.677 to 0.695 | 0.676, 0.692, 0.691 |
| agent 2 | 0.845 | 0.675 | 0.666 to 0.685 | 0.675, 0.686, 0.665 |
| `tree_dd` (Qiskit) | 0.641 | 0.675 | 0.665 to 0.684 | 0.667, 0.685, 0.672 |
| `tree` (Qiskit) | 0.652 | 0.663 | 0.654 to 0.673 | 0.660, 0.669, 0.661 |

What it showed:

1. **All six arms make genuine 12-qubit entanglement**, every one more than 15 standard errors above 0.5 in every repeat.
2. **The agents did not beat the compiler.** The plain chain from the middle was best in all three repeats.
3. **The noise model ranked the arms backwards.** Simulated with a noise model built from the same calibration snapshot, all three agent circuits beat the chain, and agent 2 was clearly best. On the chip, agent 2 was the weakest agent. The agents picked qubits by the snapshot's numbers, so a model built from that snapshot rewards exactly their picks; the hardware did not. We cannot yet say whether that is drift, error the model leaves out such as crosstalk, or where on the chip each arm landed: the agents all chose qubits 1 to 24 and Qiskit chose 105 to 146, so circuit and location are confounded. (A crossover run on 18 December separated them: it was mostly location. See [article 11](11-it-was-the-qubits-not-the-circuit.md).)
4. **A shorter chain beat a routed tree** at the same optimisation level (11 two-qubit gates against 26), by 0.07.
5. **Decoupling made no clear difference** on this sub-microsecond circuit.
6. **Repeats agreed to within 0.004 to 0.010**, about the shot-noise width. Over ten minutes the device was stable enough that one job would have ranked the arms the same way, but we only know that because we repeated them.

This answers a narrow version of E11's question: an agent that reads calibration data once and writes one circuit does not beat Qiskit's default here. Whether an agent that sees its first round's counts and tries again does better is the obvious next test.

## Experiment 2 (E9): a quantum kernel concentrating, on a simulator and a chip

In Article 5 we noted that quantum similarity measures (fidelity kernels) concentrate toward a constant as qubits are added, which makes them useless for learning. In exact simulation of a `ZZFeatureMap` kernel on handwritten digits (0 against 1, PCA-projected, 60 samples), the spread of off-diagonal kernel values falls by more than 38,000 times from 2 to 12 qubits, and the quantum SVM drops to 55% while a classical RBF kernel stays at 100%. Removing the entanglement slows the fall. Two caveats: the quantum kernel was not tuned (fixed feature scaling, C = 1) while the classical one was, and bandwidth tuning is the standard remedy; and the classical kernel solves this task at every size, so the table can show collapse but never an advantage.

On hardware we measured all 28 off-diagonal entries for 8 digit samples at 4, 6 and 8 qubits, twice, interleaved entry by entry in one 48-second job:

| Qubits | Exact variance | Noise-model variance | **`ibm_fez` variance** | 95% interval (shot noise) | Hardware / exact | Correlation with exact |
|---:|---:|---:|---:|---|---:|---:|
| 4 | 0.024273 | 0.019714 | **0.016769** | 0.015906 to 0.017769 | 0.69 | 0.996 |
| 6 | 0.003889 | 0.002787 | **0.001969** | 0.001728 to 0.002261 | 0.51 | 0.991 |
| 8 | 0.000097 | 0.000072 | **0.000039** | 0.000029 to 0.000056 | 0.40 | 0.921 |

1. **The chip follows the exact kernel entry by entry**, and its variance collapses with size as the exact one does.
2. **Hardware noise adds concentration on top of the exponential kind.** On the same entries, the measured variance is significantly below exact at every size, and the shortfall grows with qubit count. Noise mixes the state, which pulls every kernel value toward the same constant.
3. **The noise model underestimates that too**, the same direction as the GHZ result: the calibration-based model is more optimistic than the device.
4. **28 entries pin the variance down only loosely.** Resampling which pairs were measured widens the intervals to about a factor of ten. Better statements need more samples, not more shots.

## What ten minutes is good for

1. **Record what you spend, from the provider.** Our first round wrote typed-in fallback constants to the ledger as if measured. The guard now reads IBM's own usage figure, caps every job, and keeps the full reservation when the figure is missing.
2. **Interleave and repeat.** Arms run in separate jobs cannot be told apart from drift. Three interleaved repeats cost three times as much and turned anecdotes into intervals.
3. **Test your estimator on a state it must reject.** Our first GHZ formula gave a product state 0.5.
4. **Do not trust the noise model to rank things.** Twice in one day the calibration-based simulation was more optimistic than the device and, for the GHZ arms, ordered them wrongly.

## What the first version got wrong

The 11 December version of this article claimed 24 QPU seconds (fallback constants; IBM's figure was 27), certified 12-qubit entanglement with a formula that is not a fidelity (it scores a product state at 0.5; a valid bound from that data certified nothing), concluded that depth beat gate count (it compared a level-0 chain with a level-3 tree on different qubits) and that decoupling hurt by 5.9 points (two arms in separate single jobs), and presented the kernel variance drop on hardware as evidence of collapse (it reproduced the simulation of the same points). The redo above replaces all of these. The reviews that found them: [consistency review](../../docs/reviews/2026-12-15-consistency-review.md) (C2, C5, M5, M6), [code review](../../docs/reviews/2026-12-15-code-review.md) (C2, H1).
