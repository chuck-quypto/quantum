# Ten free minutes on a quantum computer

> **Corrected 15 December 2026.** The first version of this article made four claims this one no longer makes. It said we used 24 QPU seconds; that figure was three fallback constants in our scripts, written to the ledger as if measured. IBM's own figure, read back afterwards, is 27 seconds. It said a GHZ "fidelity" above 0.5 certified 12-qubit entanglement; the formula we used is not a fidelity, and a correct bound from the same data certifies nothing. It drew lessons about circuit depth and dynamical decoupling from single runs whose comparisons were confounded. And it presented the hardware kernel result as confirming collapse, when it only shows the chip agreeing with simulation at tiny sizes. New hardware runs with repeats and a proper fidelity estimate are planned; this article will be rewritten from them. See the [consistency review](../../docs/reviews/2026-12-15-consistency-review.md) (C2, C5, M5 and M6) and the [code review](../../docs/reviews/2026-12-15-code-review.md) (C2, H1).

*Article 9 of the series. Built from E9 (quantum kernel concentration on a simulator and on real hardware) and E11 (12-qubit GHZ state preparation on real IBM Heron hardware). Every hardware job ran behind `qwb.qpu.BudgetGuard` on 156-qubit `ibm_fez`.*

IBM's Quantum Open Plan gives anyone **ten free minutes of real quantum processor time every 28 days** on 156-qubit Heron chips (`ibm_fez`, `ibm_marrakesh`, `ibm_kingston`). That is not enough time to train a neural network or claim quantum advantage. It is enough to learn what real hardware teaches that simulators do not, provided you rehearse locally first, put a hard budget guard in front of the QPU, and make the guard record what IBM actually charged.

We ran three small jobs on `ibm_fez` and first reported them as 24 QPU seconds. That number was not measured: our scripts fell back to typed-in constants when IBM's usage call returned nothing, and wrote those constants down as the measurement. Reading the jobs back from IBM later gave 27 seconds (17 for E9, 10 for E11), 4.5% of one month's allowance. That is the first lesson, and the guard has since been changed to read usage from IBM and refuse to invent it.

## Experiment 1 (E9): a quantum kernel concentrating, on a simulator and a chip

In Article 5 we noted that quantum similarity measures (fidelity kernels) concentrate toward zero as qubits are added, barren plateaus in another guise. We ran the exact `ZZFeatureMap` fidelity kernel on a simulator across 2 to 14 qubits on binary handwritten digits (`0` against `1`, PCA-projected, 60 samples, 5-fold CV):

| Qubits | ZZ kernel variance | No-entanglement variance | ZZ kernel SVM | No-entanglement SVM | Classical RBF SVM |
|---:|---:|---:|---:|---:|---:|
| 2 | `0.076624` | `0.072756` | 93.3% | 96.7% | 100.0% |
| 4 | `0.013248` | `0.051300` | 90.0% | 91.7% | 100.0% |
| 6 | `0.001593` | `0.025925` | 85.0% | 90.0% | 100.0% |
| 8 | `0.000162` | `0.009153` | 73.3% | 83.3% | 100.0% |
| 10 | `0.000022` | `0.004145` | 55.0% | 86.7% | 100.0% |
| 12 | `0.000002` | `0.001473` | 55.0% | 73.3% | 100.0% |
| 14 | `< 0.000001` | `0.000481` | 55.0% | 68.3% | 100.0% |

Between 2 and 12 qubits the off-diagonal kernel variance falls by more than 38,000 times and the quantum SVM drops to 55%. Removing entanglement slows the fall: that kernel keeps about 760 times the variance at 12 qubits.

Two caveats matter. The quantum kernel was not tuned: features were scaled to a fixed range and the SVM used C = 1, while the classical RBF got a C sweep. Bandwidth tuning is the standard remedy for kernel concentration, so part of this collapse is our choice of scaling. And the accuracies are on 60 samples with no intervals, on a task the classical kernel solves perfectly at every size, so the table can show collapse but could never show an advantage.

We then measured 8×8 kernel matrices on the same 8 samples at 4 and 6 qubits on `ibm_fez`, 56 circuits in one job at 1,024 shots (job `dce8ti597ukc738s7000`, 17 QPU seconds):

| Qubits | Exact variance | `FakeTorino` noisy sim variance | Real `ibm_fez` variance | `ibm_fez` vs exact, mean absolute error |
|---:|---:|---:|---:|---:|
| 4 | `0.004417` | `0.003673` | `0.004478` | `0.00849` |
| 6 | `0.000358` | `0.000330` | `0.000269` | `0.00312` |

The measured variance falls 16.6 times from 4 to 6 qubits, close to the 12.3 times in the exact simulation of the same 8 points. That is the useful finding: at these sizes the chip agrees with the simulation, within shot noise. It is not independent evidence of collapse, since it simply reproduces the simulation. Each variance comes from 28 kernel entries in one job, with no interval.

## Experiment 2 (E11): a 12-qubit GHZ state

Our second target was a 12-qubit GHZ state, (|0…0⟩ + |1…1⟩)/√2, measured in the Z basis (for the population P(0…0) + P(1…1)) and the X basis (for the parity ⟨X^⊗12⟩). We ran three hand-written strategies, one run each, at 4,096 shots, for 10 QPU seconds in total: a linear CNOT chain at optimisation level 0, a log-depth tree at level 3, and the same tree with `XY4` dynamical decoupling in a separate job.

| Strategy | Z-population | X-parity ⟨X^⊗12⟩ | Stabiliser lower bound on fidelity | Depth | 2Q gates |
|---|---:|---:|---:|---:|---:|
| `linear_opt0` | 0.7070 | 0.3721 | 0.393 | 48 | 11 |
| `tree_opt3` | 0.6690 | 0.6738 | 0.506 ± 0.009 | 39 | 30 |
| `tree_opt3_dd` (`XY4`, separate job) | 0.6008 | 0.6250 | 0.413 | 39 | 30 |

Our first version reported F = ½(P(0…0) + P(1…1) + ⟨X^⊗12⟩) as the fidelity and said anything above 0.5 proves genuine 12-qubit entanglement. That is wrong. ⟨X^⊗12⟩ adds up the coherences between every bit string and its complement, not just the one between 0…0 and 1…1, so a state with no entanglement at all, |+⟩ on every qubit, scores 0.5002. The bound that two measurement settings do support is F ≥ P(0…0) + P(1…1) + ⟨X^⊗12⟩/2 − ½, shown in the table. No strategy clears 0.5 with any confidence. A real fidelity estimate needs parity oscillations across about 13 phase settings.

The "lessons" we drew from this table do not survive either. The linear and tree circuits differ in shape, layout and optimisation level at once, and the linear chain actually had the better Z-population, so "depth beat gate count" is not isolated. The decoupled run was a separate job, so its 5.9-point drop cannot be told apart from calibration drift. What does stand is modest: a 12-qubit GHZ circuit on `ibm_fez` puts about 0.60 to 0.71 of its population in the two ideal bit strings.

## What ten minutes is actually good for

1. **Record what you spend, from the provider.** A budget guard that estimates is not a ledger. Ours now reads IBM's own usage figure, caps every job's run time, and keeps the full reservation when the figure is missing.
2. **Spend the time on repeats, not new circuits.** One job per arm cannot separate an effect from drift. Interleave the arms you compare in one job and repeat them.
3. **Use an estimator that cannot be fooled by a product state.** Check any witness against the cheapest classical state that might pass it before trusting it.
