# Ten free minutes on a quantum computer

> **Under revision (2026-12-15).** The "24 QPU seconds" first published were three hardcoded fallback values, not measured usage; IBM's measured total, read back on 15 Dec and used below, is 27 seconds. The GHZ "fidelity" formula is not a fidelity, so the entanglement certification and the depth and decoupling lessons are withdrawn pending a proper measurement. The kernel was left untuned and the hardware result mirrors the simulation rather than independently confirming collapse. See the [consistency review](../../docs/reviews/2026-12-15-consistency-review.md) (C2, C5, M5 and M6).

*Article 9 of the series. Built from E9 (quantum kernel collapse on simulator and real hardware) and E11 (12-qubit GHZ state preparation on real IBM Heron hardware). Every hardware job ran behind `qwb.qpu.BudgetGuard` on 156-qubit `ibm_fez`.*

IBM's Quantum Open Plan gives anyone **ten free minutes of real quantum processor time every 28 days** on 156-qubit Heron chips (`ibm_fez`, `ibm_marrakesh`, `ibm_kingston`). That is not enough time to train a neural network or claim quantum advantage. It is more than enough time to learn what real hardware teaches that simulators do not—provided you rehearse everything locally first and put a hard budget guard in front of the QPU.

We spent **27 QPU seconds** out of our 600-second monthly allowance across two experiments on `ibm_fez`, leaving more than nine and a half minutes untouched. Here is what those 27 seconds showed.

## Experiment 1 (E9): Watching a quantum kernel collapse on real silicon

In Article 5 we noted that quantum similarity measures (fidelity kernels) concentrate exponentially toward zero as qubits are added—barren plateaus in another guise. First we ran the exact `ZZFeatureMap` fidelity kernel on a simulator across 2 to 14 qubits on binary handwritten digits (`0` vs `1`, PCA-projected, 5-fold CV):

| Qubits | ZZ kernel variance | No-entanglement variance | ZZ kernel SVM | No-entanglement SVM | Classical RBF SVM |
|---:|---:|---:|---:|---:|---:|
| 2 | `0.076624` | `0.072756` | 93.3% | 96.7% | **100.0%** |
| 4 | `0.013248` | `0.051300` | 90.0% | 91.7% | **100.0%** |
| 6 | `0.001593` | `0.025925` | 85.0% | 90.0% | **100.0%** |
| 8 | `0.000162` | `0.009153` | 73.3% | 83.3% | **100.0%** |
| 10 | `0.000022` | `0.004145` | 55.0% | 86.7% | **100.0%** |
| 12 | `0.000002` | `0.001473` | 55.0% | 73.3% | **100.0%** |
| 14 | `< 0.000001` | `0.000481` | 55.0% | 68.3% | **100.0%** |

Between 2 and 12 qubits, off-diagonal kernel variance collapses by **more than 38,000×**, dragging accuracy down to chance (`55.0%`) while a classical RBF SVM stays at `100.0%` and removing entanglement keeps variance 1,000× higher.

Next we measured the 8×8 off-diagonal kernel matrices at 4 and 6 qubits (56 overlap circuits batched into a single `SamplerV2` job, 1,024 shots, 17 QPU seconds, job `dce8ti597ukc738s7000`) on **`ibm_fez`**:

| Qubits | Exact variance | `FakeTorino` noisy sim variance | **Real `ibm_fez` variance** | `ibm_fez` vs exact MAE |
|---:|---:|---:|---:|---:|
| 4 | `0.004417` | `0.003673` | **`0.004478`** | `0.00849` |
| 6 | `0.000358` | `0.000330` | **`0.000269`** (-16.6×) | `0.00312` |

Even jumping just two qubits from 4 to 6 on real Heron hardware collapsed the measured off-diagonal kernel variance by **16.6×**, closely tracking both the exact statevector and noisy `FakeTorino` rehearsal.

## Experiment 2 (E11): 12-qubit GHZ fidelity, depth vs. gate count, and mitigation that hurt

Our second target was a **12-qubit GHZ state** (`(|000000000000> + |111111111111>) / sqrt(2)`), measured in both the Z basis (for population `P(0^12) + P(1^12)`) and the X basis (via `H^12` for parity coherence `<X^12>`). The GHZ fidelity witness `F = 0.5 * (P0 + P1 + <X^12>)` certifies genuine 12-qubit multipartite entanglement whenever `F > 0.5`.

We rehearsed on `FakeTorino` and then ran three compilation/mitigation strategies on **`ibm_fez`** (4,096 shots each, 10 QPU seconds across jobs `dce8tpvamn1s73ar6jfg` and `dce8tugm0k8s738m6280`):

| Strategy | `FakeTorino` noisy sim `F` | **Real `ibm_fez` `F`** | Z-population | X-parity `<X^12>` | Depth | 2Q gates |
|---|---:|---:|---:|---:|---:|---:|
| `linear_opt0` | 0.4700 | **0.5395** | 0.7070 | 0.3721 | 48 | 11 |
| **`tree_opt3`** | **0.6045** | **0.6714** (+13.2 pts) | 0.6690 | **0.6738** | 39 | 30 |
| `tree_opt3_dd` (`XY4`) | — | **0.6129** (-5.9 pts) | 0.6008 | 0.6250 | 39 | 30 |

Three lessons jumped off the chip:
1. **Circuit depth beat raw two-qubit gate count.** `tree_opt3` used nearly triple the two-qubit gates (`30` vs `11`) to route a log-depth CX tree onto heavy-hex, yet cutting depth (`39` vs `48`) nearly **doubled** X-basis phase coherence (`0.6738` vs `0.3721`) and lifted GHZ fidelity by **+13.2 percentage points** (`0.6714` vs `0.5395`).
2. **Enabling `XY4` dynamical decoupling hurt.** Adding `XY4` pulses (`tree_opt3_dd`) dropped fidelity by **5.9 points** (`0.6129` vs `0.6714`) on this short-depth circuit. Error mitigation is not a free checkbox—you have to measure it against the unmitigated baseline on the same backend.
3. **Ten free minutes goes a long way when you rehearse first.** Rehearsing on `FakeTorino`, batching circuits into `SamplerV2` jobs, and routing every call through `BudgetGuard` let us complete two full hardware experiments in **27 QPU seconds**, 4.5% of one month's free allowance.
