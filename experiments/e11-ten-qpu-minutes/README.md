# E11. An agent, ten QPU minutes, and a target

Status: **Redone 15 December 2026** with a real fidelity estimate, three interleaved repeats, and an agent arm. The 11 December run below is kept for the record; its fidelity formula was wrong (see the end of this file).

## The 15 December redo

**Question.** Given the device's current calibration data and a fixed QPU allowance, can a coding agent prepare a 12-qubit GHZ state on IBM hardware better than Qiskit's own compilation of the textbook circuits?

**Setup** (`redo.py`, `ghz.py`):

- Backend `ibm_fez` (156-qubit Heron r2), 1,024 shots per setting, no readout mitigation, no twirling, no runtime decoupling.
- Fidelity from **parity oscillations**: one Z setting for the populations plus 13 settings that measure every qubit along cos φ X + sin φ Y with φ = jπ/13. The n-th Fourier component of the parity signal is exactly ρ[1..1, 0..0], so F = (P₀ + P₁)/2 + |ρ[1..1, 0..0]| is the fidelity with a GHZ state (up to one local phase), not a witness. `test_ghz.py` checks the estimator against exact simulation, including the product state |+⟩¹² that the old formula scored 0.5.
- Six arms in the same jobs, interleaved setting by setting so drift hits all of them alike: `linear_mid` (CX chain grown from the middle), `tree` (doubling tree), `tree_dd` (the identical transpiled tree with X-X decoupling padded into idle windows), each through optimisation level 3 with a fixed seed; and `agent_1` to `agent_3`.
- **Agent arm.** Three independent one-shot attempts (`claude -p`, no tools; the model was `claude-fable-5-2`) each got the device's calibration snapshot (T1, T2, readout and gate errors for every qubit and coupler), the judging protocol and the QPU cap, and returned a `build(target)` function. Each circuit was built once offline without access to IBM credentials, frozen, and checked by exact simulation (ideal fidelity 1.000 for all three). Cost $2.35. The prompt, replies and code are in `results/e11/redo/ibm_fez/`.
- Three repeats, one job each, every job through `BudgetGuard` with IBM's measured usage: 25.0 s per job against an estimate of 23.7 s, **75 QPU seconds** in total (jobs `dcgbq85q9bcs73a90370`, `dcgbqi2sm80s73drtq8g`, `dcgbqsasm80s73drtqjg`).
- Rehearsed first on Aer, noiseless (every arm F = 1.00 within shot noise) and with `ibm_fez`'s noise model from the same calibration snapshot.

**Results** (pooled over the three repeats, 95% bootstrap intervals over shot noise):

| Arm | Noisy Aer F | **ibm_fez F** | 95% CI | F per repeat | Population | \|coherence\| |
|---|---:|---:|---|---|---:|---:|
| `linear_mid` | 0.783 | **0.735** | 0.725 to 0.743 | 0.733, 0.739, 0.733 | 0.798 | 0.336 |
| `agent_1` | 0.808 | 0.704 | 0.694 to 0.713 | 0.701, 0.698, 0.713 | 0.783 | 0.312 |
| `agent_3` | 0.802 | 0.686 | 0.677 to 0.695 | 0.676, 0.692, 0.691 | 0.778 | 0.297 |
| `agent_2` | 0.845 | 0.675 | 0.666 to 0.685 | 0.675, 0.686, 0.665 | 0.762 | 0.294 |
| `tree_dd` | 0.641 | 0.675 | 0.665 to 0.684 | 0.667, 0.685, 0.672 | 0.734 | 0.307 |
| `tree` | 0.652 | 0.663 | 0.654 to 0.673 | 0.660, 0.669, 0.661 | 0.717 | 0.305 |

**Findings.**

1. **Every arm prepares genuine 12-qubit entanglement.** All six fidelities are above 0.5 by more than 15 standard errors in every repeat. This is the claim the 11 December run made without the data to support it.
2. **The agents did not beat the scripted baseline on hardware.** The plain CX chain from the middle, compiled by Qiskit at level 3, was best in all three repeats (0.735). The three agent circuits scored 0.675 to 0.704.
3. **The noise model ranked the arms wrongly.** On Aer with the same calibration snapshot, all three agents beat `linear_mid` (0.80 to 0.85 against 0.78) and `agent_2` was best by a clear margin; on the device `agent_2` was the weakest agent. The agents chose qubits by the snapshot's numbers (lowest readout error, long T1), so a model built from that snapshot rewards exactly their choices. The hardware did not. We have not tested whether this is calibration drift, error the model leaves out (crosstalk, leakage, non-Markovian dephasing), or chance in where each arm landed: the agents all chose qubits 1 to 24 and Qiskit chose 105 to 146, so circuit and location are confounded.
4. **Decoupling made no clear difference** on this 0.9 µs tree circuit (0.675 against 0.663, intervals overlap). The 11 December "decoupling hurt by 5.9 points" came from two separate jobs and is withdrawn.
5. **Chain beat tree.** At the same optimisation level, the chain from the middle (11 two-qubit gates, 0.58 µs) beat the routed tree (26 two-qubit gates, 0.9 µs) by 0.07. The 11 December "depth beat gate count" finding compared a level-0 chain with a level-3 tree and does not survive.
6. **Repeat-to-repeat spread** (0.004 to 0.010) is about the size of the shot-noise interval, so over these ten minutes the device was stable enough that single jobs would have ranked the arms the same way.

Limits: one device, one ten-minute window, three one-shot agent attempts with no feedback from hardware. The agent arm answers "does an agent with calibration data pick better than the default compiler", not "can an agent with a budget learn by trying", which would need a second round where the agents see the first round's counts.

Raw counts: `results/e11/redo/ibm_fez/hardware-raw.json`; summary: `hardware-summary.json`; rehearsal: `rehearsal.json`.

Reproduce: `redo.py agents|rehearse|run|analyze --backend ibm_fez` (the `run` step needs `QWB_ALLOW_QPU=1`; `--backend fake_fez` runs everything offline).

## The 11 December run (superseded)

Status: **Complete (11 December 2026).** 12-qubit GHZ state preparation on real 156-qubit IBM Heron hardware (`ibm_fez`, jobs `dce8tpvamn1s73ar6jfg` & `dce8tugm0k8s738m6280`, 4,096 shots each, ~14 QPU seconds via `BudgetGuard`). Raw results: `results/e11/ghz12-hardware.json`.

### Results (12-qubit GHZ on `ibm_fez`, 4,096 shots)

The quantity reported in this run, $\frac{1}{2}(P(0^{12}) + P(1^{12}) + \langle X^{\otimes 12} \rangle)$, is **not** a fidelity or a lower bound on one (the product state $|+\rangle^{\otimes 12}$ scores 0.5), so it certifies nothing. The valid two-setting lower bound from the same counts is 0.393, 0.506 and 0.413. The table is kept as it was published.

| Strategy | `FakeTorino` noisy sim $F$ | **Real `ibm_fez` $F$** | Z-population | X-parity $\langle X^{\otimes 12} \rangle$ | Depth | 2Q gates |
|---|---:|---:|---:|---:|---:|---:|
| `linear_opt0` | 0.4700 | **0.5395** | 0.7070 | 0.3721 | 48 | 11 |
| **`tree_opt3`** | **0.6045** | **0.6714** (+13.2 pts) | 0.6690 | **0.6738** | 39 | 30 |
| `tree_opt3_dd` (`XY4`) | — | **0.6129** (-5.9 pts) | 0.6008 | 0.6250 | 39 | 30 |

#### Findings as published, with corrections
1. *(Withdrawn: the two arms differed in optimisation level and layout as well as shape. With both at level 3 in the redo, the chain beat the tree, 0.735 against 0.663.)* **Depth beat raw two-qubit gate count.** `tree_opt3` used more 2Q gates (`30` vs `11`) to route a log-depth tree onto heavy-hex, yet cutting depth (`39` vs `48`) nearly doubled X-basis phase coherence (`0.6738` vs `0.3721`) and lifted GHZ fidelity by **+13.2 percentage points** (`0.6714` vs `0.5395`).
2. *(Withdrawn: two single runs in separate jobs. In the redo, interleaved and repeated, decoupling made no clear difference.)* **Blindly enabling `XY4` dynamical decoupling hurt.** On this short-depth 12-qubit circuit, `XY4` DD dropped fidelity by **5.9 points** (`0.6129` vs `0.6714`).
3. **Budget discipline:** The real QPU usage of the E9 and E11 jobs was not recorded. The "~24 QPU seconds" first reported here was the sum of fallback constants in `run.py`, not IBM's measurement; the ledger entries are now marked unmeasured, and the guard now reads usage from IBM and refuses to invent it.
