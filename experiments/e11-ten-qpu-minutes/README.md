# E11. An agent, ten QPU minutes, and a target

Status: **Complete as designed (15 December 2026).** Parity-oscillation fidelity, three interleaved repeats, and an agent arm, on `ibm_fez`. The 11 December pilot, whose fidelity formula was wrong, is kept below for the record.

## The 18 December crossover: is it the circuit or the qubits?

Status: **design recorded, hardware run pending.** Results will replace this paragraph.

**Question.** On 15 December the plain chain (qubits 105 to 146) beat every agent circuit (qubits 1 to 24), while the noise model built from the same calibration ranked them the other way round. Circuit and location were confounded (finding 3 above). This run separates them.

**Design** (`crossover.py`, `run_crossover.sh`):

- Two frozen circuits: `chain` (the 15 December `linear_mid`, rebuilt on its own qubits) and `agent1` (the best agent circuit on hardware, loaded from its QPY file, its own X-X decoupling included).
- Three locations: **Q**, the qubits Qiskit chose on 15 December; **A**, the qubits agent 1 chose; **T**, the qubits Qiskit's level-3 layout picks for the chain today, unless they overlap Q or A by 4 or more qubits, in which case a fixed mid-chip region around qubit 68. Qubits and couplers IBM reports as dead (error of 0.5 or more) are never used; the first attempt on 18 December stopped before any hardware job because the mid-chip layout landed on dead qubit 72, and its design and predictions stay in the git history (commit 0f74133).
- Six arms (2 circuits x 3 locations). A circuit is moved by a subgraph embedding of its two-qubit interaction graph: the gate list stays the same and only the physical indices change. The embedding with the largest overlap with the location's reference qubits wins and ties go to the smallest qubit tuple. No calibration number enters the choice.
- Same protocol as the redo: 14 parity-oscillation settings, 1,024 shots, arms interleaved setting by setting, three repeats, one job each, every job through `BudgetGuard`. Estimate about 24 QPU seconds per job (84 circuits), about 75 seconds in total, inside the 117 seconds left of the 240-second allowance.
- **Predictions are written before any hardware job**: a noisy-Aer fidelity from today's calibration and an ESP score (product of gate and readout success) for every arm, in `predictions.json`, committed before the run. The run refuses to start if any arm is predicted below 0.4 (a broken qubit or coupler would swamp the comparison).

**What would answer the question.** If location drives the gap, each circuit scores higher at Q than at A, by roughly the 15 December margin (0.03). If the circuit drives it, `chain` beats `agent1` at every location. Both can be true. The third location shows whether either effect holds beyond the two original places, and the rank correlation between the predictions and hardware says whether today's noise model ranks the arms any better than the 15 December one did.

## The 15 December redo (workstream W6)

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

## The 11 December pilot (superseded)

> **Corrected 15 December 2026.** This experiment was planned as "an agent, ten QPU minutes, and a target": give an agent a target and a hard cap on QPU time and score its choices. What ran on 11 December is a fixed script with three hand-written strategies; the redo above adds the agent arm. The first version of this README also used F = ½(P(0…0) + P(1…1) + ⟨X^⊗12⟩) as a GHZ fidelity and said F > 0.5 certifies genuine 12-qubit entanglement. It does not: the product state |+⟩^⊗12 scores 0.5002 on that formula. The claims that depth beat gate count and that dynamical decoupling hurt are withdrawn too (reasons below). The "~14 QPU seconds" were fallback constants in `run.py`; IBM's measured usage, read back on 15 December, is 10 seconds (6 for the first job, 4 for the decoupling job). The raw counts stand. See the [consistency review](../../docs/reviews/2026-12-15-consistency-review.md) (C2, C5), the [code review](../../docs/reviews/2026-12-15-code-review.md) (C2, H1) and the [direction review](../../docs/reviews/2026-12-15-direction.md) (section 2.3).

The 11 December pilot: three single hardware runs, no repeats, no agent, no valid fidelity estimate. Raw results: `results/e11/ghz12-hardware.json` (jobs `dce8tpvamn1s73ar6jfg` and `dce8tugm0k8s738m6280`, 4,096 shots each, 10 QPU seconds as measured by IBM).

### Raw results (12-qubit GHZ, 4,096 shots, one job per row)

| Strategy | Z-population P(0…0)+P(1…1) | X-parity ⟨X^⊗12⟩ | Stabiliser lower bound on fidelity | Hardware depth | Hardware 2Q gates |
|---|---:|---:|---:|---:|---:|
| `linear_opt0` | 0.7070 | 0.3721 | 0.393 | 48 | 11 |
| `tree_opt3` | 0.6690 | 0.6738 | 0.506 ± 0.009 | 39 | 30 |
| `tree_opt3_dd` (`XY4`, separate job) | 0.6008 | 0.6250 | 0.413 | 39 | 30 |

The lower bound is the standard two-setting one, F ≥ P(0…0) + P(1…1) + ⟨X^⊗12⟩/2 − 1/2, which these two measured bases do support. No row is certified entangled: the best, `tree_opt3`, is 0.6 standard errors above 0.5. A real fidelity estimate needs parity oscillations (13 phase settings) or a stabiliser witness.

The `FakeTorino` noisy simulation of `linear_opt0` and `tree_opt3` gave lower values than the real chip on both quantities (for example X-parity 0.351 and 0.515), which nobody has explained. The simulated `tree_opt3` compiled to a different circuit (depth 32, 26 two-qubit gates) from the hardware one.

### What these runs can and cannot say

- **They can say** that a 12-qubit GHZ circuit on `ibm_fez` puts about 0.60 to 0.71 of its population in the two ideal bit strings.
- **Depth against gate count is confounded.** `linear_opt0` uses the trivial layout at optimisation level 0; `tree_opt3` uses noise-aware layout at level 3. Circuit shape, layout and optimisation level all change together, and the linear chain had the better Z-population.
- **Decoupling is confounded with drift.** `tree_opt3_dd` ran in a separate job from `tree_opt3`, one run each, so the 5.9-point drop cannot be separated from calibration drift or shot noise.
- **No agent chose anything.** The three strategies were written by hand.

### Run the pilot

Needs the `hardware` extra, `python-dotenv`, an IBM Quantum account saved locally, and `QWB_ALLOW_QPU=1` set by a person. Follow `.claude/skills/qpu-guard/SKILL.md` first.

```
uv run python experiments/e11-ten-qpu-minutes/run.py --backend ibm_fez
```
