# E11. Three scripted 12-qubit GHZ circuits on `ibm_fez` (the agent arm has not run yet)

> **Corrected 15 December 2026.** This experiment was planned as "an agent, ten QPU minutes, and a target": give an agent a target and a hard cap on QPU time and score its choices. What ran is a fixed script with three hand-written strategies, so the question is still open. The first version of this README also used F = ½(P(0…0) + P(1…1) + ⟨X^⊗12⟩) as a GHZ fidelity and said F > 0.5 certifies genuine 12-qubit entanglement. It does not: the product state |+⟩^⊗12 scores 0.5002 on that formula. The claims that depth beat gate count and that dynamical decoupling hurt are withdrawn too (reasons below). The "~14 QPU seconds" were fallback constants in `run.py`; IBM's measured usage, read back on 15 December, is 10 seconds (6 for the first job, 4 for the decoupling job). The raw counts stand. See the [consistency review](../../docs/reviews/2026-12-15-consistency-review.md) (C2, C5), the [code review](../../docs/reviews/2026-12-15-code-review.md) (C2, H1) and the [direction review](../../docs/reviews/2026-12-15-direction.md) (section 2.3).

Status: **Pilot, under re-test.** Three single hardware runs, no repeats, no agent, no valid fidelity estimate. Raw results: `results/e11/ghz12-hardware.json` (jobs `dce8tpvamn1s73ar6jfg` and `dce8tugm0k8s738m6280`, 4,096 shots each, 10 QPU seconds as measured by IBM).

## Raw results (12-qubit GHZ, 4,096 shots, one job per row)

| Strategy | Z-population P(0…0)+P(1…1) | X-parity ⟨X^⊗12⟩ | Stabiliser lower bound on fidelity | Hardware depth | Hardware 2Q gates |
|---|---:|---:|---:|---:|---:|
| `linear_opt0` | 0.7070 | 0.3721 | 0.393 | 48 | 11 |
| `tree_opt3` | 0.6690 | 0.6738 | 0.506 ± 0.009 | 39 | 30 |
| `tree_opt3_dd` (`XY4`, separate job) | 0.6008 | 0.6250 | 0.413 | 39 | 30 |

The lower bound is the standard two-setting one, F ≥ P(0…0) + P(1…1) + ⟨X^⊗12⟩/2 − 1/2, which these two measured bases do support. No row is certified entangled: the best, `tree_opt3`, is 0.6 standard errors above 0.5. A real fidelity estimate needs parity oscillations (13 phase settings) or a stabiliser witness.

The `FakeTorino` noisy simulation of `linear_opt0` and `tree_opt3` gave lower values than the real chip on both quantities (for example X-parity 0.351 and 0.515), which nobody has explained. The simulated `tree_opt3` compiled to a different circuit (depth 32, 26 two-qubit gates) from the hardware one.

## What these runs can and cannot say

- **They can say** that a 12-qubit GHZ circuit on `ibm_fez` puts about 0.60 to 0.71 of its population in the two ideal bit strings.
- **Depth against gate count is confounded.** `linear_opt0` uses the trivial layout at optimisation level 0; `tree_opt3` uses noise-aware layout at level 3. Circuit shape, layout and optimisation level all change together, and the linear chain had the better Z-population.
- **Decoupling is confounded with drift.** `tree_opt3_dd` ran in a separate job from `tree_opt3`, one run each, so the 5.9-point drop cannot be separated from calibration drift or shot noise.
- **No agent chose anything.** The three strategies were written by hand.

## Re-test plan

Workstream W6 of the [direction review](../../docs/reviews/2026-12-15-direction.md): one job with parity-oscillation fidelity for linear-from-the-middle, tree, and tree with decoupling, all at optimisation level 3, three interleaved repeats; three independent agent attempts given the target, current calibration data and the cap, whose circuits ride in the same job. Everything goes through `qwb.qpu.BudgetGuard`, which now reads real usage from IBM and caps each job.

## Run it

Needs the `hardware` extra, `python-dotenv`, an IBM Quantum account saved locally, and `QWB_ALLOW_QPU=1` set by a person. Follow `.claude/skills/qpu-guard/SKILL.md` first.

```
uv run python experiments/e11-ten-qpu-minutes/run.py --backend ibm_fez
```
