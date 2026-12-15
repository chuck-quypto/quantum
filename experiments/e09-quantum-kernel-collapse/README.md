# E9. Watching a quantum kernel collapse, on a simulator and on a real chip

> **Corrected 15 December 2026.** Three changes from the first version. The "~10 QPU seconds" was a fallback constant in `run.py`, not IBM's measurement; IBM's own figure, read back on 15 December, is 17 seconds. The quantum kernels were left untuned (fixed [0, π] feature scaling, C = 1) while the classical RBF baseline got a C sweep, and bandwidth tuning is the known remedy for kernel concentration, so part of the "collapse" is a choice of scaling. And the 16.6× variance drop on `ibm_fez` mirrors a 12.3× drop in the exact simulation of the same eight points: the hardware agrees with simulation at tiny sizes, which is not independent evidence of collapse. The simulator trend stands with these caveats. See the [consistency review](../../docs/reviews/2026-12-15-consistency-review.md) (C2, M5, M6) and the [code review](../../docs/reviews/2026-12-15-code-review.md) (M6).

Status: **Complete with reduced scope.** The simulator concentration sweep and one hardware job ran. The planned Hamming-weight fix, a tuned classical match and a classical approximation were not done. Raw results: `results/e09/kernel-collapse.json` (job `dce8ti597ukc738s7000` on `ibm_fez`, 56 circuits × 1,024 shots, 17 QPU seconds as measured by IBM).

## Simulator concentration sweep (digits 0 against 1, PCA-projected, 60 samples, 5-fold CV)

| Qubits ($n$) | ZZ kernel off-diagonal variance | No-entanglement variance | ZZ kernel SVM | No-entanglement SVM | Classical RBF SVM (C tuned) |
|---:|---:|---:|---:|---:|---:|
| 2 | `0.076624` | `0.072756` | 93.3% | 96.7% | **100.0%** |
| 4 | `0.013248` | `0.051300` | 90.0% | 91.7% | **100.0%** |
| 6 | `0.001593` | `0.025925` | 85.0% | 90.0% | **100.0%** |
| 8 | `0.000162` | `0.009153` | 73.3% | 83.3% | **100.0%** |
| 10 | `0.000022` | `0.004145` | 55.0% | 86.7% | **100.0%** |
| 12 | `0.000002` | `0.001473` | 55.0% | 73.3% | **100.0%** |
| 14 | `< 0.000001` | `0.000481` | 55.0% | 68.3% | **100.0%** |

Accuracies are on 60 samples with no intervals; one sample is worth 1.7 points. PCA and scaling were fitted on all 60 points before cross-validation. The task is solved at 100% by the classical kernel at every size, so the accuracy columns can only show collapse, not an advantage.

## One hardware job (`ibm_fez`, 8×8 off-diagonal kernel, 1,024 shots)

| Qubits | Exact variance | `FakeTorino` noisy sim variance | Real `ibm_fez` variance | `ibm_fez` vs exact, mean absolute error |
|---:|---:|---:|---:|---:|
| 4 | `0.004417` | `0.003673` | `0.004478` | `0.00849` |
| 6 | `0.000358` | `0.000330` | `0.000269` | `0.00312` |

These variances use the same 8 samples, so they differ from the 4- and 6-qubit rows in the simulator table, which use all 60. Each hardware variance comes from 28 kernel entries in one job, with no interval. The errors against the exact values are at the 1,024-shot noise floor, so this job cannot tell the device from a perfect one. The rehearsal used a model of a different device (`FakeTorino`) from the one that ran the job.

## What stands

- An untuned ZZ-feature-map kernel on PCA-reduced digits concentrates quickly with qubit count in exact simulation, and removing entanglement slows the concentration (the no-entanglement kernel keeps about 760 times the variance at 12 qubits and about 4,400 times at 14).
- Small kernels measured on `ibm_fez` agree with exact simulation within shot noise.

## Re-test plan

Workstream W6 of the [direction review](../../docs/reviews/2026-12-15-direction.md): 4, 6 and 8 qubits on the same 8 samples, two interleaved repeats in one job, bootstrap intervals on the variance. Later: a bandwidth-tuned quantum kernel and a task with headroom.

## Run it

Needs the `hardware` extra, `python-dotenv`, an IBM Quantum account saved locally, and `QWB_ALLOW_QPU=1` set by a person. Follow `.claude/skills/qpu-guard/SKILL.md` first. The script runs the simulator sweep and then the hardware job.

```
uv run python experiments/e09-quantum-kernel-collapse/run.py --backend ibm_fez
```
