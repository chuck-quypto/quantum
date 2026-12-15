# E9. Watching a quantum kernel collapse, on a simulator and on a real chip

> **Corrected 15 December 2026.** Three changes from the first version. The "~10 QPU seconds" was a fallback constant in `run.py`, not IBM's measurement; IBM's own figure, read back on 15 December, is 17 seconds. The quantum kernels were left untuned (fixed [0, π] feature scaling, C = 1) while the classical RBF baseline got a C sweep, and bandwidth tuning is the known remedy for kernel concentration, so part of the "collapse" is a choice of scaling. And the 16.6× variance drop on `ibm_fez` mirrors a 12.3× drop in the exact simulation of the same eight points: the hardware agrees with simulation at tiny sizes, which is not independent evidence of collapse. The simulator trend stands with these caveats. See the [consistency review](../../docs/reviews/2026-12-15-consistency-review.md) (C2, M5, M6) and the [code review](../../docs/reviews/2026-12-15-code-review.md) (M6).

Status: **Complete with reduced scope.** The simulator concentration sweep ran, and the hardware check was repeated with intervals at 4, 6 and 8 qubits on 15 December. The planned Hamming-weight fix, a tuned classical match and a classical approximation were not done. Raw results: `results/e09/kernel-collapse.json` (job `dce8ti597ukc738s7000` on `ibm_fez`, 56 circuits × 1,024 shots, 17 QPU seconds as measured by IBM).

## Hardware repeats (15 December 2026)

The first hardware check was one job, two sizes and no interval. `repeats.py` measures the same 8 digit samples at n = 4, 6 and 8 qubits, all 28 off-diagonal kernel entries per size, twice, interleaved entry by entry in one job on `ibm_fez` (job `dcgbrglq9bcs73a904l0`, 168 circuits × 1,024 shots, **48.0 QPU seconds measured by IBM**, estimate 45.8 s). PCA and the [0, π] scaling are now fitted on all 360 zeros and ones rather than on the 8 samples (with 8 samples the 8th component is numerical noise), so the exact values differ from the first run's. The noisy simulation uses `ibm_fez`'s calibration at submission time.

Off-diagonal variance (pooled over the two repeats; intervals are 95% bootstrap, "shot" over shot noise only, "shot+pairs" also resampling the 28 pairs):

| n | Exact | Noisy Aer | **ibm_fez** | 95% CI shot | 95% CI shot+pairs | ibm_fez / exact | Corr. with exact |
|---:|---:|---:|---:|---|---|---:|---:|
| 4 | 0.024273 | 0.019714 | **0.016769** | 0.015906 to 0.017769 | 0.003065 to 0.034127 | 0.69 | 0.996 |
| 6 | 0.003889 | 0.002787 | **0.001969** | 0.001728 to 0.002261 | 0.000188 to 0.004799 | 0.51 | 0.991 |
| 8 | 0.000097 | 0.000072 | **0.000039** | 0.000029 to 0.000056 | 0.000009 to 0.000081 | 0.40 | 0.921 |

Findings:

1. **The hardware kernel follows the exact kernel entry by entry** (correlation 0.996, 0.991, 0.921) and its variance collapses with size as the exact one does: 430× from 4 to 8 qubits on hardware against 250× exact.
2. **Hardware noise adds concentration on top of the exponential one.** On the same entries (the shot-only interval is the right one for this paired comparison) the hardware variance is significantly below the exact variance at every size, and the shortfall grows with n: 0.69, 0.51, 0.40 of exact. Noise that mixes the state pulls every entry toward 2⁻ⁿ, which shrinks the spread.
3. **The noise model underestimates it.** The hardware variance is also below the noisy simulation at every size, outside the shot interval. The E11 redo found the same thing from the other side: the calibration-based model was too optimistic about the device.
4. **28 entries pin down the variance only loosely.** Once the choice of pairs is resampled, the intervals span roughly a factor of ten at each size, so statements about the variance of the kernel itself (not of these 28 entries) need more samples, not more shots.

Raw counts: `results/e09/repeats/ibm_fez/hardware-raw.json`; summary `hardware-summary.json`; rehearsal `rehearsal.json`. Reproduce: `repeats.py rehearse|run|analyze --backend ibm_fez` (`run` needs `QWB_ALLOW_QPU=1`).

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

## First hardware job, 11 December (`ibm_fez`, 8×8 off-diagonal kernel, 1,024 shots; superseded by the repeats above)

| Qubits | Exact variance | `FakeTorino` noisy sim variance | Real `ibm_fez` variance | `ibm_fez` vs exact, mean absolute error |
|---:|---:|---:|---:|---:|
| 4 | `0.004417` | `0.003673` | `0.004478` | `0.00849` |
| 6 | `0.000358` | `0.000330` | `0.000269` | `0.00312` |

These variances use the same 8 samples, so they differ from the 4- and 6-qubit rows in the simulator table, which use all 60. Each hardware variance comes from 28 kernel entries in one job, with no interval. The errors against the exact values are at the 1,024-shot noise floor, so this job cannot tell the device from a perfect one. The rehearsal used a model of a different device (`FakeTorino`) from the one that ran the job.

## What stands

- An untuned ZZ-feature-map kernel on PCA-reduced digits concentrates quickly with qubit count in exact simulation, and removing entanglement slows the concentration (the no-entanglement kernel keeps about 760 times the variance at 12 qubits and about 4,400 times at 14).
- Small kernels measured on `ibm_fez` track exact simulation entry by entry, but with repeats and intervals (15 December) the device variance is significantly below exact at 4, 6 and 8 qubits: noise adds concentration on top of the exponential one.

## Next

A bandwidth-tuned quantum kernel and a task with headroom (the classical kernel scores 100% on digits 0 against 1 at every size). The hardware repeats are done (above).

## Run it

Needs the `hardware` extra, `python-dotenv`, an IBM Quantum account saved locally, and `QWB_ALLOW_QPU=1` set by a person. Follow `.claude/skills/qpu-guard/SKILL.md` first. The script runs the simulator sweep and then the hardware job.

```
uv run python experiments/e09-quantum-kernel-collapse/run.py --backend ibm_fez
```
