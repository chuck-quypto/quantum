# E9. Watching a quantum kernel collapse, on a simulator and on a real chip

> **Under revision (2026-12-15).** The hardware part was repeated with intervals on 15 December (next section). The "~10 QPU seconds" of the first hardware job is a hardcoded fallback value, not measured usage. The quantum kernel was not bandwidth-tuned while the classical baseline was, and the 16.6× hardware drop mirrors the exact simulation of the same points, so it is not independent evidence of collapse. The simulator trend stands with these caveats. See the [consistency review](../../docs/reviews/2026-12-15-consistency-review.md) (C2, M5 and M6).

Status: **Complete (11 December 2026).** Simulator concentration sweep ($n = 2 \dots 14$ qubits) + live 156-qubit IBM Heron QPU (`ibm_fez`, job `dce8ti597ukc738s7000`, 56 circuits × 1,024 shots, ~10 QPU seconds via `BudgetGuard`). Raw results: `results/e09/kernel-collapse.json`.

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

## Simulator concentration sweep (binary digits 0 vs 1, PCA-projected, 5-fold CV)

| Qubits ($n$) | ZZ kernel off-diag variance | No-entanglement variance | ZZ kernel SVM | No-entanglement SVM | Classical RBF SVM |
|---:|---:|---:|---:|---:|---:|
| 2 | `0.076624` | `0.072756` | 93.3% | 96.7% | **100.0%** |
| 4 | `0.013248` | `0.051300` | 90.0% | 91.7% | **100.0%** |
| 6 | `0.001593` | `0.025925` | 85.0% | 90.0% | **100.0%** |
| 8 | `0.000162` | `0.009153` | 73.3% | 83.3% | **100.0%** |
| 10 | `0.000022` | `0.004145` | 55.0% | 86.7% | **100.0%** |
| 12 | `0.000002` | `0.001473` | 55.0% | 73.3% | **100.0%** |
| 14 | `< 0.000001` | `0.000481` | 55.0% | 68.3% | **100.0%** |

## First hardware check, 11 December (superseded by the repeats above)

| Qubits | Exact variance | `FakeTorino` noisy sim variance | **Real `ibm_fez` variance** | `ibm_fez` vs exact MAE |
|---:|---:|---:|---:|---:|
| 4 | `0.004417` | `0.003673` | **`0.004478`** | `0.00849` |
| 6 | `0.000358` | `0.000330` | **`0.000269`** (-16.6×) | `0.00312` |
