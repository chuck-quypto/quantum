# E9. Watching a quantum kernel collapse, on a simulator and on a real chip

> **Under revision (2026-12-15).** The "~10 QPU seconds" first reported was a hardcoded fallback; IBM's measured usage, read back on 15 Dec, is 17 seconds. The quantum kernel was not bandwidth-tuned while the classical baseline was, and the 16.6× hardware drop mirrors the exact simulation of the same points, so it is not independent evidence of collapse. The simulator trend stands with these caveats. See the [consistency review](../../docs/reviews/2026-12-15-consistency-review.md) (C2, M5 and M6).

Status: **Complete (11 December 2026).** Simulator concentration sweep ($n = 2 \dots 14$ qubits) + live 156-qubit IBM Heron QPU (`ibm_fez`, job `dce8ti597ukc738s7000`, 56 circuits × 1,024 shots, 17 QPU seconds measured by IBM, read back on 15 Dec). Raw results: `results/e09/kernel-collapse.json`.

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

## Real IBM Heron QPU (`ibm_fez`, 8×8 off-diagonal kernel, 1,024 shots)

| Qubits | Exact variance | `FakeTorino` noisy sim variance | **Real `ibm_fez` variance** | `ibm_fez` vs exact MAE |
|---:|---:|---:|---:|---:|
| 4 | `0.004417` | `0.003673` | **`0.004478`** | `0.00849` |
| 6 | `0.000358` | `0.000330` | **`0.000269`** (-16.6×) | `0.00312` |
