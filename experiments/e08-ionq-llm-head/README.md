# E8. Replicating the IonQ quantum LLM fine-tuning head

> **Under revision (2026-12-15).** This is not a replication of IonQ's head: the circuit is our own, and the quantum heads got 40 full-batch steps with no tuning and scored the same as their own shuffled-label control. "Entanglement hurt trainability" and the +19-point ablation gap are not shown. Also, the run used `device=cpu`, not the RTX 4060 Ti. The classical baselines and the N=77 noise point stand. See the [consistency review](../../docs/reviews/2026-12-15-consistency-review.md) (C3).

Status: **Complete (10 December 2026).** 20-seed replication on SST-2 (`nyu-mll/glue`, `paraphrase-mpnet-base-v2` embeddings) comparing a 10-qubit Parameterized Quantum Circuit (PQC) head against L2-tuned Logistic Regression, tuned SVM, a matched 10-unit MLP, a no-entanglement ablation, and a shuffled-label control (`results/e08/sst2-20seeds-10q.json`).

## Design

- **Task & embeddings:** Sentiment classification on SST-2 (`872`-example validation set), using normalized 768-dim `sentence-transformers/paraphrase-mpnet-base-v2` embeddings (standard SetFit backbone).
- **Regimes:** 20 repeated seeds (`0..19`) in both a **few-shot regime** (`n_train = 64`, `n_val = 32`) and a **higher-data regime** (`n_train = 512`, `n_val = 128`). On every seed we also evaluate a random **77-example slice** to measure the variance of a 77-example validation set (the size reported in IonQ's `arXiv:2504.08732`).
- **Quantum head:** Exact batched 10-qubit statevector PQC (`QuantumPQCHead`, 3 variational `RY+RZ` layers with a CNOT entanglement ring, linear projection from 768 → 10 angles, readout from $\langle Z_0 \rangle \dots \langle Z_9 \rangle$).
- **Ablation & control:** Identical 10-qubit circuit with all CNOT entangling gates removed (`quantum_no_entangle_10q`), plus a shuffled-label control (`quantum_shuffled_control_10q`).

## Results (20 seeds, RTX 4060 Ti, 31 min total)

| Model | `n_train = 64` (N=872, mean ± 95% CI) | `n_train = 512` (N=872, mean ± 95% CI) | `N=77` slice std (`64` / `512`) |
|---|---:|---:|---:|
| **Logistic Regression (L2-tuned)** | **85.20% ± 0.86%** | 88.05% ± 0.39% | 4.18% / 3.10% |
| **SVM (linear/RBF-tuned)** | 84.73% ± 1.17% | **88.84% ± 0.42%** | 5.55% / 3.56% |
| **Matched MLP (10-unit bottleneck)** | 84.72% ± 1.42% | 88.00% ± 0.91% | 6.05% / 3.46% |
| **Quantum PQC (10q, 3 layers, CNOT ring)** | 50.18% ± 0.89% | 49.67% ± 0.72% | 5.03% / 6.42% |
| **Quantum PQC — no entanglement** | 55.42% ± 1.07% | 68.66% ± 1.33% | 5.47% / 5.38% |
| **Shuffled-label quantum control** | 49.89% ± 0.71% | 50.72% ± 0.84% | 5.94% / 4.54% |

## Key findings

1. **Entanglement hurt trainability directly.** On 10 qubits with 3 layers of CNOT ring entanglement, the PQC collapsed to chance (`50.18%` / `49.67%`), indistinguishable from the shuffled-label control (`49.89%` / `50.72%`). Removing the CNOT gates—turning the circuit into a purely classical product-state feature map—jumped accuracy to `55.42%` (`n=64`) and `68.66%` (`n=512`), a **+19 percentage-point gain from removing entanglement**.
2. **Tuned classical baselines win decisively.** Logistic Regression (`85.20%` / `88.05%`), SVM (`84.73%` / `88.84%`), and the matched 10-unit MLP (`84.72%` / `88.00%`) beat both quantum heads by 20–39 points.
3. **A 77-example validation set has 3–6% standard deviation.** Across 20 seeds, evaluating on 77 examples yields a standard deviation of `3.10%–6.05%` even for strong classical models—confirming that a ~1.3-point single-seed gap on 77 examples is well inside sampling noise.
