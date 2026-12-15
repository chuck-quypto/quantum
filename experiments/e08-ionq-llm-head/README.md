# E8. A quantum classification head on sentence embeddings, after IonQ

> **Corrected 15 December 2026, and under re-test.** The first version of this README called this a replication of IonQ's quantum fine-tuning head and concluded that entanglement hurt trainability. Neither holds. The circuit is our own design, not IonQ's. The quantum heads were trained for 40 full-batch steps with no tuning, and the entangled head scored the same as its own shuffled-label control. A later check on an easy synthetic problem found that both quantum heads fit the training set and score chance on held-out data, with healthy gradients, so the failure is in how the head generalises (most likely the input encoding), not entanglement or a barren plateau. The quantum rows below are kept as the record of a broken harness, not as a result. The run used the CPU, not an RTX 4060 Ti. See the [consistency review](../../docs/reviews/2026-12-15-consistency-review.md) (C3), the [code review](../../docs/reviews/2026-12-15-code-review.md) (C4, M5) and the [direction review](../../docs/reviews/2026-12-15-direction.md) (section 2.1).

Status: **Under re-test.** Classical baselines and the 77-example variance point are complete. The quantum arm failed its positive control and is being repaired.

## Design

- **Task and embeddings.** Sentiment classification on SST-2 (`nyu-mll/glue`, 872-example validation set used as the test set), using normalised 768-dimension `sentence-transformers/paraphrase-mpnet-base-v2` embeddings (the standard SetFit backbone).
- **Regimes.** 20 seeds (`0..19`) in a few-shot regime (`n_train = 64`, `n_val = 32`) and a larger one (`n_train = 512`, `n_val = 128`). On every seed we also score a random 77-example slice, to measure how noisy a 77-example validation set is (the size reported in IonQ's arXiv:2504.08732).
- **Quantum head.** Our own exact 10-qubit statevector circuit (`QuantumPQCHead`): a linear projection from 768 inputs to 10 angles, three layers of `RY+RZ` with a CNOT ring, and readout of ⟨Z⟩ on each qubit. It is not IonQ's circuit or encoding. Trained for 40 optimiser steps on the full batch (`epochs=40`), with a 2×2 grid of learning rate and weight decay. Training accuracy was not recorded.
- **Ablation and control.** The same circuit with the CNOTs removed, and the entangled circuit trained on shuffled labels.

## Results (20 seeds, CPU, 31 minutes)

| Model | `n_train = 64` (N=872, mean ± 95% CI) | `n_train = 512` (N=872, mean ± 95% CI) | `N=77` slice std (`64` / `512`) |
|---|---:|---:|---:|
| **Logistic regression (L2-tuned)** | **85.20% ± 0.86%** | 88.05% ± 0.39% | 4.18% / 3.10% |
| **SVM (linear/RBF-tuned)** | 84.73% ± 1.17% | **88.84% ± 0.42%** | 5.55% / 3.56% |
| **Matched MLP (10-unit bottleneck)** | 84.72% ± 1.42% | 88.00% ± 0.91% | 6.05% / 3.46% |
| *Quantum head (10q, 3 layers, CNOT ring): failed control, see above* | *50.18% ± 0.89%* | *49.67% ± 0.72%* | *5.03% / 6.42%* |
| *Quantum head, no CNOTs: undertrained* | *55.42% ± 1.07%* | *68.66% ± 1.33%* | *5.47% / 5.38%* |
| *Shuffled-label control (quantum head)* | *49.89% ± 0.71%* | *50.72% ± 0.84%* | *5.94% / 4.54%* |

The intervals use 1.96 for 20 seeds (the t value is 2.09) and leave out test-set sampling error, so they are slightly too narrow.

## What stands

1. **Tuned classical heads reach 85% to 89%** on these embeddings with 64 to 512 training examples.
2. **A 77-example validation set has a standard deviation of 3 to 6 points**, even for the strongest classical heads. A single-seed gap of 1.3 points on 77 examples, the size of the margin reported by IonQ over its small classical heads, is well inside that noise. This is binomial arithmetic and does not depend on the quantum model.

## What does not

- **Nothing here says anything about IonQ's reported 92.7%.** A rebuild that scores chance has not reproduced the method.
- **Nothing here says entanglement hurts.** The entangled head equals its shuffled control (paired p = 0.63 and 0.10), so no trained entangled model was compared. The no-CNOT head is also far below logistic regression, so the 19-point gap between the two quantum heads at `n_train = 512` (5 points at 64) compares two failed training runs.
- The earlier McNemar tests against the classical heads pooled 20 seeds of predictions on the same 872 sentences, which overstates the sample size.

## Re-test plan

Workstream W2 of the [direction review](../../docs/reviews/2026-12-15-direction.md): record training accuracy and loss, make the no-entanglement head reach within 3 points of logistic regression on the synthetic check (`docs/reviews/2026-12-15-direction/e8_check.py`) before any SST-2 run, then build IonQ's actual circuit and encoding and rerun 20 seeds. If the harness cannot pass the synthetic check, the quantum rows are withdrawn and only the classical and 77-example results remain.

## Run it

Needs the `ml` extra plus `sentence-transformers` and `datasets`, which are not yet declared in `pyproject.toml`:

```
uv sync --extra ml
uv pip install sentence-transformers datasets
uv run python experiments/e08-ionq-llm-head/run.py
```
