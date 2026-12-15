# E8. A quantum classification head on sentence embeddings, after IonQ

> **Corrected 15 December 2026.** The first version of this README called this a replication of IonQ's quantum fine-tuning head and concluded that entanglement hurt trainability. Neither held: the circuit was our own, the training was 40 full-batch steps, and the entangled head scored the same as its shuffled-label control. The cause has since been found and fixed, and the experiment rerun (version 2, below). The version 1 numbers are kept further down as the record of a broken harness. See the [consistency review](../../docs/reviews/2026-12-15-consistency-review.md) (C3), the [code review](../../docs/reviews/2026-12-15-code-review.md) (C4, M5) and the [direction review](../../docs/reviews/2026-12-15-direction.md) (section 2.1).

Status: **Version 2 complete (15 December 2026)**, including an 800-epoch check of the IonQ-style head.

## Version 2 (15 December 2026)

### What was wrong

The angle encoding was `RY(pi * tanh(w.x))`. The readout ⟨Z⟩ of a qubit rotated by RY(a) is cos(a), which is even, so an input and its mirror image encode the same way, and on standardised inputs the sign of the projection, which is where a linear class boundary lives, is lost. The head could only memorise. A positive control shows it: on a synthetic, linearly separable 768-dimension problem (128 training examples), the no-entanglement head with the old map scores 50.6% while logistic regression scores 94.4%. With the map changed to `RY(pi/2 * (1 + tanh(w.x)))`, which stays in [0, pi] where cos is monotone, the same head scores 93.2%. `run.py --self-test` runs this check, and every full run now runs it first and stops if it fails.

### What changed

- **Encoding fixed** as above (`QuantumPQCHead(encoding="bounded")`, the default; `"tanh_pi"` keeps the old map).
- **An IonQ-style head** (`IonQStyleHead`), following the description in arXiv:2504.08732: the raw unit-norm embedding is amplitude-encoded on 10 qubits (768 values padded to 1,024); a trainable simulated encoder (8 layers of RY plus a CNOT ring) gives 10 ⟨Z⟩ values; these are angle-encoded and re-uploaded three times into a second circuit of RY and CNOTs with connectivity growing per block; ⟨Z⟩ of qubit 0, scaled, is the logit. The paper does not give every detail (scale factors, exact block layout), so this is our reading of it, simulated exactly with no shot noise.
- **Training**: mini-batches (16 at `n_train = 64`, 32 at 512), 100 epochs, learning rate 3e-3 or 1e-2, the best (rate, epoch) chosen on validation every 10 epochs, the same rule for every trained head. Training accuracy and loss are recorded.
- **Statistics**: intervals use the t quantile; the McNemar test pooled over 20 seeds on the same sentences is gone (one McNemar on seed 0 is kept; seeds are compared by paired t and Wilcoxon).

### Results

SST-2, 872 test sentences, 20 seeds, `results/e08/sst2-20seeds-10q-v2.json`. Run on 5 CPU workers of a Ryzen 7 7700 in 72 minutes.

| Head | `n_train = 64` test (95% CI) | train | `n_train = 512` test (95% CI) | train | 77-example std (64 / 512) |
|---|---:|---:|---:|---:|---:|
| Logistic regression | **85.20%** ± 0.92 | 100% | 88.05% ± 0.41 | 98.8% | 4.2 / 3.1 |
| SVM (linear or RBF) | 84.73% ± 1.25 | 99.9% | **88.84%** ± 0.45 | 97.5% | 5.6 / 3.6 |
| Matched MLP (10 hidden) | 84.86% ± 1.08 | 99.9% | 87.71% ± 0.61 | 99.7% | 4.8 / 3.6 |
| Angle head, no CNOTs | **85.20%** ± 1.00 | 99.6% | 87.98% ± 0.35 | 98.3% | 4.8 / 3.9 |
| Angle head, CNOT ring | 52.67% ± 1.44 | 99.3% | 66.33% ± 3.05 | 97.1% | 6.7 / 8.4 |
| Angle head, CNOT ring, shuffled labels | 50.11% ± 0.80 | 99.7% | 50.39% ± 0.92 | 89.3% | 5.2 / 4.4 |
| IonQ-style head | 73.41% ± 1.34 | 96.9% | 81.92% ± 0.77 | 89.1% | 5.3 / 4.3 |
| IonQ-style head, no CNOTs | 55.81% ± 1.82 | 57.6% | 57.90% ± 0.22 | 57.3% | 8.4 / 5.9 |
| IonQ-style head, shuffled labels | 51.91% ± 2.69 | 82.0% | 52.87% ± 1.86 | 68.1% | 7.0 / 7.1 |

Every paired comparison between the IonQ-style head and another head is significant across the 20 seeds (paired t, p below 1e-8).

### What it shows

1. **The harness works now.** The angle head without CNOTs ties logistic regression in both regimes (85.20% vs 85.20%, 87.98% vs 88.05%). It is, in effect, a classical model with a bounded nonlinearity, so this is the expected result and the positive control the first version lacked.
2. **No quantum head beats the classical heads.** The best, the IonQ-style head, is 12 points below logistic regression at 64 examples and 6 points below at 512.
3. **The CNOT ring in the angle head generalises badly, and this is not a trainability failure.** It fits its training set (97 to 99%) and scores 53% and 66% on test. After a ring of CNOTs each measured ⟨Z⟩ is a parity of many encoded qubits, a feature with no linear component, which suits a linearly separable task poorly. This is a statement about this circuit's inductive bias on this task, not about entanglement in general.
4. **In the IonQ-style head, entanglement is what makes it work.** Without CNOTs, amplitude encoding plus single-qubit rotations gives the readout almost no access to the input (57% train, 58% test). With them it learns (82% at 512). The first version's conclusion is reversed for the architecture IonQ actually describes.
5. **Longer training does not close the gap.** IonQ trained for 800 epochs and reports 90.2% for a 10-qubit single-encoder head. Rerun with 800 epochs on seeds 0 to 9 at `n_train = 512` (`results/e08/sst2-10seeds-10q-v2-800ep.json`, 2.1 hours on 5 CPU workers), the IonQ-style head scores 82.19% ± 1.34, against 82.31% for the same seeds at 100 epochs and 87.92% for logistic regression. Validation picks an epoch between 10 and 310 on every seed (six of ten seeds keep the same epoch as at 100 epochs), and training accuracy at the chosen epoch is 91% against 89%. So under this selection rule and learning-rate grid, more epochs change little; how far the head could fit its training set by epoch 800 was not recorded. Our reading of the circuit plateaus about 6 points below logistic regression; the difference from IonQ's 90.2% lies in the architecture details, shot-based training or their evaluation, not in training length.
6. **The 77-example variance result stands**: 3 to 8 points of standard deviation for every head.
7. The IonQ-style shuffled-label control sits 2 to 3 points above 50%, because the epoch is selected on validation with true labels. It is still far below the trained head.

Caveats: exact simulation without shot noise or gate noise; one reading of a partly specified circuit; all heads share one frozen backbone; the test set is the SST-2 validation set (872 sentences) for every seed, so seed-to-seed spread understates test-set sampling error.

## Version 1 (10 December 2026, withdrawn)

### Design

- **Task and embeddings.** Sentiment classification on SST-2 (`nyu-mll/glue`, 872-example validation set used as the test set), using normalised 768-dimension `sentence-transformers/paraphrase-mpnet-base-v2` embeddings (the standard SetFit backbone).
- **Regimes.** 20 seeds (`0..19`) in a few-shot regime (`n_train = 64`, `n_val = 32`) and a larger one (`n_train = 512`, `n_val = 128`). On every seed we also score a random 77-example slice, to measure how noisy a 77-example validation set is (the size reported in IonQ's arXiv:2504.08732).
- **Quantum head.** Our own exact 10-qubit statevector circuit (`QuantumPQCHead`): a linear projection from 768 inputs to 10 angles, three layers of `RY+RZ` with a CNOT ring, and readout of ⟨Z⟩ on each qubit. It is not IonQ's circuit or encoding. Trained for 40 optimiser steps on the full batch (`epochs=40`), with a 2×2 grid of learning rate and weight decay. Training accuracy was not recorded.
- **Ablation and control.** The same circuit with the CNOTs removed, and the entangled circuit trained on shuffled labels.

### Results (20 seeds, CPU, 31 minutes)

| Model | `n_train = 64` (N=872, mean ± 95% CI) | `n_train = 512` (N=872, mean ± 95% CI) | `N=77` slice std (`64` / `512`) |
|---|---:|---:|---:|
| **Logistic regression (L2-tuned)** | **85.20% ± 0.86%** | 88.05% ± 0.39% | 4.18% / 3.10% |
| **SVM (linear/RBF-tuned)** | 84.73% ± 1.17% | **88.84% ± 0.42%** | 5.55% / 3.56% |
| **Matched MLP (10-unit bottleneck)** | 84.72% ± 1.42% | 88.00% ± 0.91% | 6.05% / 3.46% |
| *Quantum head (10q, 3 layers, CNOT ring): failed control, see above* | *50.18% ± 0.89%* | *49.67% ± 0.72%* | *5.03% / 6.42%* |
| *Quantum head, no CNOTs: undertrained* | *55.42% ± 1.07%* | *68.66% ± 1.33%* | *5.47% / 5.38%* |
| *Shuffled-label control (quantum head)* | *49.89% ± 0.71%* | *50.72% ± 0.84%* | *5.94% / 4.54%* |

The intervals use 1.96 for 20 seeds (the t value is 2.09) and leave out test-set sampling error, so they are slightly too narrow.

### What stands

1. **Tuned classical heads reach 85% to 89%** on these embeddings with 64 to 512 training examples.
2. **A 77-example validation set has a standard deviation of 3 to 6 points**, even for the strongest classical heads. A single-seed gap of 1.3 points on 77 examples, the size of the margin reported by IonQ over its small classical heads, is well inside that noise. This is binomial arithmetic and does not depend on the quantum model.

### What does not

- **Nothing here says anything about IonQ's reported 92.7%.** A rebuild that scores chance has not reproduced the method.
- **Nothing here says entanglement hurts.** The entangled head equals its shuffled control (paired p = 0.63 and 0.10), so no trained entangled model was compared. The no-CNOT head is also far below logistic regression, so the 19-point gap between the two quantum heads at `n_train = 512` (5 points at 64) compares two failed training runs.
- The earlier McNemar tests against the classical heads pooled 20 seeds of predictions on the same 872 sentences, which overstates the sample size.

## Run it

Needs the `ml` extra plus `sentence-transformers` and `datasets`, which are not yet declared in `pyproject.toml`:

```
uv sync --extra ml
uv pip install sentence-transformers datasets
uv run python experiments/e08-ionq-llm-head/run.py --self-test   # positive control only, about a minute
uv run python experiments/e08-ionq-llm-head/run.py --workers 5     # version 2, both regimes, 20 seeds
```
