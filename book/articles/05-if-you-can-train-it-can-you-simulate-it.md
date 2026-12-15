# If you can train it, can you simulate it?

> **Corrected 15 December 2026.** The first version of this article ended with what it called a replication of IonQ's quantum fine-tuning head, and reported that entanglement made the head collapse to chance and that removing it gained 19 points. Both claims are withdrawn. The circuit was our own, not IonQ's; the quantum heads were trained for 40 steps with no tuning; and the entangled head scored the same as its own shuffled-label control, so no trained quantum model was ever compared. A later check found that our head fits its training data and scores chance on held-out data even on an easy synthetic problem, which points to a broken harness, not to entanglement. The final section has been rewritten to say what survives. It also ran on a CPU, not the GPU we named. See the [consistency review](../../docs/reviews/2026-12-15-consistency-review.md) (C3) and the [direction review](../../docs/reviews/2026-12-15-direction.md) (section 2.1).

*Article 5 of the series. Updated 10 December 2026 with experiment E8 on the IonQ quantum LLM fine-tuning head; corrected 15 December 2026.*

This is a guide to quantum machine learning for people who already know machine learning. It assumes you know what a gradient is and why a baseline matters, and it assumes no physics.

The one-paragraph summary: as of late 2026 there is no demonstrated case of a quantum computer doing better than a classical one on ordinary data. The results that hold up are about data that is itself quantum, about tasks constructed to be hard, or about machines that do not exist yet. And there is a theoretical reason to expect the near-term picture to stay that way, which is the subject of the title.

## What a quantum model is, in ML terms

A "variational quantum circuit" or "quantum neural network" is a parameterized function, like any other model.

- The **input** is encoded by rotating qubits through angles that depend on your features.
- The **parameters** are more rotation angles, applied in layers, with fixed entangling operations between them.
- The **output** is an average: you run the circuit many times, measure, and average the results. That average is a smooth function of the parameters, so you can take gradients and train.

Mathematically, n qubits hold a vector of 2 to the power n complex numbers, and the circuit multiplies it by a large structured matrix. The hope is that this gives access to functions a classical network cannot reach at reasonable cost.

Two facts about this setup matter for everything below. Reading the output requires many repeated runs, and each gives one noisy sample. And the 2-to-the-n vector is never visible; you only see averages.

## Problem one: gradients that vanish

In 2018 it was shown that for a generic deep circuit of this kind, gradients shrink exponentially as qubits are added. The loss landscape becomes flat almost everywhere. The field calls this a barren plateau.

This is worse than the vanishing gradients familiar from deep learning. There, the gradient exists and a better architecture or normalization recovers it. Here, the gradient must be estimated by sampling, and an exponentially small gradient needs exponentially many runs to distinguish from zero. No optimizer fixes that.

The intuition: a generic circuit scrambles the state so thoroughly that every output average concentrates around the same value, whatever the parameters are.

## Problem two: the cure

Researchers found many ways to avoid barren plateaus. Use shallow circuits. Restrict the gates to ones with a lot of symmetry. Measure only local quantities. Start near a known good point.

A group led from Los Alamos then asked what these cures have in common ([arXiv:2312.09121](https://arxiv.org/abs/2312.09121)). Their answer: each one works by keeping the model inside a small, well-structured corner of the enormous space of quantum states. Small enough that averages do not concentrate, so gradients survive.

But a small, well-structured corner is exactly what classical computers are good at. In the cases the authors examined, the same structure that guarantees trainability also gives a classical algorithm for computing the model's outputs, sometimes after an initial stage of collecting data from the quantum device.

That is the title of this article. If you can prove the model trains, you can probably simulate it classically, and then the quantum computer is not buying anything.

Through 2026 no counterexample has appeared. The claim is a conjecture with strong support, not a theorem, and the authors are careful about the gaps:

- **Models that train in practice with no proof that they should.** Classical deep learning is full of these. This is the honest hope for the field.
- **Warm starts.** A good starting point found by classical means might sit in a trainable region of an otherwise untrainable model.
- **Sampling.** Some circuits can be trained classically yet remain hard to draw samples from. This is the one loophole with an explicit proposal behind it, discussed below.

## Problem three: dequantization

A second line of quantum machine learning does not use trained circuits at all. It uses quantum versions of linear algebra to speed up things like regression and recommendation, and around 2016 these were claimed to be exponentially faster than classical methods.

From 2018 onward, classical algorithms caught up. If you give a classical algorithm the same kind of data access the quantum one assumed, namely the ability to sample entries in proportion to their size, it can do nearly as well. This is called dequantization. The exponential advantage shrank to a polynomial one. A 2026 paper from JPMorganChase shows that for the worst case the remaining gap is a fourth power and shrinks no further ([arXiv:2610.42069](https://arxiv.org/abs/2610.42069)†).

A fourth-power speedup sounds large. But it ignores the cost of loading classical data into a quantum memory, which nobody knows how to build, and the overhead of error correction, which multiplies every operation by a large factor. Whether anything survives is open.

## The claims that fell

With that background, here is what happened to specific claims once someone ran the controls.

**Quantum kernels.** A kernel is a similarity measure, and quantum circuits define one. The trouble is that as qubits are added, the similarity of any two different inputs collapses toward zero, which is barren plateaus again in other clothes. A study from RIKEN run on IBM hardware found that quantum and classical kernels fall on the same curve when performance is plotted against one simple property of the similarity matrix ([arXiv:2605.30952](https://arxiv.org/abs/2605.30952)). The authors disclaim any advantage.

**Benchmarks at scale.** Xanadu tested twelve popular quantum models on 160 datasets ([arXiv:2403.07059](https://arxiv.org/abs/2403.07059)). Standard classical models generally won. More telling, removing the entanglement from a quantum model, which removes what makes it quantum, often made it no worse.

**Quantum transformers.** A 2026 study compared four quantum architectures with gradient-boosted trees on tabular data ([arXiv:2604.23931](https://arxiv.org/abs/2604.23931)†). The trees won everywhere. Removing the quantum attention layer improved one score from 0.705 to 0.851.

**Reservoir computing.** When the classical baselines were tuned as carefully as the quantum model, the quantum reservoir lost to a classical echo-state network and to a plain polynomial fit ([arXiv:2607.09905](https://arxiv.org/abs/2607.09905)).

**Fine-tuning a language model.** IonQ reported that a small simulated quantum layer on top of a sentence classifier reached 92.7 percent against 89.6 for the best classical alternative ([arXiv:2504.08732](https://arxiv.org/abs/2504.08732)). No quantum hardware was involved. The 89.6 was the weakest baseline in the paper. Against ordinary small neural heads the gap is about 1.3 points, on 77 validation examples, with no repeated seeds and no error bars.

**Bond trading.** HSBC and IBM reported that features passed through a quantum processor improved a trading model by up to 34 percent ([arXiv:2509.17715](https://arxiv.org/abs/2509.17715)†). The improvement appeared on the noisy hardware and vanished in a noiseless simulation of the same circuit. If the perfect version of the quantum computation does not help and the noisy one does, the likeliest explanation is that noise is acting as a random feature map, which a classical random projection also provides. No such control was published.

The pattern across these is the same four omissions: a baseline tuned less carefully than the new model, one random seed, a small test set, and no version of the model with the quantum part removed.

## What is still standing

Three things, and each is narrower than a headline would suggest.

**Learning from quantum data.** When the data is itself a quantum state, for example the output of a physics experiment, a quantum computer that can store and jointly process copies can learn properties with exponentially fewer experiments than any procedure that measures one copy at a time. This is proven and has been shown on hardware. It is real, and it is about physics data, not images or text.

**Quantum memory as a resource.** In 2025 a twelve-qubit experiment performed a communication task that any classical system needs at least 62 bits of memory to match, with no unproven assumption involved ([arXiv:2509.07255](https://arxiv.org/abs/2509.07255)). In 2026 Google and Caltech argued that a small fault-tolerant machine reading a stream of classical data could match classifiers that need exponentially more classical memory ([arXiv:2604.07639](https://arxiv.org/abs/2604.07639)). The advantage is in memory, not time. An independent look found the circuits for a toy problem already need about a million gates, so this is a claim about future machines.

**Train classically, sample quantumly.** Xanadu proposed training a generative model entirely on a classical computer and using the quantum device only to draw samples, which is the step believed to be hard ([arXiv:2503.02934](https://arxiv.org/abs/2503.02934)). It is the most candid near-term proposal, and it uses the sampling loophole directly. The catch is that the quantities you can train on classically are also the ones simple classical models fit well. When a group from DESY and CERN applied the idea to particle-detector images at 64 qubits, a Gaussian copula, a textbook statistical model, beat it on the reported metric ([arXiv:2605.27735](https://arxiv.org/abs/2605.27735)). The authors say so themselves.

Google's 2025 "generative quantum advantage" experiment belongs here too ([arXiv:2509.09033](https://arxiv.org/abs/2509.09033)†). It stands unrefuted. The criticism, from senior people in the field, is that the task was engineered to be hard and has no known use ([arXiv:2510.19928](https://arxiv.org/abs/2510.19928)).

## How to read the next headline

A checklist, adapted from the reporting standard in the Los Alamos primer ([arXiv:2511.15969](https://arxiv.org/abs/2511.15969)):

1. **Was a quantum computer used?** Many results are classical simulations of small circuits. That is fine for research and tells you nothing about advantage.
2. **How many qubits?** Under about 30, a laptop simulates the whole thing exactly. Under about 50, a cluster does.
3. **What was the baseline, and who tuned it?** Look for the strongest classical model in the paper, not the one in the abstract.
4. **Is there an ablation?** Remove the entanglement, or replace the circuit with a random classical feature map of the same size. If the score holds, the quantum part was not doing the work.
5. **How many seeds and how many test examples?** A gap of one point on 77 examples is noise.
6. **Is the data classical or quantum?** Advantages for quantum data are real. They do not transfer.
7. **Does the trainable version match the tested version?** Papers sometimes prove trainability for one model and benchmark another.

## An attempted replication, and what it taught us (E8)

To put the checklist to work, we set up the IonQ sentence-classification task (arXiv:2504.08732) on SST-2 (`nyu-mll/glue`, 872-example validation set) with normalised 768-dimension embeddings from `sentence-transformers/paraphrase-mpnet-base-v2`, and compared classical heads with a 10-qubit simulated quantum head across 20 seeds, at 64 and 512 training examples.

The classical side worked and is worth keeping:

| Model | `n_train = 64` (mean ± 95% CI) | `n_train = 512` (mean ± 95% CI) | Std on a 77-example slice (`64` / `512`) |
|---|---:|---:|---:|
| Logistic regression (L2-tuned) | 85.20% ± 0.86% | 88.05% ± 0.39% | 4.18% / 3.10% |
| SVM (linear/RBF-tuned) | 84.73% ± 1.17% | 88.84% ± 0.42% | 5.55% / 3.56% |
| Matched MLP (10-unit bottleneck) | 84.72% ± 1.42% | 88.00% ± 0.91% | 6.05% / 3.46% |

**A 77-example validation set has a standard deviation of 3 to 6 points**, even for the strongest classical heads. A one-seed gap of 1.3 points on 77 examples, the size of the margin in the paper's comparison with small classical heads, is well inside that noise. That is checklist item 5, measured.

The quantum side did not work, and we first reported it as if it had. Our entangled head scored 50.2% and 49.7%, the same as the same head trained on shuffled labels (49.9% and 50.7%). The version without entangling gates reached 55% and 69%. We wrote that up as "entanglement hurt trainability", which commits the exact error this article warns about, in reverse: the quantum model, not the baseline, was the one left untuned. It was our own circuit rather than IonQ's, trained for 40 optimiser steps in total, with no check that it had learned anything.

When we went back and tested the harness on an easy synthetic problem that every classical head solves at 93%, both quantum heads, with and without entanglement, fit the training set almost perfectly and scored chance on new data, with healthy gradients throughout. So this was not a barren plateau and not an effect of entanglement; the head as built does not generalise, most likely because of how it encodes its inputs. A rebuild that scores chance has not reproduced the method, so it says nothing about IonQ's 92.7%.

That gives the checklist an eighth item, aimed at our own side of the table:

8. **Did the losing method get a fair attempt?** Before reporting that a method fails, show that the harness can make it work somewhere: its published number, its own training distribution, or at least a fit to the training set that carries over to held-out data. A negative result needs a positive control.

The script (`experiments/e08-ionq-llm-head/run.py`) and raw results (`results/e08/sst2-20seeds-10q.json`) are in the repository, and the experiment's README tracks the repair. We will report the quantum rows again only once the head passes that control.
