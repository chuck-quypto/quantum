# If you can train it, can you simulate it?

> **Corrected and rerun, 15 December 2026.** The first version of this article ended with what it called a replication of IonQ's quantum fine-tuning head, and reported that entanglement made the head collapse to chance and that removing it gained 19 points. Both claims were wrong: the circuit was our own, and an encoding bug meant it could only memorise. The final section now reports the rerun with the bug fixed, a positive control, and a head built from IonQ's description. See the [consistency review](../../docs/reviews/2026-12-15-consistency-review.md) (C3) and the [direction review](../../docs/reviews/2026-12-15-direction.md) (section 2.1).

*Article 5 of the series. Updated 10 December 2026 with experiment E8 on the IonQ quantum LLM fine-tuning head; corrected and rerun 15 December 2026.*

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

## A replication, a bug, and a rerun (E8)

To put the checklist to work, we set up the IonQ sentence-classification task (arXiv:2504.08732) on SST-2 (`nyu-mll/glue`, 872-example validation set used as the test set) with normalised 768-dimension embeddings from `sentence-transformers/paraphrase-mpnet-base-v2`, and compared classical heads with simulated 10-qubit quantum heads across 20 seeds, at 64 and 512 training examples.

**The first version was broken, and we published it anyway.** Our first quantum head scored 50%, the same as the same head trained on shuffled labels, and we wrote that up as "entanglement hurt trainability". That committed the error this article warns about, in reverse: the quantum model was the one left untuned, and nobody checked it could learn anything. When we tested it on an easy synthetic problem that logistic regression solves at 94%, the head with no entanglement at all scored 51%. The cause was the input map. We encoded each input as a rotation `RY(π·tanh(w·x))` and read out ⟨Z⟩, which is cos of that angle. Cosine is even, so an input and its mirror image look the same, and the sign of `w·x`, which is exactly where a linear class boundary lives, was thrown away. The head could memorise its training set but not generalise. With the angle kept in [0, π], where cosine is monotone, the same head scores 93% on the synthetic problem, and every run now has to pass that check before it starts.

**The rerun.** Mini-batch training for 100 epochs, the same learning-rate and epoch selection for every trained head, training accuracy recorded, and two quantum designs: our angle-encoded head, and an IonQ-style head built from the paper's description (the embedding amplitude-encoded on 10 qubits, a trained encoder circuit, then three re-uploading blocks of rotations and CNOTs). The paper leaves some details out, so the second is our reading of it, simulated exactly with no noise.

| Head | `n_train = 64` test (95% CI) | `n_train = 512` test (95% CI) | Train accuracy at 512 |
|---|---:|---:|---:|
| Logistic regression | 85.20% ± 0.92 | 88.05% ± 0.41 | 98.8% |
| SVM (linear or RBF) | 84.73% ± 1.25 | 88.84% ± 0.45 | 97.5% |
| Matched MLP (10 hidden) | 84.86% ± 1.08 | 87.71% ± 0.61 | 99.7% |
| Angle head, no CNOTs | 85.20% ± 1.00 | 87.98% ± 0.35 | 98.3% |
| Angle head, CNOT ring | 52.67% ± 1.44 | 66.33% ± 3.05 | 97.1% |
| IonQ-style head | 73.41% ± 1.34 | 81.92% ± 0.77 | 89.1% |
| IonQ-style head, no CNOTs | 55.81% ± 1.82 | 57.90% ± 0.22 | 57.3% |
| Shuffled-label controls | 50–53% | 50–53% | |

What it shows:

1. **The harness works.** The angle head without CNOTs ties logistic regression. It is in effect a classical model with a bounded nonlinearity, so that is the expected answer, and the positive control the first version lacked.
2. **No quantum head beats the classical heads.** The best, the IonQ-style head, is 12 points below logistic regression at 64 examples and 6 points below at 512, significantly so across the 20 seeds.
3. **Entanglement is not simply good or bad; it depends on the circuit.** In our angle head the CNOT ring makes each measured value a parity of many inputs, a feature with no linear part, and on a linearly separable task the head fits its training data (97%) and generalises poorly (66%). In the IonQ-style head the opposite holds: without CNOTs the readout barely sees the amplitude-encoded input (58%), and with them it learns (82%). The first version's conclusion is reversed for the architecture IonQ actually describes.
4. **A 77-example validation set has a standard deviation of 3 to 8 points** for every head. A one-seed gap of 1.3 points on 77 examples, the size of the margin in the paper's comparison with small classical heads, is well inside that noise. That is checklist item 5, measured.

Longer training does not close the gap. IonQ trained for 800 epochs and reports 90.2% for a 10-qubit single-encoder head. Rerun for 800 epochs on 10 seeds at 512 examples, our IonQ-style head scores 82.19% ± 1.34, against 82.31% for the same seeds at 100 epochs and 87.92% for logistic regression. So the fair summary is: on these embeddings, a faithful-as-we-can-make-it quantum head, simulated without noise, does not reach a tuned logistic regression.

That gives the checklist an eighth item, aimed at our own side of the table:

8. **Did the losing method get a fair attempt?** Before reporting that a method fails, show that the harness can make it work somewhere: its published number, its own training distribution, or at least an easy problem it should solve. A negative result needs a positive control.

The script (`experiments/e08-ionq-llm-head/run.py`, with `--self-test` for the positive control) and raw results (`results/e08/sst2-20seeds-10q-v2.json`) are in the repository.
