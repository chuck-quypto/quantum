# A neural decoder that never changes an answer can still be worth running

*Article 10 of the series. Built from E5c, the 16 December 2026 follow-up to E5 ([article 4](04-can-a-laptop-decoder-beat-matching.md)) and its triage study E5b. All results are simulated distance-5 and distance-7 surface-code memory experiments under the same SI1000-like noise as article 4 (`p = 0.003`, Z basis, rounds equal to distance). Decoders are compared on identical held-out shots with paired McNemar tests. The code is `diag.py`, `train_triage.py` and `timing.py` in [`experiments/e05-honest-small-decoder`](../../experiments/e05-honest-small-decoder/); the numbers are in `results/e05/`.*

Article 4 ended with a network that had "barely learned" at distance 7. Then we gave the same network correlated matching to build on, trained it on 30 million shots, and it did nothing at all. Across 2 million test shots it never changed a single answer. It scored exactly what correlated matching scored, shot for shot.

The first write-up reported that as a null result and stopped. That was a mistake. A model that never acts tells you nothing about whether it learned. This article is the diagnosis, and what the model turned out to be good for.

## What a residual decoder has to get right

The network in E5 is a residual decoder. It reads the detection events as a 3D space-time volume, along with a fast matcher's answer, and outputs a score for "the matcher got this shot wrong". Where the score passes a threshold picked on validation shots, the matcher's answer is flipped.

A flip fixes a shot if the matcher was wrong and breaks it if the matcher was right. So **flipping a group of shots lowers the error count only if more than half of them really were matcher errors.** That bar doesn't move with how good the model is overall. What decides it is how sure the model can be about its most suspicious shots.

At distance 7, correlated matching is wrong on 0.18% of shots: 3,590 of the 2,000,000 test shots, and about 51,000 of the 28.5 million training shots. To flip anything usefully, the model has to find a group of shots where errors are at least 280 times as common as average.

For scale, consider Tesseract, the strongest decoder we have run. It is slow, but on these shots it makes 25% fewer errors than correlated matching. It changes correlated matching's answer on only about 0.1% of shots, and when it does, it is right roughly three times in four. Tesseract is a near-optimal search over error configurations. A 1-million-parameter CNN would need to spot errors nearly as well as Tesseract before a single flip paid off.

## The model learned; it just never got sure enough

We rescored the saved model without retraining, on 2 million shots from its own training seed and on the 2 million test shots:

| Distance-7 model, correlated-matching base, 30M shots | Training-seed shots | Test shots |
|---|---:|---:|
| Matching errors (positives) | 3,552 (0.178%) | 3,590 (0.180%) |
| Calibrated log-loss, model / constant predictor | 0.0079 / 0.0130 | 0.0080 / 0.0131 |
| ROC AUC | 0.974 | 0.975 |
| Share of real errors among the top 0.01% of shots | 32% | 30% |
| Share of real errors among the top 0.1% | 20% | 21% |
| Share of all errors caught in the top 1% | 50% | 50% |

The loss is 39% below that of a predictor that only knows the base rate, and the numbers are the same on training and test shots, so the model is not overfitting. It ranks a random error shot above a random correct shot 97% of the time. A model trained on shuffled labels, run through the same script, gets an AUC of 0.41 and a loss equal to the constant predictor's.

But even in its 200 most suspicious test shots, only 60 are real errors. Every possible threshold breaks more answers than it fixes, so "never flip" was the right choice. The model had learned a lot, just not enough to cross a 50% bar on a 0.18% base rate.

The distance-5 version of the same experiment (10M shots, correlated base) sits right at the bar. Its most confident 0.01% of shots are errors 56% of the time, so it flips a handful (0.01% of shots) and gains nothing measurable: 0.521% against 0.522% (`p = 0.11`).

## More data does not fix it

At distance 7 on the plain-matching base, errors are a little more common (0.24%), and the model improved steadily with data. So we trained it on 100 million shots, 4.5 hours on the RTX 4060 Ti:

| Plain-matching base, distance 7 | 30M shots | 60M shots | 100M shots |
|---|---:|---:|---:|
| ROC AUC (test) | 0.981 | 0.986 | 0.988 |
| Share of real errors among the top 0.01% | 59% | 68% | 71% |
| Best net fixes at any threshold, picked with hindsight | 45 | 76 | 143 |
| Error rate as a decoder (plain matching 0.244%) | 0.242% | 0.241% | 0.242% (`p = 0.27`) |

Ranking keeps improving, but precision drops below 50% after about the top 0.05% of shots. Even a threshold chosen on the test set itself would remove only 143 of 4,881 errors (3%). Correlated matching, which needs no training, sits at 0.180%. **At distance 7 this network is not a useful decoder, and more data is not the way to make it one.**

## What it is good for: choosing shots for the slow decoder

Article 4 introduced triage. Every shot gets a fast decoder's answer, and only the most doubtful fraction goes to Tesseract. A free signal does well here: send the shots where plain and correlated matching disagree. Triage doesn't need the model to be more than 50% sure of anything. It only needs a good ranking, which is exactly what the model has.

Here are the errors out of 2 million distance-7 shots. Correlated matching is the base and makes 3,590 errors. Tesseract on every shot would make 2,688. Each learned column puts the disagreement signal first and then orders shots by the network's score.

| Shots sent to Tesseract | Disagreement only | + correlated-base model, 30M | + plain-base model, 60M | + plain-base model, 100M |
|---:|---:|---:|---:|---:|
| 0.1% | 3,269 | 3,251 | 3,393 | 3,382 |
| 0.5% | 3,102 | 2,962 | 2,879 | 2,845 |
| 1% | 3,073 (57% of the gap) | 2,873 (79%) | 2,779 (90%) | **2,770 (91%)** |
| 2% | 3,037 | 2,800 | 2,755 | **2,729 (95%)** |

The model that never flipped a shot closes 79% of the gap to Tesseract at 1% escalation, against 57% for the free signal. The 60M and 100M plain-base models close 90% or more. All are paired against the free signal on the same shots, with `p` below 10⁻¹⁵ at 1%.

This overturns article 4's distance-7 conclusion that the network "adds nothing". That conclusion came from a model trained on 10 million shots on a CPU. From 30 million shots up, the network clearly adds information.

**The result holds on new shots and a second seed.** We picked the 2 million test shots above once and reused them for every decoder, which invites tuning to that set without meaning to. So we drew 2 million fresh shots from a seed nothing had touched, and trained a second 60M model from a different random start:

| Shots sent to Tesseract | Disagreement only | 60M, seed 0 | 60M, seed 1 | 100M |
|---:|---:|---:|---:|---:|
| 0.5% | 3,173 | 2,956 | 2,984 | 2,960 |
| 1% | 3,141 | 2,892 | 2,907 | 2,867 |
| 2% | 3,128 | 2,834 | 2,845 | 2,831 |

*Fresh test shots, base 3,574 errors.* Across both seeds and both test sets, the network leaves **about 6 to 10% fewer errors than the free signal** at 0.5 to 2% escalation (every comparison `p < 10⁻¹⁵`). On the fresh shots the 60M and 100M models are level, so 60 million training shots are enough. At 0.1% the free signal is still better, as it was at distance 5.

**It is also cheaper, not dearer.** In article 4 the network cost more than it saved, because it ran on a CPU. On the GPU it scores 2 million distance-7 shots in 18 seconds, about 9 microseconds a shot. Tesseract takes about 15 milliseconds on an average shot with one worker. On doubtful shots it takes much longer: 60 ms for the shots the free signal sends, and 46 ms for the shots the network sends. The network picks shots that are both more often wrong and quicker to fix.

At 1% escalation, the whole recipe costs about 3.2% of running Tesseract on every shot, against 4.1% for the free signal alone, and it leaves fewer errors. These figures add single-worker CPU seconds to GPU seconds. They come from one timing run on 2,000 sampled shots per method, so treat them as approximate.

## Training for the job directly did not help

If the network is a triage ranker, the obvious next step is to train it for triage. The target would be "Tesseract disagrees with correlated matching" instead of "matching is wrong". We had Tesseract label 4 million fresh shots, which took 1.8 hours on 13 CPU workers. Then we trained the network on that target, both from scratch and fine-tuned from the correlated-base model.

It did not beat the networks we had. At 1% escalation, the fine-tuned model left 2,868 errors against 2,873 for its starting point. From scratch, it left 3,024, barely better than the free signal's 3,073. The 100M plain-base model, trained on the "wrong" target, left 2,770.

The likely reason is the number of examples. Only 3,828 of the 4 million labelled shots (0.1%) were cases where Tesseract disagreed. The 100M run learned from about 240,000 matching errors, and those cost nothing to label because the simulator knows the true answer. Matching a tenth of that with Tesseract labels would take about 11 hours of CPU. The cheap target wins.

## Caveats

- **Simulation only.** One noise model, one physical error rate (`p = 0.003`) and one basis. Article 6 showed that moving a decoder to real hardware is where things break. The E5 network has not been tried on Willow data.
- **Two seeds**, both at 60M shots on the plain base. The 30M correlated-base and 100M models are single seeds.
- **Batch cost, not latency.** The timing measures throughput on stored shots. A real-time decoder on a live device has to answer each round in microseconds, and nothing here speaks to that.
- **Very small budgets.** Below about 0.2% escalation, the free signal alone is as good or better.

## What we take from it

The original mistake was in the measurement, not the model. "Changes the decoder's answer" is a very strict test when the decoder is already right 99.8% of the time. It can't see a model that ranks shots well but is never confident about any one of them. Before calling a learned model a null result, look at its scores directly: the loss against a constant predictor, the ranking quality, and the precision in its top few shots. Then ask whether some other way of using it needs less certainty.

A 1-million-parameter network that never changes an answer turns out to be a cheap, measurable improvement in deciding where to spend a slow, accurate decoder. That's a smaller claim than "neural decoders beat matching", and one the data supports.
