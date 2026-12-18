# Which shots need the slow decoder?

*Article 12 of the series. A synthesis of the decoder triage results from E5b, E5c and E6 (15 to 17 December 2026), which articles [4](04-can-a-laptop-decoder-beat-matching.md), [6](06-fine-tuning-decoders-on-real-willow-data.md) and [10](10-a-decoder-that-never-flips.md) each report in part. Simulated results are distance-5 and distance-7 surface-code memory experiments (SI1000-like noise, `p = 0.003`, Z basis, rounds equal to distance) on 2,000,000 held-out shots. Hardware results use Google's public Willow distance-7 data (Zenodo 13273331). Every comparison is paired on identical shots with an exact McNemar test. The write-ups are [`TRIAGE.md`](../../experiments/e05-honest-small-decoder/TRIAGE.md) and the [E6 README](../../experiments/e06-willow-finetune/README.md); the numbers are in `results/e05/` and `results/e06/long/`.*

Three times in this series we trained a neural decoder and watched it fail to beat a free classical one. A small 3D CNN on simulated distance-5 data, the same CNN at distance 7, and a 30-million-parameter transformer fine-tuned on real Willow hardware data. None of them made clearly fewer logical errors than correlated matching, which needs no training at all.

All three turned out to be useful for something else. Each was good at pointing at the shots where the fast decoder was probably wrong. That is the job this article is about, because it is the one result in the series that held up in every setting we tried.

## The problem: the best decoder is slow

A surface-code memory experiment produces a stream of shots. Each one needs a decoder to say whether a logical error happened. There is a tradeoff between speed and accuracy:

| Decoder | Distance 7, simulated: errors in 2M shots | Time per shot, one CPU worker |
|---|---:|---:|
| Plain matching (PyMatching) | 4,881 | microseconds |
| Correlated matching | 3,590 | microseconds |
| Tesseract | 2,688 | 15 to 25 ms |

Tesseract, a near-optimal search over error configurations, makes 25% fewer errors than correlated matching at distance 7. It is also thousands of times slower, and the ratio gets worse as distance grows and on real hardware. On Willow's distance-7 data it averaged 80 to 156 ms a shot depending on the machine, six to seven times its cost on simulated shots.

The obvious compromise is a cascade. Let the fast decoder answer every shot, and send only the doubtful ones to Tesseract. We call that triage. Two questions decide whether it works. Which signal finds the doubtful shots? And does the cascade cost much less than running Tesseract on everything?

## How we measured it

Every shot gets a base answer from plain or correlated matching. A signal ranks the shots, and the top fraction (0.1% to 20%) get Tesseract's answer instead. We report the errors that remain, and the share of the gap between the base decoder and Tesseract-on-everything that triage closes.

The signals:

- **Random**, as a control.
- **Free signals.** These include the weight of the matching solution and the number of detection events. The most useful is **disagreement**: run both plain and correlated matching, and flag the shots where they give different answers. It costs one extra matching pass.
- **Learned signals.** A trained network's score for "the fast decoder got this shot wrong", used to order shots. Usually we put the disagreement set first and let the network order the rest.
- **Oracle.** Escalate exactly the shots where the base and Tesseract differ. You can't do this in practice, but it shows the floor.

A learned signal only counts if it beats the best free signal at the same escalation fraction, on the same shots.

## Result 1: a free signal does most of the work in simulation

Escalating the 1% of shots where the two matchers disagree, from a correlated-matching base:

| Setting | Base errors | Disagreement, 1% | Tesseract on all | Gap closed |
|---|---:|---:|---:|---:|
| Distance 5, simulated | 10,449 | 9,212 | 8,451 | 62% |
| Distance 7, simulated | 3,590 | 3,073 | 2,688 | 57% |

Disagreement beats random by a huge margin at every fraction (at distance 5 and 1%, 505 against 1,703 discordant shots, `p ≈ 10⁻¹⁵¹`). It also beats every other free signal we tried. Solution weight on its own is barely better than random below 1%.

At distance 5, this recipe costs about 7% of running Tesseract on every shot. That's roughly 14 times cheaper, for 62% of the benefit, using nothing but a second matcher.

## Result 2: a network that cannot decode can still rank

A network that is going to *flip* a fast decoder's answer has to be right more than half the time on the shots it flips. At distance 7, correlated matching is wrong on only 0.18% of shots, and none of our networks got that sure of anything. Article 10 works through why. A ranker has a much lower bar. It only has to put the bad shots near the top of the list.

Here is the same distance-7 table with learned signals added. Each learned column takes the disagreement set first and then orders shots by the network's score.

| Shots sent to Tesseract | Disagreement only | + CNN, 30M training shots, correlated base | + CNN, 60M, plain base | + CNN, 100M, plain base |
|---:|---:|---:|---:|---:|
| 0.1% | 3,269 | 3,251 | 3,393 | 3,382 |
| 0.5% | 3,102 | 2,962 | 2,879 | 2,845 |
| 1% | 3,073 (57%) | 2,873 (79%) | 2,779 (90%) | **2,770 (91%)** |
| 2% | 3,037 | 2,800 | 2,755 | **2,729 (95%)** |

*Distance 7, simulated, correlated-matching base, 3,590 errors; Tesseract on every shot 2,688.*

The 60M network against disagreement at 1% gives 227 against 521 discordant shots (`p = 2×10⁻²⁷`). A network trained on shuffled labels does worse than disagreement, so the gain comes from what the network learned. The result also held on 2 million fresh shots from a seed no earlier run had touched, and for a second training seed. Across those, the network leaves 6 to 10% fewer errors than disagreement alone at 0.5% to 2% escalation.

The correlated-base 30M model is the one Article 10 is named after. As a decoder it never changed a single answer. As a ranker it closes 79% of the gap at 1%.

Distance 5 tells the same story. With a 100M-shot model, escalating 1% of shots closes 96% of the gap (8,538 errors against 8,451 for Tesseract on all shots). At 5% the result is level with Tesseract within noise.

## Result 3: it carries over to real hardware, with a twist

On real data the picture changes. We used Google's Willow distance-7, 10-round data, with 10,000 test shots and Google's own detector error model for every classical decoder.

From a **plain-matching** base, disagreement still works well. Escalating 5% of shots cuts 275 errors to 110, against 102 for Tesseract on every shot, and the two are not statistically distinguishable (`p = 0.37`).

From a **correlated-matching** base, the stronger starting point, disagreement is weak. At 1% it is no better than random (`p = 0.38`). The reason is that on hardware, Tesseract and correlated matching differ on 1.2% to 1.8% of shots, against about 0.1% in simulation. Most of the shots worth escalating fall outside the disagreement set, so the free signal can't find them.

A learned signal recovers most of what was lost. The NTU transformer, fine-tuned on real Willow shots (Article 6), never beat correlated matching as a decoder. But sending Tesseract the 2% of shots where it disagrees with correlated matching (topped up with its least confident shots) gives this:

| Recipe, Willow d7 | Errors in 5,000 validation shots |
|---|---:|
| Correlated matching alone | 87 |
| + Tesseract on the 2% where the two matchers disagree (free) | 79 |
| + Tesseract on the 2% the fine-tuned network flags (eight training runs) | 65 to 72 |
| Tesseract on every shot | 60 |

We spotted the 2% rule on one run's test shots, so this table uses the validation shots, which played no part in choosing it. The network-picked 2% beats correlated matching alone in all eight runs (`p = 0.0001` to `0.01`) and beats the free signal in seven of eight (`p = 0.004` to `0.04`). It closes about 70% of the gap. The zero-shot network, before fine-tuning on Willow data, is useless here. On the test shots it leaves 136 errors at 2%, worse than doing nothing. Training on the hardware is what turns it into a useful referee.

## Result 4: the cascade is cheap, and the network makes it cheaper

Doubtful shots are harder for Tesseract than average ones, so escalating 1% of shots costs more than 1% of a full run. Even so, the savings are large:

| Setting | Recipe | Gap closed | Compute, share of Tesseract on every shot |
|---|---|---:|---:|
| Distance 5, simulated | disagreement, 1% | 62% | 7% |
| Distance 5, simulated | + 10M CNN, 1%, network on CPU | 86% | 27% |
| Distance 7, simulated | disagreement, 1% | 57% | 4.1% |
| Distance 7, simulated | + 60M CNN, 1%, network on GPU | 90% | 3.2% |
| Willow d7 | + fine-tuned transformer, 2%, network on GPU | ~70% | ~13% (107 s against ~800 s per 10,000 shots) |

Two details matter here. First, where the network runs decides whether it pays. On a CPU at distance 5, its forward pass cost more than the escalations it saved. On Chuck's RTX 4060 Ti, the CNN scores a distance-7 shot in about 9 microseconds. Second, at distance 7 the network's picks were *cheaper* for Tesseract than the free signal's picks: 46 ms a shot against 60 ms. The network finds shots that are both more often wrong and quicker to fix, so the learned recipe is cheaper and more accurate at once.

The saving also grows with difficulty. Tesseract costs about 4 ms a shot at distance 5, 15 to 25 ms at distance 7 and much more on hardware data, while matching and a network forward pass barely move. The harder the decoding problem, the more triage is worth.

## What did not work

- **The 10M-shot network at distance 7.** It added nothing on top of disagreement (`p = 0.39` at 1%). From 30M shots up it did. Matching errors are rarer at distance 7, so 10M shots held too few examples to learn from.
- **Training directly on the triage target.** We had Tesseract label 4 million shots and trained a network to predict "correlated matching differs from Tesseract". Only 3,828 of those shots were positives, against about 240,000 free positives in the 100M run, whose labels come from the simulator. It did no better than the models we already had.
- **Very small budgets.** Below about 0.2% escalation, at both simulated distances, the free signal alone is as good or better than any learned ordering.

## Caveats

- **Batch cost, not latency.** All the timings are throughput on stored shots, from one machine and mostly one timing run each. A decoder on a live device has to keep up with the syndrome stream round by round, and nothing here addresses that.
- **One simulated noise model.** SI1000-like noise at one physical error rate and one basis.
- **Small hardware samples.** The Willow numbers rest on 10,000 test and 5,000 validation shots, about ±20 errors at these rates. The learned signal on Willow is a different network (the NTU transformer) from the simulated one (our CNN). We have not checked whether Google's error model was fitted on shots that fall in our test split; if it was, every classical number on Willow is optimistic.
- **Few seeds.** Two seeds for the 60M distance-7 model, eight runs on Willow, one seed elsewhere.

## What we take from it

The question "does a neural decoder beat matching?" got a mostly negative answer in this series, and that answer stands. But a better question was hiding behind it: where should you spend an expensive decoder? There, the answers were positive and consistent across distance 5, distance 7 and real hardware.

A second matcher is a free and surprisingly strong first cut in simulation. A trained network, even one that would never change an answer on its own, ranks shots better than that free signal. On real hardware, where the free signal fades, a network trained on that hardware is what makes triage work. And with the network on a GPU, the combined recipe gets 70% to 96% of the slow decoder's improvement for roughly 3% to 15% of its compute.

That is a narrower role than "neural decoder", and the referee here is still a classical algorithm. The network's job is to decide which shots the referee should look at. The broader lesson for this project is to test a learned model on the job it is actually good at, not only on the one it was trained for. And before calling it a failure, check how well it ranks, not just whether it ever changes an answer.
