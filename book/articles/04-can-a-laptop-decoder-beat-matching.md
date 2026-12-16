# Small neural decoders compared with matching, belief matching and Tesseract on surface codes

*Article 4 of the series. Built from E5 ("The honest small decoder"). Decoders are compared on identical held-out shots with paired McNemar tests, and every model has a shuffled-label control. Corrected 15 December 2026: the noise model is described accurately, the distance-5 comparison with correlated matching is stated with its seed caveat, and the three-seed check is flagged as using a different test set. See the [consistency review](../../docs/reviews/2026-12-15-consistency-review.md) (M1, M2) and the [code review](../../docs/reviews/2026-12-15-code-review.md) (H4, H5). Updated the same day with seeded reruns, distance 7 and the triage study. Corrected 16 December 2026: the distance-7 statements that the network "barely learns" and "adds nothing" to triage were based on the flip test and a 10M-shot model; [article 10](10-a-decoder-that-never-flips.md) shows that the 30M to 100M distance-7 models rank shots well and beat the free triage signal.*

Neural decoders for quantum error correction have had a strong year. Google's AlphaQubit 2 decodes surface and color codes near optimal accuracy, and Harvard's Cascade matches slow decoders on IBM's bivariate bicycle codes. Both are closed, and both took hundreds of high-end GPU hours. In AlphaQubit 2's case, training also used two to three billion samples.

That leaves a practical question for everyone without a frontier cluster: **what can a small, open neural decoder actually do on a desktop GPU, measured against fair classical baselines?**

## The setup and the fairness rules

We simulated rotated surface-code memory experiments in Stim under an SI1000-like circuit noise model (`p = 0.003`, Z basis, rounds equal to distance). It follows the superconducting-inspired SI1000 convention for two-qubit gates, resets and measurements, but applies the full p after single-qubit gates (SI1000 uses p/10) and leaves out SI1000's idle noise during measurement, so our absolute error rates are not comparable with published SI1000 numbers. The comparisons between decoders are unaffected, since every decoder sees the same shots.

Instead of asking a small network to decode raw syndromes from scratch, we built a **residual 3D convolutional network** (~175,000 parameters at distance 3; ~486,000 parameters at distance 5). It sees the detection events as a space-time volume alongside what minimum-weight perfect matching (PyMatching) predicted, and outputs the probability that matching was wrong. A flip threshold chosen on validation shots decides when to override matching.

Every run followed four strict rules:
1. **Identical held-out shots:** decoders are compared on the same 2,000,000 test shots (`seed = 2000`), never seen during training or threshold selection. One exception, noted below: the three-seed check ran on a machine whose test set came out slightly different, so it is compared only within itself.
2. **Paired statistics:** exact McNemar tests on per-shot disagreements, not side-by-side error bars.
3. **A control that must fail:** a model trained on shuffled targets must not beat matching.
4. **Full cost accounting:** training shots, wall time, and hardware are logged to the cost ledger.

## Distance-3 results for the residual CNN and matching decoders

At distance 3 (10 million training shots, 3 seeds, 15 minutes total on an RTX 4060 Ti), the small residual CNN beats both plain matching and correlated matching cleanly:

| Decoder | Logical error (2M shots) |
|---|---:|
| Matching (PyMatching) | 1.247% |
| Correlated matching | 1.281% |
| **Residual 3D CNN (3 seeds)** | **1.158%, 1.159%, 1.160%** |
| Shuffled-target control | 1.247% (0 flips) |

Across all three seeds, the model cuts logical errors by **about 7%** (fixing 2,834 matching errors while introducing 1,055 on seed 0, `p < 1e-100`). The shuffled control never flips a shot.

These first runs had a reproducibility hole: the network's initial weights were not seeded. We fixed that and reran distance 3 in two new settings, with three seeds and a control each. The result held:

| Setting (10M training shots) | Matching | Correlated matching | Model, seeds 0 / 1 / 2 | Control |
|---|---:|---:|---:|---:|
| X basis, p = 0.003 | 1.257% | 1.296% | **1.171% / 1.174% / 1.169%** | 1.257% |
| Z basis, p = 0.002 | 0.558% | 0.565% | **0.516% / 0.515% / 0.513%** | 0.558% |

The model beats both matchers by 7 to 8% in each, the seeds agree to within 0.005 points, and the controls flip nothing. In all three distance-3 settings, correlated matching is slightly *worse* than plain matching; at distance 3, plain matching is the baseline to beat.

## Distance-5 results and training-data scaling

The same 10-million-shot budget helps far less at distance 5. The model improves on plain matching by 2% (`0.588%` vs. `0.600%`) and loses badly to correlated matching (`0.522%`).

To see whether data or model capacity was the bottleneck, we ran a distance-5 data-scaling curve from 3 million to 300 million shots (bit-packed to about 17 bytes a shot so 300 million shots fit in ~8 GB RAM):

| Training shots | Residual 3D CNN | vs plain matching | vs correlated matching (0.522%) | Train time |
|---:|---:|---|---|---:|
| 3M | 0.606% | 1% worse | worse | 20 min (CPU) |
| 10M | 0.588% | 2% better | worse | 13 min (4060 Ti) |
| 30M | 0.565% | 6% better | worse | 3.3 h (CPU) |
| 100M | 0.529% | 12% better | tie (`p = 0.11`) | 11.3 h (CPU) |
| 300M | **0.520%** | **13% better** | **tie (`p = 0.52`)** | 32.2 h (CPU) |

Each row is one seed, and only the 10M row has a shuffled control. More data took the model from useless to roughly level with correlated matching. Tripling the data from 100M to 300M, however, only moved the gain over plain matching from 12% to 13%. The curve is flattening.

We then reran the 100M-shot point with **three seeds plus a shuffled-target control** at 100 million bit-packed shots on the RTX 4060 Ti (~1.8 hours per run) to rule out a lucky seed:
- **Model seeds 0, 1, 2:** `0.536%`, `0.530%`, `0.530%`, about 10–11% fewer errors than plain matching's `0.595%`. Against correlated matching's `0.523%`, seed 0 is significantly worse (`p = 0.0004`), seed 2 marginally worse (`p = 0.048`) and seed 1 level (`p = 0.058`).
- **Shuffled-target control:** `0.595%` (0.0000 flips, exact tie with matching, `p = 1.0`).

A fourth 100M model, trained later with seeded weights on the same test shots as every other table, scored `0.538%`, again significantly behind correlated matching (`p = 8e-5`). So the fair summary at distance 5 is: **about 2% behind correlated matching at 100 million shots, and level with it at 300 million on a single seed.** The seed-to-seed spread is as large as the 300M gap, so "level" is the most the data allows.

One caution about this check: plain matching scores `0.595%` here but `0.600%` in every other table, although the test seed is the same. This run used a different machine and software build, and we did not record versions or a hash of the test set, so the cause cannot be recovered. The comparisons inside this check are paired and valid; comparing its numbers with the other tables is not.

## Belief matching and Tesseract on the same distance-5 test shots

It would be tempting here to widen the CNN, train for another 50 GPU hours, and try to get below correlated matching's `0.522%`. Before doing that, we tested two stronger **free, untrained** classical decoders, **belief matching** and Google's **Tesseract**, on the **exact same 2,000,000 held-out distance-5 shots**:

| Decoder | Logical error (2M shots) | vs plain matching | vs correlated matching | Decode time (2M) |
|---|---:|---|---|---:|
| Matching (PyMatching) | 0.600% (12,010) | baseline | worse | 2.9 s |
| Correlated matching | 0.522% (10,449) | -13.0% | baseline | 7.7 s |
| *300M-shot 3D CNN (trained, one seed)* | *0.520%* | *-13.4%* | *tie (`p = 0.52`)* | *32.2 h train* |
| **Belief matching** (20 BP iters) | **0.485%** (9,704) | **-19.2%** (`p = 1.3e-189`) | **-7.1%** (`p = 2.9e-27`) | 298.1 s |
| **Tesseract** (`det_beam=15`) | **0.423%** (8,451) | **-29.6%** (`p < 1e-300`) | **-19.1%** (`p = 1.3e-195`) | 796.2 s |

**Tesseract cuts logical errors by nearly 30% over plain matching and 19% over correlated matching with zero training.** Belief matching beats correlated matching and our 300M-shot CNN by 7%.

At distance 7 (2 million held-out shots), Tesseract again leads: 0.134% against 0.180% for correlated matching, 25% fewer errors. Belief matching does not help there (0.180%, `p = 0.76`), and five times as many belief-propagation iterations do not change that (on 300,000 shots: 526 errors at 20 iterations, 529 at 100, 522 for correlated matching). Why it helps at distance 5 and not at 7 is not explained.

The network itself barely learns at distance 7. Trained on 30 million shots, it changes matching's answer on 0.01% of shots and scores 0.242% against plain matching's 0.244% (1% better, `p = 0.014`), far behind correlated matching's 0.180%. Doubling to 60 million shots moves it only to 0.241% (1.4% better than plain matching, `p = 6e-7`), still far behind. Positive examples are rarer at distance 7 (matching is wrong on 0.24% of shots, against 0.60% at distance 5) and the input is larger, so the distance-5 scaling curve suggests it needs many more shots. (16 December: it does not. At 100 million shots it scores 0.242%. The reason is that a flip only pays when more than half the flipped shots are errors, a bar this network never clears at distance 7 although it ranks shots well; see [article 10](10-a-decoder-that-never-flips.md).)

## Using the slow decoder only where it matters

Tesseract's accuracy comes at a price: 417 seconds for 2 million distance-5 shots on 20 CPU workers, against 6.4 seconds for correlated matching. So we asked a different question of the same network: instead of correcting matching, can it pick out the few shots worth sending to Tesseract?

Every shot is decoded by correlated matching; the top fraction, ranked by some signal, get Tesseract's answer instead. On the same 2 million distance-5 shots (the gap from correlated matching's 10,449 errors to Tesseract's 8,451 is 1,998):

| Shots escalated | Random | Plain and correlated matching disagree (free) | Network score on top of disagreement, 10M model | Same, 100M model |
|---:|---:|---:|---:|---:|
| 1% | 10,410 | 9,212 (62% of the gap) | 8,728 (86%) | **8,538 (96%)** |
| 5% | 10,320 | 8,964 (74%) | 8,509 (97%) | 8,453 (100%) |

Two things stand out. First, **a signal that costs nothing works well**: send the 1% of shots on which plain and correlated matching disagree, and you get 62% of Tesseract's improvement for about 7% of its compute. Second, **the trained network earns its keep here, where it could not as a decoder**: ordering the doubtful shots by its score closes 86% to 96% of the gap at the same 1%, a significant gain over the free signal (`p = 1e-32` for the 10M model). The catch is cost on a CPU: the network's forward pass then costs more than the escalations it saves (27% of Tesseract's compute against 7%). On a GPU that pass would be nearly free, but we have not measured it.

At distance 7 the free signal still works (57% of the gap at 1%), but the network trained on 10 million distance-7 shots adds nothing on top of it (`p = 0.39` at 1%), consistent with how little that network learned. With more data it does carry over: the 30M, 60M and 100M distance-7 networks beat the free signal by 6 to 10% at 0.5 to 2% escalation, on two seeds and two test sets ([article 10](10-a-decoder-that-never-flips.md)). The free signal also works on Willow hardware data, where escalating 5% of shots from plain matching brought errors from 275 to 110, against 102 for Tesseract on every shot. Details are in [E5b](../../experiments/e05-honest-small-decoder/TRIAGE.md).

## Conclusions

A laptop-scale neural decoder *can* beat plain matching: by 7 to 8% at distance 3 in every setting we tried, and by 10 to 13% at distance 5 once you feed it 100 to 300 million shots. At distance 5 it gets to within about 2% of correlated matching, and on one seed at 300 million shots it is level.

What it **cannot** do on simulated circuit noise is beat the best free classical decoders. Even a 1–2% gain over correlated matching from a larger CNN would still leave it behind belief matching (0.485%) and Tesseract (0.423%).

Where a small network did prove useful is as a triage signal: deciding which few shots deserve the slow, accurate decoder. At distance 5, combined with a free disagreement signal, it gets nearly all of Tesseract's accuracy while sending only 1% of shots to Tesseract. At distance 7 the 10M-shot network added nothing, but networks trained on 30M shots and more do, and they make triage cheaper too ([article 10](10-a-decoder-that-never-flips.md)). Whether that saves compute depends on running the network somewhere cheap. Article 6 takes the decoders to Google's real Willow data.
