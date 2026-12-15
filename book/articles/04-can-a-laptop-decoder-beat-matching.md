# Small neural decoders compared with matching, belief matching and Tesseract on surface codes

*Article 4 of the series. Built from E5 ("The honest small decoder"). Decoders are compared on identical held-out shots with paired McNemar tests, and every model has a shuffled-label control. Corrected 15 December 2026: the noise model is described accurately, the distance-5 comparison with correlated matching is stated with its seed caveat, and the three-seed check is flagged as using a different test set. See the [consistency review](../../docs/reviews/2026-12-15-consistency-review.md) (M1, M2) and the [code review](../../docs/reviews/2026-12-15-code-review.md) (H4, H5).*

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

So the fair summary at distance 5 is: **about 2% behind correlated matching at 100 million shots, and level with it at 300 million on a single seed.** The seed-to-seed spread is as large as the 300M gap, so "level" is the most the data allows.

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

## Conclusions and next experiment

A laptop-scale neural decoder *can* beat plain matching, cleanly at distance 3 and by 10–13% at distance 5 once you feed it 100–300 million shots. At distance 5 it gets to within about 2% of correlated matching, and on one seed at 300 million shots it is level.

What it **cannot** do on simulated circuit noise is beat the best free classical decoders. Even a 1–2% gain over correlated matching from a larger CNN would still leave it behind belief matching (0.485%) and Tesseract (0.423%).

On simulated noise at distance 5, with an exact detector error model, untrained Tesseract and belief matching both beat every small CNN we trained. Our next experiment (E6) took the comparison to Google's public Willow data, where the classical ranking held. The open question we now find more interesting is speed: Tesseract is about 100 times slower than correlated matching, so a cheap signal, learned or not, that picks out the few shots worth sending to the slow decoder could keep most of its accuracy at a fraction of its cost.
