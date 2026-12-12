# Small neural decoders compared with matching, belief matching and Tesseract on surface codes

*Article 4 of the series. Built from E5 ("The honest small decoder"). Every decoder is evaluated on identical held-out shots with paired McNemar tests, repeated seeds, and a shuffled-label control.*

Neural decoders for quantum error correction have had a strong year. Google's AlphaQubit 2 decodes surface and color codes near optimal accuracy, and Harvard's Cascade matches slow decoders on IBM's bivariate bicycle codes. Both are closed, and both took hundreds of high-end GPU hours. In AlphaQubit 2's case, training also used two to three billion samples.

That leaves a practical question for everyone without a frontier cluster: **what can a small, open neural decoder actually do on a desktop GPU, measured against fair classical baselines?**

## The setup and the fairness rules

We simulated rotated surface-code memory experiments in Stim under superconducting-inspired SI1000 circuit noise (`p = 0.003`, Z basis, rounds equal to distance).

Instead of asking a small network to decode raw syndromes from scratch, we built a **residual 3D convolutional network** (~175,000 parameters at distance 3; ~486,000 parameters at distance 5). It sees the detection events as a space-time volume alongside what minimum-weight perfect matching (PyMatching) predicted, and outputs the probability that matching was wrong. A flip threshold chosen on validation shots decides when to override matching.

Every run followed four strict rules:
1. **Identical held-out shots:** every decoder is scored on the exact same 2,000,000 test shots (`seed = 2000`), never seen during training or threshold selection.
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

To see whether data or model capacity was the bottleneck, we ran a distance-5 data-scaling curve from 3 million to 300 million shots (bit-packed to 25 bytes/shot so 300 million shots fit in ~8 GB RAM):

| Training shots | Residual 3D CNN | vs plain matching | vs correlated matching (0.522%) | Train time |
|---:|---:|---|---|---:|
| 3M | 0.606% | 1% worse | worse | 20 min (CPU) |
| 10M | 0.588% | 2% better | worse | 13 min (4060 Ti) |
| 30M | 0.565% | 6% better | worse | 3.3 h (CPU) |
| 100M | 0.529% | 12% better | tie (`p = 0.11`) | 11.3 h (CPU) |
| 300M | **0.520%** | **13% better** | **tie (`p = 0.52`)** | 32.2 h (CPU) |

More data took the model from useless to level with correlated matching. Tripling the data from 100M to 300M, however, only moved the gain over plain matching from 12% to 13%. The curve is flattening.

We then reran the 100M-shot point with **three seeds plus a shuffled-target control** at 100 million bit-packed shots on the RTX 4060 Ti (~1.8 hours per run) to rule out a lucky seed:
- **Model seeds 0, 1, 2:** `0.536%`, `0.530%`, `0.530%` (~10–11% fewer errors than plain matching's `0.595%`, just shy of correlated matching's `0.523%`).
- **Shuffled-target control:** `0.595%` (0.0000 flips, exact tie with matching, `p = 1.0`).

## Belief matching and Tesseract on the same distance-5 test shots

It would be tempting here to widen the CNN, train for another 50 GPU hours, and try to get below correlated matching's `0.522%`. Before doing that, we tested two stronger **free, untrained** classical decoders, **belief matching** and Google's **Tesseract**, on the **exact same 2,000,000 held-out distance-5 shots**:

| Decoder | Logical error (2M shots) | vs plain matching | vs correlated matching | Decode time (2M) |
|---|---:|---|---|---:|
| Matching (PyMatching) | 0.600% (12,010) | baseline | worse | 2.9 s |
| Correlated matching | 0.522% (10,449) | -13.0% | baseline | 7.7 s |
| *300M-shot 3D CNN (trained)* | *0.520%* | *-13.3%* | *tie (`p = 0.52`)* | *32.2 h train* |
| **Belief matching** (20 BP iters) | **0.485%** (9,704) | **-19.2%** (`p = 1.3e-189`) | **-7.1%** (`p = 2.9e-27`) | 298.1 s |
| **Tesseract** (`det_beam=15`) | **0.423%** (8,451) | **-29.6%** (`p < 1e-300`) | **-19.1%** (`p = 1.3e-195`) | 796.2 s |

**Tesseract cuts logical errors by nearly 30% over plain matching and 19% over correlated matching with zero training.** Belief matching beats correlated matching and our 300M-shot CNN by 7%.

## Conclusions and next experiment

A laptop-scale neural decoder *can* beat plain matching, cleanly at distance 3 and by 10–13% at distance 5 once you feed it 100–300 million shots. It can even tie correlated matching.

What it **cannot** do on simulated circuit noise is beat the best free classical decoders. Even a 1–2% gain over correlated matching from a larger CNN would still leave it behind belief matching (0.485%) and Tesseract (0.423%).

The real open question for small learned decoders is **real hardware**, where the physical noise departs from the SI1000 model. Our next experiment (E6) fine-tunes open decoders on Google's public Willow datasets. On simulated SI1000 noise at distance 5, with an exact detector error model, untrained Tesseract and belief matching both beat every small CNN we trained.
