# Fine-tuning a small decoder on real Google Willow data

> **Corrected 15 December 2026.** The classical-decoder results stand. The two neural-decoder conclusions in the first version do not. Our CNN was pretrained on far less data than our own previous experiment showed it needs, so it never learned anything to fine-tune. And the NTU transformer's zero-shot score was worse than a constant guess, which points to a fault in how we fed it data, not to anything about the model; we never checked that our pipeline reproduces its published accuracy. The belief-matching "reversal" is within noise and is withdrawn. The CNN has 1.87M (d=5) and 3.85M (d=7) parameters, not ~486k. See the [consistency review](../../docs/reviews/2026-12-15-consistency-review.md) (C4) and the [code review](../../docs/reviews/2026-12-15-code-review.md) (C3, M8).

*Article 6 of the series. Built from E6 ("Fine-tuning open decoders on real Willow data"). Every decoder is scored on identical held-out hardware shots from Google's public Willow dataset (Zenodo 13273331).*

In our previous experiment on simulated surface codes, a small 3D convolutional neural decoder needed 100 to 300 million shots just to tie correlated matching. It still lost badly to two free, untrained classical decoders: belief matching and Tesseract.

There is an obvious objection to any simulation-only test: **real superconducting hardware does not obey a clean textbook noise model.** Crosstalk, leakage, and drift create correlations that a simulated graph misses. Maybe a small neural decoder outperforms the classical baselines when fine-tuned directly on real quantum hardware data.

We tested that claim on Google's public 105-qubit Willow dataset (`google_105Q_surface_code_d3_d5_d7.zip`, Zenodo 13273331).

## The experimental setup

We took two 10-round Z-basis surface-code memory experiments from Willow: distance 5 (`d5_at_q4_7/Z/r10`) and distance 7 (`d7_at_q6_7/Z/r10`). Each contains **50,000 real hardware shots**, which we split deterministically into:
- **35,000 training shots** (for fine-tuning),
- **5,000 validation shots** (for choosing the flip threshold), and
- **10,000 held-out test shots** (never seen during training or threshold selection).

Every classical decoder used Willow's RL-optimized hardware detector error model (`.dem`) provided in the dataset. We tested two neural decoders on the same 35,000-shot Willow training split:

1. **Our E5 residual 3D CNN** (1.87M parameters at distance 5, 3.85M at distance 7), pretrained on 1–2 million synthetic shots sampled directly from Willow's `.dem`, evaluated **zero-shot** on the 10,000 held-out hardware shots, and then **fine-tuned** on the 35,000 real Willow training shots across three seeds plus a shuffled-target control.
2. **NTU's pretrained `AlphaQubitV2` transformer (`d7.pth`)** (~30M parameters, publicly released on Hugging Face), evaluated **zero-shot** on Willow `d7` and then **fine-tuned** for 6 epochs across three seeds plus a shuffled-target control on a Colab NVIDIA L4 GPU (`5.90` compute units, 2h 8m total).

## The results on real Willow hardware

| Decoder | Willow `d5` (`r10`, 10k test) | Willow `d7` (`r10`, 10k test) |
|---|---:|---:|
| Matching (PyMatching) | 4.120% (412) | 2.750% (275) |
| Correlated matching | 2.840% (284, -31.1%) | 1.320% (132, -52.0%) |
| Belief matching (20 BP iters) | 2.820% (282, -31.6%) | 1.420% (142, -48.4%) |
| **Tesseract (`det_beam=15`)** | **2.390%** (239, **-42.0%**) | **1.020%** (102, **-62.9%**) |
| Residual 3D CNN (zero-shot) | 4.040% (`p = 0.43` vs matching) | 2.750% (0 flips) |
| Residual 3D CNN (fine-tuned, 3 seeds) | 4.120%, 4.120%, 4.120% (0 flips) | 2.750%, 2.750%, 2.750% (0 flips) |
| Shuffled-target control (residual CNN) | 4.120% (0 flips) | 2.750% (0 flips) |
| NTU `AlphaQubitV2` (`d7.pth`, zero-shot), no positive control | — | 48.460% (4,846; worse than a constant guess) |
| NTU `AlphaQubitV2` (`d7.pth`, fine-tuned, 3 seeds), no positive control | — | 13.320%, 11.720%, 12.910% |
| Shuffled-target control (NTU `d7.pth`) | — | 40.880% (4,088; about the majority-class rate) |

With 10,000 test shots per distance the intervals are wide: Tesseract's 1.02% at distance 7 has a 95% interval of roughly 0.84% to 1.24%.

## What holds, and what does not

1. **Free classical decoders do well on real Willow data, given Willow's own error model.** Correlated matching cuts logical errors by **31% at distance 5 and 52% at distance 7** against plain matching, and **Tesseract beats correlated matching at both distances** (`p = 0.0009` at d=5, `p = 0.007` at d=7), reaching `1.020%` at distance 7 with no training. One caveat applies to every classical row: the error model is the "RL-optimised prior" shipped with the dataset, and we have not yet checked whether it was fitted on shots that land in our test split. If it was, all of these numbers are optimistic.
2. **The residual CNN result says nothing about sim-to-real transfer.** It was pretrained on 1 to 2 million synthetic shots. In E5 the same design learned nothing below about 10 million shots on a smaller problem. Zero-shot, it matched plain matching; after fine-tuning on 35,000 hardware shots (only 960 to 1,440 of which are cases where matching was wrong) it never flipped an answer, on any seed, exactly like its shuffled control. That repeats E5's small-data result. Its threshold was also picked on Willow labels, so even "zero-shot" saw some real data.
3. **The NTU transformer result is not interpretable yet.** A published distance-7 decoder scoring 48.5% zero-shot, worse than always guessing the more common answer (about 41%), is the signature of a broken integration: wrong input layout, wrong round count, or weights that did not load. We loaded the checkpoint leniently, printed but did not save the count of missing weights, and substituted our own coordinate mapper. Fine-tuning then took it to 11.7%–13.3%, about what training a large model nearly from scratch on 35,000 shots would give. Until the pipeline reproduces the model's published accuracy on its own simulated data, these rows measure our plumbing, not the model, and "fine-tuning does not rescue it" is not supported.
4. **There is no measurable ranking change between belief matching and correlated matching.** We first called it a reversal. On 10,000 shots the two are 282 against 284 errors at distance 5 (`p = 0.94`) and 142 against 132 at distance 7 (`p = 0.44`). Neither difference is distinguishable from zero.

On real Willow data, given the error model Google ships with it, correlated matching and especially Tesseract are strong, free baselines. Whether a fine-tuned neural decoder can beat them here is still open: we have not yet given one a fair attempt. The next step is the positive control: run the NTU checkpoint on the simulated data it was trained for, through the same pipeline, and confirm it reproduces its published accuracy before trusting anything it says about hardware.
