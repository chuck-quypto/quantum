# Fine-tuning a small decoder on real Google Willow data

> **Under revision (2026-12-15).** The conclusions about the CNN and the NTU transformer are in question: the CNN was never trained to a useful state before fine-tuning, and the NTU zero-shot result looks like an integration failure. The belief-matching vs correlated-matching "reversal" is within noise. The CNN has 1.87M (d=5) and 3.85M (d=7) parameters, not ~486k. The classical-decoder results stand. See the [consistency review](../../docs/reviews/2026-12-15-consistency-review.md) (C4).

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

1. **Our E5 residual 3D CNN** (~486k parameters), pretrained on 1–2 million synthetic shots sampled directly from Willow's `.dem`, evaluated **zero-shot** on the 10,000 held-out hardware shots, and then **fine-tuned** on the 35,000 real Willow training shots across three seeds plus a shuffled-target control.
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
| NTU `AlphaQubitV2` (`d7.pth`, zero-shot) | — | 48.460% (4,846 — chance) |
| NTU `AlphaQubitV2` (`d7.pth`, fine-tuned, 3 seeds) | — | 13.320%, 11.720%, 12.910% |
| Shuffled-target control (NTU `d7.pth`) | — | 40.880% (4,088) |

## Classical decoders, fine-tuning data size, and ranking shifts on hardware

1. **Free classical decoders dominate on real Willow data.** Once you hand them Willow's hardware `.dem`, correlated matching cuts logical errors by **31% at distance 5 and 52% at distance 7** over plain matching. **Tesseract cuts errors by 42% at distance 5 and 63% at distance 7**, reaching `1.020%` with zero neural training.
2. **35,000 hardware shots was not enough to fine-tune a small residual CNN.** Plain matching only errs on 2.75% to 4.12% of shots, which leaves just **960 to 1,440 positive error examples** in the 35,000-shot training split. Across all three seeds at both distances, the validation-selected threshold produced `0` flips, identical to the shuffled-target control, so the fine-tuned CNN reproduced plain matching exactly.
3. **The ranking of belief matching and correlated matching reversed on hardware at distance 7.** On synthetic SI1000 noise at distance 5, belief matching beat correlated matching by 7%. On real Willow distance 5, belief matching still edged out correlated matching (`2.820%` vs `2.840%`). On real Willow distance 7, **correlated matching (`1.320%`) outperformed 20-iteration belief matching (`1.420%`)**. Distance and noise source change together in this comparison, so it does not isolate the cause of the reversal.
4. **Fine-tuning a 30M-parameter pretrained transformer (`d7.pth`) learns real hardware signal, but stays far behind classical decoders.** Zero-shot `d7.pth` scored `48.460%` (chance). Unlike the residual CNN, fine-tuning on 35,000 real Willow shots clearly adapted to the hardware — dropping test error to `13.320%`, `11.720%`, and `12.910%` across three seeds (mean `12.65%`), well below its `40.880%` shuffled-target control. Even so, it remained **4.6× worse than plain matching (`2.750%`) and more than 12× worse than Tesseract (`1.020%`, `p < 1e-160`)**.

On real Willow data, the hardware `.dem` paired with correlated matching or Tesseract beat every neural variant we tested — both a small residual 3D CNN and a 30M-parameter pretrained transformer fine-tuned on 35,000 real hardware shots.
