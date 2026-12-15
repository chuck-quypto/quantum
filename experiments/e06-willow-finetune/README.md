# E6. Fine-tuning open decoders on real Willow data

> **Under revision (2026-12-15).** The neural-decoder half is in question. The residual CNN was pretrained far below the data scale E5 showed it needs, and the NTU zero-shot result (48.46%, below the majority class) looks like an integration failure (weight loading was not verified). "Sim-to-real ranking shift confirmed" is not supported (p = 0.94 and 0.44). The classical-decoder comparison (Tesseract ahead of correlated matching) stands. See the [consistency review](../../docs/reviews/2026-12-15-consistency-review.md) (C4).

Status: **Complete (12 December 2026).** Classical baselines (`matching`, `correlated_matching`, `belief_matching`, `tesseract`), E5 Residual 3D CNN, and NTU `AlphaQubitV2` (`d7.pth`, 30M params) zero-shot + 3-seed fine-tuning + shuffled control completed on real Google Willow 105Q `d5_at_q4_7/Z/r10` and `d7_at_q6_7/Z/r10` splits.

## Results on Real Google Willow 105Q Data (`r10`, Z basis)

Each split has 50,000 real Willow hardware shots from [Zenodo 13273331](https://zenodo.org/records/13273331) (`google_105Q_surface_code_d3_d5_d7.zip`), partitioned deterministically (`split_seed = 2026`) into **35,000 train / 5,000 val / 10,000 held-out test shots**. All classical decoders use Willow's RL-optimized hardware `.dem` (`decoding_results/correlated_matching_decoder_with_rl_optimized_prior/error_model.dem`).

| Decoder | Willow `d5_at_q4_7/Z/r10` (10k test) | Willow `d7_at_q6_7/Z/r10` (10k test) |
|---|---:|---:|
| Matching (PyMatching) | 4.120% (412) | 2.750% (275) |
| Correlated matching | 2.840% (284, -31.1%) | 1.320% (132, -52.0%) |
| Belief matching (20 BP iters) | 2.820% (282, -31.6%) | 1.420% (142, -48.4%) |
| **Tesseract (`det_beam=15`)** | **2.390%** (239, **-42.0%**) | **1.020%** (102, **-62.9%**) |
| Residual 3D CNN (zero-shot, Willow-`.dem` pretrain) | 4.040% ($p = 0.43$ vs matching) | 2.750% (0 flips) |
| Residual 3D CNN (fine-tuned 35k Willow, 3 seeds) | 4.120%, 4.120%, 4.120% (0 flips) | 2.750%, 2.750%, 2.750% (0 flips) |
| Shuffled-target control (residual CNN) | 4.120% (0 flips) | 2.750% (0 flips) |
| NTU `AlphaQubitV2` (`d7.pth`, zero-shot) | — | 48.460% (4,846 — chance) |
| NTU `AlphaQubitV2` (`d7.pth`, fine-tuned 35k Willow, 3 seeds) | — | 13.320%, 11.720%, 12.910% (mean 12.65%) |
| Shuffled-target control (NTU `d7.pth`) | — | 40.880% (4,088) |

### Key findings

1. **Free classical decoders dominate on real Willow hardware.** Using Willow's experimental `.dem`, correlated matching cuts logical errors by **31% at $d=5$ and 52% at $d=7$** over plain matching, and **Tesseract cuts errors by 42% at $d=5$ and 63% at $d=7$** (`1.020%`).
2. **Fine-tuning a small residual CNN on 35k hardware shots does not rescue it.** With only ~960–1,440 "matching was wrong" training examples in a 35k hardware split, the validation threshold conservatively refuses to flip (`0` flips across all 3 seeds at both $d=5$ and $d=7$), matching the shuffled-target control.
3. **Sim-to-real ranking shift confirmed:** On synthetic SI1000 (E5), belief matching beat correlated matching by 7%. On real Willow $d=7$, correlated matching (`1.320%`) outperformed 20-iter belief matching (`1.420%`).
4. **Fine-tuning NTU `AlphaQubitV2` (`d7.pth`) on 35k real Willow shots learns real signal but stays far behind classical decoders:** Zero-shot sits at chance (`48.46%`). Fine-tuning for 6 epochs on Colab L4 (5.90 CCUs, 2h 8m total across 3 seeds + shuffled control) drops test error to **`11.72%–13.32%`** (vs. `40.88%` shuffled control), confirming real hardware adaptation — yet it remains **4.6× worse than plain matching (`2.75%`) and >12× worse than Tesseract (`1.02%`)** ($p < 10^{-160}$).

## Blocker Audit

| Dependency | Source | Access Status | Notes |
|---|---|---|---|
| **Google Willow QEC dataset** | [Zenodo 13273331](https://zenodo.org/records/13273331) (DOI `10.5281/zenodo.13273331`) | **Open / Ready** | Public experimental surface-code and repetition-code syndrome datasets ($d=3, 5, 7$). ~5.7 GB for the main surface-code set; keep out of git (store in local cache / Colab disk). |
| **Purdue/Columbia Sim2Real benchmark** | [ShayManor/Sim2Real-Decoder-Benchmark](https://github.com/ShayManor/Sim2Real-Decoder-Benchmark) | **Open / Ready** | Open-source evaluation harness and Willow data loaders (`arXiv:2609.04557`). |
| **NTU Foundation Decoder** | [GrahamYan/ntu-decoder](https://github.com/GrahamYan/ntu-decoder) · [HF: Dreamworldsmile/ntu-surface-code-decoder](https://huggingface.co/Dreamworldsmile/ntu-surface-code-decoder) | **Open / Ready** | Pretrained surface-code checkpoints (`surface/d7.pth`, `d11.pth`, ..., `d25.pth`) are publicly downloadable on Hugging Face without gating. `d7.pth` matches Willow's distance-7 surface code directly. |
| **NVIDIA Ising Decoding** | [NVIDIA/ising-decoding](https://github.com/NVIDIA/ising-decoding) · [HF: nvidia/Ising-Decoder-SurfaceCode-1-Accurate](https://huggingface.co/nvidia/Ising-Decoder-SurfaceCode-1-Accurate) | **Gated (manual license click)** | Code is Apache 2.0 on GitHub, but pretrained weights on Hugging Face require accepting the NVIDIA Open Model License Agreement in a logged-in HF account and authenticating with `hf auth login`. |

## Recommended E6 Path

1. **Immediate unblocked track (Colab L4/A100 via CCUs):**
   - Pull the Willow $d=5$ and $d=7$ splits from Zenodo `13273331` onto a Colab GPU runtime.
   - Evaluate zero-shot vs. fine-tuned performance on a held-out Willow split for:
     - Plain matching, correlated matching, belief matching, and Tesseract (classical baselines on the exact same held-out shots).
     - **NTU `d7.pth`** (publicly downloadable right now, zero gating).
     - **Our E5 residual 3D CNN** (trained on simulated SI1000, then fine-tuned on Willow).
2. **Optional gated track (once owner clicks license on HF):**
   - Accept the NVIDIA Open Model License on Hugging Face for `nvidia/Ising-Decoder-SurfaceCode-1-Accurate` and `Fast`, then add them to the same held-out Willow split to directly answer the Purdue/Columbia open question.
