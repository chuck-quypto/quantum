# E6. Fine-tuning open decoders on real Willow data

> **Corrected 15 December 2026.** The classical-decoder comparison stands. The neural-decoder half does not test what it first claimed. The residual CNN was pretrained on 1 to 2 million synthetic shots, far below the 10 million or more that E5 showed it needs, so fine-tuning an untrained model and getting zero flips says nothing about sim-to-real transfer. NTU's published distance-7 decoder scored 48.46% zero-shot, worse than predicting the majority class (about 41%, which is also where its shuffled control lands). That is the signature of a broken integration: the checkpoint is loaded with `strict=False`, the missing and unexpected key counts were printed but not saved, and the coordinate mapper is our own substitute. No positive control (the checkpoint on the simulated data it was trained for) was run. Until one passes, the NTU rows measure a transformer relearning decoding from 35,000 shots through a possibly scrambled input. "Sim-to-real ranking shift confirmed" is also withdrawn: belief matching against correlated matching is 282 against 284 errors at d=5 (p = 0.94) and 142 against 132 at d=7 (p = 0.44). See the [consistency review](../../docs/reviews/2026-12-15-consistency-review.md) (C4), the [code review](../../docs/reviews/2026-12-15-code-review.md) (C3, M8) and the [direction review](../../docs/reviews/2026-12-15-direction.md) (section 2.2).

Status: **Classical half complete. Neural half under re-test.** Classical baselines (`matching`, `correlated_matching`, `belief_matching`, `tesseract`), the E5 residual 3D CNN, and NTU `AlphaQubitV2` (`d7.pth`, 30M parameters) zero-shot, three-seed fine-tuning and a shuffled control, all on real Google Willow 105Q `d5_at_q4_7/Z/r10` and `d7_at_q6_7/Z/r10` splits. Ran 12 December 2026.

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
| NTU `AlphaQubitV2` (`d7.pth`, zero-shot), no positive control | — | 48.460% (4,846; worse than a constant guess) |
| NTU `AlphaQubitV2` (`d7.pth`, fine-tuned 35k Willow, 3 seeds), no positive control | — | 13.320%, 11.720%, 12.910% (mean 12.65%) |
| Shuffled-target control (NTU `d7.pth`) | — | 40.880% (4,088; about the majority-class rate) |

Ten thousand test shots per distance give wide intervals: Tesseract at d=7 is 1.02% with a 95% interval of about 0.84% to 1.24%. The residual CNN has 1,868,433 parameters at d=5 and 3,850,897 at d=7.

### What stands

1. **Free classical decoders do well on real Willow data, given Willow's own error model.** Correlated matching cuts logical errors by 31% at d=5 and 52% at d=7 against plain matching. Tesseract beats correlated matching at both distances (p = 0.0009 at d=5, 0.007 at d=7), reaching 1.02% at d=7.
2. **Caveat on all classical rows:** every decoder uses Google's "RL-optimised prior" error model shipped with the dataset. If that prior was fitted on shots that fall in our test split, all the classical numbers are optimistic. This has not been checked against the dataset's documentation yet.

### What does not, yet

- **Residual CNN.** Zero-shot it is indistinguishable from matching at d=5 (p = 0.43) and makes no flips at d=7. Fine-tuned on 35,000 shots (about 960 to 1,440 examples where matching was wrong) it never flips, on every seed, exactly like its shuffled control, so the control cannot fail and shows nothing. The "zero-shot" threshold was chosen using real Willow validation labels. This repeats E5's small-data result; it is not evidence about sim-to-real transfer.
- **NTU `d7.pth`.** Not interpretable until a positive control passes (see the banner). The fine-tuned 11.7% to 13.3% is what training a large model nearly from scratch on 35,000 shots would give.
- **Belief matching against correlated matching.** Not distinguishable on 10,000 shots at either distance.

### Re-test plan

Workstream W3 of the [direction review](../../docs/reviews/2026-12-15-direction.md): reproduce `d7.pth`'s published logical error on NTU's own simulated data with zero non-buffer missing or unexpected keys (written to the result file); push the same simulated shots through our Willow mapper to find out whether the mapper is the defect; only then rerun zero-shot and fine-tuning on Willow. If the positive control does not reproduce within two hours, the NTU rows are withdrawn.

## Blocker Audit

| Dependency | Source | Access Status | Notes |
|---|---|---|---|
| **Google Willow QEC dataset** | [Zenodo 13273331](https://zenodo.org/records/13273331) (DOI `10.5281/zenodo.13273331`) | **Open / Ready** | Public experimental surface-code and repetition-code syndrome datasets ($d=3, 5, 7$). ~5.7 GB for the main surface-code set; keep out of git (store in local cache / Colab disk). |
| **Purdue/Columbia Sim2Real benchmark** | [ShayManor/Sim2Real-Decoder-Benchmark](https://github.com/ShayManor/Sim2Real-Decoder-Benchmark) | **Open / Ready** | Open-source evaluation harness and Willow data loaders (`arXiv:2609.04557`). |
| **NTU Foundation Decoder** | [GrahamYan/ntu-decoder](https://github.com/GrahamYan/ntu-decoder) · [HF: Dreamworldsmile/ntu-surface-code-decoder](https://huggingface.co/Dreamworldsmile/ntu-surface-code-decoder) | **Open / Ready** | Pretrained surface-code checkpoints (`surface/d7.pth`, `d11.pth`, ..., `d25.pth`) are publicly downloadable on Hugging Face without gating. `d7.pth` matches Willow's distance-7 surface code directly. |
| **NVIDIA Ising Decoding** | [NVIDIA/ising-decoding](https://github.com/NVIDIA/ising-decoding) · [HF: nvidia/Ising-Decoder-SurfaceCode-1-Accurate](https://huggingface.co/nvidia/Ising-Decoder-SurfaceCode-1-Accurate) | **Gated (manual license click)** | Code is Apache 2.0 on GitHub, but pretrained weights on Hugging Face require accepting the NVIDIA Open Model License Agreement in a logged-in HF account and authenticating with `hf auth login`. |

## Run it

Needs the `ml` extra plus `beliefmatching` and `tesseract-decoder`, which are not yet declared in `pyproject.toml`, and the Willow zip from Zenodo 13273331 extracted outside git. The NTU path runs on a Colab GPU through `colab_ntu_d7.ipynb`; it clones an unpinned third-party repository and loads the checkpoint with `weights_only=False`, so pin both before relying on it.

```
uv sync --extra ml
uv pip install beliefmatching tesseract-decoder
uv run python experiments/e06-willow-finetune/baselines.py --folder path/to/d7_at_q6_7/Z/r10
uv run python experiments/e06-willow-finetune/finetune_residual.py --folder path/to/d7_at_q6_7/Z/r10
uv run python experiments/e06-willow-finetune/finetune_ntu.py --folder path/to/d7_at_q6_7/Z/r10
```
