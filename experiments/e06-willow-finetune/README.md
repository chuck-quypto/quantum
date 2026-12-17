# E6. Fine-tuning open decoders on real Willow data

> **Corrected 15 December 2026, NTU rows re-run the same day.** The classical-decoder comparison stands. The residual CNN was pretrained far below the data scale E5 showed it needs, so its rows say nothing about sim-to-real transfer. The first NTU rows (48.46% zero-shot, 11.7% to 13.3% fine-tuned) came from a broken input layout and are withdrawn; see "NTU decoder: positive control and re-run" below. "Sim-to-real ranking shift confirmed" is also withdrawn: belief matching against correlated matching is 282 against 284 errors at d=5 (p = 0.94) and 142 against 132 at d=7 (p = 0.44). See the [consistency review](../../docs/reviews/2026-12-15-consistency-review.md) (C4), the [code review](../../docs/reviews/2026-12-15-code-review.md) (C3, M8) and the [direction review](../../docs/reviews/2026-12-15-direction.md) (section 2.2, W3).

Status: **Classical half complete. NTU half re-run with a positive control (15 December 2026), then extended (16-17 December): longer training, synthetic and extra real data do not make the fine-tuned NTU decoder beat correlated matching, but as a triage signal it recovers about 70% of Tesseract's gain while sending 2% of shots to Tesseract. Residual CNN rows not re-run.** Classical baselines (`matching`, `correlated_matching`, `belief_matching`, `tesseract`), the E5 residual 3D CNN, and NTU `AlphaQubitV2` (`d7.pth`, 30M parameters) zero-shot, three-seed fine-tuning and a shuffled control, all on real Google Willow 105Q `d5_at_q4_7/Z/r10` and `d7_at_q6_7/Z/r10` splits. Ran 12 December 2026.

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
| NTU `AlphaQubitV2` (`d7.pth`, zero-shot, fixed layout) | — | 5.160% (516; worse than matching, p = 3e-24) |
| NTU `AlphaQubitV2` (`d7.pth`, fine-tuned on r10 train + r13, 3 seeds, fixed layout) | — | 1.530%, 1.550%, 1.530% (153, 155, 153; mean 1.54%) |
| Shuffled-label control (NTU, same training) | — | training never left 40.3% validation error; best-on-validation kept the pretrained model (5.160%) |
| ~~NTU first run (broken layout): zero-shot / fine-tuned / shuffled~~ | — | ~~48.46% / 11.72–13.32% / 40.88%~~ withdrawn |

Ten thousand test shots per distance give wide intervals: Tesseract at d=7 is 1.02% with a 95% interval of about 0.84% to 1.24%. The residual CNN has 1,868,433 parameters at d=5 and 3,850,897 at d=7.

### What stands

1. **Free classical decoders do well on real Willow data, given Willow's own error model.** Correlated matching cuts logical errors by 31% at d=5 and 52% at d=7 against plain matching. Tesseract beats correlated matching at both distances (p = 0.0009 at d=5, 0.007 at d=7), reaching 1.02% at d=7.
2. **Caveat on all classical rows:** every decoder uses Google's "RL-optimised prior" error model shipped with the dataset. If that prior was fitted on shots that fall in our test split, all the classical numbers are optimistic. This has not been checked against the dataset's documentation yet.

### What does not, yet

- **Residual CNN.** Zero-shot it is indistinguishable from matching at d=5 (p = 0.43) and makes no flips at d=7. Fine-tuned on 35,000 shots (about 960 to 1,440 examples where matching was wrong) it never flips, on every seed, exactly like its shuffled control, so the control cannot fail and shows nothing. The "zero-shot" threshold was chosen using real Willow validation labels. This repeats E5's small-data result; it is not evidence about sim-to-real transfer.
- **NTU `d7.pth`.** Now interpretable; see the next section. Fine-tuned it beats plain matching clearly but does not beat correlated matching or Tesseract.
- **Belief matching against correlated matching.** Not distinguishable on 10,000 shots at either distance.

## NTU decoder: positive control and re-run (15 December 2026)

Workstream W3 of the [direction review](../../docs/reviews/2026-12-15-direction.md). Code: `ntu_layout.py`, `ntu_model.py`, `ntu_controls.py`, `finetune_ntu.py`, `colab_finetune.sh`. Upstream NTU code pinned at commit `9048933`; checkpoint `d7.pth` sha256 `b471a07e…324b13`. Every run loads all 117 learnable tensors (0 non-buffer missing or unexpected keys, recorded in each result file).

**What was wrong.** NTU's `FullMapper` assumes Stim's generated layout: each detector sits on its measure qubit, and the Z stabilizers are the positions that carry a final-round detector. Willow's circuit files put the final-round detectors on neighbouring data qubits, and its grid is turned 45 degrees and scaled. Fed Willow coordinates, the old mapper found 24 "Z" positions that were data qubits, 48 "X" positions that were every real stabilizer, and 11 time layers. The fix locates each detector by the measure qubit it reads, finds the one rigid map that takes Willow's stabilizer layout onto Stim's with types preserved (the other candidate decodes at 38% with matching, the chosen one at 0.28%), and permutes Willow's detector columns into Stim's order. The upstream mapper is then used unchanged.

**Positive control** (`results/e06/ntu-positive-control*.json`, RTX 4060 Ti):

| Data | Shots | Matching | Correlated matching | NTU |
|---|---:|---:|---:|---:|
| Stim d=7, 7 rounds, p = 0.003 (its training setup) | 200,000 | 0.140% | 0.073% | **0.057%** |
| Stim d=7, 7 rounds, p = 0.005 | 200,000 | 1.031% | 0.584% | **0.458%** |
| Stim d=7, 10 rounds, p = 0.003 | 30,000 | 0.187% | **0.077%** | 0.167% |
| Stim d=7, 10 rounds, p = 0.005 | 30,000 | 1.527% | **0.870%** | 1.050% |
| Willow's own SI1000 circuit, simulated, old layout | 50,000 | 0.032% | 0.016% | 34.9% |
| Willow's own SI1000 circuit, simulated, fixed layout | 50,000 | 0.032% | **0.016%** | 0.170% |

On its training setup the checkpoint beats correlated matching (paired p = 0.002 and 9e-19), so the checkpoint and our loading work. The old layout scrambles it; the fixed one does not. Two things still cost it accuracy: running 10 rounds instead of the 7 it was trained on (it falls behind correlated matching, p = 4e-5 and 0.002, though it still beats plain matching at p = 0.005), and something else about Willow's circuit (gate schedule or noise model; not separated), where it makes 5 times matching's errors.

**Re-run on real Willow d=7 r10** (`results/e06/willow-r10-ntu-d7-z-r10-fixed.json`, Colab L4, 7.79 compute units). Same 35,000 / 5,000 / 10,000 split as above. Training used the 35,000 r10 training shots plus all 50,000 shots of the r13 experiment (85,000 shots; the model handles any round count, r01 cannot be pooled because a one-round run has no X-stabilizer detectors). Three epochs, learning rate 2e-5, batch 64, epoch 0 included in best-on-validation selection.

- Zero-shot: 5.16%, about twice plain matching (2.75%). It is no longer at chance.
- Fine-tuned, three seeds: 1.53%, 1.55%, 1.53%. Each beats plain matching (p < 1e-12) and each is behind correlated matching (1.32%), but not significantly on 10,000 shots (p = 0.13, 0.08, 0.12). Tesseract's 1.02% is lower still; it was not paired with these runs.
- Shuffled-label control: training on shuffled labels sat at 40.3% validation error in every epoch, so selection returned the pretrained model. The control shows the gain needs the real labels; its test row is the zero-shot model, not a trained one.
- Validation error was still falling at epoch 3 for every seed. Fine-tuned weights were not kept. (Followed up in the next section: ten epochs do not help.)

**What this changes.** A published 30M-parameter decoder, fine-tuned for about 36 minutes on 85,000 real shots, gets within a statistically unresolved distance of correlated matching and well ahead of plain matching. It does not beat the free classical decoders that use Google's own error model. The training-data change (r13 added) and the layout fix happened together, so this run does not split the old 12.65% from the new 1.54% between them; the layout fix alone moves zero-shot from 48.46% to 5.16%.

## NTU decoder: longer fine-tuning, more data, and triage (16-17 December 2026)

Question: with more training, does the fine-tuned NTU decoder close the gap to correlated matching on real Willow d=7 r10? Code: `finetune_ntu.py` (now keeps the best weights, the per-shot test and validation logits and the training curve; `--micro-batch` for 8 GB cards; `--dem-shots` for synthetic shots), `paired_eval.py` (paired tests and Tesseract triage from saved logits; `--split val`). Results: `results/e06/long/`. Same 35,000 / 5,000 / 10,000 split, same baselines; Tesseract `det_beam = 15` reproduces 1.02% (102 errors). Every run passed the zero-shot check (5.16%, the positive control of the 15 December run). All runs on Chuck's RTX 4060 Ti (Colab refused L4 sessions all day), batch 64, learning rate 2e-5 with one-cycle schedule, epoch 0 included in best-on-validation selection.

**The decoder alone** (10,000 test shots; *p* is exact McNemar, paired):

| Run | Training data | Epochs | Test error | vs correlated (1.32%) | vs Tesseract (1.02%) | Val error (5,000) |
|---|---|---:|---:|---:|---:|---:|
| `d7-long-s2` | r10 train + r13 (85k real) | 10 | 1.69% (169) | *p* = 0.005 | *p* = 1e-7 | 1.74% |
| `d7-long-s0` | same | 10 | 1.51% (151) | *p* = 0.17 | *p* = 3e-5 | 1.76% |
| `d7-short-s0` | same | 3 | 1.55% (155) | *p* = 0.08 | *p* = 1e-5 | 1.90% |
| `d7-dem300k-s0` | same + 300k synthetic from the r10 RL-prior `.dem` | 3 | 1.57% (157) | *p* = 0.05 | *p* = 2e-6 | 1.66% |
| `d7-dem300k-s1` | same | 3 | 1.41% (141) | *p* = 0.51 | *p* = 7e-4 | 1.76% |
| `d7-short-s1` | r10 train + r13 (85k real) | 3 | 1.62% (162) | *p* = 0.02 | *p* = 1e-6 | 1.82% |
| `d7-real-r30-s0` | r10 train + r13 + r30 (135k real) | 3 | 1.50% (150) | *p* = 0.18 | *p* = 8e-5 | 1.66% |
| `d7-real-r30-s1` | r10 train + r13 + r30 (135k real) | 3 | 1.45% (145) | *p* = 0.33 | *p* = 3e-4 | 1.68% |
| Mean logit of the eight runs above | | | 1.41% (141) | *p* = 0.51 | *p* = 0.001 | 1.72% |

1. **Longer training does not help.** Ten epochs give 1.51% and 1.69% against 1.53-1.55% for three (15 December, and `d7-short-s0` here). Training loss keeps falling (0.28 to 0.13 over ten epochs on seed 2) while validation error flattens after epoch 4 to 9: the network fits the 85,000 shots, not the noise. A 5,000-shot validation set has a standard error of about 0.18 points, the size of the differences between epochs, so best-epoch selection is itself noisy.
2. **Synthetic shots from Willow's own error model do not help measurably.** Paired against the plain 3-epoch run with the same seed (`matched.py`): seed 0 157 against 155 errors (*p* = 0.92), seed 1 141 against 162 (*p* = 0.053). One borderline gain and one null; more seeds would be needed to claim an effect. That is expected in hindsight: shots drawn from the model correlated matching already decodes with cannot teach what that model misses, which is the only room a learned decoder has to beat it.
3. **Fifty thousand more real shots (the 30-round experiment) help a little at most.** Paired against the plain run with the same seed: seed 0 150 against 155 (*p* = 0.62), seed 1 145 against 162 (*p* = 0.06). Better on both seeds, significant on neither, and all comparisons share one test set. Validation error was still falling at epoch 3 on both seeds.
4. **No run, and no ensemble, beats correlated matching; every one loses to Tesseract.** Seed-to-seed spread (1.41% to 1.69%) is as large as any effect we tried.

**Triage: the decoder as a referee.** Correlated matching answers every shot; the shots where the NTU network disagrees with it (then the least confident ones, up to the escalation fraction) are sent to Tesseract (`nn_vs_corr` in `paired_eval.py`). The free comparison is E5b's signal, plain and correlated matching disagreeing (`disagree`). The 2% rule was spotted on seed 2's test shots, so it was then checked on the 5,000 validation shots, which played no part in choosing it:

| Escalated to Tesseract | Validation (5,000): errors | Test (10,000): errors |
|---|---|---|
| none (correlated matching) | 87 | 132 |
| 2%, free `disagree` | 79 | 116 |
| 2%, `nn_vs_corr`, per run (order as in the table above) | 68, 68, 68, 72, 65, 69, 66, 69 | 104, 94, 106, 101, 105, 104, 98, 102 |
| 5%, `nn_vs_corr`, per run | 62, 60, 61, 63, 62, 60, 60, 60 | 101, 97, 106, 99, 99, 104, 102, 103 |
| all shots (Tesseract) | 60 | 102 |
| oracle, 2% | 50 | 59 |

On validation, `nn_vs_corr` at 2% beats correlated matching alone for every run (test *p* = 3e-5 to 0.006; validation *p* = 1e-4 to 0.011) and beats the free signal for seven of eight runs (validation *p* = 0.004 to 0.04; the eighth, `d7-dem300k-s0`, *p* = 0.17). It is level with Tesseract on all shots at 5% (no run differs significantly). The zero-shot network is useless here (136 errors at 2% on test), so the fine-tuning is what makes the signal. At 2% escalation this recovers about 70% of Tesseract's gain over correlated matching on validation (87 to 68 against 87 to 60), for Tesseract on 2% of shots plus one forward pass of a 30M-parameter network per shot. Cost, measured for `d7-real-r30-s1` on Chuck's PC (`results/e06/long/triage-timing.json`; one Tesseract worker, RTX 4060 Ti for the network): the network's forward pass takes 3.7 ms per shot, correlated matching 0.025 ms, Tesseract 80 ms on an average shot but 350 ms on the 2% the network flags (4.4 times harder). For 10,000 shots that is about 107 s for triage against about 800 s for Tesseract on every shot, roughly 7 times cheaper; the flagged shots are two-thirds of the triage time and the network most of the rest.

**Conclusion.** On real Willow d=7 data the fine-tuned NTU transformer is a correlated-matching-class decoder, not a better one, and neither more epochs nor synthetic data from the same error model changes that. More real data (r30) helped on both seeds but not significantly (0.10 to 0.17 points). Its value is as a selector: it finds the shots correlated matching gets wrong better than the free plain-versus-correlated signal does, which repeats E5b's simulation result on hardware data. Whether much more real data would move the decoder itself is open: Willow's d=7 set has 50,000 Z shots per round count up to 250 rounds (plus the X basis, which our layout code does not handle yet), but per-shot cost grows with rounds, and r50 does not fit an 8 GB card at a useful speed.

## Blocker Audit

| Dependency | Source | Access Status | Notes |
|---|---|---|---|
| **Google Willow QEC dataset** | [Zenodo 13273331](https://zenodo.org/records/13273331) (DOI `10.5281/zenodo.13273331`) | **Open / Ready** | Public experimental surface-code and repetition-code syndrome datasets ($d=3, 5, 7$). ~5.7 GB for the main surface-code set; keep out of git (store in local cache / Colab disk). |
| **Purdue/Columbia Sim2Real benchmark** | [ShayManor/Sim2Real-Decoder-Benchmark](https://github.com/ShayManor/Sim2Real-Decoder-Benchmark) | **Open / Ready** | Open-source evaluation harness and Willow data loaders (`arXiv:2609.04557`). |
| **NTU Foundation Decoder** | [GrahamYan/ntu-decoder](https://github.com/GrahamYan/ntu-decoder) · [HF: Dreamworldsmile/ntu-surface-code-decoder](https://huggingface.co/Dreamworldsmile/ntu-surface-code-decoder) | **Open / Ready** | Pretrained surface-code checkpoints (`surface/d7.pth`, `d11.pth`, ..., `d25.pth`) are publicly downloadable on Hugging Face without gating. `d7.pth` matches Willow's distance-7 surface code directly. |
| **NVIDIA Ising Decoding** | [NVIDIA/ising-decoding](https://github.com/NVIDIA/ising-decoding) · [HF: nvidia/Ising-Decoder-SurfaceCode-1-Accurate](https://huggingface.co/nvidia/Ising-Decoder-SurfaceCode-1-Accurate) | **Gated (manual license click)** | Code is Apache 2.0 on GitHub, but pretrained weights on Hugging Face require accepting the NVIDIA Open Model License Agreement in a logged-in HF account and authenticating with `hf auth login`. |

## Run it

Needs the `ml` extra plus `beliefmatching` and `tesseract-decoder`, which are not yet declared in `pyproject.toml`, and the Willow zip from Zenodo 13273331 extracted outside git. The NTU path needs the NTU repository at commit `9048933` (`git clone https://github.com/GrahamYan/ntu-decoder.git` then check out that commit) and `surface/d7.pth` from Hugging Face `Dreamworldsmile/ntu-surface-code-decoder`. The checkpoint is a pickle loaded with `weights_only=False`; check its sha256 against the one in the result files first. `colab_finetune.sh` does all of this on a fresh Colab GPU VM. `colab_ntu_d7.ipynb` is the first run's notebook and uses the withdrawn layout.

```
uv sync --extra ml
uv pip install beliefmatching tesseract-decoder
uv run python experiments/e06-willow-finetune/baselines.py --folder path/to/d7_at_q6_7/Z/r10
uv run python experiments/e06-willow-finetune/finetune_residual.py --folder path/to/d7_at_q6_7/Z/r10
uv run python experiments/e06-willow-finetune/ntu_controls.py --stage sim willow-sim willow-real \
    --folder path/to/d7_at_q6_7/Z/r10 --ckpt path/to/d7.pth --ntu-dir path/to/ntu-decoder/codes/Surface
uv run python experiments/e06-willow-finetune/finetune_ntu.py --folder path/to/d7_at_q6_7/Z/r10 \
    --extra-folders path/to/d7_at_q6_7/Z/r13 --ckpt path/to/d7.pth --ntu-dir path/to/ntu-decoder/codes/Surface \
    --epochs 3 --lr 2e-5 --label d7-z-r10-fixed
```
