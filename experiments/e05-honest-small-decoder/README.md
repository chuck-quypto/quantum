# E5. The honest small decoder

A decoder reads the error signals from a quantum memory and guesses whether the stored bit flipped. The best neural decoders are closed and need hundreds of GPU hours. The question here is what a small one can do, measured fairly.

Status: **Complete with reduced scope** (corrected 15 December 2026). The question is answered for distances 3 and 5 with a residual design on top of matching (distance 3 also in the X basis and at p = 0.002), and the strong baselines were run at distance 7. A distance-7 model was trained at 30M shots and barely learns; the pre-decoder design from the field map is not done. The follow-on triage study is in [TRIAGE.md](TRIAGE.md). The wording of the distance-5 comparison with correlated matching, the description of the noise model, and the 9 December test set were corrected after the [consistency review](../../docs/reviews/2026-12-15-consistency-review.md) (M1 to M4) and the [code review](../../docs/reviews/2026-12-15-code-review.md) (H3 to H5).

## Design

- **Data.** Rotated surface code memory, simulated with Stim under an SI1000-like noise model built from Stim's generator (`qwb.referees.qec.si1000_memory`): every Clifford gate, single-qubit ones included, depolarises at p, data qubits depolarise at p/10 before each round, resets flip at 2p and measurements at 5p. True SI1000 uses p/10 after single-qubit gates and adds 2p idle noise on data qubits during measurement and reset, so absolute error rates here are not comparable with published SI1000 numbers. Result files label this noise "SI1000".
- **Baselines.** Minimum-weight matching and correlated matching (PyMatching), decoded on the same shots.
- **Model.** A three-layer 3D convolutional network (about 175,000 parameters at distance 3) that sees the error signals as a space-time volume, plus what matching predicted. It outputs the probability that matching is wrong. The final answer is matching's, flipped when the model's score passes a threshold chosen on validation shots. The field map called for a pre-decoder that cleans up signals before matching; this residual design was chosen first because it trains from the final label alone.
- **Fairness.** Held-out shots from a seed that training never sees. Paired exact McNemar tests. A control trained on shuffled targets, which must not beat matching. Several seeds, all reported. Shots and wall time recorded.

## Results (4 December 2026)

Rotated surface code memory, p = 0.003, Z basis, rounds equal to distance. 10 million training shots (the last 5% held back to pick the flip threshold), 2 million held-out shots, 4 epochs, three seeds. Run on one RTX 4060 Ti (8 GB).

| Decoder | Distance 3 | Distance 5 |
|---|---|---|
| Matching | 1.247% (1.232 to 1.263) | 0.600% (0.590 to 0.611) |
| Correlated matching | 1.281% (1.266 to 1.297) | **0.522%** (0.513 to 0.533) |
| Model, seed 0 | **1.158%** | 0.588% |
| Model, seed 1 | **1.159%** | 0.586% |
| Model, seed 2 | **1.160%** | 0.587% |
| Shuffled control | 1.247% | 0.600% |
| Model parameters | 174,737 | 486,033 |
| Wall time, whole run | 15 minutes | 60 minutes |
| Peak GPU memory (read from the monitor, not recorded in the result file) | 3.5 GB | 7.5 GB |

Logical error per held-out shot, with 95% intervals for the baselines. Every model run has an interval about 0.015 points either side at distance 3 and 0.011 at distance 5.

**Distance 3: the model beats both baselines.** About 7% fewer errors than matching, the same on all three seeds. On seed 0 the model fixed 2,834 shots that matching got wrong and broke 1,055 that matching got right (paired test p below 1e-100). It also beats correlated matching, which is slightly worse than plain matching at this size.

**Distance 5: the model beats matching and loses to correlated matching.** It improves on plain matching by about 2% (seed 0: fixed 573, broke 326, p = 1.5e-16). Correlated matching is 13% better than plain matching here, and the model does not come close: against it the model is wrong alone on about 3,600 shots and right alone on about 2,300. The honest headline at distance 5 is that a free, untrained decoder beats our trained one.

**The control held.** Trained on shuffled targets, the model never flips an answer and lands exactly on matching at both distances.

**The gain shrinks with size.** 7% at distance 3, 2% at distance 5, with the same training budget. That is the pattern the literature reports for small decoders, and the reason the strong ones use billions of samples.

### Data scaling and a correlated base at distance 5 (6 December 2026)

Same setup as above (p = 0.003, Z basis, 5 rounds, 4 epochs, the same 2 million held-out shots), seed 0 only, trained on the CPU (12 threads of a Ryzen AI 9 HX 370; its Radeon 890M ran about 3 times slower under ROCm). Matching scores 0.600% and correlated matching 0.522% on these shots.

| Training shots | Model | vs matching (fixed / broke) | vs correlated matching | Train time |
|---|---|---|---|---|
| 3M | 0.606% | 1% worse (488 / 597, p = 0.001) | worse, p = 2e-99 | 20 min |
| 10M (RTX 4060 Ti, above) | 0.588% | 2% better (573 / 326) | worse, p = 3e-66 | 13 min |
| 30M | 0.565% | 6% better (1,397 / 696, p = 8e-54) | worse, p = 3e-29 | 3.3 h |
| 100M | 0.529% | 12% better (2,760 / 1,324, p = 5e-114) | tie: wrong alone on 3,038 shots vs 2,913, p = 0.11 | 11.3 h |
| 300M (`--packed`) | **0.520%** | **13% better** (2,812 / 1,201, p = 2e-146) | **tie**: wrong alone on 2,851 shots vs 2,901, p = 0.52 | 32.2 h |

**More data helps, and on this seed at 100 million shots the model is within noise of correlated matching.** The gain over plain matching grows from nothing at 3 million shots to 12% at 100 million. At 100 million this single CPU run is statistically indistinguishable from correlated matching (0.529% vs 0.522%, 95% interval 0.519 to 0.539). It has not beaten it, and the three-seed rerun below puts the model about 2% behind.

**At 300 million shots the model is level with correlated matching, on one seed with no control.** It scores 0.520% (95% interval 0.510 to 0.530) against 0.522%, and is wrong alone on 50 fewer shots out of 2 million (p = 0.52). That difference is noise: the seed-to-seed spread at 100 million is as large as it. The gain over plain matching grew only from 12% to 13% for three times the data, so the curve is flattening: this model size looks close to its limit at distance 5. Beating correlated matching outright probably needs a larger model or a correlated base, not more shots.

**Building on correlated matching taught nothing at 10 million shots.** With correlated matching as the base (`--base correlated`), the model never flipped an answer and scored exactly 0.522%, the same as its shuffled-target control. Correlated matching is wrong on only 0.5% of shots, so the residual has fewer and harder mistakes to learn from; the plain-matching residual needed more than 3 million shots before it learned anything either.

Cautions for this section: one seed per point, no shuffled control at 3M, 30M, 100M and 300M, and the 10M point comes from a different machine (same code and seeds). Model initialisation was not seeded (the network is built before `torch.manual_seed` runs), so no model number here can be reproduced exactly and the per-seed spread is not a clean seed effect.

### 100M-shot multi-seed & shuffled-control verification on GPU (9 December 2026)

Same distance-5 setup (`p = 0.003`, Z basis, 5 rounds, 4 epochs, `--packed`, `--batch 4096`, 2,000,000 held-out shots from seed 2000) run across 3 seeds plus a shuffled-target control on a single RTX 4060 Ti (`torch 2.15.0+cu132`, ~1.8 h per run, result file `results/e05/d5-r5-p0.003-z-100000000-packed-gpu-verify.json`):

| Run | Logical error | Flip fraction | vs matching ($p$) | vs correlated matching ($p$) | Train time |
|---|---:|---:|---:|---:|---:|
| Matching (PyMatching) | 0.595% | — | — | — | — |
| Correlated matching | 0.523% | — | — | — | — |
| Model, seed 0 | **0.536%** | 0.0020 | $4.46\times 10^{-78}$ | $3.9\times 10^{-4}$ (worse) | 6,412 s |
| Model, seed 1 | **0.530%** | 0.0020 | $7.15\times 10^{-97}$ | $0.058$ (tie) | 6,453 s |
| Model, seed 2 | **0.530%** | 0.0020 | $4.94\times 10^{-93}$ | $0.048$ (slightly worse) | 6,442 s |
| Shuffled control, seed 0 | **0.595%** | 0.0000 | $1.0$ (exact tie) | $1.2\times 10^{-83}$ | 6,431 s |

**The control holds, and the model is about 2% behind correlated matching at 100 million shots.** All three seeds land at `0.530%–0.536%`, about 10–11% fewer errors than plain matching. Against correlated matching (`0.523%`) seed 0 is significantly worse (p = 0.0004), seed 2 marginally worse (p = 0.048) and seed 1 level (p = 0.058). The shuffled-target control flips zero shots and lands exactly on plain matching.

**These are not the same held-out shots as every other E5 table.** Plain matching scores 0.5952% here (11,904 errors) against 0.6005% (12,010) in every other distance-5 file, and correlated matching 10,452 against 10,449 errors, although the seed is the same. The run came from a different machine and software build, and no result file records the Stim or PyMatching version or a hash of the test set, so the cause cannot be recovered. Comparisons inside this table are paired and valid; comparisons between this table and the others, including the belief-matching and Tesseract table below, are not paired.

### Stronger classical baselines at distance 5 (9 December 2026)

Evaluated on the same 2,000,000 held-out shots as the 4 and 6 December runs (`p = 0.003`, Z basis, 5 rounds, SI1000-like noise, `seed = 2000`; matching gives the same 12,010 errors) via `baselines.py` (12 workers in WSL2, result file `results/e05/d5-r5-p0.003-z-baselines-2000000.json`):

| Decoder | Logical error | 95% Wilson CI | vs matching | vs correlated matching | Decode time (2M shots) |
|---|---:|---:|---|---|---:|
| Matching (PyMatching) | 0.600% (12,010) | 0.590% – 0.611% | — | worse ($p = 7.1\times 10^{-94}$) | 2.9 s |
| Correlated matching (PyMatching) | 0.522% (10,449) | 0.513% – 0.533% | 13.0% fewer errors | — | 7.7 s |
| **Belief matching** (`beliefmatching`, 20 BP iters) | **0.485%** (9,704) | 0.476% – 0.495% | **19.2% fewer** ($p = 1.3\times 10^{-189}$) | **7.1% fewer** ($p = 2.9\times 10^{-27}$) | 298.1 s |
| **Tesseract** (`tesseract-decoder`, `det_beam=15`) | **0.423%** (8,451) | 0.414% – 0.432% | **29.6% fewer** ($p < 10^{-300}$) | **19.1% fewer** ($p = 1.3\times 10^{-195}$) | 796.2 s |

**The takeaway is clear.** Both free, untrained classical decoders beat correlated matching, and our 300M-shot residual 3D CNN (0.520%, 32.2 h CPU), by a wide margin. Tesseract cuts logical errors by nearly 30% over plain matching and 19% over correlated matching with zero training. Chasing a 1–2% synthetic-data gain over correlated matching with a larger CPU-trained CNN is the wrong target. Tesseract is also about 100 times slower than correlated matching, which is where the next question lies (see Next).

### Seeded reruns, another basis and a lower error rate (15 December 2026)

`train.py` now seeds the model before constructing it (initial weights used to differ in every process), names checkpoints by their hyperparameters, writes partial results after every model, saves trained weights with `--save-models`, and records the commit, package versions and a SHA-256 of the held-out detectors in each result file. The runs below were chained by `gpu_queue.sh` on the RTX 4060 Ti, all with `--packed`, 4 epochs, batch 4096, and the 2 million seed-2000 held-out shots.

| Setting | Matching | Correlated matching | Model, seeds 0 / 1 / 2 | Shuffled control | Model vs matching (worst seed) |
|---|---:|---:|---:|---:|---|
| d = 3, X basis, p = 0.003, 10M shots | 1.257% | 1.296% | **1.171% / 1.174% / 1.169%** | 1.257% (no flips) | 7% fewer errors, *p* = 4e-155 |
| d = 3, Z basis, p = 0.002, 10M shots | 0.558% | 0.565% | **0.516% / 0.515% / 0.513%** | 0.558% (no flips) | 8% fewer errors, *p* = 8e-78 |
| d = 5, Z basis, p = 0.003, 100M shots | 0.600% | **0.522%** | 0.538% (seed 0 only) | | 10% fewer; worse than correlated matching, *p* = 8e-5 |
| d = 7, Z basis, p = 0.003, 30M shots | 0.244% | **0.180%** | 0.242% (seed 0 only) | 0.244% (no flips) | 1% fewer (fixed 120, broke 84, *p* = 0.014); far worse than correlated matching, *p* = 6e-116 |
| d = 7, Z basis, p = 0.003, 60M shots | 0.244% | **0.180%** | 0.241% (seed 0 only) | | 1.4% fewer (fixed 133, broke 63, *p* = 6e-7); far worse than correlated matching, *p* = 4e-111 |
| d = 7, correlated-matching base, 30M shots | 0.244% | **0.180%** | 0.180% (seed 0 only; never flips) | | identical to correlated matching (*p* = 1) |
| d = 7, Z basis, p = 0.003, 100M shots | 0.244% | **0.180%** | 0.242% (seed 0 only) | | 0.7% fewer, not significant (fixed 529, broke 493, *p* = 0.27); far worse than correlated matching, *p* = 9e-111 |

- **The distance-3 result holds in the other basis and at a lower error rate.** All three seeds beat both matchers by 7 to 8%, the three seeds agree to within 0.005 points, and the shuffled controls flip nothing.
- **Correlated matching is again worse than plain matching at distance 3**, in both new settings, as it was in the Z basis at p = 0.003. It is better at distance 5 and 7. So at distance 3, plain matching is the baseline to beat.
- **The 100M distance-5 model** (0.538%) agrees with the three seeds from 9 December (0.530% to 0.536%) and again falls just short of correlated matching. Its weights are in `results/e05/models/` and feed the [triage study](TRIAGE.md).
- Wall time: about 15 minutes per distance-3 setting (four models) and 2.5 hours for the 100M run.

- **At distance 7 the model barely learns from 30M shots.** It changes matching's answer on 0.01% of shots and is 1% better than plain matching, short of the p < 0.01 the plan set for spending Colab units on seeds 1 and 2, so they were not run. Correlated matching (0.180%) and Tesseract (0.134%, from the [triage study](TRIAGE.md), same 2M shots) are far ahead. This matches the distance-5 curve, where 3M shots gave nothing and gains appeared only from 10M up, and the distance-7 model is 2.2 times larger (1.09M parameters against 486k). With 60M shots the gain over plain matching doubles (net 70 errors instead of 36) and becomes significant, but it closes only about 5% of the gap to correlated matching. One seed per size, so this is a hint of the distance-5 data-scaling curve, not a measurement of it. Both distance-7 models flip about 0.01% of shots, the strictest point of `train.py`'s threshold grid, so we checked whether the grid was limiting them. `rescore.py` rebuilds the validation shots, re-picks the threshold on a 56-point grid reaching the 0.999999 quantile, and re-scores the test shots without retraining (`results/e05/rescore-*.json`). Its original grid reproduces `train.py` to within one test shot (CPU against GPU arithmetic). The finer grid changes nothing: for 30M it picks the same threshold, and for 60M a looser one that flips twice as many shots for exactly the same error count. The validation curve is flat there, so the limit is how well the model ranks shots, not where it cuts.
- **Building on correlated matching at distance 7 never flips, but the model did learn** (corrected 16 December; `diag.py`, `results/e05/diag-d7.json`). At 30M shots validation picks "never flip", so its flip decoder equals correlated matching exactly, as the distance-5 correlated base did at 10M. That is a limit of the flip test, not proof of an empty model. A flip lowers the error count only if more than half the flipped shots were base errors, and correlated matching is wrong on only 0.179% of shots (3,590 of 2M test; about 51,000 in training). The model's scores are informative: its calibrated loss is 39% below the constant predictor (0.0080 against 0.0131 nats, identical on training and test shots), its ROC AUC is 0.974 (the shuffled control: 0.41, loss equal to the constant), and its top 1% of shots holds 50% of all correlated-matching errors. But its most confident 0.01% of shots are errors only 30% of the time, so every threshold breaks more answers than it fixes. For scale, Tesseract itself changes correlated matching's answer on about 0.1% of shots and is right about 73% of the time when it does. The same scores are useful for triage (see [TRIAGE.md](TRIAGE.md), distance 7).
- **100M shots at distance 7 do not rescue the flip decoder** (16 December, `results/e05/d7-r7-p0.003-z-100000000-packed-w5c.json`, `diag-d7-100m.json`). The model ranks better than at 60M (ROC AUC 0.988 against 0.986; its top 0.01% of shots are matching errors 71% of the time against 68%), but precision falls below 50% after about 0.05% of shots, so even a threshold picked with hindsight on the test shots nets only 143 fixes out of 4,881 errors. Validation picked a threshold that flips 0.05% of shots, for no significant gain. At distance 7 the network is a triage ranker, not a decoder. Training took 4.5 h on the RTX 4060 Ti.
- **E5c conclusion (16 December).** At distance 7 the residual network is not a useful decoder on either base, but it is a useful and cheap triage ranker: placed behind the free "plain and correlated matching disagree" signal it cuts the errors left at 0.5 to 2% escalation by 6 to 10%, over two seeds and two test sets, and lowers the Tesseract time spent. Training directly on Tesseract labels (4M shots) did not do better. Details in [TRIAGE.md](TRIAGE.md). Simulated SI1000 noise at p = 0.003, Z basis only.
- **The 4 December distance-3 headline reproduces with seeded weights**: 1.161% / 1.159% / 1.161% today against 1.158% / 1.159% / 1.160% then, matching 1.247%, correlated matching 1.281%, control 1.247% with no flips.
- **So does the distance-5 10M point**: 0.587% today (seed 0) against 0.588% then, matching 0.600%, correlated matching 0.522%, control 0.600% with no flips.

Result files: `results/e05/*-w5.json`. Distance-7 training takes about 73 minutes per model for 30M shots on the 4060 Ti.

### What changed from the first attempt

The first run used 400,000 shots and the model learned nothing: it never flipped an answer and tied matching exactly (1.246% both; result file `d3-r3-p0.003-z-400000.json`). Three things changed: 25 times more data, a weight on the rare "matching was wrong" class, and a flip threshold chosen on validation shots. We did not separate their effects.

### Cautions

- One noise model (SI1000-like, see Design), all simulated. Distance 3 was also run in the X basis and at p = 0.002 (above); distance 5 only in the Z basis at p = 0.003.
- The training budget was fixed, not tuned per distance. Distance 5 has three times the parameters and five times the input size for the same shots.
- Results before 15 December were trained with unseeded initial weights, so they cannot be reproduced exactly; later files are seeded and record provenance.
- The same 2 million test shots have been used for every design decision since 4 December.
- At distance 3, correlated matching is significantly worse than plain matching in all three settings tried, which has not been explained.

## Next

Done: the data-scaling curve, the correlated base at 10M, belief matching and Tesseract, and Willow (E6). More shots or a bigger network on this design is not worth the GPU time: even a clear win over correlated matching would leave the model 19% behind Tesseract. From the [direction review](../../docs/reviews/2026-12-15-direction.md):

1. **Decoder triage (E5b): done, see [TRIAGE.md](TRIAGE.md).** At distance 5, sending the 1% of shots where plain and correlated matching disagree to Tesseract closes 62% of the gap from correlated matching to Tesseract, for about 7% of Tesseract's compute. Ordering those shots by this network's score raises that to 86% (10M training shots) or 96% (100M). The learned arm beats the free signal at equal escalation (*p* = 10⁻³²), but on CPU its forward pass costs more than the escalations it saves. Free signals also work on distance-7 simulations and on Willow hardware data. At distance 7, a network trained on 10M shots adds nothing over the free signal.
2. Filler when a GPU would otherwise sit idle: X basis and p = 0.002 at distance 3 (done, above); distance 7 at 30M shots, one seed plus control (done, above: barely learns).
3. Seed model construction, and record package versions, commit and a test-set hash in every result file (done).

## Run it

```
uv sync --extra ml
uv run python experiments/e05-honest-small-decoder/train.py --distance 3 --train-shots 10000000 --test-shots 2000000 --epochs 4 --batch 4096 --seeds 0 1 2 --label full
uv run python experiments/e05-honest-small-decoder/train.py --distance 5 --train-shots 10000000 --test-shots 2000000 --epochs 4 --batch 4096 --seeds 0 1 2 --label full
```

The distance-5 scaling runs, on CPU (`--base correlated` for the correlated-matching residual):

```
uv run python experiments/e05-honest-small-decoder/train.py --distance 5 --train-shots 100000000 --test-shots 2000000 --epochs 4 --batch 4096 --seeds 0 --control-seeds --device cpu --label scale-cpu
uv run python experiments/e05-honest-small-decoder/train.py --distance 5 --train-shots 10000000 --test-shots 2000000 --epochs 4 --batch 4096 --seeds 0 --control-seeds 0 --base correlated --device cpu --label cpu
```

100 million shots at distance 5 need about 30 GB of RAM. Add `--packed` to keep training shots bit-packed (about 17 bytes a shot instead of 136 at distance 5, about 8% slower; packed samples differ from the default path); the 300M run used it and peaked near 8 GB.

The strong baselines need `beliefmatching` and `tesseract-decoder`, which are not yet declared in `pyproject.toml`:

```
uv pip install beliefmatching tesseract-decoder
uv run python experiments/e05-honest-small-decoder/baselines.py --distance 5 --test-shots 2000000 --seed 2000
```
