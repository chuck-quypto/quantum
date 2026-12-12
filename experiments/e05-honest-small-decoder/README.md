# E5. The honest small decoder

A decoder reads the error signals from a quantum memory and guesses whether the stored bit flipped. The best neural decoders are closed and need hundreds of GPU hours. The question here is what a small one can do, measured fairly.

## Design

- **Data.** Rotated surface code memory, simulated with Stim under SI1000 noise, which mimics superconducting hardware better than uniform noise.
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
| Peak GPU memory | 3.5 GB | 7.5 GB |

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

**More data keeps helping, and at 100 million shots the model catches correlated matching.** The gain over plain matching grows from nothing at 3 million shots to 12% at 100 million, with no sign of levelling off. At 100 million the model is statistically indistinguishable from correlated matching (0.529% vs 0.522%, 95% interval 0.519 to 0.539). It has not beaten it.

**At 300 million shots the model edges just below correlated matching, but not significantly.** It scores 0.520% (95% interval 0.510 to 0.530) against 0.522%, and is wrong alone on 50 fewer shots out of 2 million (p = 0.52). The gain over plain matching grew only from 12% to 13% for three times the data, so the curve is flattening: this model size looks close to its limit at distance 5. Beating correlated matching outright probably needs a larger model or a correlated base, not more shots.

**Building on correlated matching taught nothing at 10 million shots.** With correlated matching as the base (`--base correlated`), the model never flipped an answer and scored exactly 0.522%, the same as its shuffled-target control. Correlated matching is wrong on only 0.5% of shots, so the residual has fewer and harder mistakes to learn from; the plain-matching residual needed more than 3 million shots before it learned anything either.

Cautions for this section: one seed per point, no shuffled control at 3M, 30M, 100M and 300M, and the 10M point comes from a different machine (same code and seeds).

### 100M-shot multi-seed & shuffled-control verification on GPU (9 December 2026)

Same distance-5 setup (`p = 0.003`, Z basis, 5 rounds, 4 epochs, `--packed`, `--batch 4096`, 2,000,000 held-out shots) run across 3 seeds plus a shuffled-target control on a single RTX 4060 Ti (`torch 2.15.0+cu132`, ~1.8 h per run, result file `results/e05/d5-r5-p0.003-z-100000000-packed-gpu-verify.json`):

| Run | Logical error | Flip fraction | vs matching ($p$) | vs correlated matching ($p$) | Train time |
|---|---:|---:|---:|---:|---:|
| Matching (PyMatching) | 0.595% | — | — | — | — |
| Correlated matching | 0.523% | — | — | — | — |
| Model, seed 0 | **0.536%** | 0.0020 | $4.46\times 10^{-78}$ | $3.9\times 10^{-4}$ (worse) | 6,412 s |
| Model, seed 1 | **0.530%** | 0.0020 | $7.15\times 10^{-97}$ | $0.058$ (tie) | 6,453 s |
| Model, seed 2 | **0.530%** | 0.0020 | $4.94\times 10^{-93}$ | $0.048$ (slightly worse) | 6,442 s |
| Shuffled control, seed 0 | **0.595%** | 0.0000 | $1.0$ (exact tie) | $1.2\times 10^{-83}$ | 6,431 s |

**Result holds across seeds and the control holds.** All three seeds land tightly at `0.530%–0.536%` (~10–11% fewer errors than plain matching, just behind correlated matching at `0.523%`), and the shuffled-target control flips zero shots and lands exactly on plain matching (`0.595%`).

### Stronger classical baselines at distance 5 (9 December 2026)

Evaluated on the **exact same 2,000,000 held-out shots** (`p = 0.003`, Z basis, 5 rounds, SI1000, `seed = 2000`) via `baselines.py` (12 workers in WSL2, result file `results/e05/d5-r5-p0.003-z-baselines-2000000.json`):

| Decoder | Logical error | 95% Wilson CI | vs matching | vs correlated matching | Decode time (2M shots) |
|---|---:|---:|---|---|---:|
| Matching (PyMatching) | 0.600% (12,010) | 0.590% – 0.611% | — | worse ($p = 7.1\times 10^{-94}$) | 2.9 s |
| Correlated matching (PyMatching) | 0.522% (10,449) | 0.513% – 0.533% | 13.0% fewer errors | — | 7.7 s |
| **Belief matching** (`beliefmatching`, 20 BP iters) | **0.485%** (9,704) | 0.476% – 0.495% | **19.2% fewer** ($p = 1.3\times 10^{-189}$) | **7.1% fewer** ($p = 2.9\times 10^{-27}$) | 298.1 s |
| **Tesseract** (`tesseract-decoder`, `det_beam=15`) | **0.423%** (8,451) | 0.414% – 0.432% | **29.6% fewer** ($p < 10^{-300}$) | **19.1% fewer** ($p = 1.3\times 10^{-195}$) | 796.2 s |

**The takeaway is decisive.** Both free, untrained classical decoders beat correlated matching—and our 300M-shot residual 3D CNN (0.520%, 32.2 h CPU)—by a wide margin. Tesseract cuts logical errors by nearly 30% over plain matching and 19% over correlated matching with zero training. Chasing a 1–2% synthetic-data gain over correlated matching with a larger CPU-trained CNN is the wrong target; the real open gap is real-hardware transfer (E6 on Willow).

### What changed from the first attempt

The first run used 400,000 shots and the model learned nothing: it never flipped an answer and tied matching exactly (1.246% both; result file `d3-r3-p0.003-z-400000.json`). Three things changed: 25 times more data, a weight on the rare "matching was wrong" class, and a flip threshold chosen on validation shots. We did not separate their effects.

### Cautions

- The model was built on top of plain matching. Building it on correlated matching is the obvious next test, and might beat both at distance 5 or might not.
- One error rate, one basis, one noise model, all simulated.
- The training budget was fixed, not tuned per distance. Distance 5 has three times the parameters and five times the input size for the same shots.
- Belief matching and Tesseract, both stronger baselines, are not included yet.

## Next

1. Done: data-scaling curve and the correlated base at distance 5 (section above). 300 million shots added (tie with correlated matching, gains flattening). Next on this line: a larger model, more seeds, and the correlated base with 30M or more shots.
2. X basis and a second error rate.
3. Belief matching and Tesseract as baselines.
4. Then the pre-decoder design, and Google's public Willow data.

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

100 million shots at distance 5 need about 30 GB of RAM. Add `--packed` to keep training shots bit-packed (25 bytes a shot instead of 136, about 8% slower); the 300M run used it and peaked near 8 GB.
