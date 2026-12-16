# E5b. Decoder triage: which shots need the slow decoder?

Status: **complete for 15 December 2026** (distance 5, distance 7, Willow d5/d7). Plan: `docs/reviews/2026-12-15-direction.md`, workstream W4.

## Question

Tesseract makes 19% fewer logical errors than correlated matching at distance 5, but takes 417 s for 2 million shots on 20 CPU workers against 6.4 s. Can a fast decoder answer most shots and hand only the doubtful ones to Tesseract? And does a learned score pick the doubtful shots better than signals that cost nothing?

## Design

`triage.py`. Every shot is decoded by a base matcher (plain or correlated matching). The top fraction *f* of shots, ranked by a signal, get Tesseract's answer instead. Same 2,000,000 held-out shots as every other E5 result (`p = 0.003`, Z basis, *d* rounds, SI1000, `seed = 2000`); Tesseract settings as in `baselines.py` (`det_beam = 15`, beam climbing, no revisits).

Signals:

| Signal | Cost | What it is |
|---|---|---|
| `disagree` | one extra matching pass | plain and correlated matching give different answers; ties ordered by correlated matching's solution weight |
| `corr_weight`, `plain_weight` | free | weight of the matcher's solution |
| `n_events` | free | number of detection events |
| `learned` | a forward pass of the E5 network | the residual network's logit that plain matching is wrong (one seed, 10M training shots, plain-matching base) |
| `learned+disagree` | both | disagreement first, then the learned logit |
| `random` | free | control: a seeded random fraction (the exact expectation is also stored) |
| `oracle` | not available in practice | escalate exactly the shots where base and Tesseract differ: the fewest escalations that reach Tesseract's error |

Every comparison is paired (exact McNemar on the same shots) at 1%, 5% and 20% escalation. The learned arm counts only if it beats the best free signal at the same fraction.

## Results, distance 5

Logical errors out of 2,000,000 shots. Correlated matching alone: 10,449 (0.522%). Tesseract on every shot: 8,451 (0.423%). "Gap closed" is the share of the 1,998-error gap between them.

**Base = correlated matching**

| Escalated | Random | `corr_weight` | `disagree` | `learned` | `learned+disagree` | Oracle |
|---:|---:|---:|---:|---:|---:|---:|
| 0.1% | 10,444 | 10,374 | 10,074 (19%) | 10,208 | 10,314 | 9,551 |
| 0.5% | 10,437 | 10,220 | 9,301 (57%) | 9,730 | 8,953 (75%) | 8,451 |
| 1% | 10,410 | 10,085 | 9,212 (62%) | 9,454 | **8,728 (86%)** | 8,451 |
| 5% | 10,320 | 9,523 | 8,964 (74%) | 8,737 | **8,509 (97%)** | 8,451 |
| 20% | 10,023 | 8,838 | 8,659 (90%) | 8,456 | **8,450 (100%)** | 8,451 |

**The 100M-shot model** (the GPU thread's checkpoint, `results/e05/models/d5-r5-p0.003-z-100000000-packed-...-s0.pt`, scored by `--model`; result `triage-d5-r5-p0.003-z-2000000-learn100M.json`) picks shots better again. Base: correlated matching.

| Escalated | `disagree` (free) | `learned+disagree`, 10M | `learned+disagree`, 100M | `learned`, 100M |
|---:|---:|---:|---:|---:|
| 0.1% | 10,074 | 10,314 | 10,403 | 10,182 |
| 0.5% | 9,301 | 8,953 | 8,710 (87%) | 9,540 |
| 1% | 9,212 (62%) | 8,728 (86%) | **8,538 (96%)** | 9,175 |
| 5% | 8,964 | 8,509 | 8,453 (100%) | 8,646 |

With the 100M model, escalating 1% of shots gets 96% of Tesseract's improvement. Both models are single seeds, and the two have no paired test against each other. Below 0.5% on the correlated base, the free signal still wins: ordering the disagreement set by the network is worse there than ordering it by correlated matching's weight.

With plain matching as the base the curves above 0.5% are the same (the disagreement set already contains every shot where the two matchers differ); below 0.5% `learned+disagree` is better on the plain base (0.1%: 10,789 against 11,079 for `disagree`).

What this shows:

1. **Disagreement between plain and correlated matching is a strong free signal.** It beats random by a wide margin at every fraction (1%: 505 against 1,703 discordant shots, *p* ≈ 10⁻¹⁵¹) and beats the weight and event-count signals everywhere. Escalating the 0.5% of shots where the two matchers disagree closes 57% of the gap to Tesseract.
2. **Solution weight alone is a poor signal.** `corr_weight` and `plain_weight` are barely better than random below 1%.
3. **The learned score adds real information, but only on top of disagreement.** `learned` alone loses to `disagree` at 1% (1,564 against 1,322 discordant shots, *p* = 7×10⁻⁶) and wins from 5% up. `learned+disagree` beats `disagree` at all three test fractions: 1% (591 against 1,075, *p* = 10⁻³²), 5% (*p* = 3×10⁻³⁰) and 20% (*p* = 5×10⁻¹⁸). At 1% escalation it closes 86% of the gap, against 62%.
4. **At 5% escalation the combination is level with Tesseract on all shots within noise** (8,509 against 8,451).

### Cost: is it cheaper than just running Tesseract?

Doubtful shots are harder for Tesseract than average shots, so escalating a fraction *f* costs more than *f* of the full run. Measured with `--time-escalated` (one worker, 3,000 escalated shots per row; result `triage-d5-r5-p0.003-z-2000000-learn10M-timing.json`). The box was also running the distance-7 job, so the ratios are more reliable than the absolute times.

| Shots sent to Tesseract | ms per shot (one worker) | Relative to a random shot |
|---|---:|---:|
| random | 4.9 | 1.0 |
| `disagree`, top 1% / 5% | 26.1 / 16.6 | 5.3 / 3.4 |
| `learned`, top 1% / 5% | 17.0 / 11.2 | 3.5 / 2.3 |
| `learned+disagree`, top 1% / 5% | 18.8 / 11.8 | 3.9 / 2.4 |

Total cost as a share of running Tesseract on every shot (417 s wall for 2 million shots on 20 workers). The fast decoders add 8.9 s (2%). The network's forward pass adds 86 s (21%) on this CPU; on a GPU it would be a few seconds, but that was not measured here.

| Recipe | Gap closed | Cost, CPU network | Cost, network free |
|---|---:|---:|---:|
| correlated matching only | 0% | 2% | 2% |
| `disagree`, 1% escalated | 62% | 7% | 7% |
| `disagree`, 5% escalated | 74% | 19% | 19% |
| `learned+disagree`, 1% escalated (10M model) | 86% | 27% | 6% |
| `learned+disagree`, 1% escalated (100M model) | 96% | 28% | 7% |
| `learned+disagree`, 5% escalated (10M model) | 97% | 35% | 14% |
| Tesseract on every shot | 100% | 100% | 100% |

So:

- **The free recipe alone is a clear win.** Escalating the 1% of shots chosen by `disagree` gets 62% of Tesseract's improvement for 7% of its compute, about 14 times cheaper.
- **With a cheap forward pass, the learned score is clearly better.** At 1% escalation it closes 86% of the gap for about the same compute as `disagree`, and at 5% it is level with Tesseract (97%, within noise) for about a seventh of the cost.
- **On this CPU, the network's forward pass dominates the cost.** Then the learned recipe is a point on the trade-off curve, not a clean win: 86% of the gap for 27% of the compute, against 74% for 19%.

The 100M row uses a second timing run (`--time-escalated 2000`, while the distance-7 training shared the CPU). Its two random rows differ by 12%, so its escalated-shot cost of 5.4% of a full run, against 3.9% for the 10M model, is rough. In the timing files, `tesseract_per_shot_cpu_seconds` is 10 times too small: the script multiplied by the timing run's 2 workers, not the 20 that did the decode. The correct value is 0.0042 s, as in the free-signal run. Fixed in `triage.py` for future runs.

These are compute shares from one machine, not a latency budget for real-time decoding.

## Cautions

- One training seed for each learned model (10M on CPU here, 100M on GPU from the GPU thread), one noise model, one error rate, simulated data.
- The learned network was trained to predict plain matching's errors, not Tesseract's disagreements. Training it directly on "base differs from Tesseract" is the obvious next step and may do better.
- The matching-weight *gap* (the weight difference to the best solution with the opposite logical outcome) was in the plan but was not built. PyMatching does not give it directly, and making it needs the observable turned into a boundary split. The plain solution weights tested here are a weaker stand-in.
- The learned model's initial weights are not seeded (as in `train.py`), so a rerun gives a slightly different model.
- The 2,000,000 test shots are the same ones every E5 decoder is scored on, so all numbers are paired.

## Distance 7 (simulated)

Baselines on 2,000,000 held-out shots (`results/e05/d7-r7-p0.003-z-baselines-2000000.json`): plain matching 0.244% (4,881), correlated matching 0.180% (3,590), belief matching 0.180% (3,606), Tesseract 0.134% (2,688; 25% fewer errors than correlated matching).

**Belief matching does not beat correlated matching at distance 7** (1,227 against 1,211 discordant shots, *p* = 0.76), although it beat it by 7% at distance 5. A positive control on the same machine and install reproduces the distance-5 result exactly (9,704 errors, `d5-r5-p0.003-z-baselines-2000000-bmcheck-ubuntu.json`), so a broken install is unlikely. More belief-propagation iterations do not change this. On the first 300,000 of those shots, belief matching makes 526 errors at 20 iterations and 529 at 100, against 522 for correlated matching (*p* = 0.87 and 0.75; `bm_iters.py`, `d7-bm-iters-300000.json`). The tie looks real for this setup (SI1000, *p* = 0.003, Z basis). Why belief matching helps at distance 5 and not at 7 is not explained.

Triage, free signals (`triage-d7-r7-p0.003-z-2000000.json`), errors out of 2,000,000:

| Escalated | Random | `corr_weight` | `disagree` | Oracle |
|---:|---:|---:|---:|---:|
| 0.1% | 3,589 | 3,556 | 3,269 (36%) | 2,688 |
| 1% | 3,581 | 3,442 | 3,073 (57%) | 2,688 |
| 5% | 3,547 | 3,203 | 2,958 (70%) | 2,688 |
| 20% | 3,384 | 2,927 | 2,822 (85%) | 2,688 |

Base: correlated matching. Percentages are the share of the 902-error gap to Tesseract that is closed. Disagreement again beats random by a wide margin at every fraction (1%: 198 against 706 discordant shots, *p* ≈ 10⁻⁶⁷). Tesseract differs from correlated matching on only 0.096% of shots, so the oracle needs just 0.1%. The free signal falls well short of that: it closes 57% of the gap at 1%, against 62% at distance 5. Tesseract costs 25 ms per shot per worker at distance 7, against 4.2 ms at distance 5, so the saving from triage grows with distance.

**The learned arm does not carry over to distance 7 at 10M shots** (`triage-d7-r7-p0.003-z-2000000-learn10M.json`, same recipe as distance 5, 3 h of CPU training). Base: correlated matching.

| Escalated | `disagree` (free) | `learned` | `learned+disagree` |
|---:|---:|---:|---:|
| 0.1% | 3,269 | 3,556 | 3,322 |
| 0.5% | 3,102 | 3,502 | 3,098 |
| 1% | 3,073 | 3,452 | 3,059 |
| 5% | 2,958 | 3,265 | 2,941 |
| 20% | 2,822 | 2,998 | 2,810 |

The learned score alone is significantly worse than disagreement (1%: 631 against 252 discordant shots, *p* = 3×10⁻³⁸) and, from 1% up, also worse than the free `corr_weight` signal. `learned+disagree` is level with `disagree` (1%: 106 against 120, *p* = 0.39; 5% *p* = 0.45; 20% *p* = 0.60), so it fails the rule that a learned arm must beat the free signal. One candidate cause: matching errors are rarer at distance 7 (0.24% against 0.60%), so 10M shots hold about 24,000 positive examples against 60,000, for a larger input. A 100M run at distance 7 would test that. The shots that `learned+disagree` picks were cheaper for Tesseract in one timing sample (36 against 62 ms per shot at 1%, random 12 ms). That is a lead, not a result.

**With more training data the learned arm does carry over to distance 7** (16 December, `diag.py`, `results/e05/diag-d7.json`). The 30M and 60M models from the GPU queue (`train.py`, seed 0), scored on the same 2M shots, Tesseract run on every escalated shot. Base: correlated matching, 3,590 errors; Tesseract on all shots 2,688.

| Escalated | `disagree` (free) | corr-base 30M, `learned+disagree` | plain-base 30M, `learned+disagree` | plain-base 60M, `learned` | plain-base 60M, `learned+disagree` | shuffled control, `learned+disagree` |
|---:|---:|---:|---:|---:|---:|---:|
| 0.1% | 3,269 (36%) | 3,251 | 3,367 | 3,449 | 3,393 | 3,283 |
| 0.2% | 3,127 | 3,076 | 3,064 | 3,349 | 3,042 | 3,134 |
| 0.5% | 3,102 | 2,962 | 2,919 | 3,179 | 2,879 | 3,133 |
| 1% | 3,073 (57%) | 2,873 (79%) | 2,832 (84%) | 3,029 | **2,779 (90%)** | 3,131 |
| 2% | 3,037 | 2,800 | 2,778 | 2,919 | **2,755 (93%)** | 3,125 |

Paired against `disagree` at 1%: corr-base 30M *p* = 7×10⁻¹⁶, plain-base 30M *p* = 2×10⁻²⁰, plain-base 60M *p* = 2×10⁻²⁷; the shuffled control is worse than `disagree` (*p* = 2×10⁻⁶). So the 10M failure above was a data limit: from 30M shots up, `learned+disagree` beats the free signal from 0.2% escalation up, and the 60M model at 1% closes 90% of the gap, close to the distance-5 100M model's 96%. Below 0.2% the free signal is still as good or better, as at distance 5. The distance-5 100M model rescored by `diag.py` gives 8,537 errors at 1% against 8,538 in the table above, a check that the two scripts agree. One seed per model; the Tesseract cost of the escalated shots was not timed in this run.

The plain-base 100M model (`diag-d7-100m.json`) improves a little on the 60M one: `learned+disagree` leaves 3,382 / 3,017 / 2,845 / **2,770 (91%)** / **2,729 (95%)** errors at 0.1 / 0.2 / 0.5 / 1 / 2% (*p* = 6×10⁻²⁸ against `disagree` at 1%), and is still worse than `disagree` at 0.1%. The step from 60M to 100M is small (2,779 to 2,770 at 1%), so this network's triage quality is close to saturating.

**The gain holds on fresh test shots** (`diag.py --test-seed 5000`, `results/e05/diag-fresh-s5000.json`): 2,000,000 shots from a seed no E5 run had used. Base: correlated matching, 3,574 errors. `learned+disagree`:

| Escalated | `disagree` | plain-base 60M | plain-base 100M | corr-base 30M |
|---:|---:|---:|---:|---:|
| 0.1% | 3,343 | 3,437 | 3,428 | 3,324 |
| 0.5% | 3,173 | 2,956 | 2,960 | 3,055 |
| 1% | 3,141 | 2,892 | **2,867** | 2,981 |
| 2% | 3,128 | 2,834 | **2,831** | 2,910 |

The 60M and 100M models beat `disagree` from 0.2% up (*p* < 10⁻¹⁰), by 7 to 10% fewer errors at 0.5 to 2%, slightly less than on the seed-2000 shots (8 to 10%); at 0.1% they are worse. On fresh shots 60M and 100M are level, so 60M training shots are enough for this network. At distance 5 the 100M model gives 8,464 against 9,225 at 1% (*p* = 2×10⁻⁶⁰).

**A second training seed agrees** (plain-base 60M, seed 1; `diag-d7-60m-s1.json`, `diag-d7-60m-s1-fresh-s5000.json`). `learned+disagree` at 0.5 / 1 / 2%: 2,901 / 2,828 / 2,756 on the seed-2000 shots (seed 0: 2,879 / 2,779 / 2,755) and 2,984 / 2,907 / 2,845 on the fresh shots (seed 0: 2,956 / 2,892 / 2,834), all *p* < 10⁻¹⁵ against `disagree`. Over two seeds and two test sets the network cuts the errors left by `disagree` by 6 to 10% at 0.5 to 2% escalation.

**And it makes triage cheaper, not dearer** (`timing.py`, `results/e05/timing-d7-...-60000000-...-s0.json`, Chuck's PC: RTX 4060 Ti, Ryzen 7 7700). For 2M shots: plain + correlated matching 31 s, the network 18 s on the GPU (9 µs a shot), Tesseract 14.9 ms a shot on one worker for random shots, 59.9 ms for the `disagree` top 1% and 45.7 ms for the `learned+disagree` top 1% (2,000 sampled shots each, one run). So escalating 1% costs about 1,230 s with `disagree` and 960 s with `learned+disagree`: 4.1% and 3.2% of Tesseract on every shot, while leaving fewer errors. The network picks shots that Tesseract finishes faster. These add GPU seconds to single-worker CPU seconds, are batch costs (not single-shot latency), and come from one timing run.

**Training directly on the triage target does not help with 4M labelled shots** (`train_triage.py`, `results/e05/triage-target-d7-4000000-v1.json`). Tesseract labelled 4,000,000 fresh shots (seed 4000; 1.8 h on 13 CPU workers); correlated matching differs from Tesseract on 3,828 of them (0.096%). A network with correlated matching's answer as input was trained on the target "correlated matching differs from Tesseract", from scratch and fine-tuned from the 30M correlated-base model. `learned+disagree`, errors out of 3,590:

| Escalated | `disagree` | from scratch | fine-tuned | its starting model (corr-base 30M) | plain-base 100M |
|---:|---:|---:|---:|---:|---:|
| 0.5% | 3,102 | 3,068 | 2,949 | 2,962 | **2,845** |
| 1% | 3,073 | 3,024 | 2,868 | 2,873 | **2,770** |
| 2% | 3,037 | 2,947 | 2,787 | 2,800 | **2,729** |

Fine-tuning changes the starting model by 5 to 13 errors; from scratch it is barely better than the free signal (1%: *p* = 0.006). The likely cause is the number of positives: 3,828 Tesseract-disagreement shots against about 240,000 matching errors in the 100M run, which cost no Tesseract time. Matching about a tenth of the 100M run's positives would need roughly 25M labelled shots (about 11 h of CPU on this PC). Not pursued.

The distance-5 correlated-base model, retrained on 10M shots with weights saved (`results/e05/diag-d5corr.json`), shows the same pattern: as a decoder it barely flips (0.521% against correlated matching's 0.522%, *p* = 0.11) because its most confident 0.01% of shots are base errors only 56% of the time, yet its ROC AUC is 0.972 and as a triage ranker it closes 80% of the gap at 1% (8,816 errors against 9,212 for `disagree`, *p* = 7×10⁻²⁴).

## Willow hardware data

Google's Willow 105-qubit runs `d5_at_q4_7/Z/r10` and `d7_at_q6_7/Z/r10` (Zenodo 13273331), with the same 10,000 held-out test shots and the hardware DEM as E6 (`results/e05/triage-willow-*.json`). The error counts match E6's baselines exactly.

| Base, data | Base alone | `disagree` 1% | `disagree` 5% | `disagree` 20% | Tesseract on all |
|---|---:|---:|---:|---:|---:|
| matching, d5 | 412 | 368 | 263 | 245 | 239 |
| correlated, d5 | 284 | 274 | 263 | 245 | 239 |
| matching, d7 | 275 | 210 | 110 | 106 | 102 |
| correlated, d7 | 132 | 127 | 110 | 106 | 102 |

- From plain matching, the free signal works on hardware data too. At distance 7, escalating 5% of shots cuts errors from 275 to 110, against 102 for Tesseract on every shot (34 against 26 discordant shots, *p* = 0.37). That is not distinguishable from Tesseract, which is not the same as equal.
- From correlated matching, the free signal is weak on hardware. At 1% it is not distinguishable from random (d5 *p* = 0.11, d7 *p* = 0.38). Only at 5% and above does it separate (d7 *p* = 0.0015). On Willow, Tesseract and correlated matching differ on 1.2% to 1.8% of shots, against 0.1% to 0.2% in simulation, so a larger share of the useful shots sit outside the disagreement set.
- On hardware data, Tesseract costs 28 ms (d5) and 156 ms (d7) per shot per worker, 6 to 7 times more than at the same distance in simulation. That makes triage more valuable there.
- 10,000 shots give intervals of about ±20 errors here. These are indications, not measurements. No learned signal was run on Willow (the E5 network is trained on simulated SI1000 data, and E6 showed that transfer is the hard part).

## Run it

On the Ubuntu box (never `uv run` there; it replaces the ROCm torch):

```
cd experiments/e05-honest-small-decoder
../../.venv/bin/python triage.py --distance 5 --test-shots 2000000 --workers 20
../../.venv/bin/python triage.py --distance 5 --test-shots 2000000 --workers 20 --learn 10000000 --label learn10M
../../.venv/bin/python triage.py --willow /path/to/d5_at_q4_7/Z/r10 --workers 20
```

The whole chain: `scripts/e5b-chain.sh`. Slow decodes are cached in `.data/triage/`, so reruns only redo the cheap parts.
