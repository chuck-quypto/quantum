# E5b. Decoder triage: which shots need the slow decoder?

Status: **distance 5 done (15 December 2026); distance 7 and Willow running.** Plan: `docs/reviews/2026-12-15-direction.md`, workstream W4.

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
| `learned+disagree`, 1% escalated | 86% | 27% | 6% |
| `learned+disagree`, 5% escalated | 97% | 35% | 14% |
| Tesseract on every shot | 100% | 100% | 100% |

So:

- **The free recipe alone is a clear win.** Escalating the 1% of shots chosen by `disagree` gets 62% of Tesseract's improvement for 7% of its compute, about 14 times cheaper.
- **With a cheap forward pass, the learned score is clearly better.** At 1% escalation it closes 86% of the gap for about the same compute as `disagree`, and at 5% it is level with Tesseract (97%, within noise) for about a seventh of the cost.
- **On this CPU, the network's forward pass dominates the cost.** Then the learned recipe is a point on the trade-off curve, not a clean win: 86% of the gap for 27% of the compute, against 74% for 19%.

These are compute shares from one machine, not a latency budget for real-time decoding.

## Cautions

- One training seed for the learned arm, one noise model, one error rate, simulated data. The learned model was trained on 10M shots; the 100M checkpoint from the GPU thread will be scored when it lands.
- The learned network was trained to predict plain matching's errors, not Tesseract's disagreements. Training it directly on "base differs from Tesseract" is the obvious next step and may do better.
- The 2,000,000 test shots are the same ones every E5 decoder is scored on, so all numbers are paired.

## Distance 7

Baselines on 2,000,000 held-out shots (`results/e05/d7-r7-p0.003-z-baselines-2000000.json`): plain matching 0.244% (4,881), correlated matching 0.180% (3,590), belief matching 0.180% (3,606). **Belief matching does not beat correlated matching at distance 7** (1,227 against 1,211 discordant shots, *p* = 0.76), although it beat it by 7% at distance 5. A positive control on the same machine and install reproduces the distance-5 result exactly (9,704 errors, `d5-r5-p0.003-z-baselines-2000000-bmcheck-ubuntu.json`), so a broken install is unlikely. The likely cause is the fixed 20 belief-propagation iterations on a larger graph, which was not tested. Tesseract and the triage curves at distance 7 are running.

## Run it

On the Ubuntu box (never `uv run` there; it replaces the ROCm torch):

```
cd experiments/e05-honest-small-decoder
../../.venv/bin/python triage.py --distance 5 --test-shots 2000000 --workers 20
../../.venv/bin/python triage.py --distance 5 --test-shots 2000000 --workers 20 --learn 10000000 --label learn10M
../../.venv/bin/python triage.py --willow /path/to/d5_at_q4_7/Z/r10 --workers 20
```

The whole chain: `scripts/e5b-chain.sh`. Slow decodes are cached in `.data/triage/`, so reruns only redo the cheap parts.
