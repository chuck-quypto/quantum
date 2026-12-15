# Fine-tuning a decoder on real Google Willow data

*Article 6 of the series. Built from E6 ("Fine-tuning open decoders on real Willow data") and the Willow part of E5b. Every decoder is scored on identical held-out hardware shots from Google's public Willow dataset (Zenodo 13273331). Rewritten 15 December 2026 after a positive control found and fixed a fault in how we fed the transformer its input; the first version's claims, and what was wrong with them, are listed at the end.*

In our previous experiment on simulated surface codes (Article 4), a small 3D convolutional decoder needed 100 to 300 million shots just to get level with correlated matching, and two free, untrained classical decoders, belief matching and Tesseract, beat it outright.

There is an obvious objection to any simulation-only test: **real superconducting hardware does not obey a textbook noise model.** Crosstalk, leakage and drift create correlations a simulated model misses. Maybe a neural decoder, fine-tuned on real hardware data, catches what the classical decoders cannot.

We tested that on Google's public 105-qubit Willow dataset.

## The setup

Two 10-round Z-basis memory experiments from Willow: distance 5 (`d5_at_q4_7/Z/r10`) and distance 7 (`d7_at_q6_7/Z/r10`), 50,000 real shots each, split once into 35,000 training, 5,000 validation and 10,000 held-out test shots. Every classical decoder used the detector error model shipped with the dataset (Google's "RL-optimised prior").

Two neural decoders:

1. **Our E5 residual 3D CNN** (1.87M parameters at distance 5, 3.85M at distance 7), pretrained on 1 to 2 million synthetic shots from Willow's error model, then fine-tuned on the real training shots.
2. **NTU's pretrained `AlphaQubitV2` transformer (`d7.pth`, 30M parameters)**, publicly released, trained by its authors on simulated distance-7 data. Evaluated zero-shot, then fine-tuned on real Willow shots across three seeds, with a shuffled-label control, on a Colab L4.

## The results

| Decoder | Willow d5 (10k test) | Willow d7 (10k test) |
|---|---:|---:|
| Matching (PyMatching) | 4.120% (412) | 2.750% (275) |
| Correlated matching | 2.840% (284) | 1.320% (132) |
| Belief matching (20 iterations) | 2.820% (282) | 1.420% (142) |
| **Tesseract** | **2.390%** (239) | **1.020%** (102) |
| Residual CNN, zero-shot | 4.040% | 2.750% (no flips) |
| Residual CNN, fine-tuned, 3 seeds | 4.120% (no flips) | 2.750% (no flips) |
| NTU `d7.pth`, zero-shot | — | 5.160% (516) |
| NTU `d7.pth`, fine-tuned, 3 seeds | — | **1.530%, 1.550%, 1.530%** |
| NTU shuffled-label control | — | never left 40% validation error; kept the zero-shot model |

With 10,000 test shots the intervals are wide: Tesseract's 1.02% at distance 7 has a 95% interval of roughly 0.84% to 1.24%.

## How we nearly published the wrong answer about the transformer

Our first run put NTU's decoder at 48.5% zero-shot, worse than always guessing the more common outcome, and at 11.7% to 13.3% after fine-tuning, four to five times worse than plain matching. We wrote that up as a finding about the model. It was a finding about our plumbing.

The fix began with a positive control: before trusting anything the model said about hardware, run it through our pipeline on the simulated data it was trained for. There it worked, beating correlated matching on its own training setup (0.057% against 0.073% at p = 0.003, paired p = 0.002), so the checkpoint and our loading were fine. Then we simulated Willow's own circuit and pushed it through the same path: 34.9% error, against 0.016% for correlated matching. The fault was in the input layout. NTU's code assumes Stim's generated layout, where each detector sits on its measure qubit; Willow's circuit files put the final-round detectors on neighbouring data qubits, on a grid rotated 45 degrees and scaled. Fed Willow coordinates, the mapper mistook data qubits for Z stabilizers and every real stabilizer for an X one. With each detector located by the measure qubit it reads and the layout mapped rigidly onto Stim's, the same simulated Willow data decodes at 0.17%.

On the real data, the layout fix alone moves zero-shot from 48.5% to 5.2%. Fine-tuning on the 35,000 training shots plus the 50,000 shots of Willow's 13-round experiment, for three epochs, then gives 1.53% to 1.55% on all three seeds.

## What holds

1. **Fine-tuning works for a decoder that started out competent.** The fine-tuned transformer beats plain matching clearly (p below 1e-12 on every seed) and ends up behind correlated matching's 1.32%, though not significantly on 10,000 shots (p = 0.08 to 0.13). The shuffled-label control never learned anything, so the gain needs the real labels. Validation error was still falling when training stopped, so more epochs might close more of the gap. The layout fix and the extra 13-round training data arrived together, so this run does not say how much each contributed to fine-tuning.
2. **It still does not beat the free classical decoders that use Google's own error model.** Tesseract, untrained, is at 1.02%. Even the zero-shot transformer is held back by two things the positive control found: it was trained on 7 rounds, not 10 (on simulated 10-round data it falls behind correlated matching), and something else about Willow's circuit, gate schedule or noise, that we did not separate.
3. **The residual CNN result says nothing about sim-to-real transfer.** It was pretrained on far less data than Article 4 showed it needs, so there was nothing to fine-tune; it never flipped an answer, exactly like its control.
4. **Correlated matching and Tesseract are strong on hardware, with one open caveat.** We have not checked whether Google's shipped error model was fitted on shots that fall in our test split. If it was, every classical number here is optimistic.
5. **There is no measurable ranking change between belief matching and correlated matching.** 282 against 284 errors at distance 5 (p = 0.94), 142 against 132 at distance 7 (p = 0.44). Our first version called this a reversal.

One more result points somewhere useful. Tesseract is slow: on Willow data it takes 28 ms per shot at distance 5 and 156 ms at distance 7 per CPU worker, six to seven times more than on simulated data. Sending only the shots where plain and correlated matching disagree to Tesseract, 5% of them at distance 7, cut plain matching's 275 errors to 110, against 102 for Tesseract on every shot. That triage idea is the subject of the E5b study.

## What the first version got wrong

It reported the transformer at chance zero-shot and 4.6 times worse than matching after fine-tuning; both came from the scrambled input layout described above. It concluded that fine-tuning "does not rescue" small decoders, from a CNN that had never been trained enough to have anything to rescue. It called a two-error difference between belief and correlated matching a confirmed ranking shift. And it gave the CNN's size as about 486,000 parameters; the models had 1.87 million and 3.85 million. The reviews that found these: [consistency review](../../docs/reviews/2026-12-15-consistency-review.md) (C4), [code review](../../docs/reviews/2026-12-15-code-review.md) (C3, M8).
