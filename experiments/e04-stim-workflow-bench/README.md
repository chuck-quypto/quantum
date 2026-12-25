# E4. A Stim workflow benchmark for agents

Existing benchmarks test whether a model can write a quantum circuit. None tests the daily loop of error-correction work: build a memory experiment, derive its error model, decode it, and report a number that is right. This benchmark does, with every answer checked numerically.

Status: **Version 1 complete, and too easy** (see First score). Version 2 is built and scored once: 17 of 17 with the bare setup, so also too easy. Version 3 (6 harder tasks, 18 December 2026) was also cleared, 6 of 6, by the bare setup, but separates smaller models; it was grown to 20 tasks the same day.

## What is here

29 tasks in eight families. Each has a prompt, a reference solution and a checker. A solution is a Python file with a `solve()` function, run in a separate process.

| Family | Tasks | What is asked | How it is checked |
|---|---|---|---|
| gen | 4 | Generate a standard memory circuit with stated noise | Its error model must match the reference |
| hand | 3 | Build a small circuit by hand | Structure and sampled statistics |
| ana | 6 | Count detectors, find the distance, and similar | Exact |
| dec | 6 | Decode and report a logical error rate | Within statistical tolerance |
| scale | 3 | Compare distances, estimate suppression | Tolerance or band |
| fix | 3 | Repair a broken circuit | The circuit must become valid |
| sinter | 1 | Collect a small table of error rates | Every point within tolerance |
| dem | 3 | Work with an error model directly | Exact |

`run.py --self-test` confirms that every reference solution passes and that an empty solution is rejected: 29 of 29. It does not yet test that a wrong but plausible answer is rejected.

## First score (4 December 2026)

Claude Code, default model (the exact model name was not recorded), no tools, one reply per task: **29 of 29** (95% interval 88% to 100%), for $1.43 in total across the 29 ledger entries (an earlier version of this README said $0.91).

That is a finding about the benchmark more than about the model: **version 1 is too easy.** A benchmark that a current model clears without running any code cannot separate models or setups. It is still useful as a regression check for the workbench and as a floor for weaker models.

## Version 2 (15 December 2026)

Version 2 is 17 new tasks in `tasks_v2.py`, built for what version 1 lacked. Each task has a reference solution, a checker, and a plausible wrong solution: the mistake a careful person could make. `run.py --suite v2 --self-test` requires, for every task, that the reference passes and that both an empty answer and the wrong solution are rejected: **17 of 17**. Frozen inputs (two circuits and an error model) are in `v2_data/`, rebuilt by `v2_data/make_data.py`.

| Task | What is asked | Plausible wrong solution the checker rejects |
|---|---|---|
| code-1 | Steane [[7,1,3]] memory built from MPP, 3 rounds | X_ERROR instead of DEPOLARIZE1 ("a Z memory only sees X errors") |
| code-2 | Exact logical failure rate of the [[5,1,3]] code under biased Pauli noise with a minimum-weight decoder | Counts every error of weight 2 or more as a failure |
| code-3 | Count hyperedge errors (3 or more detectors) in a colour code error model | Counts observable targets as detectors |
| code-4 | 3x3 Bacon-Shor subsystem code memory from gauge measurements | Detectors on single gauge outcomes, which are random |
| noise-1 | Dephasing after CX and measurement flips, including X-basis measurements | Uses X_ERROR before X-basis measurements too, where it does nothing |
| noise-2 | Idle depolarisation on qubits not used in each TICK layer | Treats resets, Hadamards and measurements as idle |
| noise-3 | Two-qubit Pauli channel (XX, ZZ, Z on target) via PAULI_CHANNEL_2 | Z on the control instead of the target (argument order) |
| fault-1 | Find detectors that are XORs of earlier detectors | Only finds exact duplicates |
| fault-2 | Repair a circuit whose CX layer order gives hook errors and distance 2 | Reverses the layers, which keeps distance 2 |
| thresh-1 | Per-round threshold crossing of d=3 and d=5 surface codes | Crossing of per-shot rates, ignoring that the distances run different round counts |
| thresh-2 | Suppression factor Lambda between d=3 and d=5 | Ratio of per-shot rates |
| dec-1 | Logical error rate with pymatching's correlated matching | Plain matching |
| dec-2 | Logical error rate when the decoder's model underestimates measurement errors | Decodes with the true model |
| size-1 | d=13 surface code rate from 400,000 shots inside the time limit | Reports the per-round rate |
| size-2 | Exact failure rate of the optimal decoder on a 34-mechanism model (2^34 combinations will not finish) | Probability that the observable flips at all |
| dem-1 | Exact probability of an undetected logical flip in a model with a repeat block and shift_detectors | Ignores shift_detectors |
| dem-2 | Count error mechanisms in a d=15 model with REPEAT blocks expanded | Counts without expanding the blocks |

Checks are exact where the answer is exact, compare detector error models where the answer is a noisy circuit, and use statistical tolerances (5 standard errors or a stated band) for Monte Carlo answers. The threshold band was tested against two other valid methods (bisection and a wider grid fit, three seeds each): all six estimates fell within 0.0008 of the reference.

### First version 2 score (15 December 2026)

Claude Code, default model (Fable 5.2 at the time), no tools, one reply per task, run on the Windows machine because headless Claude cannot sign in from a cloud session: **17 of 17** (95% interval 82% to 100%), for $2.93 across the 17 ledger entries. The run was made in two parts because it reached a spending cap after 8 tasks, so `score.json` has costs only for the last 9; the ledger has all 17.

The bare setup already passes everything, so version 2 cannot show a gain from tools or repair for this model either. One run per task cannot rule out a modest failure rate. Solutions are in `results/e04/claude-default-bare-v2/`.

## Version 3 (18 December 2026)

Version 2 was cleared 17 of 17 by the bare setup, so it cannot show a difference between models or setups. Version 3 is 6 tasks in `tasks_v3.py`, each of which needs a method, not just careful bookkeeping, and where the obvious approach gives a wrong answer. As in version 2, each has a reference, a checker and a plausible wrong solution. `run.py --suite v3 --self-test` passes **6 of 6** (reference passes; empty answer and wrong solution rejected) in about 30 seconds on 4 cores.

| Task | What is asked | Plausible wrong solution the checker rejects |
|---|---|---|
| ml-1 | Exact failure probability of the maximum-likelihood decoder on a d=3, 3-round surface code (219 error mechanisms, so 2^219 patterns). The reference uses two Walsh-Hadamard transforms over the 2^25 detector-and-observable states, about 10 s. Checked to 1e-6. | A 2-million-shot estimate with correlated matching |
| count-1 | Number and total probability of the weight-3 undetectable logical errors in a d=3 surface code model (136 sets): the leading-order coefficient of the logical error rate | Counting on the decomposed model, whose graphlike pieces are not independent mechanisms (18,834) |
| dec-3 | Return a decoder for a d=5 colour code (2 rounds, p=0.003) with logical error rate at most 0.0068 on the checker's own 300,000 samples. The optimal decoder gets 0.0047. | Matching on the decomposed model, 0.035 |
| noise-4 | Convert CX layers to H-CZ-H and add SI1000-style noise, including stronger idle noise in measurement and reset layers. Checked by comparing detector error models. | One idle rate everywhere |
| dist-1 | True circuit distance of a frozen d=5 circuit with five correlated errors (`v3_data/correlated_d5.stim`): 4 | `shortest_graphlike_error`, which cannot use an error that flips three or more detectors, so says 5 |
| code-5 | Two Steane blocks with transversal CNOTs between rounds, built by hand from MPP; detectors must follow the stabilizers through the CNOTs | Each stabilizer compared with its own previous value, which is not deterministic after a CNOT |

New checkers: `exact_tuple` (several exact values) and `decoder_bound` (runs the candidate's decoder on fresh samples). With six tasks one score says little about a rate; the point of version 3 is to find out whether these tasks leave room for a model to fail. If they do, the next step is to grow the set to 20 or more of this kind.

### First version 3 score (18 December 2026)

Claude Code 2.1.330, default model (not pinned; the run did not record which model answered, and `agent.py` now writes the model names from the CLI's report into the ledger note), no tools, one reply per task, on the Windows machine: **6 of 6** (95% interval 61% to 100%) for $2.13.

| Task | Result | Cost |
|---|---|---|
| ml-1 | exact; the model wrote its own Walsh-Hadamard transform over the 2^25 states without being told the method | $0.32 |
| count-1 | exact | $0.17 |
| dec-3 | logical error rate 0.00468 (limit 0.0068), an exact maximum-likelihood lookup table with an approximate fallback for larger models | $0.45 |
| noise-4 | detector error model matches | $0.21 |
| dist-1 | exact | $0.75 |
| code-5 | structure and statistics match | $0.23 |

The first ml-1 call exited after 2.6 seconds with no reply and was graded as a wrong answer, because the harness only stopped on an error report from the CLI. It was re-run once and passed; the $0 attempt stays in the ledger. `qwb/agents.py` now treats a crashed call as an agent error, so it stops the run instead of being scored.

**What this says.** The tasks were built so that the obvious approach fails, and the model did not take the obvious approach on any of them. A pass/fail task with one known method cannot show headroom for this model: it knows the methods. Two ways forward: score weaker models on versions 2 and 3, so the benchmark measures a ladder instead of a ceiling; and move headroom questions to open-ended, continuously scored tasks such as E1's circuit search, where there is no single answer to recall.

### Weaker models on versions 2 and 3 (18 December 2026)

Same bare setup, models pinned with `--model`, on the Windows machine, $1.04 for all four runs:

| Model | Version 2 (17) | Version 3 (6) | Version 3 failures |
|---|---|---|---|
| default (18 Dec run above) | 17 (15 Dec, Fable 5.2) | **6** | none |
| Sonnet 5.5 | 16, **17** after the sandbox fix | **4** | dec-3 (rate 0.102, limit 0.0068), dist-1 (its own code crashed) |
| Haiku 5.5 | 12, **13** after the sandbox fix | **4** | dec-3 (rate 0.0345: decomposed matching, the planted wrong answer), code-5 (wrong detector count) |

Haiku's other version 2 failures: noise-2 (error models differ), fault-1 (used an attribute Stim does not have), thresh-1 (outside the band), dec-1 (outside tolerance after the fix).

**Sandbox fix.** Three version 2 failures were PicklingErrors: the sandbox loaded each solution as a module without registering it, so a solution that used a multiprocessing pool could not run. `qwb/sandbox.py` now registers it. The saved solutions were regraded without new agent calls: Sonnet's dec-1 then passes; Haiku's dec-1 runs and misses the tolerance; Haiku's size-1 passes. The committed `score.json` files keep the original grading; the bold numbers are the regraded ones.

**What this says.** Version 3 separates models where version 2 barely does: two smaller models drop to 4 of 6 on it, while the default model clears it. dec-3 is the strongest discriminator: both smaller models used matching or something worse on a colour code. With 6 tasks the intervals are wide (4 of 6 is 30% to 90%), so this is a sign, not a ranking. Version 3 is worth growing to 20 or more tasks of the same kind.

### Version 3, second batch: 20 tasks (18 December 2026)

Version 3 separated models but had only 6 tasks, so 14 more of the same kind were added, all in `tasks_v3.py` (frozen inputs `v3_data/herald_rep.stim`, `hook_hidden.stim` and `no_detectors.stim`, regenerated by `v3_data/make_data.py`). `run.py --suite v3 --self-test` covers all 20.

| Task | What is asked | Plausible wrong solution the checker rejects |
|---|---|---|
| undet-1 | Exact probability of a logical flip with no detection event at all (3.8e-6) | The leading-order sum over weight-3 sets |
| ml-2 | Exact failure of a maximum-likelihood decoder built for p = 0.002 when the noise is p = 0.004 | The decoder that knows the true noise |
| ml-3 | Exact maximum-likelihood failure for the SI1000 X-basis circuit from noise-4, given as text | A matching estimate from samples |
| ml-4 | Exact maximum-likelihood failure for the Steane MPP memory from version 2 | The undecoded flip probability |
| count-2 | Number and probability of weight-3 undetectable logical errors in the SI1000 circuit (128 sets) | Counting on the decomposed model |
| pm-1 | Exact failure probability of PyMatching itself: decode all 2^24 detector patterns and weight them exactly (about a minute) | A 2-million-shot estimate |
| rare-1 | PyMatching's error rate at p = 0.0002 (3.1e-5) within 1%, which sampling cannot reach in the time limit | A 2-million-shot estimate |
| dec-4 | A decoder for a repetition code with heralded erasures, at most 0.0012 (the optimal one gets 0.0004) | Matching that ignores the heralds, 0.0034 |
| dem-3 | Log-probability of no detection in a million-block error model whose blocks are chained | Treating blocks as independent |
| fault-3 | Declare a complete independent set of detectors for a circuit with all detectors removed | Missing the detectors on the final measurements |
| fault-4 | Which detectors and observable one given Y error flips | Inserting it one TICK early |
| noise-5 | Crosstalk: a correlated ZZ error for every pair of CX targets at distance exactly 2 | "Within distance 2" |
| code-6 | Exact joint flip probabilities of the two observables of the transversal-CNOT circuit | Treating the observables as independent |
| fault-5 | Find the one ancilla, in a relabelled d=5 circuit with no coordinates, whose CX order lowers the distance to 4 | Blaming the ancilla of the first detector of the shortest logical error |

`checkers.fixed` now also checks, when asked, that detectors are independent and that the observable is not a product of detectors; `exact_tuple` accepts lists.

### Version 3 score on all 20 tasks (18 December 2026)

Bare setup, on the Windows machine, $5.82 for the 14 new tasks on three models (the first 6 reuse the answers scored above). The ledger records the model of every call.

| Model | Score (95% interval) | Failed | Cost of the 14 new tasks |
|---|---|---|---|
| default (Fable 5.2) | 19/20 (76% to 99%), **20/20** after the fault-3 prompt fix | fault-3 | $4.71 |
| Sonnet 5.5 | 16/20 (58% to 92%) | dec-3, dist-1, dec-4, fault-5 | $1.00 |
| Haiku 5.5 | 16/20 (58% to 92%) | dec-3, code-5, dec-4, count-2 | $0.12 |

Failure details:

- **fault-3, default model: the task's fault, not the model's.** The prompt said "return the same circuit" but not that it must be a `stim.Circuit`, and the model returned the circuit as text. Parsed with `stim.Circuit(...)`, its answer passes the checker. The prompt now says "must return a stim.Circuit", as every other circuit task does. The committed `score.json` keeps the original grading.
- **dec-4, both smaller models:** they called `detector_error_model()` without `approximate_disjoint_errors=True`, which Stim requires for `HERALDED_ERASE`, so their code crashed. Knowing that is part of the task, so these stay failures.
- **fault-5, Sonnet:** called `Circuit.flatten()`, which does not exist (`flattened()` does). **count-2, Haiku:** used `DemTarget.is_observable_include`, which does not exist either.
- dec-3, dist-1 and code-5 are the earlier failures listed above.

**What this says.** The second batch adds less separation than hoped. 11 of the 14 new tasks were passed by all three models, including the exact-computation tasks (ml-2 to ml-4, pm-1, rare-1, undet-1, dem-3). Haiku passed those for $0.12 in all. The tasks that separate the models are decoders for unusual noise or codes (dec-3, dec-4), plus API slips. The default model's lead is 3 to 4 tasks out of 20, and the intervals overlap. Future tasks should be more like dec-3 and dec-4: a decoder or a circuit that must be built for an unusual setting, graded against a bound. Exact-answer computations are not enough, because every model can do them.

## Version 4: decoders for unusual settings (25 December 2026)

Version 3's score showed that exact-answer tasks no longer separate models. Only the decoder tasks did (dec-3, dec-4). Version 4 (`tasks_v4.py`, `run.py --suite v4`) has only that kind of task: `solve()` returns a decoder, and the checker samples fresh shots with its own seed and requires a logical error rate under a bound. Each bound sits between the reference decoder and a plausible wrong one, at least 5 standard errors from both.

| Task | Setting | Reference (rate) | Plausible wrong decoder (rate) | Bound |
|---|---|---|---|---|
| dec-5 | d=3 surface code, data noise mostly Y | maximum likelihood by lookup table (0.0049) | correlated matching (0.0108) | 0.0070 |
| dec-6 | two Steane blocks joined by transversal CNOTs: predict both observables | BP+OSD on the whole error model (0.047) | matching, decomposition failures ignored (0.067) | 0.060 |
| dec-7 | d=5 colour code, 5 rounds, 45 detectors (too many for a table) | BP+OSD (0.0104) | matching (0.068) | 0.016 |
| dec-8 | repetition code whose real noise differs from its annotation; 200,000 sampled shots given | matching with every edge fitted from detector correlations (0.0027) | matching from the annotation (0.0066) | 0.0036 |
| dec-9 | d=5 surface code, data noise mostly Y | correlated matching (0.0010) | plain matching (0.0025) | 0.0015 |

In dec-8, a lookup table of the training shots with matching as fallback reaches 0.0045, so it also fails. Fitting the noise is required. dec-6 and dec-7 tell the model that `ldpc` and `scipy` are installed and allow 300 seconds. Frozen inputs for dec-8 are `v4_data/drift_*` (`v4_data/make_data.py`). Self-test: 5/5 (about 1 minute).

### Version 4 score (25 December 2026)

Bare setup on the Windows machine, models pinned with `--model` (Chuck's list of current models: Fable 5.2, Opus 5.6, Sonnet 5.6, and Haiku 5.5, since there is no Haiku 5.6). $4.58 in all, including a first run whose unpinned "default" switched from Fable 5.2 to Opus 5.5 after one task. That run and its Sonnet 5.5 column are kept in `results/e04/claude-default-bare-v4` and `claude-claude-sonnet-5-5-bare-v4` (4/5 and 3/5). Raw replies are saved as `<task>.reply.txt` from the pinned rerun on.

| Task | Fable 5.2 | Opus 5.6 | Sonnet 5.6 | Haiku 5.5 | Bound |
|---|---|---|---|---|---|
| dec-5 | 0.00488 | 0.00488 | 0.00488 | ✗ 0.01149 | 0.0070 |
| dec-6 | 0.01685 | 0.01423 | 0.01685 | ✗ 0.06718 | 0.060 |
| dec-7 | 0.00543 | 0.00340 | ✗ no valid code | ✗ 0.06795 | 0.016 |
| dec-8 | 0.00301 | 0.00259 | ✗ 0.00393 | ✗ 0.00462 | 0.0036 |
| dec-9 | 0.00103 | ✗ empty reply | ✗ no valid code | ✗ 0.00248 | 0.0015 |
| **Score** | **5/5** | **4/5** | **2/5** | **0/5** | |
| Cost | $2.00 | $0.77 | $0.33 | $0.02 | |

What this says:

- **Version 4 spreads the models out much more than version 3**, where 11 of 14 new tasks were passed by everyone. Here no task was passed by all four models, and the order is Fable, Opus, Sonnet, Haiku. Every Haiku answer was a working decoder that missed its bound: matching or correlated matching where the task needed maximum likelihood, BP+OSD or fitted noise.
- **Several decoders beat our references.** On dec-6, Fable, Opus and Sonnet reached 0.014 to 0.017, against 0.047 for our BP+OSD. Fable's file shows how: both observables are Z-type, so it used maximum likelihood on the 24 detectors that bear on them, a lookup table our reference did not use. A bound near 0.025 would still pass all three and fail BP+OSD, and it would change no score here. On dec-7, Opus reached 0.0034 against our 0.0104. The bounds still separate the plausible wrong decoders, but a tighter reference would allow tighter bounds.
- **Three of the four Opus and Sonnet failures are about the reply, not the decoder.** Sonnet 5.6 twice wrote out a tool call, although tools are off, instead of or before its code. Opus 5.6 returned an empty reply on dec-9, with 739 output tokens billed. Only Sonnet's dec-8 (0.00393 against 0.0036) is a real miss.
- **With 5 tasks and one run each, the intervals overlap widely** (Fable 57% to 100%, Opus 38% to 96%, Sonnet 12% to 77%, Haiku 0% to 43%). Before comparing Opus with Sonnet, the bare prompt should say that no tools are available, replies without usable code should be counted apart from wrong decoders, and each model should get several runs.

### Version 4 repeats with a no-tools prompt (25 December 2026)

Three of the four Opus and Sonnet failures above were malformed replies. So the bare reply rule in `qwb/agents.py` now says the model has no tools and must not write tool calls. `agent.py` also counts replies that do not parse or define no `solve()` (`no_usable_code` in `score.json`), and `--run-tag` labels repeat runs. Then Opus 5.6 and Sonnet 5.6 ran three times each, until the budget stopped the batch partway through the third runs ($3.60 recorded; the cap was $3.50, see below).

| Run | Opus 5.6 | Sonnet 5.6 |
|---|---|---|
| r1 | 5/5 ($1.00) | 5/5 ($0.44) |
| r2 | 5/5 ($1.03) | 5/5 ($0.45) |
| r3, partial | 2/2 ($0.32) | 4/4 ($0.36) |

Logical error rates per task, in run order:

| Task | Bound | Opus 5.6 | Sonnet 5.6 |
|---|---|---|---|
| dec-5 | 0.0070 | 0.00488 ×3 | 0.00488 ×3 |
| dec-6 | 0.060 | 0.01423 ×3 | 0.01685, 0.01412, 0.01412 |
| dec-7 | 0.016 | 0.00340, 0.00332 | 0.00360, 0.00562, 0.00535 |
| dec-8 | 0.0036 | 0.00259 ×2 | 0.00263, 0.00265, 0.00256 |
| dec-9 | 0.0015 | 0.00093, 0.00035 | 0.00038, 0.00035 |

What this says:

- **The prompt fix removed the format failures**: 0 unusable replies in 26 answers, against 3 in 10 before. All 26 passed.
- **Version 4 does not separate Fable 5.2, Opus 5.6 and Sonnet 5.6.** The earlier gap came from malformed replies. Sonnet's one real miss (dec-8) passed all three times here. Version 4 separates these three only from Haiku 5.5, whose single run (old prompt) failed all five tasks with working decoders. Rerun with the new prompt (`claude-claude-haiku-5-5-bare-v4-r1`, $0.02): 1/5. dec-7 passed at 0.0062, but grading took 181 of the 300 seconds allowed. The other four decoders ran but missed their bounds; on dec-5, dec-6 and dec-9 its rates equal those of plain or correlated matching.
- **The models beat several of our references.** dec-9 reached 0.00035 against our correlated matching's 0.0010, dec-7 0.0033 against our BP+OSD's 0.0104, and dec-6 0.014 against 0.047. Harder tasks should start from stronger references and tighter bounds, near what the best of these decoders reach.
- **Budget overrun:** the batch's budget stop fired at $3.29 but left two processes running, which made more calls for about a minute. The recorded total is $3.60. One or two calls cut off mid-answer are not in the ledger, so the true total may be up to about $0.35 higher. The fix: `agent.py --budget-usd` stops inside the run itself, before any task that could take it past its share, so no process outlives the stop. Parallel runs each get their own share, and outside scripts that watch the ledger are no longer used to stop paid runs. E1's `search.py --budget-usd` already works this way.

## Version 5: tight bounds (25 December 2026)

Version 4 no longer separates Fable 5.2, Opus 5.6 and Sonnet 5.6, and their best decoders beat our references. Version 5 (`tasks_v5.py`, `run.py --suite v5`) keeps three version 4 settings and sets each bound between the best decoder seen and the next best, with more shots. The references and plausible wrong solutions are the models' own version 4 answers, frozen in `v5_data/`.

| Task | Setting | Reference (rate) | Plausible wrong (rate) | Bound | Shots |
|---|---|---|---|---|---|
| dec-6t | two Steane blocks, both observables | Opus 5.6: exact state-tracking maximum likelihood (0.0140) | Fable 5.2: maximum likelihood on the Z detectors only (0.0161) | 0.0150 | 300,000 |
| dec-7t | d=5 colour code, 5 rounds | Opus 5.6: all one- and two-mechanism explanations (0.0030) | Fable 5.2 (0.0054) | 0.0042 | 100,000 |
| dec-9t | d=5 surface code, mostly Y noise | Sonnet 5.6: beam-search maximum likelihood (0.00035) | Opus 5.6's first decoder (0.00093); correlated matching 0.0010 | 0.0006 | 300,000 |

dec-8 was not tightened. On a million shots the best decoders reach 0.00254, our fitted matching 0.00262 and the weakest passing answer 0.00293, too close for a fair bound. Time limits are 300 to 900 seconds, because the best decoders are slow (dec-9t's reference takes 81 seconds on 4 cloud cores). Self-test: 3/3 (about 2 minutes).

### Version 5 score (25 December 2026)

Two runs each, no-tools prompt, models pinned, each run with its own in-process budget share. $6.01 of a $7 cap. Fable's second run went $0.87 over its $1.60 share, because the stop estimates the next task from the dearest so far ($0.74) and dec-7t cost $1.74. The two stops left 3 of Fable's 6 tasks unasked.

| Task | Bound | Fable 5.2 | Opus 5.6 | Sonnet 5.6 |
|---|---|---|---|---|
| dec-6t | 0.0150 | 0.01400 / 0.01400 | 0.01400 / 0.01400 | 0.01400 / 0.01400 |
| dec-7t | 0.0042 | not asked / 0.00297 | 0.00297 / 0.00297 | 0.00300 / 0.00301 |
| dec-9t | 0.0006 | not asked / not asked | 0.00034 / 0.00035 | 0.00034 / 0.00033 |
| Cost per run | | $0.95, $2.47 | $1.02, $0.83 | $0.37, $0.37 |

All 15 answers passed, with no unusable replies. All three models reach the reference decoders' rates to within sampling noise, which suggests these settings are solved close to optimally. Tighter bounds would not separate them. Cost does: a full pass cost $0.37 on Sonnet 5.6 and about $0.92 on Opus 5.6, and Fable's single answers cost $0.74 to $1.74. A version 6 that separates the top models needs another kind of difficulty: codes too large for near-optimal decoding to be practical, or a strict limit on decoding time.

## Version 6: distance-7 codes (25 December 2026)

Version 5's settings turned out to be solved close to optimally by all three top models, with methods that work at distance 5: exact maximum likelihood, enumeration of low-weight explanations, beam search. Version 6 (`tasks_v6.py`, `run.py --suite v6`) moves to distance 7, where those methods stop scaling. Each bound sits between the Tesseract search decoder and the best standard tool. The reference uses `tesseract-decoder`, now an optional extra (`uv sync --extra decoders`, pinned because only dev releases exist on PyPI). The prompts do not mention it.

| Task | Setting | Reference: Tesseract | Plausible wrong | Others measured | Bound | Shots |
|---|---|---|---|---|---|---|
| dec-10 | d=7 surface code, 7 rounds, data noise mostly Y (336 detectors) | 0.00058 | correlated matching 0.00289 | BP+OSD about 0.0016, matching 0.0089 | 0.0012 | 100,000 |
| dec-11 | d=7 colour code, 7 rounds, p = 0.0015 (126 detectors) | 0.00025 | BP+OSD (order 7) 0.0038 | matching 0.066 | 0.0015 | 40,000 |

Reference and plausible-wrong rates are on the checker's own shots. Rates under "Others measured" come from 20,000 shots or fewer. Self-test: 2/2 (about 25 minutes on 4 cloud cores). Time limits are 1,200 seconds; Tesseract needs about 5 minutes on 4 cloud cores for each task.

### Version 6 score (25 December 2026)

Two runs each, no-tools prompt, models pinned, without `tesseract-decoder` installed. $9.15 of a $10 cap. Each model's grading was first pinned to 4 logical CPUs, which are only 2 physical cores on that machine. Fable's first dec-11 answer adapts to its time budget, so it failed there (0.00217). Re-graded alone on 4 physical cores, as the task promises, it passes (0.00118). That re-grade is the score below. Both score files are kept.

| Task | Bound | Tesseract | Fable 5.2 | Opus 5.6 | Sonnet 5.6 |
|---|---|---|---|---|---|
| dec-10 | 0.0012 | 0.00058 | 0.00112 / 0.00118 | 0.00053 / 0.00067 | 0.00062 / 0.00057 |
| dec-11 | 0.0015 | 0.00025 | 0.00118 / 0.00030 | 0.00025 / 0.00030 | 0.00025 / 0.00025 |
| Passed | | | 4/4 | 4/4 | 4/4 |
| Cost | | | $6.97 | $1.69 | $0.49 |

What this says:

- **No model needed Tesseract to match it.** On both tasks, Opus 5.6 and Sonnet 5.6 wrote their own search decoders, unprompted: a matching pass followed by beam search over error sets on the hard shots, or an A*-style search. Their error rates equal Tesseract's within sampling noise. Sonnet's second dec-11 answer wrote and compiled its search in C.
- **Fable 5.2 passed everything, but with weaker methods on three of four answers.** On dec-10 it used belief propagation followed by matching, about twice the reference's error rate, just under the bound. On its first dec-11 answer it ran BP+OSD once per candidate answer and summed. Its second dec-11 answer searched low-weight error sets, like Opus and Sonnet.
- **Pass counts no longer separate the top models; error rate and cost do.** Sonnet 5.6 matched Opus 5.6 for about 30% of the cost, and Fable 5.2 cost four times Opus for worse rates.
- **Grading hardware matters for decoders that watch the clock.** Grade one answer at a time on the promised number of physical cores, and record the CPU with each score. `qwb/sandbox.py` now also kills a candidate's worker processes when grading ends or times out, so a timed-out decoder cannot slow the next one.

### Graded score for versions 5 and 6 (25 December 2026)

Pass or fail no longer separates the top three models, so `graded.py` scores the answers already collected (no new model calls). Each answer's score is its error rate divided by the reference decoder's (1.0 matches the reference; lower is better). Cost comes from the ledger, and a re-grade on the promised hardware replaces the original row. Output: `results/e04/graded-v5-v6.json`.

| Model | v5 geometric mean (worst) | v5 cost per answer | v6 geometric mean (worst) | v6 cost per answer |
|---|---|---|---|---|
| Sonnet 5.6 | 0.98 (1.00) | $0.12 | 1.01 (1.07) | $0.12 |
| Opus 5.6 | 0.98 (1.00) | $0.31 | 1.06 (1.20) | $0.42 |
| Fable 5.2 | 0.99 (1.00), 3 answers | $1.14 | 2.17 (4.72) | $1.74 |

On version 5, all three sit at the reference: those settings are solved. On version 6, Sonnet and Opus stay at Tesseract's level, while Fable's answers average twice its error rate. The 4.72 is the clock-adaptive decoder re-graded on 4 physical cores. Sonnet gives the best rate per dollar on both, at about a third of Opus's cost and a fourteenth of Fable's.

Treat the small ratio differences as noise. dec-11's reference makes only about 10 errors on 40,000 shots, so 1.0 against 1.2 is 10 errors against 12. Only Fable's version 6 gap (about 2× on dec-10 in both runs, 4.7× on one dec-11 answer) is clearly larger than sampling noise.

### Still open

- More tasks: 40 to 50 are needed for a ten-point difference to be detectable; version 1 and 2 together give 46, but version 1 is saturated.
- A second model family, once the Gemini CLI is installed.

## Run it

```
uv run python experiments/e04-stim-workflow-bench/run.py --self-test
uv run python experiments/e04-stim-workflow-bench/run.py --export prompts.jsonl
uv run python experiments/e04-stim-workflow-bench/run.py --solutions path/to/solutions
uv run python experiments/e04-stim-workflow-bench/agent.py --setup bare
uv run python experiments/e04-stim-workflow-bench/run.py --suite v2 --self-test
uv run python experiments/e04-stim-workflow-bench/agent.py --suite v2 --setup bare
uv run python experiments/e04-stim-workflow-bench/run.py --suite v3 --self-test
uv run python experiments/e04-stim-workflow-bench/agent.py --suite v3 --setup bare
```
