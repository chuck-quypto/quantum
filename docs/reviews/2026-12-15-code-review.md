# Code quality and correctness review, 15 December 2026

Scope: every line of `qwb/`, `tests/`, `.github/workflows/ci.yml` and the experiment code for E1, E2, E3, E4, E5, E6, E8, E9, E11 and E12, read against the committed result files in `results/`. This review does not fix anything. Document, article and roadmap consistency are covered by the two sibling reviews.

Reviewed at commit `76abfae` (the only commit on `main`).

## Bottom line

The core library (`qwb/referees`, the ledger, the statistics helpers) is small, readable and mostly correct. The problems are in the experiments added most recently. Four of the ten experiments have a headline number that the code does not support:

| Experiment | Headline as committed | Verdict |
|---|---|---|
| E12 AI transpiler | AI depth is 0.41x Qiskit's, p = 1.6e-8 | **Invalid.** The AI output is never translated to the device basis, so its gates are counted in different units (C1). |
| E11 GHZ on hardware | F = 0.54 to 0.67, "certifies genuine 12-qubit entanglement" | **Unsupported.** The formula is not a fidelity or a lower bound. The rigorous bound from the same data is 0.39, 0.51 and 0.41 (C2). |
| E6 NTU decoder on Willow | zero-shot 48.5%, fine-tuned 12 to 13% | **Not interpretable.** A published decoder at coin-flip accuracy is the signature of a broken integration, and nothing in the code rules that out (C3). |
| E8 IonQ quantum head | quantum head 50.2% vs classical 85% | **Not interpretable.** The quantum arm is statistically identical to its own shuffled-label control, so no trained quantum model was ever compared (C4). |
| E9 hardware part | 24 QPU seconds used across E9 and E11 | **Number is made up by a fallback.** Real usage was never read (H1). |
| E5 decoder | model ties correlated matching at 100M to 300M shots | Numbers reproduce, with caveats on seeding, the noise label and the held-out set (H3, H4, H5). |
| E1 popcount search | 7,240 to 1,467 | Result re-verified here on 2 million extra inputs. The referee itself can be gamed (H2). |
| E2, E3, E4 | | No correctness bugs that change a reported number. Design and coverage issues only. |

Before any of the newly authorised IBM minutes are spent, H1 must be fixed: the budget guard does not cap a running job and the ledger does not hold real usage.

## What was checked by running code

- `pytest tests`: 9 passed (after installing torch; the CI job passes on `main`).
- `ruff check qwb tests experiments`: 48 style findings, 2 with the CI rule set (`F`), none of them bugs.
- E5 held-out set regenerated (2,000,000 shots, seed 2000, stim 1.16.0, pymatching 2.4.0): 12,010 matching errors and 10,449 correlated-matching errors, identical to every committed E5 file except one (H4).
- E1 `best.py` rebuilt and re-refereed: score 1,467 confirmed. An extra 2,000,099 inputs at n = 32 and 2,000,051 at n = 16 (all-zeros, all-ones, one-hot, one-cold, prefixes, and random inputs at bit densities 0.05 to 0.95) all pass, with clean ancillas.
- E1 referee attack: a candidate that subclasses `ReversibleCircuit` and overrides `cost()` is accepted with score 0 (H2).
- E8 statevector simulator compared with Qiskit on random parameters: fidelity 1.0000 on three inputs. The simulator is correct; the problem is training (C4).
- PyTorch default generator printed in two fresh processes: different seed and different `nn.Linear` initial weights each time (H3).

Not checked: anything needing the Willow data, the NTU checkpoint, SST-2 embeddings, IBM credentials or `qiskit-ibm-transpiler` models. None of those are reachable from the review environment.

## Critical findings

### C1. E12 compares circuits in different gate sets

`experiments/e12-ai-transpiler-bench/run.py:67-73` builds the AI pass manager from `coupling_map` only. `run.py:80` gives Qiskit the full `backend`, so Qiskit's output is translated to the native basis (`cz`, `sx`, `rz`). The AI output is not. `circuit_metrics` (`run.py:52-56`) then counts only gates named `cz, cx, ecr, swap, rzz, iswap`.

The committed rows prove it by arithmetic:

- QFT on 10 qubits has 10 H, 45 controlled-phase and 5 SWAP gates, 60 in total. The AI row reports 98 total gates and 43 "two-qubit gates". 98 - 43 = 55 = 10 H + 45 controlled-phase. So the 45 controlled-phase gates are still in the circuit, are not counted as two-qubit gates, and the 43 counted gates are all SWAPs (each worth three native gates).
- Quantum Volume on 10 qubits has 50 two-qubit unitary blocks. The AI row reports 160 total and 110 two-qubit. 160 - 110 = 50. The 50 blocks are uncounted and each will cost up to three native two-qubit gates.

Depth, two-qubit count and total gates for the AI method are therefore all understated by an unknown factor. The depth ratio 0.4055 and both Wilcoxon p-values (`run.py:119`, `run.py:121`) are artefacts. Further issues in the same file:

- The suite has 42 rows but far fewer independent circuits. QFT is identical for every seed (`run.py:31-32`); EfficientSU2 and ZZFeatureMap differ only in angles, which do not change gate counts. The Wilcoxon test treats all 42 as independent.
- No referee. Nothing checks that the AI output implements the same circuit as the input, which breaks the project's own rule that every experiment has an independent check.
- The first AI call includes model loading in its wall time.

### C2. E11 "fidelity" is not a fidelity and the entanglement claim does not follow

`experiments/e11-ten-qpu-minutes/run.py:70` computes `0.5 * (population + <X...X>)` and `run.py:77` reports `entangled_gt_0_5`.

The GHZ fidelity is `population/2 + Re(rho[0..0, 1..1])`. The X-parity expectation equals the sum of every anti-diagonal coherence, not only the GHZ one, so the code's value can exceed the true fidelity. A concrete counterexample: the product state `|+>^12` has population 2/4096 and X-parity 1, so the code returns 0.50024 and flags a state with no entanglement at all as "genuinely 12-qubit entangled".

What the two measured bases do support is the standard two-setting stabilizer bound, `F >= population + <X...X>/2 - 1/2`. Applied to `results/e11/ghz12-hardware.json`:

| Strategy | Code's value | Rigorous lower bound | Entanglement certified? |
|---|---|---|---|
| linear_opt0 | 0.540 | 0.393 | No |
| tree_opt3 | 0.671 | 0.506 +/- 0.009 | No (0.6 standard errors above 0.5) |
| tree_opt3_dd | 0.613 | 0.413 | No |

Also: no error bars are computed anywhere; the "dynamical decoupling hurt by 5.9 points" comparison is across two separate jobs with no repeat, so drift and shot noise are not separated from the effect; and the linear and tree strategies differ in both circuit and optimisation level.

### C3. E6 NTU result has an unverified integration

`results/e06/willow-r10-ntu-d7-z-r10.json` reports zero-shot error 48.46% for a published 30M-parameter decoder, on data where plain matching gets 2.75%. The shuffled-label control scores 40.88%, which implies the classes are unbalanced and a constant predictor would score about 41%. So the pretrained model is worse than predicting a constant. The README treats this as a finding about the model. The code offers several ordinary explanations that were never excluded:

- `finetune_ntu.py:117-118` loads the checkpoint with `strict=False` and only prints the count of missing and unexpected keys. There is no assertion, and the Colab log is not committed, so a partly or wholly unloaded model would run silently.
- `finetune_ntu.py:48-54` multiplies Willow detector coordinates by two to fit the upstream mapper. Nothing checks that the resulting layout, stabilizer type assignment or detector ordering matches what the checkpoint was trained on.
- `finetune_ntu.py:95` and `:180` take `logits[:, -1]` as the answer without a check on what that index means for a 10-round input.
- There is no positive control: the pipeline was never run on simulated data of the kind the checkpoint was trained on, where it must score well.

The fine-tuned numbers (11.7% to 13.3%, four to five times worse than matching) are what training a large model nearly from scratch on 35,000 shots would give. Until a positive control passes, E6 Part 2 says nothing about the NTU decoder or about fine-tuning.

Other E6 issues are listed under M8.

### C4. E8 never trained a quantum model

`results/e08/sst2-20seeds-10q.json`: the entangled quantum head scores 50.18% (64 examples) and 49.67% (512 examples). Its shuffled-label control scores 49.89% and 50.72%; the paired tests between them give p = 0.63 and p = 0.10. The model under test is indistinguishable from the null control in both regimes, while the same head without entangling gates reaches 55% and 69%.

The simulator is not the cause (it matches Qiskit exactly). The training loop is the likely cause: `experiments/e08-ionq-llm-head/run.py:193-198` runs 40 full-batch gradient steps, so "40 epochs" is 40 optimiser updates in total. With three rings of CNOTs before single-qubit Z readout (`run.py:134-145`), the measured expectation values start near zero (mean absolute value 0.07 at initialisation in a local probe), and 40 steps do not move them.

The fair-baseline rule cuts both ways. A quantum arm that never leaves chance is a failed training run, not evidence that "the quantum head loses by 35 points". The paired statistics against classical models are also inflated (M5).

## High findings

### H1. QPU accounting and the budget guard

1. **Recorded usage is invented.** `e09-quantum-kernel-collapse/run.py:159` and `e11-ten-qpu-minutes/run.py:135` and `:154` fall back to 10.0, 8.0 and 6.0 seconds when `job.usage()` is not a positive number. `results/ledger.jsonl` lines 252, 254 and 256 record "actual 10.00s", "actual 8.00s" and "actual 6.00s", exactly the fallbacks. The real usage of all three hardware jobs is unknown, and the "about 24 QPU seconds" in the E11 README is the sum of the fallbacks.
2. **Nothing caps a running job.** `BudgetGuard` (`qwb/qpu.py:54-65`) checks the caller's estimate. Neither experiment sets `max_execution_time` on the sampler, so a job can run past `max_job_seconds`.
3. **Estimates are hard-coded guesses** (20, 15 and 12 seconds at `e09 run.py:165`, `e11 run.py:141` and `:160`), against the guard's own docstring (`qwb/qpu.py:58`) and the `qpu-guard` skill.
4. **The guard's memory depends on the working directory.** `qwb/ledger.py:20` resolves `results/ledger.jsonl` relative to the current directory and `qwb/qpu.py:45` uses it by default. Run from any other directory and the guard sees zero past spend.
5. `BudgetGuard.run` is untested (`tests/test_referees.py:59-68` covers `authorize` only).

### H2. The E1 referee trusts the candidate's own object

`experiments/e01-referee-kit/evaluate.py:31` accepts any subclass of `ReversibleCircuit`, and `:36` asks that object for its own cost. The candidate module is also imported into the same interpreter as the referee, so it could patch `verify` directly. Demonstrated: a subclass overriding `cost()` is accepted with Toffoli count 0 and score 0. A search loop that rewards low scores will find this eventually.

The committed `best.py` does not do this. It returns a plain `ReversibleCircuit` and was re-verified as described above.

### H3. E5 and E6 model initialisation is not seeded

`experiments/e05-honest-small-decoder/train.py:217` constructs the model before `fit` calls `torch.manual_seed(seed)` at `:87`. In torch 2.15 the default generator starts from a different seed in every process (confirmed), so the first model of every run has unreproducible initial weights. Later models in the same process inherit generator state from earlier ones, so "seed 1" depends on which seeds and controls ran before it. `e06-willow-finetune/finetune_residual.py:156` has the same pattern for the pretrained model.

Consequences: no E5 model number can be reproduced exactly, the per-seed spread is not a clean seed effect, and the claim in `train.py:85-86` that a resumed run "takes exactly the same steps" holds only within one run.

### H4. The E5 held-out set is assumed identical across runs but is not verified

Every E5 file is nominally scored on the same 2,000,000 shots (seed 2000). The seven other d = 5 files with a 2,000,000-shot test set agree: 12,010 matching errors. `results/e05/d5-r5-p0.003-z-100000000-packed-gpu-verify.json` reports 11,904 (0.5952%) for matching and 10,452 for correlated matching. Either the shots or the decoder behaved differently on that machine that day. No result file records the stim or pymatching version, a hash of the test detectors, or the git commit, so the cause cannot be recovered. That file is the three-seed result quoted in the E5 README, and comparing it with the Tesseract and belief-matching numbers from a different file is no longer a paired comparison.

### H5. The noise model labelled SI1000 is not SI1000

`qwb/referees/qec.py:18-28` passes four parameters to Stim's generator. Counting the instructions in the generated d = 5 circuit gives `DEPOLARIZE1(p)` after single-qubit Cliffords, where SI1000 specifies p/10, and no idle error on data qubits during measurement and reset, where SI1000 specifies 2p. The label "SI1000" is written into every result (`train.py:237`, `baselines.py:143`), the docstring, and the `stim-memory` skill. Absolute error rates are not comparable with published SI1000 numbers.

## Medium findings

**M1. Test and CI coverage is thin.**
- `tests/test_referees.py:39` asserts a tuple, which is always true. The determinism check is never tested.
- CI (`.github/workflows/ci.yml:21-23`) runs `pytest tests` and lints `qwb` and `tests` with one rule family. No experiment file is linted, imported or tested. `pyproject.toml` lists `experiments` as a test path but it contains no tests.
- Untested: `BudgetGuard.run`, `sandbox.run_candidate`, `agents.run_agent`, `qec.sample_packed`, `qec.detector_grid`, `acts_as_on_clean_ancillas`, every E4 checker, every statistic beyond one happy-path case each.
- `experiments/e04-stim-workflow-bench/run.py:4` promises that perturbed answers must fail; `run.py:96-108` only tests a `None` answer.

**M2. Sampled verification has a blind spot.** `qwb/referees/reversible.py:139` draws at most 62 random bits. For the adder and comparator at n = 32 (64 input bits) the top two bits of `b` are always zero. Sampling is uniform only, so rare-pattern bugs such as long carry chains are unlikely to be hit. The headline score is taken at n = 32.

**M3. E1 search loop.** `search.py:83-99` does not detect agent errors, so a usage-limit reply is logged as a failed round (rounds 4 and 5 of the committed log have zero tokens and zero cost). `search.py:87` lets a timeout crash the loop, and `:157` writes the log only at the end, so a crash loses the run.

**M4. E3 agent comparison.**
- In the `repair` and `skills` setups the agent has shell or file-read tools (`qwb/agents.py:56`, `:62`) while the benchmark's tests and reference solutions sit in `experiments/e03-agent-tooling-ab/data/` on the same disk. "The agent never sees the tests" is a hope, not a guarantee.
- 30 of 151 and 34 of 151 reference solutions fail in this environment and are dropped (`run.py:105-107`). Only 28 tasks were run, with unequal counts per setup (48, 46, 48, 47 rows).
- `run.py:141-142` pools repeated samples of the same task into one Wilson interval as if independent.

**M5. E8 statistics.** `run.py:339` pools 20 seeds of predictions on the same 872 test sentences into one McNemar test, which multiplies the apparent sample size by 20. `run.py:320` uses 1.96 for 20 seeds (the t value is 2.09) and the interval ignores test-set sampling error.

**M6. E9 simulator sweep.** The classical baseline picks the best of three C values by cross-validation score (`run.py:92`) while both quantum kernels use C = 1 untuned (`:89-90`). PCA and scaling are fitted on all 60 points before cross-validation (`:83-84`). The docstring says 2 to 16 qubits; the loop stops at 14 (`:82`). On hardware, the mean absolute error against exact values (0.0085 and 0.0031) is at the 1,024-shot noise floor, so the hardware run cannot distinguish the device from a perfect one. The rehearsal used a model of a different device from the one that ran the job.

**M7. E5 checkpoints and bookkeeping.** The checkpoint name (`train.py:176-177`, `:220`) omits epochs, batch, learning rate and width, so a stale checkpoint from a different configuration is resumed silently. Finished seeds are not saved, so a crash reruns them. The same 2M test shots have been reused for every design decision since 4 December. At d = 3, correlated matching is significantly worse than plain matching (p = 2e-17) and nobody has explained why.

**M8. E6 beyond C3.**
- 10,000 test shots per distance. Tesseract against correlated matching at d = 7 is 102 against 132 errors.
- "Zero-shot" picks its flip threshold using real Willow labels (`finetune_residual.py:174`).
- Every fine-tuned residual model, all three seeds and the control, ends at "never flip" and equals matching exactly. The control cannot fail, so it shows nothing.
- The decoding prior is Google's reinforcement-learning-optimised model (`willow_data.py:45`). If that prior was fitted on shots that land in this test split, every baseline is optimistic.
- The notebook clones an unpinned third-party repository and loads an unpinned checkpoint with `weights_only=False` (`finetune_ntu.py:103`), which executes arbitrary code from the file.
- Cached progress is keyed by label only (`finetune_ntu.py:252-255`, `:278`); `elapsed_seconds_prior` is never updated (`:297`, `:390`).

**M9. Environment and provenance.**
- Imports with no entry in `pyproject.toml`: `datasets`, `sentence_transformers` (E8), `dotenv` (E9, E11), `qiskit_ibm_transpiler` (E12, present only through the `agents` extra), `beliefmatching`, `tesseract_decoder` (E5, E6). A fresh `uv sync` cannot run these experiments.
- No result file records the git commit or package versions (torch only, in E5).
- `main` is a single squashed commit dated 12 December and the pull-request list is empty. The history that tied each result to the code that produced it is gone.
- The ledger path is anchored to the repository in E1 and E3 but relative to the working directory in E4 (`agent.py:44`), E5, E6, E8, E9 and E12.

## Low findings

- `reversible.py:64`: `toffoli_depth_upper` is the Toffoli count under another name.
- `stabilizer.py:32`: `max_seconds_hint` is unused.
- `qpu.py:75-76`: settlement writes negative entries; a reservation and its settlement can fall on opposite sides of the 28-day window.
- `agents.py:42-46` and `search.py:102-105`: the longest code block wins, whatever it is.
- `e04 agent.py:48`, `:55`: a "no code returned" placeholder is cached and never retried.
- `e04 checkers.py:10-14`: the 10% relative tolerance on rates accepts some wrong methods.
- `stats.py:43-48`: bootstrap allocates `n_boot x n` indices at once.
- E2 `compare.py`: transcribed constants with no test; arithmetic is correct.
- The notebook imports `os` and `subprocess` twice.

## Repository state worth confirming

The repository is now public and its history was replaced by one commit titled "Initial public release" on 12 December. Project notes still describe it as private. A scan for tokens, keys, addresses and home-directory paths in tracked files found none; the result files do contain IBM job ids and one Windows-relative data path. If the switch to public was not intended, that needs attention before anything else is pushed.

## Recommended order of repair

1. H1: read real usage from IBM, set `max_execution_time`, anchor the ledger path, then correct the ledger entries and the README number. Do this before any new hardware job.
2. C1: translate the AI output to the device basis, count gates in one basis for all methods, add an equivalence check, rerun E12. Expect the headline to change.
3. C2: replace the formula with the stabilizer lower bound (or measure parity oscillations for a real fidelity), add shot-noise intervals, and restate E11's claims.
4. C3: add a positive control on simulated data and assert on checkpoint loading before drawing any conclusion from E6 Part 2.
5. C4: train the quantum head to convergence (mini-batches, more steps, report training accuracy) or relabel E8 as a failed replication of the training setup.
6. H3, H4, H5: seed before model construction; record versions, commit and a test-set hash in every result; either implement SI1000 or rename the noise model. Rerun the three-seed d = 5 result.
7. H2, M2: make the referee compute cost itself from plain data, run candidates in a separate process from the checker, add structured edge-case inputs.
8. M1: fix the tuple assertion, add tests for the guard, checkers and statistics, and lint and import-test the experiments in CI.
