# E4. A Stim workflow benchmark for agents

Existing benchmarks test whether a model can write a quantum circuit. None tests the daily loop of error-correction work: build a memory experiment, derive its error model, decode it, and report a number that is right. This benchmark does, with every answer checked numerically.

Status: **Version 1 complete, and too easy** (see First score). Version 2 is in progress.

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

### First version 2 score (partial, 15 December 2026)

Claude Code, default model (Fable 5.2 at the time), no tools, one reply per task, run on the Windows machine because headless Claude cannot sign in from a cloud session. **8 of 8 tasks run so far passed**: code-1 to code-4, noise-1 to noise-3 and fault-1, at about $0.17 a task. The run stopped at its spending cap before fault-2, the threshold, decoder, size and dem tasks. Those are the tasks built to separate setups, so this is not yet a score for the suite. Solutions are on branch `e04-v2-bare-score` (PR 9).

To finish (it skips tasks that already have a saved solution):

```
uv run python experiments/e04-stim-workflow-bench/agent.py --suite v2 --setup bare
```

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
```
