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

## What version 2 needs

- Tasks that cannot be answered from memory of the Stim documentation: non-standard codes, custom noise models, circuits with a subtle error to diagnose.
- Multi-step tasks where an early mistake changes the final number, such as estimating a threshold from several distances.
- Tasks at sizes where a careless solution is too slow, so that knowing the tools matters.
- 40 to 50 tasks, so that a difference of ten points is detectable.
- A second model family scored for comparison.

## Run it

```
uv run python experiments/e04-stim-workflow-bench/run.py --self-test
uv run python experiments/e04-stim-workflow-bench/run.py --export prompts.jsonl
uv run python experiments/e04-stim-workflow-bench/run.py --solutions path/to/solutions
uv run python experiments/e04-stim-workflow-bench/agent.py --setup bare
```
