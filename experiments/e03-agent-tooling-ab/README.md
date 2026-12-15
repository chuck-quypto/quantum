# E3. Do MCP servers and skills make agents better at Qiskit?

> **Corrected 15 December 2026.** This is a pilot, not a completed A/B. In the `docs` and `skills` arms every run finished in one turn: the agent never called the documentation server or read a skill. So the result measures the cost of offering tools on tasks the model answers from memory, not whether the tools help when used. With 27 or 28 paired tasks, of which only six ever fail in any arm, each comparison has at most three discordant pairs, so no realistic effect could have reached significance. Most of the "34 failing references" are our Windows environment or harness, not Qiskit drift. See the [consistency review](../../docs/reviews/2026-12-15-consistency-review.md) (C6) and the [code review](../../docs/reviews/2026-12-15-code-review.md) (M4).

Status: **Pilot, underpowered.** No detectable difference at this size. One agent (Claude Code; the model name was recorded only as "default"), one suite, 46 to 48 runs per setup, stopped by the usage limit. The plan also called for Gemini as a second agent, the API-drift set and QuantumKatas.

IBM ships tool servers and skill packs for coding agents and has published no measurement of whether they help. This experiment runs the same tasks in four setups and compares pass rates on hidden tests.

| Setup | What the agent may use |
|---|---|
| `bare` | Nothing. One reply, the code is taken from it. |
| `docs` | Only IBM's Qiskit documentation server. |
| `skills` | Only IBM's Qiskit skill pack (read access). |
| `repair` | A shell and file tools: it may run its code and fix it before finishing. |

Tasks come from Qiskit HumanEval and its hard variant (151 tasks each). The tests are not in the prompt, but in the `repair` and `skills` setups the agent has file or shell access on a disk that holds them, so isolation is not guaranteed. Results are compared with paired tests, and every run records its cost.

## Pilot results (10 December 2026)

Ran on local Windows (`Qiskit 2.6.3`, live `qiskit-docs-mcp-server 0.3.0`, `Qiskit/skills`, Claude Code default model) across 27–28 paired `qhe-hard` tasks (including 19 `intermediate`/`difficult` tasks × 2 samples; 189 total runs in `results/e03/runs.jsonl`, stopping cleanly at Claude's weekly usage limit on task 20).

| Setup | Runs (`n`) | Pass rate | 95% Wilson CI | USD / solved | Sec / task |
|---|---:|---:|---|---:|---:|
| `bare` | 48 | **89.6%** | 77.8% – 95.5% | **$0.136** | 7.0 s |
| `docs` (live IBM MCP) | 48 | 83.3% | 70.4% – 91.3% | $0.156 | 7.6 s |
| `skills` (IBM skill pack) | 47 | **91.5%** | 80.1% – 96.6% | $0.283 (2.1× bare) | 6.7 s |
| `repair` (shell + files) | 46 | 82.6% | 69.3% – 90.9% | $0.217 (1.6× bare) | 17.3 s |

**Paired exact McNemar tests (27–28 paired tasks):**
- `bare` vs `docs`: 0 vs 1 (`p = 1.000`)
- `bare` vs `skills`: 1 vs 0 (`p = 1.000`)
- `bare` vs `repair`: 0 vs 2 (`p = 0.500`)
- `repair` vs `skills`: 3 vs 0 (`p = 0.250`)

**No detectable difference between any setup and `bare`, and the test could not have detected one.** The intervals span 15 to 25 points. What the pilot does show is cost: `skills` cost **2.1×** as much per solved task (`$0.283` vs `$0.136`) from prompt overhead alone, and `repair` took **2.5×** longer (`17.3 s` vs `7.0 s`) and cost **1.6×** as much. On `qiskitHumanEval/37` (a Qiskit 2.6 `Sampler`/`DataBin` API-drift trap), all four setups failed 2/2 times. The Wilson intervals pool repeated samples of the same task as if they were independent.

**Reference solutions under Qiskit 2.6.3.** 117 of 151 `qhe-hard` reference solutions pass their own tests here (`canonical-qhe-hard.json`; for the easier `qhe` suite it is 121 of 151). Of the 34 failures, 10 are timeouts, 7 are Windows `PermissionError` on `~/.qiskit`, 3 are missing optional plotting libraries, 4 are `SamplerOptions` type errors, 9 are assertion failures and 1 is a retired cloud function. At least 20 of the 34 are our environment or harness, so at most 14 can be version drift. Failing tasks are skipped.

What the pilot established:

- **The easy tasks carry no signal.** A current model passes them with no tools.
- **The agent did not use the tools it was offered** (see the banner). A fair test needs tasks where memory fails, such as version-specific questions.
- **Tools cost money even unused**: 2.1× per solved task for skills.
- **Variance is large.** In both early repair failures the agent returned a different type than the hidden test expects, and rerunning one of them passed. Multiple samples per task are needed.

## What a real test needs

1. Tasks where version knowledge matters: the API-drift set (arXiv:2607.04072) and a QuantumKatas sample, with enough tasks to detect a 10-point difference.
2. Three samples per task, the model name recorded, and Gemini as a second agent.
3. The tests moved off the disk the agent can read.
4. Budget: at pilot prices, 120 tasks in four setups with three samples is roughly 150 dollars of usage at list price, most of it in the repair and skills setups. On a subscription it counts against the usage limit instead, which this pilot hit.

## Run it

```
uv run python experiments/e03-agent-tooling-ab/run.py fetch
uv run python experiments/e03-agent-tooling-ab/run.py canonical --suite qhe-hard
uv run python experiments/e03-agent-tooling-ab/run.py agent --suite qhe-hard --setups bare repair --difficulty intermediate difficult --limit 20
uv run python experiments/e03-agent-tooling-ab/run.py report
```
