# E3. Do MCP servers and skills make agents better at Qiskit?

> **Under revision (2026-12-15).** In the `docs` and `skills` arms the agent never called the docs server or read a skill (every run was one turn), so this measures the cost of offering tools, not whether they help. With at most three discordant pairs per comparison the test could not detect an effect. Most of the "34 failing references" are our environment, not Qiskit drift. The stale pilot section below contradicts the results; treat this as a pilot. See the [consistency review](../../docs/reviews/2026-12-15-consistency-review.md) (C6).

IBM ships tool servers and skill packs for coding agents and has published no measurement of whether they help. This experiment runs the same tasks in four setups and compares pass rates on hidden tests.

| Setup | What the agent may use |
|---|---|
| `bare` | Nothing. One reply, the code is taken from it. |
| `docs` | Only IBM's Qiskit documentation server. |
| `skills` | Only IBM's Qiskit skill pack (read access). |
| `repair` | A shell and file tools: it may run its code and fix it before finishing. |

Tasks come from Qiskit HumanEval and its hard variant (151 tasks each). The agent never sees the tests. Results are compared with paired tests, and every run records its cost.

## State: local 4-arm A/B complete (10 December 2026)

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

**No tool setup beat `bare` significantly.** Meanwhile, `skills` cost **2.1×** as much per solved task (`$0.283` vs `$0.136`) from prompt overhead, and `repair` took **2.5×** longer (`17.3 s` vs `7.0 s`) and cost **1.6×** as much. On `qiskitHumanEval/37` (a Qiskit 2.6 `Sampler`/`DataBin` API-drift trap), all four setups failed 2/2 times.

**Benchmark drift under Qiskit 2.6.3 (`canonical-qhe-hard.json`):** Only **117 of 151** reference solutions pass their own tests (34 fail due to `SamplerOptions` API changes, deprecated cloud `ibm/transpiler-function`, missing optional plotting libraries, or IBM account access).

What the pilot did establish:

- **The benchmark has drifted.** It was written for Qiskit 2.4. Under the 2.6 we install, 30 of the 151 reference solutions fail their own tests: some need an IBM account, some use removed features, some have assertions that no longer hold. Those tasks are skipped, and the list is in `results/e03/canonical-*.json`. Anyone scoring a model on this benchmark without checking this will under-report.
- **The easy tasks carry no signal.** A current model passes them with no tools. The full run should use the intermediate and difficult tasks, plus harder suites.
- **The agent did not use the tools it was offered.** In the docs and skills setups every task took a single turn. On tasks this easy the model answers from memory. A fair test needs tasks where memory fails, such as version-specific questions.
- **The docs setup could not be tested from the cloud session.** The server starts, but the cloud session's network rules block IBM's documentation site, so every search fails. This arm has to run on a local machine.
- **Tools cost money even unused.** The skills setup cost about five times the bare setup per task, only from the extra instructions loaded into each request.
- **The two repair failures look like variance.** In both, the agent returned a different type than the hidden test expects. Rerunning one of them passed. Multiple samples per task are needed.

## Before the full run

1. Run from a machine that can reach IBM's documentation site.
2. Use tasks where version knowledge matters: the API-drift set (arXiv:2607.04072) and a QuantumKatas sample.
3. Three samples per task, and Gemini as a second agent.
4. Budget: at pilot prices, 120 tasks in four setups with three samples is roughly 150 dollars of usage at list price, most of it in the repair and skills setups. On a subscription it counts against the usage limit instead, and the pilot alone was enough to hit that limit once.

## Run it

```
uv run python experiments/e03-agent-tooling-ab/run.py fetch
uv run python experiments/e03-agent-tooling-ab/run.py canonical --suite qhe-hard
uv run python experiments/e03-agent-tooling-ab/run.py agent --suite qhe-hard --setups bare repair --difficulty intermediate difficult --limit 20
uv run python experiments/e03-agent-tooling-ab/run.py report
```
