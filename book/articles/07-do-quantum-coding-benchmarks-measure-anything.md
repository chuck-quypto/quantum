# Do quantum coding benchmarks measure anything?

> **Under revision (2026-12-15).** The E3 conclusions are narrower than written: the agent never used the docs server or skills, and the test was too small to detect an effect. At least 20 of the "34 failing references" are our Windows environment or harness, not version drift. The E4 results stand. See the [consistency review](../../docs/reviews/2026-12-15-consistency-review.md) (C6).

*Article 7 of the series. Built from E3 (local 4-arm Qiskit MCP/skills A/B), E4 (Stim workflow benchmark), and the ORNL benchmark audit (`arXiv:2610.28678`).*

Vendor toolkits for coding agents now ship with MCP servers, skill packs, and leaderboard charts—usually without a single controlled A/B measurement showing whether the tools actually improve pass rates or how much extra they cost.

When we set out to measure IBM's Qiskit MCP servers and Qiskit agent skills on our own workbench, we ran into a prior problem: **the standard quantum coding benchmarks are either saturated or quietly broken.**

## What breaks before you even test a model

An October 2026 audit from Oak Ridge National Laboratory (`arXiv:2610.28678`) tested five quantum code-generation suites across 15 models and found three uncomfortable facts:
1. Standard Qiskit HumanEval is saturated at **98.7%**.
2. One popular benchmark suite **never actually ran its tests**.
3. After correcting for multiple comparisons, **the gap between the top two models is not statistically significant on any suite**, and much of the reported variance came from harness bugs (such as a token cap that made one model return empty code 42% of the time).

We saw both sides of this firsthand in our own workbench:
- **Benchmark drift (E3):** Qiskit HumanEval Hard (`qhe-hard`) was written for Qiskit 2.4. Under Qiskit 2.6.3, **34 of its 151 canonical reference solutions fail their own tests** (`117/151` pass)—broken by `SamplerOptions` API changes, the retired cloud `ibm/transpiler-function`, missing optional plotting libraries, or hardcoded IBM account lookups. Anyone scoring a model on `qhe-hard` without filtering broken references first is measuring environment drift, not the model.
- **Immediate saturation (E4):** When we built our own 29-task Stim error-correction workflow benchmark with validated numerical checkers, a single current model scored **29 of 29** on version 1 for $1.43.

## The controlled A/B: do Qiskit MCP servers and skills help?

To test IBM's tooling fairly, we ran **189 controlled runs** on `qhe-hard` (27–28 paired tasks per arm, including 19 `intermediate` and `difficult` tasks × 2 samples, skipping all broken canonical references) on a local Windows machine where `qiskit-docs-mcp-server` can reach IBM's live documentation site.

Every task ran in four isolated setups using Claude Code:
- **`bare`:** no tools at all; one reply.
- **`docs`:** only IBM's live `qiskit-docs-mcp-server`.
- **`skills`:** only IBM's official `Qiskit/skills` pack (read access).
- **`repair`:** shell and file tools so the agent can execute and fix its code before finishing.

| Setup | Runs (`n`) | Pass rate | 95% Wilson CI | USD / solved | Sec / task |
|---|---:|---:|---|---:|---:|
| **`bare`** | 48 | **89.6%** | 77.8% – 95.5% | **$0.136** | 7.0 s |
| **`docs`** (live IBM MCP) | 48 | 83.3% | 70.4% – 91.3% | $0.156 | 7.6 s |
| **`skills`** (IBM skill pack) | 47 | **91.5%** | 80.1% – 96.6% | $0.283 (**2.1× bare**) | 6.7 s |
| **`repair`** (shell + files) | 46 | 82.6% | 69.3% – 90.9% | $0.217 (**1.6× bare**) | 17.3 s |

## What the paired statistics show

Every pairwise exact McNemar test across the 27–28 paired tasks is statistically indistinguishable from noise:
- `bare` vs `docs`: `p = 1.000` (only `bare` failed 0, only `docs` failed 1)
- `bare` vs `skills`: `p = 1.000` (only `bare` failed 1, only `skills` failed 0)
- `bare` vs `repair`: `p = 0.500` (only `bare` failed 0, only `repair` failed 2)
- `repair` vs `skills`: `p = 0.250` (only `repair` failed 3, only `skills` failed 0)

Three practical lessons fall straight out of the data:
1. **Tools cost money even when they do not change the answer.** Loading the Qiskit skill pack more than doubled the cost per solved task (`$0.283` vs `$0.136`) with no statistically significant gain over `bare`.
2. **Execute-and-repair is slower and does not fix mismatched expectations.** `repair` took 2.5× longer (`17.3 s` vs `7.0 s`) and cost 1.6× as much, yet still failed on Qiskit 2.6 API-drift traps like `qiskitHumanEval/37` (`Sampler` / `DataBin`), where **all four setups failed 2 out of 2 times**.
3. **Measure before adopting.** Until a quantum coding benchmark tests genuinely hard, version-verified tasks where frontier models fail from memory, adding MCP servers and skill packs to every prompt is a guaranteed tax with an unproven return.

The harness (`experiments/e03-agent-tooling-ab/run.py`), canonical drift report (`results/e03/canonical-qhe-hard.json`), and full 189-run log (`results/e03/runs.jsonl`) are in the repository.
