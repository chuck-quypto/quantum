# Do quantum coding benchmarks measure anything?

> **Corrected 15 December 2026.** Three changes. Most of the "34 failing reference solutions" turn out to be our own Windows environment and harness, not benchmark drift, which is the very mistake this article warned about. Our E3 A/B is now described as what it was, a pilot: in the `docs` and `skills` setups the agent never used the tools, and the test was too small to detect any realistic effect. And the closing advice is narrowed to what that pilot can support. The E4 result stands. See the [consistency review](../../docs/reviews/2026-12-15-consistency-review.md) (C6).

*Article 7 of the series. Built from E3 (a local 4-arm Qiskit MCP/skills pilot), E4 (Stim workflow benchmark), and the ORNL benchmark audit (`arXiv:2610.28678`).*

Vendor toolkits for coding agents now ship with MCP servers, skill packs, and leaderboard charts—usually without a single controlled A/B measurement showing whether the tools actually improve pass rates or how much extra they cost.

When we set out to measure IBM's Qiskit MCP servers and Qiskit agent skills on our own workbench, we ran into a prior problem: **the standard quantum coding benchmarks are either saturated or quietly broken.**

## What breaks before you even test a model

An October 2026 audit from Oak Ridge National Laboratory (`arXiv:2610.28678`) tested five quantum code-generation suites across 15 models and found three uncomfortable facts:
1. Standard Qiskit HumanEval is saturated at **98.7%**.
2. One popular benchmark suite **never actually ran its tests**.
3. After correcting for multiple comparisons, **the gap between the top two models is not statistically significant on any suite**, and much of the reported variance came from harness bugs (such as a token cap that made one model return empty code 42% of the time).

We saw both sides of this firsthand in our own workbench:
- **Broken references (E3):** Qiskit HumanEval Hard (`qhe-hard`) was written for Qiskit 2.4. On our Windows machine under Qiskit 2.6.3, **34 of its 151 reference solutions fail their own tests**. When we sorted them by error, 10 were timeouts, 7 were Windows permission errors on `~/.qiskit`, 3 were missing optional plotting libraries, 4 were `SamplerOptions` type errors, 9 were assertion failures and 1 called a retired cloud function. So at least 20 of the 34 are our environment or harness, and at most 14 can be version drift. The lesson is the one we first drew, applied to ourselves: anyone scoring a model on `qhe-hard` without first running the references in their own environment is partly measuring that environment, not the model.
- **Immediate saturation (E4):** When we built our own 29-task Stim error-correction workflow benchmark with validated numerical checkers, a single current model scored **29 of 29** on version 1 for $1.43.

## A pilot A/B: do Qiskit MCP servers and skills help?

To test IBM's tooling, we ran a pilot of **189 runs** on `qhe-hard` (27–28 paired tasks per arm, including 19 `intermediate` and `difficult` tasks × 2 samples, skipping all broken canonical references) on a local Windows machine where `qiskit-docs-mcp-server` can reach IBM's live documentation site.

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

## What the paired statistics show, and what they cannot

Every pairwise exact McNemar test across the 27–28 paired tasks is indistinguishable from noise:
- `bare` vs `docs`: `p = 1.000` (only `bare` failed 0, only `docs` failed 1)
- `bare` vs `skills`: `p = 1.000` (only `bare` failed 1, only `skills` failed 0)
- `bare` vs `repair`: `p = 0.500` (only `bare` failed 0, only `repair` failed 2)
- `repair` vs `skills`: `p = 0.250` (only `repair` failed 3, only `skills` failed 0)

That is less informative than it looks. Only six tasks ever failed in any setup, so each comparison had at most three tasks where the two setups disagreed, and no realistic effect could have reached significance. "No significant difference" was the only possible outcome. Worse, in the `docs` and `skills` setups every run finished in a single turn: the agent never called the documentation server and never opened a skill. It answered from memory, as it does in `bare`.

So what the pilot measured is narrower than its title:
1. **Offering tools costs money even when they go unused.** Loading the Qiskit skill pack into the prompt more than doubled the cost per solved task (`$0.283` vs `$0.136`).
2. **Execute-and-repair is slower.** `repair` took 2.5× longer (`17.3 s` vs `7.0 s`) and cost 1.6× as much, and like every other setup it failed the Qiskit 2.6 API-drift trap `qiskitHumanEval/37` (`Sampler` / `DataBin`) 2 out of 2 times.
3. **Whether the tools help when they are used is untested.** That needs tasks where a current model fails from memory, such as version-specific API questions, and enough of them to detect a 10-point difference. Until someone runs that test, adding MCP servers and skill packs to every prompt is a cost with an unmeasured return.

The harness (`experiments/e03-agent-tooling-ab/run.py`), canonical drift report (`results/e03/canonical-qhe-hard.json`), and full 189-run log (`results/e03/runs.jsonl`) are in the repository. The model was recorded only as Claude Code's default.
