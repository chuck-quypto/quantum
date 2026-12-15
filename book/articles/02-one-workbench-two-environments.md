# One workbench, two environments

> **Corrected 15 December 2026.** Three passages changed. The "24.0 QPU seconds" were fallback constants in our scripts, not measured usage; IBM's own figure, read back on 15 December, is 27 seconds. The E3 paragraph now says what that pilot measured: the cost of offering tools the agent never used, on a test too small to detect an effect. The sentence calling Gemini the second model in every comparison described the plan, not what ran: no Gemini run is in the ledger yet. The API and Colab totals are correct. See the [consistency review](../../docs/reviews/2026-12-15-consistency-review.md) (C2, C6, M7, M9 and M12).

*Article 2 of the series. Updated 12 December 2026 with ledger totals across nine logged experiments (E1–E12), our local 4-arm E3 agent-tooling pilot, headless Colab L4 runs, and real IBM QPU jobs. Corrected 15 December 2026.*

This series reruns claims about AI and quantum computing. To do that we need one place where an AI coding agent can write a circuit, simulate it, decode an error-correction experiment, train a small neural network, and occasionally send a job to a real quantum computer, without each task needing its own setup. This article describes that place, why it is shaped the way it is, and what it costs.

The short version: one repository, two Python environments, and a handful of rules.

## Why not one environment

The quantum software world is split across frameworks that were never designed to be installed together. IBM's Qiskit, Google's Cirq and Stim, Xanadu's PennyLane and NVIDIA's CUDA-Q each pull in their own versions of the same numerical libraries. Most combinations work. A few do not, and they fail in ways that cost an afternoon.

Three constraints decided the design.

**Python 3.12 is the one interpreter every package accepts.** Newer releases are outside the supported range of at least one tool we need, and older ones are being dropped by others.

**NVIDIA's GPU stack cannot share with the rest.** CUDA-Q pins a version of NVIDIA's simulation library that conflicts with the GPU build of Qiskit's simulator, and it needs Linux with an NVIDIA card. So it gets its own environment, and in practice that environment lives on Google Colab, where the GPUs are.

**A few useful packages pin old versions of everything.** Error-mitigation and compiler tools such as Mitiq, Catalyst and Guppy, and some hardware clients, each hold back Qiskit, Cirq, JAX or pydantic. They are kept out of the core and installed in a throwaway environment only when an experiment needs them.

That gives two standing environments. The **core** runs anywhere, including a laptop without a GPU. The **GPU** environment is built on Colab on demand.

## What is in the core

Measured versions from the lock file:

| Purpose | Packages |
|---|---|
| Circuits and simulation | Qiskit 2.6.3, Qiskit Aer 0.18.4 |
| Error correction | Stim and Sinter 1.16.0, PyMatching 2.4.0, ldpc 2.4.1 |
| Numerics and classical baselines | NumPy 2.5.5, SciPy, scikit-learn 1.9.1 |

Optional groups, installed by name when needed:

| Group | Adds | Why it is optional |
|---|---|---|
| `ml` | PyTorch 2.15.0 | Large. Only the decoder and machine learning experiments need it. |
| `qml` | PennyLane 0.45.1 with Lightning | Only the quantum machine learning replications need it. |
| `hardware` | qiskit-ibm-runtime 0.52.1 | Only needed to reach IBM's machines. |
| `agents` | Qiskit MCP servers 0.12.1 | Tools an AI agent can call. |
| `notebooks`, `dev` | JupyterLab, pytest, ruff | Convenience. |

Qiskit is the default framework for three reasons. Language models write it more reliably than the alternatives: one study gave the same 42 tasks in three frameworks and found scores 5 to 20 points higher in Qiskit ([arXiv:2604.08570](https://arxiv.org/abs/2604.08570)). It is the only framework with official tooling for AI agents. And it is the route to free time on real hardware.

Stim is the standard tool for error-correction experiments. It simulates the restricted class of circuits that error correction uses, exactly, at thousands of qubits, on a laptop.

## What it weighs

Measured on Linux:

| Install | Disk |
|---|---|
| Core, notebooks and dev tools | 0.7 GB |
| Everything, with the default PyTorch build | 6.2 GB |

Almost all of the difference is PyTorch. The default Linux build bundles NVIDIA's GPU libraries whether or not the machine has a GPU. On a machine without one, installing the CPU-only build (`uv pip install torch --torch-backend=cpu`) keeps the footprint small; on Windows with an RTX 4060 Ti, `uv pip install --reinstall-package torch torch --torch-backend=auto` pulls the CUDA wheel (`torch 2.15.0+cu132`). And when a Linux-only decoder like Google's `tesseract-decoder` has no Windows wheel, WSL2 runs it cleanly via `uv run --no-project` against the same repo directory.

## How the pieces fit

```
quantum/
  pyproject.toml        core environment, locked with uv
  envs/gpu/             the Colab environment
  qwb/                  the workbench library
    referees/           checkers: circuit equivalence, reversible arithmetic,
                        stabilizer checks, memory experiments, statistics
    ledger.py           what every run cost
    qpu.py              budget guard for real hardware
    sandbox.py          runs model-written code in a separate process
    agents.py           runs a coding agent headlessly in a controlled setup
  experiments/eNN-.../  one folder each: code, README, results
  .claude/skills/       recipes the agent follows in this repo
  .mcp.json             Qiskit tool servers for the agent
  book/                 these articles
```

Three parts deserve a sentence each.

**Referees.** A referee is a piece of code that checks a result without trusting whoever produced it. The first article explains why this is the centre of the project. In the library they are ordinary functions: give one a circuit and a specification and it returns pass or fail with a counterexample.

**The ledger.** Every run appends one line to a file: which experiment, which model, tokens in and out, dollars, GPU units, seconds of quantum hardware, wall-clock time. Published results include it. Nobody else in this area publishes costs, and they turn out to be one of the more interesting numbers.

**The hardware guard.** IBM's free plan allows ten minutes of quantum processor time every 28 days. An agent in a retry loop could spend that in one mistake. So no code path reaches hardware except through a guard that refuses unless a person has switched it on, checks the ledger for what has been spent, keeps a reserve, and caps any single job at one minute.

## How an agent drives it

The driver is Claude Code, run either on the local machine or in a cloud session. It reads the repository, runs commands, and edits files. Three things adapt it to this work.

**Tool servers.** IBM publishes open servers that expose Qiskit to agents through the Model Context Protocol: building and transpiling circuits, searching documentation for the installed version, and submitting hardware jobs. The documentation server matters most on paper, because the commonest failure when models write quantum code is using a function that was renamed two versions ago ([arXiv:2607.04072](https://arxiv.org/abs/2607.04072)).

**Skills.** A skill is a short instruction file the agent loads when a task matches. This repo carries three of its own: how to build and report an error-correction memory experiment, a checklist for fair comparisons, and the rules for hardware. IBM publishes a larger set for Qiskit.

**A second model.** The plan is for Gemini's command-line agent to be the second model under test in every comparison, and a reviewer of the first model's work. As of mid-December no comparison has used it yet.

Does any of this tooling make the agent better at quantum code? IBM has published no measurement. One independent study found that letting a model run its code and fix the errors was worth far more than giving it documentation ([arXiv:2603.22184](https://arxiv.org/abs/2603.22184)). Our experiment E3 piloted the comparison on local Windows (189 runs on `qhe-hard`, 27–28 paired tasks per arm, with live `qiskit-docs-mcp-server`):

| Setup | Runs | Pass rate | 95% Wilson CI | USD / solved | Sec / task |
|---|---:|---:|---|---:|---:|
| `bare` | 48 | **89.6%** | 77.8% – 95.5% | **$0.136** | 7.0 s |
| `docs` (live IBM MCP) | 48 | 83.3% | 70.4% – 91.3% | $0.156 | 7.6 s |
| `skills` (IBM skill pack) | 47 | **91.5%** | 80.1% – 96.6% | $0.283 (2.1×) | 6.7 s |
| `repair` (shell + files) | 46 | 82.6% | 69.3% – 90.9% | $0.217 (1.6×) | 17.3 s |

No setup differed detectably from `bare` (paired exact McNemar tests, `p >= 0.25`), but the pilot could not have detected a real difference: only six tasks ever failed in any arm. And in the `docs` and `skills` setups the agent answered every task in one turn without calling the documentation server or reading a skill, so what it measured is the cost of offering tools on tasks the model already knows, not whether the tools help. That cost is real: `skills` more than doubled the cost per solved task. We cover the full benchmark audit in Article 7 (*Do quantum coding benchmarks measure anything?*).

## Where the computing happens

| Where | Good for | Cost |
|---|---|---|
| Laptop or cloud session | Full simulation to about 29 qubits. Error-correction circuits to thousands. All classical baselines. | Free |
| Colab L4 or A100 GPU | Small-to-medium decoder fine-tuning. GPU simulation to about 31 qubits. | About 2 to 3 Colab units an hour on L4 (measured `2.75`/hr) |
| IBM Quantum open plan | A real 156-qubit processor. | Free, 10 minutes per 28 days |

In practice, the agent drives Colab headlessly through Google's `google-colab-cli` in WSL2 — provisioning an A100 or L4 runtime, uploading a minimal dataset bundle, streaming logs, downloading the result JSON, and terminating the runtime automatically so no idle compute units are burned.

The 29-qubit limit is arithmetic. Simulating n qubits in full means storing 2 to the power n complex numbers, and 29 qubits is about 8 GB.

## What it costs each month

Nothing here needs a research budget. The fixed costs are the two AI subscriptions most readers interested in this will already have: a Claude plan that includes Claude Code, and Google's AI Ultra, which bundles the Gemini agent with Colab units and some cloud credit. Google lists two Ultra tiers at 99.99 and 199.99 dollars a month. Quantum hardware is free at the scale we use it.

The variable cost is model usage for long search loops. Across our first nine logged experiments (257 entries in `results/ledger.jsonl`: E1, E3, E4, E5, E6, E8, E9, E11, and E12), total list-price API spend was **$40.51** ($6.59 for E1, $32.48 for E3, $1.43 for E4, and $0 in API spend for E5, E6, E8, E9, E11, and E12), plus **5.90 Colab compute units** (2h 8m on a Colab L4 for E6's NTU `d7.pth` transformer fine-tuning) and **27 QPU seconds** on IBM's 156-qubit `ibm_fez` (17 s for E9 and 10 s for E11, as measured by IBM and read back on 15 December, out of a 600-second monthly free allowance). We first published 24 seconds; that figure was fallback constants our scripts wrote when IBM's usage call returned nothing, and the budget guard now reads usage from IBM and refuses to invent it. These totals cover experiment runs only: the agent sessions that wrote and drove the experiments, which cost more, are not in the ledger. (By the end of the 15 December repair push the ledger stood at $45.78 of API usage, 13.69 Colab units and 150 QPU seconds, the extra hardware time going to the repeated E9 and E11 runs.) On a subscription the API cost shows up as rate limits: the 189-run E3 sweep reached Claude's weekly usage limit on its final task. Long loops need either a budget for metered usage or patience.

## Try it

```
git clone https://github.com/chuck-quypto/quantum.git
cd quantum
uv sync --extra notebooks --extra dev     # core, 0.7 GB
uv run pytest                             # checks the referees, ledger and QPU guard (torch tests skip on the core install)
uv run python -m qwb.ledger               # prints cumulative cost totals
```
