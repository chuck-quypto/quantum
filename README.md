# quantum

Research, experiments and writing on where AI and quantum computing meet. The working idea: a model proposes, an independent referee checks, and every run records what it cost.

## Map of the repo

| Path | What it is |
|---|---|
| `docs/field-map.md` | The field map: findings, research list in plain language, workbench design, experiments E1 to E14, article proposals |
| `qwb/` | The workbench library: referees, cost ledger, hardware budget guard, sandbox, headless agent runner |
| `experiments/` | One folder per experiment, each with a README that says what was run and what was found |
| `book/articles/` | Article drafts |
| `results/` | Raw results and `ledger.jsonl`, the cost record of every run |
| `research/` | Source notes behind the field map |
| `report/` | Source of the published field-map page (`node report/build.js` rebuilds it) |
| `.claude/skills/`, `.mcp.json` | Recipes and tool servers for coding agents working in this repo |
| `envs/gpu/` | The Colab GPU environment (driven headlessly via `google-colab-cli`) |

## Setup

Needs [uv](https://docs.astral.sh/uv/). Python 3.12 is fetched automatically.

```
uv sync --extra notebooks --extra dev      # core: Qiskit, Aer, Stim, PyMatching, ldpc      about 0.7 GB
uv sync --all-extras                       # adds PyTorch, PennyLane, IBM Runtime, MCP servers  about 6.2 GB on Linux
uv run pytest tests                        # 9 quick checks of the referees, ledger, guard, and checkpointing
```

Most of the 6.2 GB is PyTorch's bundled GPU libraries. On a machine without an NVIDIA card, install the smaller build after syncing the other extras: `uv pip install torch --torch-backend=cpu`.

Which extras each experiment needs: E1, E2 and E4 run on the core. E3 needs `agents` and the Claude Code or Gemini command line. E5 needs `ml`.

## Experiments so far

> **Under revision (2026-12-15).** A [consistency review](docs/reviews/2026-12-15-consistency-review.md) found that the E12 and E8 conclusions, the neural-decoder half of E6, E11's fidelity claims and the QPU seconds reported for E9 and E11 are not supported by the code, and that E3 answers a narrower question than stated. Rows marked *under revision* below should not be cited until fixed.

| | Experiment | State |
|---|---|---|
| E1 | [Referee kit](experiments/e01-referee-kit/): can public models find cheaper arithmetic circuits? | Referee and search loop built. One real search run on popcount ($6.59). |
| E2 | [One arcsin, two numbers](experiments/e02-arcsin-reconciliation/): reconciling 32× and 290× | **Complete.** Reconciled on qubits × T and verified against DeepMind's Lean 4 spec. |
| E3 | [Do MCP servers and skills help agents at Qiskit?](experiments/e03-agent-tooling-ab/) | **Complete, under revision.** 189-run 4-arm A/B (`bare` 89.6%, `docs` 83.3%, `skills` 91.5% at 2.1× cost, `repair` 82.6%; no significant win over `bare`). |
| E4 | [A Stim workflow benchmark](experiments/e04-stim-workflow-bench/) | 29 tasks with validated checkers. One model scored 29/29 ($1.43). |
| E5 | [The honest small decoder](experiments/e05-honest-small-decoder/) | **Complete.** Beats matching at d=3; ties correlated matching at d=5 (300M shots: 0.520% vs 0.522%), behind belief matching (0.485%) and Tesseract (0.423%). |
| E6 | [Fine-tuning open decoders on real Willow data](experiments/e06-willow-finetune/) | **Complete, under revision.** On 10k Willow d=7 shots: Tesseract 1.020%, correlated matching 1.320%, plain matching 2.750%, residual 3D CNN 2.750% (0 flips), fine-tuned NTU `d7.pth` transformer 11.72%–13.32% (5.90 Colab L4 CCUs). |
| E8 | [Replicating the IonQ LLM head](experiments/e08-ionq-llm-head/) | **Complete, under revision.** 20 seeds on SST-2: classical baselines 84.7–88.8%; 10q entangled PQC collapsed to chance (50.2% / 49.7%). |
| E9 | [Quantum kernel collapse](experiments/e09-quantum-kernel-collapse/) | **Complete, under revision.** Simulator variance collapses >38,000×. Hardware repeats on `ibm_fez` (15 Dec, 48 QPU s, two repeats, 4/6/8 qubits): the device kernel tracks the exact one (corr. 0.92 to 0.996) but noise shrinks its variance further, to 0.69, 0.51 and 0.40 of exact. |
| E11 | [Ten free minutes on a quantum computer](experiments/e11-ten-qpu-minutes/) | **Redone 15 Dec.** 12-qubit GHZ on `ibm_fez`, parity-oscillation fidelity, 3 repeats, 75 QPU s: every arm is genuinely 12-qubit entangled; Qiskit's chain from the middle 0.735, three calibration-aware agent circuits 0.675 to 0.704 (they won on the noise model), tree 0.663, tree with decoupling 0.675. |
| E12 | [IBM's local AI transpiler vs Qiskit](experiments/e12-ai-transpiler-bench/) | **Complete, under revision.** 42 circuits on 133Q `FakeTorino`: cuts median depth 59%, but Qiskit `opt3` wins 21–18 on 2Q gates at 22× the speed. |

## House rules

- Every experiment has a referee that does not depend on the model being tested.
- Every quantum result ships with a tuned classical baseline, repeated seeds and a control that should fail.
- Every run writes its cost to the ledger (`uv run python -m qwb.ledger` prints the totals).
- Nothing reaches real quantum hardware except through `qwb.qpu.BudgetGuard`, which stays off until a person sets `QWB_ALLOW_QPU=1`.
- Tests written by a model are never the only check on code written by a model.

## License

Code is licensed under the [MIT License](LICENSE). Essays and documentation in `book/articles/` and `docs/` are licensed under [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/).
