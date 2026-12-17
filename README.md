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
uv run pytest tests                        # quick checks of the referees, ledger and QPU guard (the torch tests skip on the core install)
```

Most of the 6.2 GB is PyTorch's bundled GPU libraries. On a machine without an NVIDIA card, install the smaller build after syncing the other extras: `uv pip install torch --torch-backend=cpu`.

Which extras each experiment needs: E1, E2 and E4 run on the core. E3 needs `agents` and the Claude Code or Gemini command line. E5 needs `ml`. E6 and E8 need `ml`, E9 and E11 need `hardware`, and E12 needs `hardware` and `agents`. Some experiments import packages not yet declared in `pyproject.toml` (`beliefmatching` and `tesseract-decoder` for E5 and E6, `sentence-transformers` and `datasets` for E8, `python-dotenv` for E9 and E11); each README's "Run it" section says what to install.

## Experiments so far

Each row's state is one of: **pilot** (a first run, too small to settle the question), **complete as designed**, **complete with reduced scope** (answered a narrower question than planned), **under re-test** (a published claim failed review and is being rerun) or **withdrawn**. On 15 December 2026 three reviews ([consistency](docs/reviews/2026-12-15-consistency-review.md), [code](docs/reviews/2026-12-15-code-review.md), [direction](docs/reviews/2026-12-15-direction.md)) found several published claims unsupported; they are listed under [What we got wrong](#what-we-got-wrong).

| | Experiment | State |
|---|---|---|
| E1 | [Referee kit](experiments/e01-referee-kit/): can public models find cheaper arithmetic circuits? | **Pilot.** Referee and search loop built. One search run on popcount (7,240 to 1,467, $6.59). |
| E2 | [One arcsin, two numbers](experiments/e02-arcsin-reconciliation/): reconciling 32× and 290× | **Complete as designed.** Reconciled on qubits × T and checked against DeepMind's Lean 4 spec. |
| E3 | [Do MCP servers and skills help agents at Qiskit?](experiments/e03-agent-tooling-ab/) | **Pilot, underpowered.** 189 runs, one model, 28 tasks: no detectable difference, and the agent never used the docs server or skills. Skills cost 2.1× per solved task. |
| E4 | [A Stim workflow benchmark](experiments/e04-stim-workflow-bench/) | **Version 1 complete, too easy.** 29 tasks with validated checkers; one model scored 29/29 ($1.43). Version 2, 17 harder tasks: the same setup scored 17/17 ($2.93). |
| E5 | [The honest small decoder](experiments/e05-honest-small-decoder/) | **Complete with reduced scope.** Beats both matchers by 7–8% at d=3 (three seeds, two bases, two error rates). At d=5, about 2% behind correlated matching at 100M shots (four models) and level at 300M (one seed: 0.520% vs 0.522%). Belief matching (0.485%) and Tesseract (0.423%) beat it with no training. **E5b triage** ([TRIAGE.md](experiments/e05-honest-small-decoder/TRIAGE.md)): sending the 1% of d=5 shots where plain and correlated matching disagree to Tesseract closes 62% of the gap for 7% of its compute; ordering them by the 100M network closes 96%. At d=7 the model barely learns from 30M or 60M shots (0.242% and 0.241% vs matching 0.244%, correlated 0.180%), and a 10M learned score adds nothing to the free signal. |
| E6 | [Fine-tuning open decoders on real Willow data](experiments/e06-willow-finetune/) | **Classical half complete; NTU half re-run with a positive control.** On 10k Willow d=7 shots: Tesseract 1.02%, correlated matching 1.32%, plain matching 2.75%. NTU `d7.pth` with a fixed input layout: 5.16% zero-shot, 1.41% to 1.69% fine-tuned over eleven runs (more epochs, synthetic shots and an extra 50k real shots give no significant gain; never significantly better than correlated matching). As a triage signal it works: sending the 2% of shots where it disagrees with correlated matching to Tesseract recovers about 70% of Tesseract's gain on held-out shots. The first NTU rows came from a broken layout. The residual CNN was undertrained. |
| E8 | [A quantum head on sentence embeddings, after IonQ](experiments/e08-ionq-llm-head/) | **Version 2 complete (15 Dec).** Encoding bug found and fixed; positive control passes. 20 seeds on SST-2: classical heads 85–89%; an IonQ-style head (amplitude encoding, re-uploading) 73.4% / 81.9% at 64 / 512 examples, below logistic regression; removing its CNOTs drops it to 56–58%; 800 epochs do not help (82.2%). |
| E9 | [Quantum kernel concentration](experiments/e09-quantum-kernel-collapse/) | **Complete with reduced scope.** An untuned ZZ kernel's variance falls more than 38,000× from 2 to 12 qubits in simulation. Hardware repeats on `ibm_fez` (48 QPU s, 4/6/8 qubits, two repeats) track the exact kernel entry by entry, but noise shrinks the variance further, to 0.69, 0.51 and 0.40 of exact. |
| E11 | [An agent, ten QPU minutes, and a target](experiments/e11-ten-qpu-minutes/) | **Complete as designed.** 12-qubit GHZ on `ibm_fez`, parity-oscillation fidelity, three interleaved repeats (75 QPU s): all six arms are genuinely 12-qubit entangled. Qiskit's chain from the middle scored 0.735; three calibration-aware agent circuits scored 0.675 to 0.704 on hardware although they won on the noise model ($2.35). |
| E12 | [IBM's local AI transpiler vs Qiskit](experiments/e12-ai-transpiler-bench/) | **Rerun (v2, 15 Dec).** All methods in the same native gates, with an equivalence referee. Against Qiskit `opt3` over 21 distinct circuits: two-qubit gates tie (ratio 0.98, CI 0.93–1.03), depth about 13% lower (0.87, CI 0.79–0.94), about 14× slower to compile. Crashes on QFT in its default mode; reports a wrong qubit layout in 12 of 27 small outputs. |

## What we got wrong

Each item was published in this repository and has been corrected in the experiment README and article named. Reasons and evidence are in the reviews linked above.

- **E12 / Article 8.** The AI transpiler's "59% shallower" and "−32% two-qubit gates" came from counting its untranslated output in different units from Qiskit's. Withdrawn, then rerun: two-qubit gates tie and depth is about 13% lower.
- **E8 / Article 5.** Called a replication of IonQ's head; the circuit was our own, and an angle-encoding bug (an even function of the input) meant it could only memorise. "Entanglement hurt trainability" compared two failed training runs. Rerun with the bug fixed and a positive control: no quantum head beats logistic regression, and in the IonQ-style head entanglement is what makes it learn, the reverse of the first claim.
- **E6 / Article 6.** "Fine-tuning does not rescue" the CNN or the NTU transformer: the CNN was undertrained, and our pipeline fed the transformer a scrambled input layout (48.46% zero-shot). With the layout fixed and a positive control passed, the fine-tuned transformer reaches 1.53% to 1.55%, ahead of plain matching. "Ranking shift confirmed" between belief and correlated matching was noise. The CNN parameter count was wrong.
- **E11 / Article 9.** The GHZ "fidelity" formula is not a fidelity and certifies nothing; "depth beat gate count" and "decoupling hurt" were confounded single runs; and the experiment involved no agent. Redone with parity oscillations, interleaved repeats and an agent arm: every arm is genuinely entangled, decoupling made no clear difference, and the agents did not beat Qiskit.
- **E9, E11 / Articles 2 and 9.** The "24 QPU seconds" were fallback constants written as measured usage. IBM's own figure, read back later, is 27 seconds; the budget guard now reads usage from IBM and caps every job.
- **E9 / Article 9.** The hardware variance drop was presented as evidence of collapse; it reproduces the simulation of the same points. The quantum kernel was untuned while the classical one was tuned. Repeated with intervals: the chip tracks the exact kernel, and its noise adds concentration on top.
- **E3 / Articles 2 and 7.** Called a completed A/B; it was an underpowered pilot in which the agent never used the tools. Most "drifted" references were our environment.
- **E5 / Article 4.** "Ties correlated matching" rested on one seed; three seeds at 100M put the model about 2% behind. The three-seed check used a different test set from the other tables. Model weights were not seeded before 15 December. The noise model is SI1000-like, not SI1000.
- **Article 2.** Said Gemini was the second model in every comparison; it has not been used yet.
- **The method behind most of these.** Our rules guarded against weak baselines but not against weak new methods written up as negative results. The house rules below now require a positive control.

## Next steps

From section 6 of the [direction review](docs/reviews/2026-12-15-direction.md) and what the 15 December push found:

1. **Distance-7 learned triage with a 100M-shot model.** At distance 5 a learned score on top of the free disagreement signal closed 96% of the gap to Tesseract at 1% escalation; at distance 7 a 10M-shot model added nothing and the decoder barely learned at 30M or 60M shots (0.241% against 0.244% for matching). A 100M distance-7 run, then the triage rerun, settles whether the distance-5 result carries over. Also time the network's forward pass on a GPU, which decides whether learned triage saves compute.
2. **E9 on a task with headroom.** Digits 0 against 1 are solved by the classical kernel at every size. Add a bandwidth-tuned quantum kernel, the Hamming-weight fix and a classical approximation, on a task where the classical kernel does not saturate.
3. **E11, second round.** Let the agents see their first round's hardware counts and try again, and separate circuit from qubit location by running each circuit on both regions of the chip.
4. **E1 redesign.** A subroutine whose best known circuit is not already optimal (low-precision arcsin ties it to E2), and a referee that computes cost itself in a separate process.
5. **E3 with Gemini and the API-drift set**, sized to detect a 10-point difference, with the tests moved off the agent's disk. E4 version 2 also needs a second model family: the bare setup cleared all 17 tasks.
6. **E14 as a reading project.** E7, E10 and E13 stay parked until a result elsewhere makes one of them necessary.
7. **Open checks on finished work.** Whether Google's shipped Willow error model was fitted on shots in our test split (it affects every classical E6 number); why correlated matching is worse than plain matching at distance 3; why belief matching helps at distance 5 but not 7.

## House rules

- Every experiment has a referee that does not depend on the model being tested.
- Every quantum result ships with a tuned classical baseline, repeated seeds and a control that should fail.
- No method is reported as failing until the harness has shown it working somewhere: its published number, its own training distribution, or at least a fit to the training set that carries over to held-out data. A negative result needs a positive control, and the losing side needs the same tuning effort as the winner.
- Before any comparison table, a referee checks that the outputs are valid: same gate set on both sides, weights actually loaded, simulator cross-checked, the estimator tested on a case it must reject.
- Every run writes its cost to the ledger (`uv run python -m qwb.ledger` prints the totals).
- Nothing reaches real quantum hardware except through `qwb.qpu.BudgetGuard`, which stays off until a person sets `QWB_ALLOW_QPU=1`.
- Tests written by a model are never the only check on code written by a model.

## License

Code is licensed under the [MIT License](LICENSE). Essays and documentation in `book/articles/` and `docs/` are licensed under [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/).
