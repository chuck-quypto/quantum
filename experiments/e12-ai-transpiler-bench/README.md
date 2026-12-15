# E12. IBM's local AI transpiler against Qiskit

Status: **Rerun 15 December 2026 (v2), replacing the withdrawn first run.** All methods are now counted in the same native gates, and a referee checks every output.

## Result in one paragraph

With the default AI layout mode, IBM's local AI pass manager (`qiskit-ibm-transpiler` 0.19.0) used **the same number of two-qubit gates as Qiskit `opt3`** (geometric-mean ratio 0.98, 95% CI 0.93 to 1.03; 7 wins, 9 losses, 5 ties over 21 distinct circuits) and produced **circuits about 13% shallower** (ratio 0.87, CI 0.79 to 0.94; 14 wins, 4 losses, sign test p = 0.03), at **about 14 times the compile time** (median 0.62 s against 0.034 s, model loading excluded). It **crashed on every QFT circuit** in that mode. Its gates were always a correct compilation, but in 12 of 27 small-circuit outputs it **reported the wrong qubit layout**, which in one case (QFT in `keep` mode) would make the Qiskit Estimator workflow measure the wrong qubits. The first run's "59% shallower, 32% fewer two-qubit gates" was an artefact and is gone.

## What changed from the first run

The first run (11 December, `results/e12/transpiler-bench.json`, kept for the record) gave the AI pass manager only a coupling map, so its output was never translated to the device's native gates, and the metric counted two-qubit gates by name. Its `cp` and `unitary` gates went uncounted (see the [code review](../../docs/reviews/2026-12-15-code-review.md), C1). v2 fixes that and adds checks:

1. **Same units.** Every method gets the full `FakeTorino` backend (133-qubit Heron), so every output is in `cz`, `rz`, `sx`, `x`. `referee.native_violations` checks this for every output. Two-qubit gates are counted by arity (`referee.metrics`), never by name.
2. **Equivalence.** On a 5-qubit suite (every family, 3 seeds, every method), `referee.layout_aware_fidelity` simulates input and output on random entangled states, undoing the compiler's reported initial and final qubit placement. Where that fails, `referee.relabelled_equivalence` searches every placement to tell "wrong circuit" from "right gates, wrong reported layout".
3. **Floor.** Every Quantum Volume output must be at or above 3 two-qubit gates per SU(4) block (after merging consecutive blocks on the same pair). The first run's 110 for QV-10 seed 0 is below that floor (114).
4. **Controls** (`test_referee.py`, Qiskit only, runs in CI): Qiskit's own output passes; deleting one `cz` fails; scrambling the reported layout fails the strict check but passes the relabelled one; the first run's coupling-map-only pipeline fails the native-gate check and its name-based count misses the controlled-phase gates.
5. **Fair counting.** QFT, EfficientSU2 and ZZFeatureMap have one gate structure per size (seeds change only angles), so each size is one instance and the 3 seeds are compiler-seed repeats. Quantum Volume and random Clifford give a new circuit per seed. That makes 24 distinct instances (21 for the AI's default mode, which fails on QFT), not 42. Statistics are geometric-mean ratios with bootstrap CIs and a sign test over instances.
6. **Timing.** Each pass manager is built and run once on a warm-up circuit before timing, so model loading is not counted. Versions and the git commit are in the result file.

## Methods

| Method | What it is |
|---|---|
| `qiskit_opt1/2/3` | `generate_preset_pass_manager(level, backend=FakeTorino(), seed_transpiler=s)` |
| `qiskit_opt3_trivial_layout` | Qiskit `opt3` forced to the trivial layout (control for the AI `keep` mode) |
| `ai_opt3` | `generate_ai_pass_manager(optimization_level=3, ai_optimization_level=3, backend=..., ai_layout_mode="optimize", include_ai_synthesis=True)`: the AI picks the layout and routes |
| `ai_opt3_keep_layout` | the same with `ai_layout_mode="keep"`: trivial layout, AI routing and synthesis (the first run's setting) |

Suite: QFT, Quantum Volume (depth = width), EfficientSU2 (circular, 2 reps), ZZFeatureMap (linear, 2 reps) at 10, 20 and 30 qubits, random Clifford at 10 and 20 qubits, 3 seeds. Run on Chuck's PC (WSL, Ryzen 7 7700, CPU only), Qiskit 2.6.3, 247 s in total.

## Results

Raw: `results/e12/transpiler-bench-v2.json` (all rows and comparisons), `results/e12/equivalence-v2.json` (referee verdict for every 5-qubit output), `results/e12/diag-v2/` (those outputs as QPY).

### Paired against Qiskit `opt3` (ratio < 1 means fewer or shallower than Qiskit)

| Method | Instances | 2Q gates ratio [95% CI] | W-L-T | Depth ratio [95% CI] | W-L-T | 2Q-depth ratio |
|---|---:|---|---|---|---|---:|
| `ai_opt3` (AI layout) | 21 | **0.985** [0.934, 1.028] | 7-9-5 (p = 0.80) | **0.867** [0.791, 0.940] | 14-4-3 (p = 0.03) | 0.856 |
| `ai_opt3_keep_layout` | 24 | 1.556 [1.375, 1.800] | 0-23-1 | 1.244 [1.151, 1.357] | 3-20-1 | 1.322 |
| `qiskit_opt2` | 24 | 0.998 [0.980, 1.016] | 9-9-6 | 0.992 [0.953, 1.023] | 8-11-5 | 0.987 |
| `qiskit_opt1` | 24 | 1.153 [1.097, 1.222] | 0-20-4 | 1.263 [1.219, 1.310] | 0-24-0 | 1.143 |
| `qiskit_opt3_trivial_layout` | 24 | 1.548 [1.359, 1.805] | 1-22-1 | 1.320 [1.203, 1.462] | 2-21-1 | 1.412 |

Like-for-like on the trivial layout, `ai_opt3_keep_layout` against `qiskit_opt3_trivial_layout`: two-qubit gates 1.005 [0.973, 1.035] (9-14-1), depth 0.942 [0.895, 0.990] (15-8-1). So the AI routing and synthesis alone match Qiskit on gate count and are a few percent shallower; the poor `keep` numbers come from the trivial layout, not the AI.

`ai_opt3` two-qubit ratio by family: EfficientSU2 0.88 (1-1), Quantum Volume 1.04 (2-6), random Clifford 0.95 (4-2), ZZFeatureMap 1.00 (identical). Depth ratio by family: EfficientSU2 0.83 (3-0), Quantum Volume 0.84 (5-4), random Clifford 0.86 (6-0), ZZFeatureMap 1.00.

### Means over the 33 circuits where every method compiled (QFT excluded)

| Method | Mean 2Q gates | Mean depth | Mean 2Q depth | Mean time | Median time |
|---|---:|---:|---:|---:|---:|
| Qiskit `opt1` | 759.2 | 785.9 | 237.2 | 0.019 s | 0.013 s |
| Qiskit `opt2` | 694.2 | 647.1 | 214.2 | 0.063 s | 0.020 s |
| Qiskit `opt3` | 687.8 | 640.6 | 209.3 | 0.098 s | 0.034 s |
| Qiskit `opt3`, trivial layout | 927.1 | 833.0 | 293.8 | 0.032 s | 0.020 s |
| AI `opt3` | 726.6 | 601.6 | 194.8 | 3.021 s | 0.624 s |
| AI `opt3`, keep layout | 955.2 | 807.9 | 278.2 | 1.866 s | 0.380 s |

The AI's mean two-qubit count is above Qiskit's because of Quantum Volume at 20 and 30 qubits (1,638 against 1,476 and 4,490 against 4,158 for seed 0); per instance the counts are a statistical tie. The per-circuit compile-time ratio has a median of 15.6 and a geometric mean of 14.4.

### Referee findings

- **No wrong circuits.** Every output of every method is in native gates, every Quantum Volume output is above its floor, and every 5-qubit output computes its input under some qubit placement.
- **QFT crash.** `ai_opt3` (layout mode `optimize`, the default) raises `KeyError: The item <Qubit register=(133, "q"), index=0> does not exist in the Layout` on every QFT circuit, at 5, 10, 20 and 30 qubits. The first run hit the same error and switched to `keep`.
- **Wrong reported layout, `optimize` mode.** In 9 of the 12 small `ai_opt3` outputs (all but ZZFeatureMap), the reported initial layout names physical qubits the circuit never touches (for example `[89, 21, 128, 36, 79]` for a circuit acting on qubits 87 to 94). The reported final layout is right, so `SparsePauliOp.apply_layout`, which uses only the final layout, still works.
- **Wrong reported layout, `keep` mode on QFT.** In all 3 small QFT outputs the gates are correct but the reported final layout is reversed relative to the true one. That is consistent with the QFT's closing SWAPs being removed (Qiskit's `ElidePermutations` at level 3) without the resulting permutation being recorded. Mapping an observable through `apply_layout` on this output would measure the wrong qubits.

These findings come from one backend and one version of each package. We have not yet reported them upstream.

## Limits

- One topology (`FakeTorino`), one version of each package, CPU only. The AI routing has no seed we can set, so the AI arm's repeat variation comes only from the Qiskit stages around it.
- Equivalence is checked at 5 qubits only; at 10 to 30 qubits the checks are the native-gate check and the Quantum Volume floor.
- 21 to 24 distinct instances; the depth result for `ai_opt3` is p = 0.03 on a sign test, so treat "about 13% shallower" as likely, not settled. The two-qubit result is a tie.
- Compile time is a single run per circuit on one machine.

## Run it

Needs `qiskit-ibm-runtime` and `qiskit-ibm-transpiler` (both arrive with `uv sync --extra hardware --extra agents`). The AI models download from huggingface.co on first use; no IBM token is needed.

```
uv run pytest -q experiments/e12-ai-transpiler-bench          # referee controls, Qiskit only
uv run python experiments/e12-ai-transpiler-bench/run.py --seeds 3
uv run python experiments/e12-ai-transpiler-bench/dump_small.py               # 5-qubit outputs as QPY
uv run python experiments/e12-ai-transpiler-bench/reanalyse_equivalence.py    # referee on the QPY, no models needed
```

`run.py --no-ai` runs the Qiskit arms only. `run_wsl.sh` is the script used on Chuck's PC (separate worktree, pushes the result).
