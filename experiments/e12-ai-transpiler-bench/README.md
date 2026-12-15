# E12. IBM's local AI transpiler against Qiskit

> **Withdrawn pending rerun (15 December 2026).** The two-qubit gate and depth comparison counts different gate sets on each side. Qiskit's output is translated to the device's native gates; the AI pass manager's output is not, so its `cp` and `unitary` gates, which carry the computation, are not counted at all and its "two-qubit gates" are mostly SWAPs. For 10-qubit Quantum Volume we report 110 two-qubit gates where no exact compilation can use fewer than 150. The −31.8% two-qubit and 59%-shallower headlines, the 21–18 split and the Wilcoxon tests are therefore withdrawn; for QFT and Quantum Volume the true comparison may well reverse. The 42 rows are also far fewer independent circuits (QFT is identical across seeds; EfficientSU2 and ZZFeatureMap differ only in angles), and the AI wall time includes model loading. Nothing here should be read as a claim about IBM's product until the metric is fixed and the benchmark rerun. See the [consistency review](../../docs/reviews/2026-12-15-consistency-review.md) (C1) and the [code review](../../docs/reviews/2026-12-15-code-review.md) (C1).

Status: **Withdrawn pending rerun.** Ran 11 December 2026. 42 circuits across 5 families (`qft`, `quantum_volume`, `efficient_su2`, `zz_feature_map`, `random_clifford`; 10–30 qubits, 3 seeds each) compiled to 133-qubit `FakeTorino` (IBM Heron topology) comparing Qiskit `opt1`/`opt2`/`opt3` against IBM's local AI pass manager (`qiskit_ibm_transpiler` 0.19.0, `generate_ai_pass_manager(optimization_level=3, ai_optimization_level=3, coupling_map=backend.coupling_map, ai_layout_mode="keep", include_ai_synthesis=True)`). Raw results: `results/e12/transpiler-bench.json`.

## Results as first reported (invalid metric, kept for the record)

| Method | Mean 2Q gates | Median 2Q gates | Mean depth | Median depth | Mean time | Total time |
|---|---:|---:|---:|---:|---:|---:|
| Qiskit `opt1` | 869.3 | 210.0 | 849.2 | 430.0 | 0.017 s | 0.73 s |
| Qiskit `opt2` | 721.0 | 165.0 | 675.4 | 305.0 | 0.043 s | 1.82 s |
| Qiskit `opt3` | 706.0 | 166.5 | 664.7 | 334.0 | 0.063 s | 2.63 s |
| IBM Local AI (`opt3`), untranslated output | 481.8 | 183.5 | 213.2 | 130.5 | 1.404 s | 58.95 s |

## Paired comparison as first reported (withdrawn)

Every statement in this section rests on the invalid metric.

- **Circuit depth:** reported as a median depth ratio of 0.4055 (59% shallower, paired Wilcoxon $p = 1.65\times 10^{-8}$).
- **Two-qubit gate count:** reported as a split verdict: mean 2Q gates 31.8% lower for the AI ($p = 0.044$), driven by `qft` and `quantum_volume`, where the metric is most wrong, while Qiskit `opt3` won more individual circuits (21 against 18, 3 ties; median 2Q ratio 1.0068), particularly on `zz_feature_map` and `random_clifford`.
- **Wall-clock time:** IBM Local AI was **22× slower**, but the two sides did unequal work (one stops before basis translation) and the AI side includes model loading (`1.404 s` vs. `0.063 s` per circuit; 58.95 s vs. 2.63 s total).

## Fix before rerunning

Pass the backend target to the AI pass manager or run a basis-translation and optimisation stage after it, count two-qubit gates by `num_qubits == 2` on the translated circuit for every method, and add a referee check that both outputs use only native gates and are equivalent to the input on small sizes. Then rewrite [Article 8](../../book/articles/08-does-ibms-local-ai-transpiler-beat-qiskit.md) from the new numbers, whatever they show.

## Run it

Needs the `agents` extra (which brings `qiskit-ibm-transpiler`) and its local AI models:

```
uv sync --extra agents
uv run python experiments/e12-ai-transpiler-bench/run.py --seeds 3
```
