# E12. IBM's local AI transpiler against Qiskit

> **Under revision (2026-12-15).** The two-qubit gate and depth comparison counts different gate sets on each side: the AI pass manager's output is never translated to native gates, so its untranslated `cp` and `unitary` gates are not counted. The −31.8% two-qubit and 59%-shallower headlines, the 21–18 split and the Wilcoxon tests are not supported until the metric is fixed and the benchmark rerun. See the [consistency review](../../docs/reviews/2026-12-15-consistency-review.md) (C1).

Status: **Complete (11 December 2026).** 42 circuits across 5 families (`qft`, `quantum_volume`, `efficient_su2`, `zz_feature_map`, `random_clifford`; 10–30 qubits, 3 seeds each) compiled to 133-qubit `FakeTorino` (IBM Heron topology) comparing Qiskit `opt1`/`opt2`/`opt3` against IBM's local AI pass manager (`qiskit_ibm_transpiler` 0.19.0, `generate_ai_pass_manager(optimization_level=3, ai_optimization_level=3, coupling_map=backend.coupling_map, ai_layout_mode="keep", include_ai_synthesis=True)`). Raw results: `results/e12/transpiler-bench.json`.

## Results (42 circuits, `FakeTorino`)

| Method | Mean 2Q gates | Median 2Q gates | Mean depth | Median depth | Mean time | Total time |
|---|---:|---:|---:|---:|---:|---:|
| Qiskit `opt1` | 869.3 | 210.0 | 849.2 | 430.0 | 0.017 s | 0.73 s |
| Qiskit `opt2` | 721.0 | 165.0 | 675.4 | 305.0 | 0.043 s | 1.82 s |
| Qiskit `opt3` | 706.0 | **166.5** | 664.7 | 334.0 | 0.063 s | 2.63 s |
| **IBM Local AI (`opt3`)** | **481.8** (-31.8%) | 183.5 (+10.2%) | **213.2** (-67.9%) | **130.5** (-60.9%) | 1.404 s (22×) | 58.95 s |

## Paired comparison (`ibm_local_ai_opt3` vs `qiskit_opt3`)

- **Circuit depth:** IBM Local AI wins decisively—median depth ratio **0.4055** (**59% shallower**, paired Wilcoxon $p = 1.65\times 10^{-8}$).
- **Two-qubit gate count:** Split verdict. IBM Local AI cuts **mean** 2Q gates by **31.8%** ($p = 0.044$) driven by large wins on dense circuits (`qft`, `quantum_volume`), but **Qiskit `opt3` wins more individual circuits** (**21 wins vs. 18 for IBM AI**, 3 ties; median 2Q ratio **1.0068**), particularly on `zz_feature_map` and `random_clifford`.
- **Wall-clock time:** IBM Local AI is **22× slower** (`1.404 s` vs. `0.063 s` per circuit; 58.95 s vs. 2.63 s total).
