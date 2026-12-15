# Does IBM's local AI transpiler beat Qiskit?

> **Under revision (2026-12-15).** This article's comparison rests on E12, whose metric counts different gate sets on each side (the AI pass manager's output is never translated to native gates). The gate-count and depth results and the practical rule should not be relied on until E12 is fixed and rerun; this article will be rewritten from the new numbers. See the [consistency review](../../docs/reviews/2026-12-15-consistency-review.md) (C1).

*Article 8 of the series. Built from E12 (`experiments/e12-ai-transpiler-bench/`). Every circuit is compiled to the same 133-qubit IBM Heron topology (`FakeTorino`) with two-qubit gate count, depth, and wall-clock time reported together.*

In 2026 IBM moved its AI-powered transpiler passes—learned routing and linear-function synthesis—out of the cloud so they download and run locally on your own machine (`qiskit-ibm-transpiler`). The release notes did not include a benchmark table comparing them against Qiskit's own built-in optimizer.

Compiler benchmarks are notoriously easy to flatter: report whichever single metric improved (depth, or two-qubit gates, or one cherry-picked circuit family) and leave out compile time. Here is the full three-metric comparison on a 42-circuit suite.

## The benchmark suite

We compiled **42 circuits** across five standard families—**QFT**, **Quantum Volume**, **EfficientSU2** (circular entanglement), **ZZFeatureMap** (linear entanglement), and **Random Clifford**—spanning 10 to 30 qubits (3 seeds each) onto Qiskit's 133-qubit `FakeTorino` Heron backend.

Every circuit was compiled with:
- Standard Qiskit `transpile(..., optimization_level=1, 2, 3)`
- IBM's local AI pass manager (`generate_ai_pass_manager(optimization_level=3, ai_optimization_level=3, coupling_map=backend.coupling_map, ai_layout_mode="keep", include_ai_synthesis=True)`)

Note one practical engineering catch: under Qiskit 2.6.3, the default `ai_layout_mode="optimize"` threw a `KeyError` in `ApplyLayout` on `FakeTorino`; switching to `ai_layout_mode="keep"` with the explicit `coupling_map` ran cleanly across all 42 circuits with no IBM API token required.

## Results: depth, two-qubit gates, and wall time together

| Method | Mean 2Q gates | Median 2Q gates | Mean depth | Median depth | Mean time | Total time (42) |
|---|---:|---:|---:|---:|---:|---:|
| Qiskit `opt1` | 869.3 | 210.0 | 849.2 | 430.0 | 0.017 s | 0.73 s |
| Qiskit `opt2` | 721.0 | 165.0 | 675.4 | 305.0 | 0.043 s | 1.82 s |
| Qiskit `opt3` | 706.0 | **166.5** | 664.7 | 334.0 | 0.063 s | 2.63 s |
| **IBM Local AI (`opt3`)** | **481.8** (-31.8%) | 183.5 (+10.2%) | **213.2** (-67.9%) | **130.5** (-60.9%) | 1.404 s (**22×**) | 58.95 s |

## A split verdict that depends on what you optimize

Paired Wilcoxon tests across the 42 circuits (`ibm_local_ai_opt3` vs `qiskit_opt3`) make the trade-off unmistakable:

1. **On circuit depth, IBM Local AI is a clear win.** It cuts median depth by **59%** (median ratio `0.4055`, paired Wilcoxon `p = 1.65e-8`) and mean depth by **68%** (`213.2` vs `664.7`). On noisy hardware where coherence time caps how deep a circuit can go, that is a substantial gain.
2. **On two-qubit gate count, the verdict splits by circuit family.** IBM Local AI cuts **mean** two-qubit gates by **31.8%** (`p = 0.044`) because it achieves large reductions on dense all-to-all circuits like QFT (`43` vs `166` at 10 qubits) and Quantum Volume (`110` vs `222` at 10 qubits). Yet **Qiskit `opt3` actually wins more individual circuits** (**21 wins vs. 18 for IBM AI**, 3 ties; median 2Q ratio `1.0068`), beating IBM AI on sparser or structured circuits like `zz_feature_map` (`116` vs `182` at 30 qubits) and `random_clifford` (`999` vs `1,166` at 20 qubits).
3. **Compile time is 22× slower.** IBM Local AI averaged `1.404 s` per circuit (`58.95 s` total) versus `0.063 s` (`2.63 s` total) for Qiskit `opt3`.

## The practical rule

Use IBM's local AI transpiler when you are compiling **dense circuits** (QFT, Quantum Volume) or when **circuit depth** is your bottleneck and a 1–2 second compile time per circuit is fine. Keep standard Qiskit `opt3` as your default for sparse ansätze, fast inner loops, or when minimizing raw two-qubit gate count on structured circuits.
