# Does IBM's local AI transpiler beat Qiskit?

> **Withdrawn, 15 December 2026.** The first version of this article reported that IBM's local AI transpiler cut median circuit depth by 59% and mean two-qubit gates by 32% against Qiskit `opt3`, and gave a practical rule for when to use it. Those numbers came from a broken metric, explained below, and are withdrawn. We make no claim about how the AI transpiler compares with Qiskit until the benchmark is fixed and rerun; this article will then be rewritten from the new numbers, whatever they show. See the [consistency review](../../docs/reviews/2026-12-15-consistency-review.md) (C1) and the [code review](../../docs/reviews/2026-12-15-code-review.md) (C1).

*Article 8 of the series. Built from E12 (`experiments/e12-ai-transpiler-bench/`). Every circuit is compiled to the same 133-qubit IBM Heron topology (`FakeTorino`) with two-qubit gate count, depth, and wall-clock time reported together.*

In 2026 IBM moved its AI-powered transpiler passes—learned routing and linear-function synthesis—out of the cloud so they download and run locally on your own machine (`qiskit-ibm-transpiler`). The release notes did not include a benchmark table comparing them against Qiskit's own built-in optimizer.

Compiler benchmarks are notoriously easy to flatter: report whichever single metric improved (depth, or two-qubit gates, or one cherry-picked circuit family) and leave out compile time. We set out to report all three metrics on a 42-circuit suite, and then flattered one side by accident in a different way: by counting its gates in different units.

## The benchmark suite

We compiled **42 circuits** across five standard families—**QFT**, **Quantum Volume**, **EfficientSU2** (circular entanglement), **ZZFeatureMap** (linear entanglement), and **Random Clifford**—spanning 10 to 30 qubits (3 seeds each) onto Qiskit's 133-qubit `FakeTorino` Heron backend.

Every circuit was compiled with:
- Standard Qiskit `transpile(..., optimization_level=1, 2, 3)`
- IBM's local AI pass manager (`generate_ai_pass_manager(optimization_level=3, ai_optimization_level=3, coupling_map=backend.coupling_map, ai_layout_mode="keep", include_ai_synthesis=True)`)

Note one practical engineering catch: under Qiskit 2.6.3, the default `ai_layout_mode="optimize"` threw a `KeyError` in `ApplyLayout` on `FakeTorino`; switching to `ai_layout_mode="keep"` with the explicit `coupling_map` ran cleanly across all 42 circuits with no IBM API token required.

## What went wrong

Qiskit's `transpile` was given the full backend, so its output was translated to the chip's native gates (`cz`, `sx`, `rz`). The AI pass manager was given only the coupling map, and its output was never translated. Our metric then counted as "two-qubit gates" only gates with native or SWAP names. On the AI side that meant counting mostly SWAPs and skipping the controlled-phase and two-qubit `unitary` gates that carry the actual computation.

The committed numbers show it by arithmetic. A 10-qubit QFT has 10 H, 45 controlled-phase and 5 SWAP gates. The AI row reported 98 gates in total and 43 "two-qubit gates": 98 − 43 = 55, exactly the 10 H and 45 controlled-phase gates left untranslated and uncounted. A 10-qubit Quantum Volume circuit has 50 generic two-qubit blocks, each needing up to three native two-qubit gates, so no exact compilation can use fewer than 150; we reported 110. Depth was likewise measured in an untranslated gate set on one side and native gates on the other.

So every comparison of gate counts and depth in the first version was between unlike quantities, and for QFT and Quantum Volume, where the AI looked strongest, the true comparison may well reverse. The suite also had far fewer independent circuits than its 42 rows suggest (QFT is identical across seeds, and two families differ only in rotation angles, which do not change gate counts), and the AI wall time included loading its models.

## What the rerun will do

Translate every method's output to the same native gate set, count two-qubit gates by the number of qubits each gate acts on, check that each output is equivalent to its input on small sizes, and count each distinct circuit once. Then report depth, two-qubit gates and compile time together, as this article set out to do.

The one lesson that survives is about benchmarks, not transpilers: before comparing two compilers, check that both outputs are in the same gate set and still compute the same thing.
