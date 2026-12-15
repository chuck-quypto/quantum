# Does IBM's local AI transpiler beat Qiskit?

> **Rewritten 15 December 2026.** The first version of this article reported that IBM's local AI transpiler cut median circuit depth by 59% and mean two-qubit gates by 32% against Qiskit `opt3`. Those numbers came from counting the AI's output in different gates from Qiskit's, and they were withdrawn the same morning. This version is built from the corrected benchmark (E12 v2). The short answer changed: on gate count it is a tie, on depth the AI is somewhat better, and it is much slower. See the [consistency review](../../docs/reviews/2026-12-15-consistency-review.md) (C1) and the [code review](../../docs/reviews/2026-12-15-code-review.md) (C1) for what went wrong.

*Article 8 of the series. Built from E12 v2 (`experiments/e12-ai-transpiler-bench/`). Every circuit is compiled for the same 133-qubit IBM Heron device model (`FakeTorino`), and two-qubit gates, depth and compile time are reported together.*

In 2026 IBM made its AI transpiler passes (learned routing and learned synthesis of linear functions) run locally through `qiskit-ibm-transpiler`, with the models downloaded to your own machine. We wanted to know whether they beat Qiskit's own optimizer, and by how much.

## What we got wrong the first time

A compiler takes a circuit written in convenient gates and rewrites it into the gates a chip actually runs, placing the circuit's qubits on the chip and adding SWAPs where two qubits that must interact are not neighbours. The number that matters most is two-qubit gates on the chip, because they carry most of the error.

We gave Qiskit the full device description, so its output came back in the chip's native gates (`cz`, `rz`, `sx`). We gave the AI pass manager only the chip's wiring map, so its output came back routed but never translated. Then we counted "two-qubit gates" by name. On the AI side that counted the SWAPs and skipped the controlled-phase and generic two-qubit blocks that do the actual work. A 10-qubit Quantum Volume circuit came out at 110 "two-qubit gates", below the 114 that any exact compilation of that circuit needs. The flattering headline was a units error.

## How the rerun works

We made three changes, and each one is a check that would have caught the first mistake.

1. **Same units.** Every method gets the full device, and a referee rejects any output containing a gate the chip cannot run. Two-qubit gates are counted by how many qubits a gate touches, never by its name.
2. **Same computation.** On 5-qubit versions of every circuit, we simulate the input and each compiled output on random entangled input states, undoing the qubit placement the compiler reports. If that fails, a second check searches every placement, to tell a wrong circuit from right gates with a wrongly reported placement.
3. **A floor and controls.** Each Quantum Volume output must use at least three two-qubit gates per generic block. And before trusting the referee on the AI, we tested it on Qiskit alone: Qiskit's output passes, deleting one gate fails, and the first run's pipeline fails the native-gate check.

We also stopped pretending to have 42 independent data points. QFT is the same circuit for every seed, and EfficientSU2 and ZZFeatureMap differ only in rotation angles, which do not change gate counts. Counted honestly, the suite is 24 distinct circuits from five families at 10 to 30 qubits. We compare per circuit with ratios, a bootstrap confidence interval and a sign test, and we exclude the AI's one-time model loading from its timing.

## Results

With its default settings, where the AI also chooses the qubit placement, the AI pass manager against Qiskit `opt3`:

| | AI ÷ Qiskit `opt3` (geometric mean) | 95% CI | AI better / worse / tie |
|---|---:|---|---|
| Two-qubit gates | 0.98 | 0.93 to 1.03 | 7 / 9 / 5 |
| Circuit depth | 0.87 | 0.79 to 0.94 | 14 / 4 / 3 |
| Compile time | about 14× slower | | median 0.62 s against 0.034 s |

That is 21 circuits, not 24, because the AI crashed on every QFT circuit in this mode (more below).

**Two-qubit gates: a tie.** The AI wins some circuits and loses others, and the interval sits on 1.0. It does better on EfficientSU2 (0.88) and random Cliffords (0.95) and worse on Quantum Volume (1.04, losing 6 of 8). On ZZFeatureMap both produce identical counts.

**Depth: the AI is probably about 13% shallower.** It wins 14 of 18 circuits that differ, and the interval excludes 1.0, though a sign-test p of 0.03 on 21 circuits is not a settled result. The gain shows on every family except ZZFeatureMap.

**Time: the AI is an order of magnitude slower.** Sub-second for most circuits, a few seconds for the largest. That matters in a loop that compiles thousands of circuits and not at all for a single hardware job.

To separate the AI's routing from its choice of placement, we also forced both compilers onto the same fixed placement. There the AI and Qiskit tie on two-qubit gates (1.005) and the AI is about 6% shallower (0.94, interval 0.90 to 0.99). Both are far worse than either compiler choosing its own placement, so the original run's `keep` setting also handicapped the AI.

## What the referee found along the way

The equivalence check found no wrong circuits: every AI output computes its input. But it found three problems a user would hit.

- **A crash.** In its default placement mode the AI pass manager raises a `KeyError` on every QFT circuit we gave it, from 5 to 30 qubits. The first run hit this too and switched modes to get around it.
- **A wrong reported starting placement.** In 9 of 12 small outputs in default mode, the reported starting placement names qubits the circuit never touches. The reported final placement is correct, and that is the one Qiskit's tools use to map observables, so most workflows will not notice.
- **A wrong reported final placement.** In the fixed-placement mode, on all three small QFT circuits, the gates are right but the reported final placement is reversed. That pattern fits Qiskit's level-3 optimizer removing the QFT's closing SWAPs without the AI stage recording the permutation. An expectation value computed through that layout would be computed on the wrong qubits.

These come from one device model and one version of each package, and we have not yet confirmed them with IBM.

## So, does it beat Qiskit?

On gate count, no: it ties. On depth, it is likely a modest win, about 13%, at roughly 14 times the compile time, and it cannot compile QFT in its default mode. If depth is your bottleneck and compile time is not, it is worth trying on your circuits. Check the output's layout before you trust it.

The lesson that outlived the first version is about benchmarks, not transpilers. Before comparing two compilers, put both outputs in the same gates, check that both still compute the input, and count how many independent circuits you really have. Each of those checks changed our answer.
