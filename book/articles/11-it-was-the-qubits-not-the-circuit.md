# It was the qubits, not the circuit

*Article 11 of the series. Built from the two 18 December 2026 follow-ups to E11 ([article 9](09-ten-free-minutes-on-a-quantum-computer.md)): a crossover experiment on 156-qubit `ibm_fez` that separates a circuit from the qubits it runs on (75 QPU seconds, measured by IBM), and an offline round in which agents were told what the crossover found (no QPU). Fidelities are 12-qubit GHZ fidelities from parity oscillations, pooled over three interleaved repeats, with 95% intervals over shot noise. The code is `crossover.py` and `rule_agents.py` in [`experiments/e11-ten-qpu-minutes`](../../experiments/e11-ten-qpu-minutes/); the numbers are in `results/e11/crossover/` and `results/e11/rule-agents/`.*

Article 9 ended with a result and a confession. The result: on real IBM hardware, Qiskit's plain CNOT chain made a better 12-qubit GHZ state than any of three circuits a coding agent designed from the device's calibration data. The confession: the agents had all put their circuits on qubits 1 to 24, and Qiskit had put its chain on qubits 105 to 146. So we could not say whether Qiskit wrote a better circuit or just picked a better neighbourhood. And the noise model built from the same calibration had ranked the arms almost backwards, which nobody could explain.

Both questions have answers now. Qiskit won by picking better qubits. And one number you can read straight off the calibration sheet, the summed error of the two-qubit gates a circuit uses, predicts the hardware far better than the full noise model. Once the agents were told that, they caught up with Qiskit, and so did a twenty-line greedy search.

## Separating the circuit from the qubits

The design is a two-by-three crossover. Take two frozen circuits:

- `chain`: Qiskit's winning chain from 15 December.
- `agent1`: the best agent circuit on 15 December, a tree with its own decoupling pulses.

Run each one in three places:

- **Q**, the qubits Qiskit chose on 15 December.
- **A**, the qubits the agent chose.
- **T**, a third region. This was meant to be wherever Qiskit's layout pass chose today, but it chose exactly Q again, all 12 of 12 qubits. So T fell back to a fixed region in the middle of the chip.

Moving a circuit keeps its gate list and changes only which physical qubits it lands on. We find the placement of its interaction graph that overlaps most with the target region's qubits, and break ties by index. No calibration number enters that choice, so the experiment cannot quietly pick good couplers for one arm and not another.

Before any hardware job, the run recorded two predictions for every arm and committed them to git: a noisy simulation built from that day's calibration, and an "estimated success probability" (the product of every gate's and readout's success rate). It also refused to start if any arm was predicted below 0.4. That gate earned its place on the first attempt. Qubit 72 was dead that afternoon (IBM reported an error of 1.0), the mid-chip placement of `agent1` landed on it, and the run stopped before spending anything. The fixed design skips any qubit or coupler IBM marks as broken.

The six arms then ran interleaved, setting by setting, in three jobs of 25 seconds each.

## What the chip said

| Arm | Qubits | Noise-model prediction | **`ibm_fez` fidelity** | 95% interval | Summed CZ error |
|---|---|---:|---:|---|---:|
| `chain` at Q (its own) | 105 to 143 | 0.789 | **0.761** | 0.752 to 0.769 | 0.021 |
| `agent1` at Q | 104 to 143 | 0.738 | 0.715 | 0.705 to 0.724 | 0.022 |
| `agent1` at A (its own) | 2 to 24 | 0.797 | 0.683 | 0.673 to 0.692 | 0.035 |
| `chain` at A | 3 to 23 | 0.778 | 0.640 | 0.631 to 0.651 | 0.045 |
| `agent1` at T | 45 to 90 | 0.715 | 0.634 | 0.623 to 0.643 | 0.045 |
| `chain` at T | 37 to 71 | 0.726 | 0.612 | 0.602 to 0.622 | 0.045 |

Three repeats agreed within 0.02. Read across the table and three things stand out.

**Location is the bigger effect.** Both circuits do best at Q. Moving the chain from Q to A costs it 0.12, and moving it to T costs 0.15. The agent's circuit loses 0.03 and 0.08 on the same moves. Article 9's headline, that the compiler beat the agents, was mostly the compiler choosing a better part of the chip.

**Neither circuit is better in general.** At Q the chain beats the agent's circuit by 0.046. At A the agent's circuit wins by 0.042, and at T by 0.021. All three differences are clear of zero. Each circuit was laid out to fit its own couplers. A moved copy lands partly on couplers its original layout had avoided. At A, for instance, the chain uses gates whose errors sum to 0.045, while the agent's tree there sums to 0.035.

**The chain on its own qubits reproduced.** It scored 0.735 on 15 December and 0.761 three days later, on the same 12 qubits.

## One number beat the noise model

The last column of the table is the sum of the calibrated error rates of the two-qubit (CZ) gates each arm uses. It takes a line of code to compute. Across the six arms it correlates with hardware fidelity at r = −0.96. A straight line through those points, F ≈ 0.845 − 4.8 × summed CZ error, fits all six within a few hundredths.

The full noise model does much worse. Its predictions and the estimated success probability both rank the six arms with a correlation of only 0.66, and both picked `agent1` at A as the best arm. On the chip it was third.

The reason shows up in how far off the model is. On Q's low-error couplers it overpredicts by 0.02 to 0.03. Elsewhere it overpredicts by 0.08 to 0.14, and the size of the miss grows with the summed CZ error (r = 0.86). The model charges each CZ gate its calibrated error as independent noise. The chip charges several times that. We have not measured why. The usual suspects are crosstalk between neighbouring gates and leakage out of the qubit states, and a per-gate depolarising model leaves out both.

The rule was fitted to these six arms after seeing them, so on its own it proves little. But there was data it had never seen: the four best arms from 15 December. Their summed CZ errors were 0.021 for Qiskit's chain, then 0.028, 0.029 and 0.031 for agents 1, 3 and 2. Their hardware fidelities came in exactly that order, 0.735, 0.704, 0.686 and 0.675. The noise model had ranked agent 2 first. Four points is a check, not a proof, but it explains article 9's puzzle. The agents picked qubits mainly for low readout error and long T1. A noise model built from those same numbers rewarded the picks. The hardware cared about the two-qubit gates.

## Telling the agents

If the rule is that simple, does an agent that knows it beat Qiskit? This follow-up costs no QPU time, because the rule itself predicts the result.

Three one-shot agents got the 15 December prompt, today's calibration, and one added paragraph: on this device, hardware fidelity tracked summed CZ error; readout error and T1 did not help; and the noisy simulation ranked circuits wrongly. We scored their circuits against Qiskit's chain and tree, and against a greedy search, about twenty lines of Python with no AI. It grows a 12-qubit tree by repeatedly adding whichever coupler has the lowest error.

| Arm | Qubits | Summed CZ error | Predicted fidelity | Noise model | Two-qubit gates |
|---|---|---:|---:|---:|---:|
| Qiskit chain | 105 to 143 | 0.0214 | 0.742 | 0.793 | 11 |
| greedy search (no AI) | 117 to 146 | 0.0215 | 0.741 | 0.803 | 11 |
| agent 2 | 104 to 145 | 0.0222 | 0.738 | 0.826 | 11 |
| agent 3 | 104 to 145 | 0.0222 | 0.738 | 0.813 | 11 |
| Qiskit tree | 101 to 145 | 0.0544 | 0.583 | 0.724 | 26 |

Agent 1's call returned nothing, and a test call straight after it worked, so it was a dropped reply, not a sign-in problem. The "predicted fidelity" column is the fitted line above, not a measurement.

The rule closed the gap. Untold, the agents had chosen couplers summing to 0.028 to 0.031. Told, both working agents moved to Qiskit's region and reached 0.0222. But they tied Qiskit rather than beating it, and the greedy search tied too. Qiskit's level-3 layout pass already scores placements by gate error, which is why it won on 15 December without being told anything. Its tree does badly for a different reason: routing it onto the chip's heavy-hex lattice more than doubles its gate count.

The agents also still hedged. Both kept readout error and T1 in their scoring next to CZ error, and the noise model still preferred their picks (0.826 against Qiskit's 0.793), the same mis-ranking as before.

We did not spend the 42 QPU seconds left in the allowance on this. The top four arms differ by a predicted 0.004 in fidelity. One three-repeat arm has a 95% interval about 0.02 wide, so the chip could not have told them apart.

## Caveats

- **One device, one afternoon.** `ibm_fez` on 18 December, two circuits, three regions. Another chip, or this one next month, may reward different things.
- **The rule is fitted on six points** and checked out of sample on four. It may not hold for circuits much deeper than 11 to 26 two-qubit gates, where idle errors and T1 should matter more.
- **Moved copies are not perfect transplants.** A chain cannot be embedded exactly on a tree's qubits, so the moved copies overlap their target regions 10 of 12 qubits.
- **The agents were one-shot.** None saw hardware counts and tried again. An agent that learns from its own runs is a different question, and still an open one.

## What we take from it

Article 9 compared an agent with a compiler and found the compiler better. That was true, but for a reason the experiment could not see. When a result depends on where a circuit runs, a comparison that lets each arm choose its own qubits mixes two questions together, and the crossover design is cheap enough to separate them.

The more useful lesson is about the noise model. A detailed simulation built from the calibration data ranked circuits worse than a one-line sum of two-qubit errors. That's a reminder that a richer model isn't automatically a better one, and that with ten free minutes a month, the cheapest check against the hardware is worth running before trusting any prediction.

For the original E11 question, whether an agent beats the compiler at this task, the answer is now no. Told nothing, the agent picks worse qubits. Told the rule, it ties the compiler, and a greedy search ties it too. Any gain would have to come from something the calibration sheet doesn't show, which means running on the hardware and learning from the results.
