# E2. One arcsin, two numbers

Two papers from autumn 2026 used AI-driven search to make the same building block cheaper: a reversible circuit that computes arcsin(x), which the HHL linear-systems algorithm needs to turn an eigenvalue into a rotation angle. One reports a gain of 32 times, the other more than 290 times. This folder puts both on one scale.

Status: **Complete (9 December 2026).** Primary-source verification of both papers and DeepMind's public Lean 4 specification (`google-deepmind/formal-quantum-computation`) is done. Nothing here needed a model run or a quantum computer.

## What each paper reports

| | Harvard, Anthropic, QuEra ([arXiv:2610.22367](https://arxiv.org/abs/2610.22367)) | Google DeepMind ([arXiv:2611.09822](https://arxiv.org/abs/2611.09822)) |
|---|---|---|
| Row | "HHL rotation angle", Table 1 | arcsin row of the results table |
| Cost metric | Toffoli count × peak qubits | T-gate count × qubits |
| Baseline | 1.6e4 Toffoli, 300 qubits | more than 1.08e8 qubit·T (piecewise polynomial, their ref. 157) |
| New circuit | 1,348 Toffoli, 115 qubits | 3,698 T gates, 100 qubits |
| Printed gain | 32 | more than 290 |
| Precision | $f(X) = \text{round}(2^{32}\arcsin(2^{-15}X))$, error $< 10^{-7}$ rad (Sec. III.1) | 25-bit `Q2.23` input/output, max abs. error $\le 1.25\times 10^{-7}$ on $[-1, 1]$ |

## One scale

A Toffoli gate is not a T gate. The usual exchange rate in fault-tolerant accounting is 4 T gates per Toffoli when a measured helper qubit is allowed, and 7 for the textbook circuit without one. `compare.py` converts everything to T gates and multiplies by qubits.

At 4 T per Toffoli (`python compare.py`):

| | T gates | qubits | qubits × T |
|---|---|---|---|
| Harvard baseline | 64,000 | 300 | 1.92e7 |
| Harvard new | 5,392 | 115 | 6.2e5 |
| DeepMind baseline | not given | not given | more than 1.08e8 |
| DeepMind new | 3,698 | 100 | 3.7e5 |

## What explains the gap

The two headline factors differ by about 9.4 times (292 against 31). That splits cleanly into two parts:

1. **The starting points differ by about 5.6 times.** DeepMind's baseline costs at least 1.08e8 on the common scale; Harvard's costs 1.9e7. Most of the difference in the headlines comes from where each paper started counting, not from where it finished.
2. **The finishing points differ by about 1.7 times.** DeepMind's circuit is cheaper: 3.7e5 against 6.2e5.

5.6 × 1.7 ≈ 9.4, which accounts for all of it.

Two cross-comparisons make the point sharper. Measured against Harvard's baseline, DeepMind's circuit is a gain of about 52 times, not 290. Measured against DeepMind's baseline, Harvard's circuit is a gain of about 174 times, not 32.

The exchange rate changes the split but not the conclusion. At 7 T per Toffoli the baselines differ by 3.2 times and the new circuits by 2.9 times.

## Fine print that matters

- **DeepMind's baseline is quoted at a looser precision than its own target.** The baseline figure is given for an error near 1e-6, while the new circuit meets 1.25e-7. A baseline tightened to the same precision would cost more, so the "more than" in "more than 290" is doing real work, in DeepMind's favor.
- **The two specifications are close, not identical.** DeepMind uses 25-bit signed two's-complement `Q2.23` fixed-point inputs and outputs on $[-1, 1]$ with $L_\infty$ error $\le 1.25\times 10^{-7}$ (50 data wires + 50 clean ancillas = 100 qubits; 3,698 T gates, with a 3,662-T variant noted in Appendix F). Harvard's Section III.1 computes $f(X) = \text{round}(2^{32}\arcsin(2^{-15}X))$ to error $< 10^{-7}$ radians against the Häner, Roetteler, and Svore ([arXiv:1805.12445](https://arxiv.org/abs/1805.12445)) baseline. Because the bit-width conventions differ slightly, the 1.7× gap between the two final circuits is indicative rather than an apples-to-apples tiebreak.
- **Harvard counts Toffoli gates with measurement-based uncomputation allowed.** That is the cheaper convention, and it is why 4 T per Toffoli is the right default for converting its numbers.
- **Neither number includes** the cost of producing T states, routing, or error-correction overhead. Both are counts at the logical level.
- **Both results were checked by an automatic referee, not by the model.** That part of both papers holds up, and it is the pattern E1 reproduces at small scale.

## Resolved verification items (9 December 2026)

1. **Harvard specification & baseline (`arXiv:2610.22367`, Sec. III.1):** Confirmed the HHL rotation-angle target is $f(X) = \text{round}(2^{32}\arcsin(2^{-15}X))$ with error $< 10^{-7}$ radians, benchmarked against Häner, Roetteler, and Svore ([arXiv:1805.12445](https://arxiv.org/abs/1805.12445)).
2. **DeepMind Appendix F (`arXiv:2611.09822`):** Confirmed 100 qubits (50 data + 50 clean ancillas), 3,698 T gates (3,662 in a minor variant), $L_\infty$ error $\le 1.25\times 10^{-7}$ on $[-1, 1]$, compared against a degree-3 piecewise-polynomial baseline (ref. 157, $>1.08\times 10^8$ qubit·T at looser $\sim 10^{-6}$ precision).
3. **DeepMind Lean 4 library (`google-deepmind/formal-quantum-computation`):** Directly inspected `QuantumComputationSpecs/Primitives/Arcsin.lean` and `ArcsinK25ConstCost.json`. The formal spec requires **both** theorems under standard Lean axioms (`propext`, `Quot.sound`, `Classical.choice`):
   - `arcsin_correctness`: exact clean-ancilla realization (`RealizesCleanSubroutine`) and $L_\infty$ error $\le 1.25\times 10^{-7}$ over all $2^{24}+1$ valid `Q2.23` inputs in $[-1, 1]$.
   - `arcsin_k25_const_cost`: forbids primitive `TOFF` gates (`count PrimitiveGate.TOFF = 0`, forcing explicit Clifford + T + measurement decomposition) and bounds `T_count * (2*25 + ancillas) <= arcsinK25ConstCost`.

This README is now ready to anchor Article 3, "What does 290 times cheaper mean?"
