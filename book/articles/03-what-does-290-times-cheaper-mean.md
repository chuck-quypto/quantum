# What does 290 times cheaper mean?

*Article 3 of the series. Built from [E2 (One arcsin, two numbers)](../../experiments/e02-arcsin-reconciliation/README.md). Every resource number is traced to the primary papers and DeepMind's public Lean 4 specification.*

In the autumn of 2026, two frontier AI labs used agentic search to optimize the same quantum subroutine: a reversible circuit that computes $\arcsin(x)$, the step the HHL linear-systems algorithm uses to turn an eigenvalue into a rotation angle.

- Harvard, Anthropic, and QuEra ([arXiv:2610.22367](https://arxiv.org/abs/2610.22367)) reported a **32×** reduction.
- Google DeepMind and Google Quantum AI ([arXiv:2611.09822](https://arxiv.org/abs/2611.09822)) reported a **more than 290×** reduction.

On a common qubits × T scale, most of the gap between the two headline numbers comes from the baselines each paper measured against.

## Putting both papers on one scale

Fault-tolerant quantum resource estimates count expensive non-Clifford gates (either **Toffoli gates** or **T gates**) multiplied by the number of logical qubits (**spacetime volume**).

With measurement-based uncomputation (the convention both papers allow), one Toffoli costs **4 T gates** (versus 7 T gates for the textbook decomposition without a measured ancilla). Converting Harvard's Toffoli counts at 4 T per Toffoli puts both papers on the same **qubits × T** axis:

| Circuit | T gates | Logical qubits | Qubits × T |
|---|---:|---:|---:|
| Harvard baseline (Häner et al., arXiv:1805.12445) | 64,000 | 300 | 1.92 × 10⁷ |
| Harvard new circuit | 5,392 | 115 | 6.20 × 10⁵ |
| DeepMind baseline (piecewise polynomial, ref. 157) | — | — | > 1.08 × 10⁸ |
| DeepMind new circuit | 3,698 | 100 | 3.70 × 10⁵ |

## Where the 9.4× headline gap actually comes from

The two headline gains differ by a factor of about **9.4×** (292 vs. 31). That factor splits cleanly into two pieces:

1. **5.6× comes from the starting baselines.** DeepMind's baseline costs more than $1.08 \times 10^8$ qubit·T; Harvard's baseline costs $1.92 \times 10^7$ qubit·T. Most of the gap between "32×" and "290×" is where each paper started counting.
2. **1.7× comes from the final circuits.** DeepMind's finished circuit is cheaper ($3.70 \times 10^5$ vs. $6.20 \times 10^5$ qubit·T, with a minor 3,662-T variant noted in Appendix F).

- Measured against **Harvard's baseline**, DeepMind's circuit is a **52×** gain.
- Measured against **DeepMind's baseline**, Harvard's circuit is a **174×** gain.

If you switch the conversion rate to 7 T per Toffoli, the split shifts to 3.2× from baselines and 2.9× from final circuits, and the baselines still account for the larger share. **A headline speedup factor is a ratio of two numbers, and in this comparison the choice of denominator accounts for most of the gap between the two headlines.**

## Specification details and the Lean 4 proofs

The primary specifications settle three details:

1. **The specifications are close, not identical.** DeepMind's Appendix F specifies 25-bit signed two's-complement `Q2.23` fixed-point inputs and outputs on $[-1, 1]$ with $L_\infty$ error $\le 1.25 \times 10^{-7}$ (50 data wires plus 50 clean ancillas). Harvard's Section III.1 computes $f(X) = \text{round}(2^{32}\arcsin(2^{-15}X))$ to error $< 10^{-7}$ radians against Häner, Roetteler, and Svore ([arXiv:1805.12445](https://arxiv.org/abs/1805.12445)). Because the bit-width conventions differ slightly, the 1.7× gap between final circuits is indicative rather than an exact like-for-like comparison.
2. **DeepMind's "more than 290×" is conservative in DeepMind's favor.** Its baseline figure ($1.08 \times 10^8$ qubit·T) is quoted at a looser precision ($\sim 10^{-6}$) than its new circuit's $1.25 \times 10^{-7}$ bound. Tightening the baseline to match would make the ratio larger.
3. **DeepMind's Lean 4 library proves both correctness and cost.** Inspecting `QuantumComputationSpecs/Primitives/Arcsin.lean` in `google-deepmind/formal-quantum-computation` confirms that the formal specification requires two theorems under standard Lean axioms (`propext`, `Quot.sound`, `Classical.choice`):
   - `arcsin_correctness`: exact clean-ancilla uncomputation (`RealizesCleanSubroutine`) and $L_\infty$ error $\le 1.25 \times 10^{-7}$ across all $2^{24}+1$ valid inputs in $[-1, 1]$.
   - `arcsin_k25_const_cost`: forbids primitive `TOFF` gates (`count PrimitiveGate.TOFF = 0`, forcing explicit Clifford + T + measurement decomposition) and bounds `T_count * (2*25 + ancillas)` by the claimed constant.

## What neither number includes

Both papers count at the **logical circuit level**. Neither number includes magic-state factory overhead for producing T states, 2D lattice routing, or surface-code error-correction overhead. These overheads add to both papers' logical counts.
