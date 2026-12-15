# E11. An agent, ten QPU minutes, and a target

> **Under revision (2026-12-15).** The formula F = ½(P₀ + P₁ + ⟨X^⊗12⟩) is not a GHZ fidelity, so "certifies genuine 12-qubit entanglement" is withdrawn. "Depth beat gate count" is confounded by layout, the decoupling comparison is two single runs in separate jobs, and no agent was involved. The "~14 QPU seconds" first reported were hardcoded fallbacks; IBM's measured usage is 10 seconds. The raw counts stand. See the [consistency review](../../docs/reviews/2026-12-15-consistency-review.md) (C2 and C5).

Status: **Complete (11 December 2026).** 12-qubit GHZ state preparation on real 156-qubit IBM Heron hardware (`ibm_fez`, jobs `dce8tpvamn1s73ar6jfg` & `dce8tugm0k8s738m6280`, 4,096 shots each, 10 QPU seconds measured by IBM (6 + 4), read back on 15 Dec). Raw results: `results/e11/ghz12-hardware.json`.

## Results (12-qubit GHZ on `ibm_fez`, 4,096 shots)

GHZ fidelity witness: $F = \frac{1}{2}(P(0^{12}) + P(1^{12}) + \langle X^{\otimes 12} \rangle)$. $F > 0.5$ certifies genuine 12-qubit multipartite entanglement.

| Strategy | `FakeTorino` noisy sim $F$ | **Real `ibm_fez` $F$** | Z-population | X-parity $\langle X^{\otimes 12} \rangle$ | Depth | 2Q gates |
|---|---:|---:|---:|---:|---:|---:|
| `linear_opt0` | 0.4700 | **0.5395** | 0.7070 | 0.3721 | 48 | 11 |
| **`tree_opt3`** | **0.6045** | **0.6714** (+13.2 pts) | 0.6690 | **0.6738** | 39 | 30 |
| `tree_opt3_dd` (`XY4`) | — | **0.6129** (-5.9 pts) | 0.6008 | 0.6250 | 39 | 30 |

### Key findings
1. **Depth beat raw two-qubit gate count.** `tree_opt3` used more 2Q gates (`30` vs `11`) to route a log-depth tree onto heavy-hex, yet cutting depth (`39` vs `48`) nearly doubled X-basis phase coherence (`0.6738` vs `0.3721`) and lifted GHZ fidelity by **+13.2 percentage points** (`0.6714` vs `0.5395`).
2. **Blindly enabling `XY4` dynamical decoupling hurt.** On this short-depth 12-qubit circuit, `XY4` DD dropped fidelity by **5.9 points** (`0.6129` vs `0.6714`).
3. **Budget discipline:** E9 and E11 together used **27 QPU seconds** (17 + 6 + 4, IBM's `qpu_charge_time_seconds`, matching the account's consumed total) out of the 600-second IBM Open Plan allowance. The "~24 QPU seconds" first reported here was the sum of fallback constants in `run.py`; the guard now reads usage from IBM and refuses to invent it, and the ledger carries correction entries.
