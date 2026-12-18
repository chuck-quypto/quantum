# E1. Referee kit: can public models find cheaper arithmetic circuits?

The frontier-lab results of autumn 2026 all ran one loop: a model proposes a circuit, an independent checker scores it. This experiment builds a small open version of that loop for reversible arithmetic and runs it with models anyone can use.

Status: **Pilot.** The referee and loop work; one search run on one task with one model (model name not recorded). On 18 December 2026 the referee was hardened (see Version 2) and four harder tasks were added; they are self-tested but not yet searched.

## What is here

- `tasks.py` defines eight tasks with fixed qubit layouts: an adder, a comparator and a popcount (count the ones in a bit string), and since version 2 a multiplier, a squarer, a table lookup, a majority vote and a lookup of random data (qrom).
- `evaluate.py` is the referee. For the first three tasks it tests a candidate on every input for sizes 1 to 8, and on 262,144 random inputs at sizes 16 and 32 (version 2 tasks have their own sizes, below), checks that helper qubits end at zero, and counts gates. The score is Toffoli count times qubits, summed at sizes 8 and 32 for the first three tasks. Lower is better. CNOT and X gates are free, and an AND that is undone by measurement costs one Toffoli, the convention the Harvard paper uses.
- `candidates/` holds textbook constructions that set the starting scores, one deliberately broken adder that the referee must reject, and in `candidates/wrong/` the version 2 negative controls and two cheat candidates.
- `search.py` is the loop. Any command that reads a prompt and prints a reply can be the proposer. The model sees the task, the best candidates so far with their scores, and the referee's verdict on its last attempt. It never grades itself.

| Starting candidate | Toffoli at 8 / 32 | Score |
|---|---|---|
| Adder, Cuccaro ripple-carry | 16 / 64 | 4,512 |
| Adder, Gidney temporary-AND | 8 / 32 | 3,264 |
| Comparator, Cuccaro style | 16 / 64 | 4,512 |
| Comparator, temporary-AND | 8 / 32 | 3,264 |
| Popcount, repeated increment | 24 / 160 | 7,240 |

## First real run (4 December 2026)

Task: popcount. Proposer: Claude Code, default model, no tools. Start: the repeated-increment circuit.

| Round | Verified | Toffoli at 8 / 32 | Qubits at 8 / 32 | CNOT at 32 | Score | Cost |
|---|---|---|---|---|---|---|
| start | yes | 24 / 160 | 15 / 43 | 192 | 7,240 | |
| 0 | yes | 7 / 32 | 15 / 46 | 455 | 1,577 | $1.75 |
| 1 | yes | 7 / 32 | 13 / 43 | 2,551 | 1,467 | $1.87 |
| 2 | yes | same as round 1 | | | 1,467 | $0.67 |
| 3 | yes | same as round 1 | | | 1,467 | $2.31 |

Total: $6.59 and about 29 minutes for four rounds. Rounds 4 and 5 returned nothing because the account's usage limit was reached; they are not model failures and are not counted.

What this shows, and what it does not:

- **The loop works end to end.** Every candidate was checked by the referee, and the best is 4.9 times cheaper than the starting circuit on our score.
- **The starting circuit was weak.** Repeated increment is the naive construction. The model replaced it with a tree of full adders, which is the standard good answer. This is a model recalling known technique, not discovering anything.
- **The Toffoli count is close to a known floor.** Counting the ones in n bits is known to need about n minus (the number of ones in n written in binary) AND gates. That gives 7 at size 8 and 31 at size 32, against 7 and 32 here. (Recalled from the multiplicative-complexity literature; confirm the citation before publishing.) So there is almost nothing left to find on this task under this score.
- **The search exploited the score.** Round 1 saved three qubits by spending CNOT gates, which our score treats as free: 2,551 of them at size 32, up from 192. On real hardware that trade is not free. This is the same lesson the big papers report, at small scale: the search finds whatever the referee does not charge for.
- **It stalled at once.** Rounds 2 and 3 returned the round 1 circuit. One run on one task says nothing about how often that happens.

## Version 2: harder tasks and a referee that cannot be gamed (18 December 2026)

The popcount run above showed the problem: the model reached a near-optimal circuit in one round, so the task could not separate a better search from a worse one. Version 2 adds four tasks where the textbook baseline is far from the best known construction, so there is room to improve over several rounds.

| Task | Specification | Baseline (`candidates/`) | Toffoli at the two report sizes | Score | Why there is headroom |
|---|---|---|---|---|---|
| multiplier | p = a * b, out of place, 2n-bit product | schoolbook: AND row into temporaries, Gidney add | 128 / 512 (n = 8 / 16) | 54,656 | Fewer, cheaper partial-product rows and fewer ancillas are known; Karatsuba-style splits change the trade-off |
| square | s = a * a | schoolbook square, diagonal by CNOT | 120 / 496 (n = 8 / 16) | 43,864 | Symmetry: a^2 needs only the cross terms with i < j, about half the ANDs |
| lookup | out = T_n[x] for a fixed pseudo-random 8-bit table of 2^n entries | one multi-controlled NOT per address | 320 / 9,216 (n = 6 / 10) | 254,912 | Unary iteration (Babbush et al. 2018) needs about 2^n Toffolis; select-swap networks trade qubits for fewer |
| qrom | out = D[x] for 1,024 random bytes given as data (added after the first search, see below) | the same naive lookup | 320 / 9,216 (n = 6 / 10) | 254,912 | As lookup, but the data has no formula to exploit |
| majority | flag = 1 when more than half of the n bits are 1 | count by repeated increment, compare with a constant, uncompute | 51 / 325 (n = 8 / 32) | 17,270 | An adder-tree count needs about n Toffolis instead of n log n, and the comparison is a short carry chain |

Each task has its own sizes (`tasks.SIZES`): the multiplier is checked on every input up to n = 8 and on random inputs at 12 and 16, squaring up to 12 and at 16 and 24, the lookup on every address up to n = 10, majority up to 16 and at 24 and 32. The old tasks keep their sizes and scores.

**The lookup task has a flaw.** Its table is stated as a formula (the top byte of a multiply by a constant), and the first search (18 December) found a 40-Toffoli circuit at n = 10 that computes the formula instead of looking anything up: correct on every address, but it measures constant-arithmetic tricks, not table lookup, which needs about 2^n Toffolis for unstructured data. The `qrom` task fixes this with 1,024 random bytes given as data; `lookup` stays as it was so the search result can be reproduced.

**Referee fix (code review H2).** The old referee imported the candidate and checked it in the same process, so a candidate could replace the checker. A test candidate that swaps `verify()` for one that always passes and returns an empty circuit was accepted by the old referee as a correct adder with 0 Toffolis. Now the subprocess only returns each circuit's gate list, and the referee rebuilds and checks the circuits in its own process, which never imports the candidate. Costs are counted from the gates, so a candidate that reports its own cost is scored honestly.

**Self-test.** `python selftest.py` checks that every baseline scores as in the tables, that a plausible wrong candidate for each new task is rejected (a multiplier that leaves the last carry in a spare qubit, a square without the diagonal terms, a lookup with the address bits reversed, a majority that counts ties), that the broken adder is still rejected, and that both cheat candidates in `candidates/wrong/` fail to lower a score: **16 of 16** (with `qrom`).

## What is next

1. Search the version 2 tasks, starting from the baselines, three or four rounds each. Low-precision arcsin, which ties this to E2, is still open.
2. A second proposer (Gemini) on the same tasks, three or more runs each, to compare cost per verified improvement.
3. A score that charges for CNOT depth, to see how the answers change.

## Run it

```
uv run python experiments/e01-referee-kit/evaluate.py --task adder experiments/e01-referee-kit/candidates/adder_gidney.py
uv run python experiments/e01-referee-kit/search.py --task adder --rounds 2 --proposer mock      # no model
uv run python experiments/e01-referee-kit/search.py --task popcount --rounds 6 --proposer claude
uv run python experiments/e01-referee-kit/selftest.py
uv run python experiments/e01-referee-kit/search.py --task lookup --rounds 4 --proposer claude --seed-candidates experiments/e01-referee-kit/candidates/lookup_naive.py
```
