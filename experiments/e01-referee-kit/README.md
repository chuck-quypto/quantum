# E1. Referee kit: can public models find cheaper arithmetic circuits?

The frontier-lab results of autumn 2026 all ran one loop: a model proposes a circuit, an independent checker scores it. This experiment builds a small open version of that loop for reversible arithmetic and runs it with models anyone can use.

Status: **Pilot.** The referee and loop work; one search run on one task with one model (model name not recorded). On 18 December 2026 the referee was hardened (see Version 2) and four harder tasks were added; the first search on them (below) improved every baseline, by 50% to 99%.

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

### First version 2 search (18 December 2026)

Proposer: Claude Code, default model (Fable on that machine), no tools, 4 rounds per task, seeded with the baseline, run on the Windows machine. $30.97 in total. Every scored round was verified correct; the only failed rounds were empty replies when the plan's usage limit was reached, which cost $0 and were re-run (a multiplier round 0 was lost the same way). Best circuits were re-checked independently in a cloud session.

| Task | Baseline | Round 0 | Round 1 | Round 2 | Round 3 | Best: Toffoli / qubits at the larger size | Cost |
|---|---|---|---|---|---|---|---|
| multiplier | 54,656 | (no reply) | 44,268 | 27,261 | 27,261 | 306 / 78 at n = 16 (baseline 512 / 95) | $8.37 |
| square | 43,864 | 14,640 | 13,296 | 13,200 | 13,200 | 249 / 48 at n = 16 (baseline 496 / 79) | $7.14 |
| lookup | 254,912 | 14,830 | 3,304 | 2,808 | 2,432 | 40 / 50 at n = 10 (baseline 9,216 / 27) | $4.42 |
| majority | 17,270 | 2,058 | 2,058 | 2,058 | 2,058 | 31 / 63 at n = 32 (baseline 325 / 50) | $4.00 |
| qrom | 254,912 | 15,600 | 11,784 | 10,954 | 10,674 | 144 / 70 at n = 10 (baseline 9,216 / 27) | $7.05 |

What this shows:

- **There is headroom now, and the search uses it.** Unlike popcount, three tasks kept improving after the first round (multiplier, lookup, qrom). Square and majority converged early.
- **Majority converged in one reply.** 31 Toffolis at n = 32 is n minus the number of ones in n written in binary, the count-the-ones bound recalled in the popcount section, so the model counted with an adder tree and compared: recall of a known construction, as with popcount. Whether a majority vote needs fewer ANDs than a full count is an open question here.
- **Lookup was solved by computing its formula**, not by a lookup (see the flaw note above). On random data (qrom) the best circuit uses 144 Toffolis at n = 10, about 7 times fewer than unary iteration's roughly 1,000. Its file explains the method: split the address, precompute monomials of each half, and cover each output bit's remaining matrix with rank-2 products, two monomial terms per Toffoli, sharing products between output bits. It uses 8,028 CNOTs at n = 10 against the baseline's 4,084, which our score does not charge for. A rough counting argument (there must be at least as many circuits as tables) puts the floor for a random table this size at a few dozen Toffolis, so 144 is plausible, and it was checked on every address. We have not compared it with the select-swap literature; check before claiming anything about it.
- **CNOTs are free here, and the search spends them.** The pattern from popcount holds: the cheapest circuits trade Toffolis and qubits for CNOTs. A score that charges for CNOT depth (item 3 below) would change the answers.

Results: `results/e01/2026121*-{multiplier,square,lookup,majority,qrom}-claude-default/` (each has every round's candidate, `log.json` and `best.py`).

### Extra rounds on multiplier and qrom (18 December 2026)

These were the two tasks still improving, so each got up to 6 more rounds, seeded with the previous best. Same proposer and machine. The cap was $40: $20 for the multiplier and the rest for qrom. `search.py` gained `--budget-usd`, which stops before a round that could exceed the cap, and `--stop-on-empty`, which stops on a $0 empty reply such as a usage limit. $31.86 in total. Every scored round was verified correct, and both new best circuits were re-checked in a cloud session.

| Task | Start | Rounds (score, cost) | Best: Toffoli / qubits | Cost |
|---|---|---|---|---|
| multiplier | 27,261 | 27,261 ($7.34); no `build()` ($2.37); 25,677 ($4.51); 25,345 ($3.55) | 83 / 37 at n = 8, 301 / 74 at n = 16 (was 306 / 78) | $17.77 |
| qrom | 10,674 | 10,328 ($2.57); 10,328 ($1.61); 8,788 ($3.29); then 8,788 three times ($6.62) | 24 / 22 at n = 6, 140 / 59 at n = 10 (was 144 / 70) | $14.09 |

The multiplier stopped on its budget after 4 rounds, and one more round was lost to a Windows Update restart.

What this shows:

- **The multiplier is close to done for this score.** A 7% gain cost $17.77. The best file explains the method: schoolbook rows that add or subtract with an implicit sign, which costs n^2 + 2n - 1 Toffolis (287 at n = 16). It also reuses finished low product bits as carry space, which saves qubits. Further gains probably need a different algorithm, such as Karatsuba, which only pays off at sizes larger than 16.
- **Qrom gained 18%, mostly in qubits** (70 to 59 at n = 10). Toffolis barely moved (144 to 140). It plateaued after round 2, and the last three rounds ($6.62) found nothing. CNOTs rose to 8,723 at n = 10.
- **Each improvement now costs more**: about $7 to $9 per improvement here, against about $2.50 in the first search ($30.97 for 13 improvements).

Results: `results/e01/20261218-{094801,115120}-multiplier-claude-default/` and `results/e01/20261218-122637-qrom-claude-default/`.

### Second proposer: Gemini Neon (25 December 2026)

**Read this first:** Gemini ran at high effort here and Claude at medium. At matching effort the lead on square and qrom disappears; see "what the comparison shows" at the end of this section.

Four rounds on each of the five version 2 tasks with `gemini-4-neon-high` through `agy_proposer.py`, seeded with the same baselines as the first Claude search. It ran on a Google plan, so there is no dollar cost; the 20 rounds and some setup tests used about 16% of the weekly allowance. The best circuit per task from each model was re-checked with `evaluate.py` afterwards, and every score matched.

| Task | Baseline | Gemini by round | Claude after 4 rounds | Claude best | Gemini Toffoli / qubits at the largest n | Claude best, same n | Gemini tokens in / out |
|---|---|---|---|---|---|---|---|
| multiplier | 54,656 | 44,268; 27,261; timed out; 26,436 | 27,261 | **25,345** (8 rounds) | 302 / 77 (n = 16) | 301 / 74 | 129k / 635k |
| square | 43,864 | 13,200; 13,128; 12,249; **11,602** | 13,200 | 13,200 (4 rounds) | 190 / 55 (n = 16) | 249 / 48 | 207k / 700k |
| lookup | 254,912 | 4,060; 2,105; 1,703; **1,277** | 2,432 | 2,432 (4 rounds) | 43 / 23 (n = 10) | 40 / 50 | 364k / 791k |
| majority | 17,270 | 2,058 four times | 2,058 | 2,058 (4 rounds) | 31 / 63 (n = 32) | 31 / 63 | 156k / 419k |
| qrom | 254,912 | 10,070; 8,939; 8,600; **8,151** | 10,674 | 8,788 (10 rounds) | 151 / 51 (n = 10) | 140 / 59 | 310k / 644k |

What this shows:

- **After the same four rounds, Gemini is ahead on four tasks and level on majority.** Against Claude's best at any number of rounds it leads on three (square, lookup, qrom) and trails on the multiplier. This is one run per model, so it does not say which model is better in general.
- **Square is the clearest gain**: 59 fewer Toffolis at n = 16 for 7 more qubits, from radix-4 Booth squaring. On qrom and lookup, Gemini uses slightly more Toffolis and fewer qubits than Claude.
- **Lookup is still not a lookup.** Both models compute the table's formula (see the flaw note above); qrom is the fair test.
- **Majority looks finished for this score**: both models gave the same 31 / 63 circuit cost in every round.
- **Square, lookup and qrom were still improving in the last round**, so four rounds did not reach a plateau.

Differences from the Claude runs:

- `agy` adds about 16,000 tokens of its own system prompt to each call, and a denied tool call adds another turn. Gemini tried one command in each of its 19 answered rounds, and every one was denied.
- The Claude runs did not pin a model. The saved sessions show `claude-fable-5-2` at medium effort, while Gemini ran at high effort.
- The multiplier's third round hit the 45-minute limit; its tokens are not in the totals. The multiplier's fourth round, run after a restart, saw only the best earlier answer and the baseline.
- One lookup call failed before reaching the model, because the prompt was too long for a command-line argument. It was rerun and is not counted as a round. Prompts are now streamed and capped at 180 KB by leaving out the weakest earlier example; `log.json` records `prompt_bytes` and `examples_shown` from then on.

Results: `results/e01/20261225-*-gemini-4-neon-high/`.

#### Extra rounds on square and qrom (25 December 2026)

Square and qrom were still improving, so each got 4 more rounds with the same model, wrapper and limits, seeded with Gemini's four earlier answers. The two searches ran side by side. They used about 1% of the weekly allowance. Both final circuits were re-checked with `evaluate.py` and score the same.

| Task | Start | Extra rounds | Claude best | Toffoli / qubits | Gemini tokens in / out |
|---|---|---|---|---|---|
| square | 11,602 | 11,540; 8,496; 8,328; **7,944** | 13,200 | 35 / 24 at n = 8, 148 / 48 at n = 16 (was 48 / 24, 190 / 55) | 427k / 708k |
| qrom | 8,151 | 8,084; rejected; 8,005; **7,954** | 8,788 | 29 / 14 at n = 6, 148 / 51 at n = 10 (was 30 / 15, 151 / 51) | 536k / 678k |

- **Square fell another 32%**, to 40% below Claude's best. Most of it came in one round, from one idea: track A - 2^(j-1) instead of A, so each step always adds or subtracts and never needs a controlled addition. That removes the controlled additions' extra Toffolis and all the ancillas (3n qubits in total). Claude's best multiplier uses the same kind of implicit sign.
- **Qrom gained 2%** and is flattening out.
- The rejected qrom answer passed the referee's 120-second limit. Scored again with a longer limit, it is correct at 8,056, in 191 seconds while other work was using the machine. The best qrom file also searches for its circuit when it runs. It took 77 seconds in the re-check, and one step stops trying new seeds after 1.6 seconds on the clock, so a slower machine could time out or get a different score. Both times we scored it here, it gave 7,954.
- The qrom prompts showed only one or two earlier answers instead of three, because the files are long (`examples_shown` in `log.json`).
- This is still one search per model, and Claude has had only four rounds on square.

Results: `results/e01/20261225-165522-{square,qrom}-gemini-4-neon-high/`.

#### Four more Claude rounds on square (25 December 2026)

To give both models 8 rounds on square, Claude (`claude-fable-5-2`, tools off) got 4 more, seeded with its own four earlier answers and run from an empty folder. Cost $1.32.

| Model | Effort | Rounds 1 to 4 | Rounds 5 to 8 | Best: Toffoli / qubits at n = 16 |
|---|---|---|---|---|
| Gemini Neon | high | 13,200; 13,128; 12,249; 11,602 | 11,540; 8,496; 8,328; **7,944** | 148 / 48 |
| Claude Fable 5.2 | medium | 14,640; 13,296; 13,200; 13,200 | 13,200 four times | 249 / 48 |

- **Claude did not find Gemini's idea; it stopped searching.** All four replies are byte-for-byte copies of its earlier best file, with 230 to 620 thinking tokens each. Its first four rounds used 14,500 to 56,800. The same thing happened in the later qrom rounds on 18 December, three of which used under 1,600.
- **The effort setting differs between the models, in every comparison in this section.** The saved sessions show that the answered 18 December rounds ran on `claude-fable-5-2` at medium effort, the Claude Code default here. Gemini ran as `gemini-4-neon-high`. So the gap on square may come from effort as much as from the model.
- The fair next test is Claude at high effort. `search.py` could also reject a reply that repeats an earlier candidate, so that a copy does not count as a round.

Results: `results/e01/20261225-184440-square-claude-fable-5-2/`.

#### Claude at high effort on square (25 December 2026)

One round, no answer. `claude-fable-5-2` with `--effort high` (confirmed in the saved session), tools off, seeded with Claude's own four answers from 18 December, under a $10 cap for up to 4 rounds.

- **What happened.** The first step spent all of its 128,000 output tokens on thinking. A second step was still running when the round hit the 45-minute limit. The run then stopped, as planned, because the cost of a cut-off call is not reported.
- **Cost: about $9.70, estimated** from the elapsed time and the output rate of the first step (about 230,000 tokens in total). It could be up to about $10.50, because the machine's clock and the search's timer disagree by almost 4 minutes on how long the round ran. The ledger has $0 for the round itself, followed by a separate line with the estimate.
- **It does not settle the effort question.** Claude's best on square stays at 13,200 and Gemini's at 7,944. At medium effort Claude stopped searching; at high effort it ran out of time. Gemini's square rounds at high effort used 114,000 to 250,000 output tokens each and all finished.
- `search.py` now flags a reply identical to an earlier candidate: `copy` in `log.json` and the ledger note, and the next prompt says so. It also logs thinking tokens where the CLI reports them.

Results: `results/e01/20261225-190426-square-claude-fable-5-2-high/`.

#### Gemini at medium effort on square (25 December 2026)

Four rounds with `gemini-4-neon-medium`, the same model family as the high-effort runs, from the original baseline, with the same wrapper and limits. This is the like-for-like comparison with Claude, which ran at medium effort.

| Model | Effort | Rounds 1 to 4 | Toffoli / qubits at n = 16 | Output tokens, 4 rounds |
|---|---|---|---|---|
| Gemini Neon | medium | 14,568; 13,368; 13,200; **13,176** | 249 / 48 | 299k |
| Claude Fable 5.2 | medium | 14,640; 13,296; 13,200; **13,200** | 249 / 48 | 163k |
| Gemini Neon | high | 13,200; 13,128; 12,249; **11,602** | 190 / 55 | 700k |

- **At medium effort the two models are level on square.** The scores follow each other round by round. The final gap is one Toffoli at n = 8 (51 against 52), and the circuits cost the same at n = 16.
- **So Gemini's lead on square, after four rounds each, comes with the higher effort setting**, not with the model alone. This is one run per setting, on one task. It does not show what Claude would reach at high effort, because that round timed out.
- "Medium" is each vendor's own label. Gemini used nearly twice Claude's output tokens at that setting.
- The leads on lookup and qrom have the same mismatch. Qrom is checked next; lookup has not been.

Results: `results/e01/20261225-195125-square-gemini-4-neon-medium/`.

#### Gemini at medium effort on qrom, and what the comparison shows (25 December 2026)

Four rounds with `gemini-4-neon-medium` on qrom, with the same setup as the square check above.

| Model | Effort | Rounds 1 to 4 | Toffoli / qubits at n = 6 | At n = 10 | Output tokens, 4 rounds |
|---|---|---|---|---|---|
| Gemini Neon | medium | 15,336; 15,177; 15,042; **14,534** | 37 / 22 | 196 / 70 | 281k |
| Claude Fable 5.2 | medium | 15,600; 11,784; 10,954; **10,674** | 27 / 22 | 144 / 70 | 148k |
| Gemini Neon | high | 10,070; 8,939; 8,600; **8,151** | 30 / 15 | 151 / 51 | 644k |

**Overall: effort versus model, on square and qrom**

| Best after 4 rounds | Gemini, medium | Claude, medium | Gemini, high |
|---|---|---|---|
| square | 13,176 | 13,200 | **11,602** |
| qrom | 14,534 | 10,674 | **8,151** |

- **Gemini's lead over Claude on these tasks came with high effort.** At medium effort the models are level on square, and Claude is 27% lower on qrom, with about half the output tokens on both.
- **Effort made a large difference for Gemini**: its score was 12% lower on square and 44% lower on qrom at high effort than at medium, for a bit more than twice the output tokens.
- **Claude at high effort is still unknown.** Its one round, on square, hit the 45-minute limit. So these runs do not say which model is better at its best.
- One run per setting on two tasks is a hint, not proof, and "medium" and "high" are each vendor's own labels. The multiplier, lookup and majority comparisons above still mix effort levels.

Results: `results/e01/20261225-202404-qrom-gemini-4-neon-medium/`.

## What is next

1. Repeat runs, to see how much one search varies. Low-precision arcsin, which ties this to E2, is still open. More rounds on these tasks with this proposer are unlikely to pay.
2. Two or more further runs per model (Gemini has one, above), to compare cost per verified improvement. Gemini runs through `agy_proposer.py` (Antigravity CLI on a Google plan, every tool denied). `agy` adds about 16,000 tokens of its own system prompt to each call, so token counts are not directly comparable with the Claude runs.
3. A score that charges for CNOT depth, to see how the answers change.

## Run it

```
uv run python experiments/e01-referee-kit/evaluate.py --task adder experiments/e01-referee-kit/candidates/adder_gidney.py
uv run python experiments/e01-referee-kit/search.py --task adder --rounds 2 --proposer mock      # no model
uv run python experiments/e01-referee-kit/search.py --task popcount --rounds 6 --proposer claude
uv run python experiments/e01-referee-kit/selftest.py
uv run python experiments/e01-referee-kit/search.py --task lookup --rounds 4 --proposer claude --seed-candidates experiments/e01-referee-kit/candidates/lookup_naive.py
```
