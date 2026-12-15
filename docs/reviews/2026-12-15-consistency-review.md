# Consistency review: code, results, READMEs, field map and articles

15 December 2026. Scope: every numeric claim in `README.md`, `experiments/*/README.md`, `docs/field-map.md` and `book/articles/*.md` was traced to a file under `results/` and to the code that wrote it. Nothing in the articles or READMEs was edited. This review is adversarial on purpose: it looks for what is wrong, stale or overclaimed.

How it was done: all result JSON files and `results/ledger.jsonl` were re-read and the derived figures recomputed; the E1 best candidate, the E2 arithmetic, the E4 self-test and the referee tests were rerun in a fresh core install; the code of E5, E6, E8, E9, E11, E12 and `qwb/qpu.py` was read against the claims. Not done: no GPU or QPU job was rerun, the Willow data was not downloaded, and arXiv is blocked from this session, so no external citation was checked.

## Summary

The arithmetic is mostly right. Almost every number in the READMEs and articles matches a result file to the printed precision. The problems are one level up: what the numbers mean.

- **Four of the nine "Complete" experiments have a headline conclusion that the code does not support** (E12, E8, E6's neural half, E11), and a fifth (E3) answers a narrower question than the one stated.
- **One reported quantity was never measured**: the "24 QPU seconds" are three hardcoded fallback constants.
- **The solid results are E2, E5 and the classical-decoder half of E6**, plus E1 and E4 as small, honestly described pilots.
- **The repository is public.** GitHub reports `chuck-quypto/quantum` as public, created 12 December 2026 with a single commit titled "Initial public release". Project notes still describe it as private. Every issue below is therefore already published, including a claim about an IBM product (E12) that is an artifact of our metric.

Severity used below: **Critical** means a published conclusion is wrong or unsupported. **Major** means a claim is misleading, stale, or missing a caveat that changes how to read it. **Minor** is a slip.

## Critical findings

### C1. E12: the AI-transpiler comparison counts different things on each side

Claim (root README, E12 README, Article 8): IBM's local AI transpiler cuts mean two-qubit gates by 31.8% and median depth by 59% against Qiskit `opt3`.

What the code does: the Qiskit side is `transpile(qc, backend=FakeTorino)`, which routes and translates to the native basis (`cz`, `rz`, `sx`, `x`). The AI side is `generate_ai_pass_manager(..., coupling_map=backend.coupling_map)`, with no target or basis gates, and its output is not translated afterwards. `circuit_metrics` then counts only `cz, cx, ecr, swap, rzz, iswap` as two-qubit gates.

Evidence from `results/e12/transpiler-bench.json`, with input gate counts recomputed here in Qiskit 2.6.3:

| Circuit | Input (after `.decompose()`) | AI output: "2Q gates" / total gates | Total minus "2Q" |
|---|---|---|---|
| QFT 10 | 10 `h`, 45 `cp`, 5 `swap` | 43 / 98 | 55 = 10 `h` + 45 `cp` |
| QFT 20 | 20 `h`, 190 `cp`, 10 `swap` | 356 / 566 | 210 = 20 `h` + 190 `cp` |
| Quantum Volume 10 | 50 two-qubit `unitary` | 110 / 160 | 50 |
| Quantum Volume 20 | 200 `unitary` | 812 / 1,012 | 200 |
| Quantum Volume 30 | 450 `unitary` | 2,227 / 2,677 | 450 |

The differences match the input's untranslated gates exactly. So on the AI side the "two-qubit gate count" is the number of SWAPs, each of which costs three CZ, and the `cp` and `unitary` gates that carry the actual computation are not counted at all. A 10-qubit Quantum Volume circuit has 50 generic two-qubit blocks that need three CZ each, so no exact compilation can be below 150; we report 110. Depth is likewise measured in an untranslated gate set on one side and the native set on the other.

Consequence: the headline numbers (−31.8% 2Q, 59% shallower, "use it for dense circuits") are not supported, and for QFT and Quantum Volume the true comparison probably reverses. The 21–18 "split verdict" and the Wilcoxon p-values inherit the same flaw. Only the wall-time ratio (22×) stands, and it too compares unequal work. Article 8's practical rule should not be relied on.

Fix: pass the backend target or run a basis-translation and optimization stage after the AI passes, count two-qubit gates by `num_qubits == 2` on the translated circuit, and add a referee check that both outputs use only native gates and are equivalent to the input on small sizes. This is a laptop job of minutes.

### C2. The "24 QPU seconds" were not measured

Claim (root README, E9 and E11 READMEs, Articles 2 and 9): E9 used about 10 QPU seconds and E11 about 14, 24 in total, "4% of one month's free allowance".

What the code does (`experiments/e09-.../run.py`, `experiments/e11-.../run.py`):

```
usage = job.usage()
actual = float(usage) if isinstance(usage, (int, float)) and usage > 0 else 10.0   # 8.0 and 6.0 in E11
```

The ledger records "actual 10.00s", "actual 8.00s" and "actual 6.00s", which are exactly the three fallback values. Real usage landing on all three constants is not credible, so `job.usage()` almost certainly did not return a positive number and the fallbacks were written as "actual". The 24-second figure, the ledger's `qpu_seconds` and the budget arithmetic in `BudgetGuard` all rest on guesses.

Consequence: we do not know how much of the allowance was spent. It may be more or less. This matters now because a further 4 QPU minutes have been authorized.

Fix: fetch the three jobs by id (`dce8ti597ukc738s7000`, `dce8tpvamn1s73ar6jfg`, `dce8tugm0k8s738m6280`) and read `job.metrics()["usage"]`, correct the ledger, and make the guard refuse to settle a reservation with a fallback (keep the full reservation instead). Reading job metadata costs no QPU time.

### C3. E8 is not a replication of the IonQ head, and "entanglement hurt trainability" is not shown

Claim (E8 README, Article 5, field map finding 2 by extension): a 20-seed replication of IonQ's quantum fine-tuning head; the entangled 10-qubit circuit "collapsed to chance" and removing entanglement improved accuracy by 19 points.

What the code does (`experiments/e08-ionq-llm-head/run.py`):

- Every torch head is trained for **40 full-batch steps** (`epochs=40`, one optimizer step per epoch) on a 2×2 grid of learning rate and weight decay. The classical MLP reaches 85–88% in that budget. The quantum head lands on 50.2% and 49.7%, statistically the same as its own shuffled-label control (paired t-test p = 0.63 and 0.10). It learned nothing.
- The circuit is our own design, not IonQ's. The readout measures single-qubit Z after a ring of ten CNOTs. Pulled back through the ring, each measured Z is a parity over up to ten qubits, and with inputs encoded as rotations spread over ±π the expectation of such a parity is close to zero at initialization. That is the most likely reason nothing trained in 40 steps. This mechanism is my reading of the code and has not been tested.
- The no-entanglement version, at 55% and 69%, is also far below a logistic regression on the same features, so it is undertrained too.

Consequence: the result shows that one untuned circuit with one optimizer budget failed to train. It says nothing about IonQ's reported 92.7%, and it does not show a general effect of entanglement. Our own house rule is that the baseline gets equal tuning; here the quantum model is the one that got none, which is the same error in the other direction. The "+19 points" also holds only at `n_train = 512`; at 64 it is 5 points.

What does stand: the classical baselines (84.7–88.8%) and the point that 77 validation examples give 3 to 6 points of standard deviation, which is binomial arithmetic and needs no quantum model.

Also: the README and Article 5 say the run was on an RTX 4060 Ti. The result file and the ledger both record `device=cpu`.

Fix: train the heads properly (minibatches, hundreds of steps, a learning-rate sweep that includes the quantum head, a small-angle initialization, local readout before the last entangling layer), confirm the simulator against Qiskit on random inputs, and state plainly which parts of IonQ's architecture are and are not reproduced. Until then Article 5's replication section should not be cited.

### C4. E6: the neural-decoder half does not test what it claims

Claims (E6 README, Article 6, root README): fine-tuning does not rescue a small CNN on Willow data; NTU's pretrained transformer is at chance zero-shot and 4.6× worse than matching after fine-tuning.

Problems:

1. **The residual CNN was never trained to a useful state before fine-tuning.** It was pretrained on 2 million (d=5) and 1 million (d=7) synthetic shots. E5 showed the same architecture learns nothing below about 10 million shots at the smaller d=5, r=5 problem. Here the zero-shot model makes 0 flips at d=7 and is indistinguishable from matching at d=5 (p = 0.43). Fine-tuning an untrained model on 35,000 shots and getting 0 flips repeats E5's small-data result; it is not evidence about sim-to-real transfer.
2. **The NTU zero-shot result (48.46%) looks like an integration failure, not a property of the model.** A published d=7 decoder scoring worse than always guessing the majority class means our input mapping, round count, basis convention or weight loading is wrong. `load_ntu_model` uses `load_state_dict(strict=False)` and prints the count of missing and unexpected keys but does not save it, so the result file cannot show whether the checkpoint loaded at all. The coordinate mapper is a subclass that bypasses the upstream constructor and rescales coordinates by hand. With that unresolved, "fine-tuning learned real hardware signal but stays 4.6× behind matching" describes a model that may have been trained nearly from scratch on 35,000 shots.
3. **The NTU shuffled control scores 40.88%, not about 50%.** That is probably the majority-class rate of the raw observable, but the base rate is not recorded, so the control cannot be interpreted from the result file.
4. **"Sim-to-real ranking shift confirmed" is not supported.** Belief matching against correlated matching on Willow: 282 vs 284 errors at d=5 (p = 0.94) and 142 vs 132 at d=7 (p = 0.44). Neither difference is distinguishable from zero on 10,000 shots. Article 6 softens the cause but still reports a "reversal"; the README says "confirmed".
5. **Article 6 gives the CNN as "~486k parameters".** The result files record 1,868,433 (d=5) and 3,850,897 (d=7).
6. **Possible leakage in the baselines' favor, unverified.** All classical decoders use Google's "RL-optimized prior" error model shipped with the dataset. If that prior was fitted on the same shots we hold out, the classical numbers are optimistic. This needs a check against the dataset's documentation.

What stands: on 10,000 held-out Willow shots with the shipped error model, Tesseract beats correlated matching (p = 0.0009 at d=5, 0.007 at d=7) and correlated matching beats plain matching by a wide margin. The intervals are wide (Tesseract d=7: 0.84% to 1.24%) and the tables print none.

### C5. E11: the fidelity formula is not a fidelity, and the three "lessons" rest on single runs

Claims (E11 README, Article 9, root README): `F = ½(P(0…0) + P(1…1) + ⟨X^⊗12⟩)` is a GHZ fidelity witness; F > 0.5 certifies genuine 12-qubit entanglement; depth beat gate count; XY4 decoupling hurt by 5.9 points.

Problems:

1. **The formula is wrong for this purpose.** GHZ fidelity is ½(P₀ + P₁) plus the real part of the single coherence between |0…0⟩ and |1…1⟩. `⟨X^⊗n⟩` is the sum of coherences between every bit string and its complement, so it is not that term and does not bound it. Our own data shows the problem: for `tree_opt3` the X-parity (0.6738) exceeds the population (0.6690), which the true coherence term can never do. The standard methods are parity oscillations or multiple-quantum coherences, which need several measurement settings. "Certifies genuine 12-qubit entanglement" must be withdrawn until one of those is run.
2. **"Depth beat two-qubit gate count" is confounded.** `linear_opt0` uses the trivial layout on whatever qubits 0 to 11 are; `tree_opt3` uses noise-aware layout. Qubit quality, not depth, may explain the difference, and the linear chain had the *better* Z-population (0.707 vs 0.669). One run per strategy, no error bars.
3. **The decoupling comparison is across two separate jobs**, so calibration drift is not controlled, and there are no repeats.
4. The simulated `tree_opt3` was compiled differently (depth 32, 26 two-qubit gates) from the hardware one (39, 30); the README table shows one depth column for both.
5. **No agent was involved.** The field map defines E11 as giving an agent a target and a QPU cap and scoring its choices. What ran is a fixed three-strategy script. The README keeps the title "An agent, ten QPU minutes, and a target" and is marked complete.

What stands: the raw counts, and that a 12-qubit GHZ circuit on `ibm_fez` gives about 0.67 to 0.71 population in the two ideal bit strings.

### C6. E3: the tools were never used, and the test cannot detect an effect

Claims (root README, E3 README, Articles 2 and 7): a completed four-arm A/B shows no setup beat `bare`; adding MCP servers and skills is "a guaranteed tax with an unproven return".

Recomputed from `results/e03/runs.jsonl`: all pass rates, intervals, costs and McNemar counts in the tables are correct. But:

1. **In the `docs` and `skills` arms, all 95 runs finished in a single turn.** The agent never called the documentation server and never read a skill. (`repair` runs took 2 to 7 turns.) The older pilot text in the E3 README says this outright; the new results section and both articles omit it. The experiment therefore measures the cost of *offering* tools on tasks the model answers from memory. It does not measure whether the tools help when used.
2. **It is underpowered by construction.** 27 or 28 paired tasks, of which only six ever fail in any arm, give at most three discordant pairs per comparison. No effect size short of enormous could reach significance. "No significant difference" was the only possible outcome.
3. **"34 of 151 reference solutions fail under Qiskit 2.6.3" overstates drift.** By error type in `canonical-qhe-hard.json`: 10 timeouts, 7 Windows `PermissionError` on `~/.qiskit`, 3 missing optional plotting libraries, 4 `SamplerOptions` type errors, 9 assertion failures, 1 retired cloud function. At least 20 of the 34 are our Windows environment or harness, not the benchmark. At most 14 can be version drift. Article 7's sentence that anyone not filtering these "is measuring environment drift, not the model" applies first to us.
4. **The E3 README contradicts itself.** A stale pilot section says 30 of 151 references fail (that is the other suite, `qhe`), that skills cost "about five times" bare (the table says 2.1×), that the docs arm "could not be tested", and lists a "Before the full run" plan, directly under results labelled complete.
5. **Design versus delivery.** The field map specifies two agents, three benchmarks and a few hundred runs per setup. Delivered: one agent, one suite, 46 to 48 runs per setup, stopped by a usage limit. The model identity is stored as `"default"`; the actual model name is not recorded for E1, E3 or E4.

## Major findings

| # | Where | Issue |
|---|---|---|
| M1 | E5 README (9 Dec section), Article 4 rule 1 | The 100M three-seed GPU verification was scored on **different held-out shots** from every other E5 run: matching is 0.5952% and correlated 0.5226% there, against 0.6005% and 0.52245% everywhere else. Same seed (2000), so the likely cause is a different platform or Stim build (the run postdates the move to native Windows). Article 4 states every decoder was scored on "the exact same 2,000,000 test shots". Within-run paired tests are unaffected; cross-table comparisons and the "same setup" wording are wrong. |
| M2 | Root README, E5 README, Article 4 | "Ties correlated matching at d=5" rests on **one seed at 300M with no shuffled control**. The three-seed 100M check gives 0.530–0.536%, with seed 0 significantly *worse* than correlated matching (p = 0.0004) and seed 2 marginally worse (p = 0.048). Seed-to-seed spread is as large as the 300M gap. "Edges just below" is noise. |
| M3 | E5 README | Stale and self-contradictory sections: "no sign of levelling off" directly above "the curve is flattening"; Cautions and Next still say belief matching and Tesseract are "not included yet" and that a correlated base is "the obvious next test", both already done above. Peak GPU memory (3.5 / 7.5 GB) is in no result file. |
| M4 | E5 status "Complete" | The field map specifies a pre-decoder, distances 3, 5 and 7, and both bases. Delivered: a residual on matching, distances 3 and 5, Z basis, one error rate. |
| M5 | E9 README, Article 9 | The quantum kernel is the one left untuned: features are scaled to [0, π] with two repetitions and no bandwidth search, while the classical RBF gets a C sweep. Bandwidth tuning is the known remedy for kernel concentration, so "collapse" here is partly a choice of scaling. The accuracy figures are on 60 samples with no intervals. The field map's Hamming-weight fix and classical approximation were not implemented. |
| M6 | E9 hardware claim | The 16.6× variance drop from 4 to 6 qubits on `ibm_fez` mirrors a 12.3× drop in the exact simulation of the same eight data points. The hardware result shows agreement with simulation at tiny sizes, computed from 28 kernel entries, with no uncertainty. It is not independent evidence of collapse. |
| M7 | Article 2 | "Gemini's command-line agent is the second model under test in every comparison, and a reviewer of the first model's work." The ledger contains no Gemini run. |
| M8 | Article 1 header | "Verified 9 December 2026: all arXiv identifiers and primary claims checked." The same article states the popcount result is "within one gate of a known lower bound", while the E1 README still says of that bound "confirm the citation before publishing". |
| M9 | Root README, Article 2 "Try it" | `uv sync --extra notebooks --extra dev` followed by `uv run pytest` **fails at collection**: `tests/test_finetune_ntu_ckpt.py` imports torch, which the core install lacks. CI passes only because it installs torch separately. The referee tests alone are 8, not 9. |
| M10 | Reproducibility | `beliefmatching`, `tesseract-decoder`, `sentence-transformers` and `datasets` are in neither `pyproject.toml` nor `uv.lock`. The E5 strong baselines, all of E6 and E8 cannot be rerun from the documented install. E6, E8, E9, E11 and E12 READMEs have no "Run it" section. |
| M11 | E4 README | Says the first score cost $0.91. The ledger has 29 E4 entries totalling $1.43, which is what the root README and Article 7 quote. |
| M12 | Ledger claims | "Every run records what it cost" covers experiment runs only. The agent sessions that wrote and drove the experiments, which are the larger cost, are not in the ledger. Articles 1 and 2 present the $40.51 as the cost of the work. |
| M13 | `docs/field-map.md` | Dated 4 December and not regenerated. Its caveats ("nothing was test-installed", "none has been rerun here") and its seven-article list no longer match a repo with nine articles and nine experiments marked complete. |

## Minor findings

- Article 4 prints −13.3% for the 300M model against matching; the file gives 13.4% (10,399 vs 12,010 errors).
- `--packed` is "about 17 bytes a shot" in `train.py` and `qec.py`, "25 bytes" in the E5 README and Article 4.
- Article 9: removing entanglement "keeps variance 1,000× higher"; the file gives 759× at 12 qubits and about 4,400× at 14.
- E9's docstring says the sweep runs to 16 qubits; it runs to 14.
- E9 and E11 are dated 11 December in the READMEs; ledger timestamps are 12 December UTC.
- E12's field-map design includes tket and BQSKit; neither was run.
- E6 result files embed a Windows-relative data path; harmless, but it shows results came from two platforms.

## Claim trace by experiment

| Experiment | Numbers match result files | Result file reproducible from current code | Conclusion supported |
|---|---|---|---|
| E1 referee kit | Yes. Best candidate re-verified here: score 1,467. Costs sum to $6.594. | Yes (referee). Search is one run. | Yes, as written. The README is appropriately modest. |
| E2 arcsin | Yes. `compare.py` reproduces every factor (31.0, 292, 9.4, 5.6, 1.7, 51.9, 174.2). | Yes. | Yes for the arithmetic. Paper figures and Lean inspection not re-verified here. |
| E3 tooling A/B | Yes, all table values. | Harness yes; model unrecorded. | Only the narrow reading (C6). |
| E4 Stim benchmark | 29/29 yes; cost wrong in its own README (M11). | Self-test passes 29/29 here. | Yes: "version 1 is too easy". |
| E5 small decoder | Yes, every rate, count and p-value checked. | Yes, but samples are platform-dependent (M1). | Mostly. "Ties correlated matching" needs the seed caveat (M2). |
| E6 Willow | Yes, all rates and counts. | Not from the lock file (M10). Data not re-downloaded. | Classical half yes. Neural half no (C4). |
| E8 IonQ head | Yes. Device misreported. | Not from the lock file. | Baselines and N=77 noise yes. Quantum claims no (C3). |
| E9 kernel collapse | Yes. QPU seconds not measured (C2). | Simulator part yes. | Simulator trend yes with caveats (M5). Hardware adds little (M6). |
| E11 GHZ | Raw counts yes. QPU seconds not measured (C2). | Needs hardware. | No (C5). |
| E12 AI transpiler | Yes, the tables match the file. | Yes. | No. The metric is invalid (C1). |

Ledger totals in Article 2 are correct as sums: 257 entries, $40.51 ($6.59 + $32.48 + $1.43), 5.90 Colab units (7,702 s on an L4, about 2.76 units an hour). The QPU total is the exception (C2).

## What we have actually discovered so far

Stated at the confidence the evidence supports.

**Well supported**

1. *The two arcsin headlines differ mostly by baseline.* On a common qubits × T scale the 9.4× gap between "32×" and ">290×" splits into about 5.6× from the starting points and 1.7× from the final circuits. The split holds at either Toffoli-to-T exchange rate, though at 7 T per Toffoli it is nearly even (3.2× and 2.9×). (E2)
2. *A small residual CNN on top of matching beats plain matching at d=3 by about 7%, on three seeds, with a control that holds.* (E5)
3. *At d=5 the same model needs on the order of 100 million shots to get within noise of correlated matching and does not beat it.* Gains over plain matching grow from nothing at 3M shots to 10–13% at 100–300M and flatten. A residual on correlated matching learned nothing at 10M. (E5)
4. *Free classical decoders beat everything we trained.* On identical simulated d=5 shots, belief matching is 7% and Tesseract 19% better than correlated matching, at 40× and 100× its decode time. On 10,000 real Willow shots Tesseract again leads, using the error model shipped with the data. (E5, E6)
5. *A current model clears our 29-task Stim benchmark without running code*, so version 1 cannot separate models. (E4)
6. *A referee loop with a public model works end to end and exploits whatever the score does not charge for.* One popcount run, 7,240 to 1,467, by recalling the standard construction and then trading free CNOTs for qubits. (E1)

**Supported in a narrower form than written**

7. *Offering Qiskit docs or skills to an agent on tasks it can answer from memory costs more and changes nothing measurable, because the agent does not use them.* Skills cost 2.1× per solved task from prompt overhead. Whether the tools help on tasks that need them is untested. (E3)
8. *An untuned ZZ-feature-map kernel concentrates quickly on PCA-reduced digits*, and small kernels measured on `ibm_fez` agree with exact simulation. (E9)
9. *A 77-example validation set cannot resolve a 1.3-point gap.* True, and independent of any quantum model. (E8)

**Not established, despite being written up as findings**

10. IBM's local AI transpiler reduces two-qubit gates or depth against Qiskit `opt3`. (E12, C1)
11. Entanglement hurts trainability in an IonQ-style head, or anything about IonQ's reported gain. (E8, C3)
12. Fine-tuning fails to rescue learned decoders on Willow data, or anything about the NTU decoder's quality. (E6, C4)
13. Genuine 12-qubit entanglement on `ibm_fez`; depth mattering more than gate count; dynamical decoupling hurting. (E11, C5)
14. The ranking of belief matching and correlated matching reverses on hardware. (E6, C4.4)
15. How many QPU seconds have been spent. (C2)

**A pattern worth naming.** The project's rules are aimed at one failure: a new method compared with a weak baseline. Three of the critical findings are the mirror image, a *weak new method* compared with a strong baseline and written up as a negative result (the quantum head in E8, the neural decoders in E6, the kernel in E9). A negative result needs the losing side to be a fair attempt too. The `fair-baseline` skill should say so.

A second pattern: the experiments from 9 December onward (E6, E8, E9, E11, E12) each went from first run to "Complete" and an article within about a day, have no "Run it" section, and account for all five unsupported conclusions. The earlier experiments (E1, E2, E4, E5) have modest READMEs with explicit cautions and hold up.

## Recommended corrections, in order

1. **Decide what to do about the public repo now.** Either mark Articles 5 (replication section), 6, 8 and 9 and the E8, E11 and E12 READMEs as under revision, or take the repo private until the fixes land. Article 8 makes a comparative claim about a named vendor product from a broken metric and is the most urgent.
2. **E12: fix the metric and rerun** (minutes on a laptop). Rewrite Article 8 from the new numbers, whatever they show.
3. **QPU accounting: read real usage for the three jobs**, correct the ledger, harden the guard. Do this before spending any of the new 4 minutes.
4. **E11: measure GHZ fidelity properly** (parity oscillations or multiple-quantum coherence), same layout for both circuit shapes, interleaved repeats in one job for the decoupling comparison. This is a good use of part of the 4 QPU minutes. Either involve an agent as designed or retitle.
5. **E8: train the quantum head fairly**, validate the simulator, and separate "our circuit" from "IonQ's circuit". CPU or one GPU hour.
6. **E6: diagnose the NTU integration** (record missing keys, reproduce the model's published accuracy on its own simulated data first), pretrain the CNN at a scale E5 showed is needed (tens of millions of shots; a use for Colab units), record class base rates, check how Google's RL prior was fitted, and print intervals.
7. **E3: either rename it a pilot or build the task set where tools can matter** (version-specific API questions the model gets wrong from memory), with enough tasks to detect a 10-point difference, and record the model name.
8. **E5: clean the README** (stale sections, the different test set, seed caveat on the tie). Optional: a second seed at 300M.
9. **Housekeeping:** fix the test command and test count, declare the missing dependencies as an extra, add "Run it" to five READMEs, fix the E4 cost, regenerate or date-stamp the field map, drop or qualify the Gemini sentence and the "verified" banner, and add a "status: pilot / complete as designed / complete with reduced scope" line to each README so "Complete" stops meaning "has numbers".
10. **Process:** add to the house rules that a negative result requires a fair attempt at the losing method, and that a referee check on output validity (native gates only, weights loaded, simulator cross-checked) precedes any comparison table.

## Not checked

- External citations and paper figures (arXiv unreachable from this session). Articles 1, 3 and 5 depend on them heavily.
- GPU and QPU results were not rerun; they are taken from the committed result files.
- The Willow dataset and NTU checkpoint were not downloaded, so the C4 diagnoses of the NTU path are inferences from code and outputs.
- Code quality in general and the forward plan are covered by the two sibling reviews.
