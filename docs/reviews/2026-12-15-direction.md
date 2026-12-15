# Direction review, 15 December 2026

Scope: compare the original plan (`docs/field-map.md`, experiments E1 to E14, threads A to E) with what was done, judge which directions are worth more effort, and give a sequenced 10-hour work plan. Code correctness and document consistency are covered by two sibling reviews; this one only looks at code where a result decides the direction.

Written from the repository at commit `76abfae`. One new check was run for this review (section 2.1); everything else is read from the READMEs, result files and scripts.

## 1. Summary

1. **The project finished the cheap half of the plan and wrote it up as if it had finished all of it.** Ten of fourteen experiments are marked complete after eleven days. Three of those headline results do not survive a close read (E8, E6's transformer row, E11's entanglement claim), and two more are thinner than their wording (E3, E9). The repository is public, so these are published claims about named groups.
2. **The first job is repair, not expansion.** A project whose pitch is "independent refereeing" cannot carry a replication that is broken in its own harness. About four of the ten hours should go to rerunning E8, E6 and E11 with a positive control and correcting the text.
3. **The decoder thread has answered its original question and should change question.** A small residual network needs 100 to 300 million shots to tie correlated matching at distance 5, and Tesseract beats all of them by 19% with no training. More shots or a bigger network on the same design is not worth the GPU time. The useful remaining question is speed: can a cheap rule or a small model decide which shots need the slow decoder?
4. **Hardware time should buy error bars, not new circuits.** Both hardware results rest on one job each. The 240 seconds are best spent repeating E11 with a correct fidelity estimate and E9 with repeats.
5. **Do not start E7, E10, E13 or E14 in this window.** Reasons are in section 4.

## 2. Findings that change the plan

### 2.1 E8: the quantum head memorises; it does not "collapse from entanglement"

The README says the entangled 10-qubit head "collapsed to chance" and that "entanglement hurt trainability directly". Article 5 repeats it.

Check run for this review (`docs/reviews/2026-12-15-direction/e8_check.py`, CPU, the repo's own `QuantumPQCHead` and `MatchedMLPHead` classes, the same optimiser and learning rate): a synthetic 768-dimension two-class problem that is linearly separable with margin, 128 training and 872 test examples.

| Head | Gradient norm at start | Train accuracy, 40 steps | Test accuracy, 40 steps | Test accuracy, 150 steps |
|---|---:|---:|---:|---:|
| Logistic regression | | | 93.6% | |
| Matched MLP | 0.23 | 100% | 93.2% | 93.7% |
| Quantum head, entangled | 0.47 | 98.4% | 49.9% | 50.6% |
| Quantum head, no entanglement | 1.36 | 100% | 50.3% | 50.8% |

What this shows:

- The gradient is not vanishing and the head fits the training set almost perfectly. This is not a trainability failure and not a barren plateau.
- Both quantum heads, with and without entanglement, score chance on held-out data on a problem every classical head solves at 93%. The head as built cannot generalise even on an easy problem. The likely cause is the input stage (`tanh(proj(x)) * pi` on standardised 768-dimension inputs, which saturates and wraps the angles), but that is a guess and was not isolated.
- IonQ's paper reports 92.7% for its quantum head. A rebuild that scores 50% has not reproduced the method, so it cannot say anything about the claim. The 77-example variance result (3 to 6 points of standard deviation) is independent of this and stands.
- `train_torch_head` runs 40 full-batch steps and never reports training accuracy, which is why this went unseen.

One seed, synthetic data, 128 training examples. It is enough to withdraw the explanation, not enough to replace it.

### 2.2 E6: the transformer result has no positive control

`finetune_ntu.py` loads the NTU checkpoint with `strict=False`, drops every geometry buffer by name, and substitutes a mapper built from Willow coordinates multiplied by two. It prints the counts of missing and unexpected keys and does not record or check them. The model then scores 48.5% zero-shot, which is chance, and 11.7% to 13.3% after fine-tuning, which is 4.6 times worse than plain matching.

A released decoder scoring chance on its own code distance is the signature of an input-layout mismatch, not of a sim-to-real gap. The experiment never ran the checkpoint on simulated data it was trained for, so the harness has never been shown to produce the model's published accuracy. Until it does, the fine-tuned number measures how well a transformer relearns decoding from 35,000 shots through a scrambled input, and the sentence "fine-tuning does not rescue it" is not supported.

The classical rows (matching, correlated matching, belief matching, Tesseract) do not depend on this and are the solid part of E6. The residual network row is honest but uninformative: zero flips means the threshold refused to act on about a thousand positive examples, which is a statement about data volume.

### 2.3 E11: the fidelity formula does not certify entanglement, and no agent was involved

- The README uses F = ½(P(0…0) + P(1…1) + ⟨X⊗12⟩) and says F above 0.5 certifies genuine 12-qubit entanglement. It does not. ⟨X⊗n⟩ sums the coherences of every pair of complementary bit strings, not only the pair 0…0 and 1…1. The product state |+⟩⊗12 gives ⟨X⊗12⟩ = 1 and P(0…0) + P(1…1) = 2⁻¹¹, so this formula returns 0.5002 for a state with no entanglement at all. The `linear_opt0` value of 0.5395 certifies nothing. A valid estimate needs parity oscillations (13 phase settings) or a stabiliser witness.
- Each number is one job of 4,096 shots. The dynamical-decoupling arm ran in a separate job from the arm it is compared with, so the 5.9-point drop is confounded with drift.
- `linear_opt0` against `tree_opt3` changes circuit shape and optimisation level together. "Depth beat gate count" needs the missing two cells.
- The noisy simulator scored lower than the real chip on both arms (0.47 against 0.54, 0.60 against 0.67), which nobody explained.
- The experiment's premise was an agent choosing its own strategy under a hard cap. The three strategies were hand-written. Thread B's hardware question is still unanswered.

### 2.4 E5: complete for its question, with two wording problems

- The headline "ties correlated matching at distance 5" rests on single seeds at 100M (CPU) and 300M. The three-seed GPU run at 100M gives 0.530% to 0.536% against 0.523%, and two of three seeds are significantly worse (p = 0.0004 and 0.048). The fair summary is "about 2% behind at 100M, level at 300M on one seed".
- The GPU verification section says it used "the same 2,000,000 held-out shots". Its result file reports plain matching at 0.5952%, against 0.6005% in every other file, so the held-out set differs. The comparison inside that file is still paired and valid.
- Never done from the original spec: distance 7, the X basis, a second error rate, the pre-decoder design.

### 2.5 E3, E9, E12, E1, E4: thinner than "complete"

- **E3.** 27 or 28 paired tasks, about 47 runs per arm, one model, stopped by the usage limit. Intervals span 15 to 25 points, so the experiment could not have detected a real 10-point effect. The honest title is "no detectable difference at this size". The README also contradicts itself (30 against 34 broken reference solutions; "about five times" against 2.1 times for skills cost) and still carries the pilot's to-do list under a "complete" banner. Gemini, the API-drift set and QuantumKatas were in the plan and were not run.
- **E9.** The 4-qubit variance is 0.0132 in the simulator table and 0.0044 in the hardware table because the two use different samples, which the README does not say. The hardware claim comes from 28 kernel entries in one job with no interval. The plan's other three parts (Hamming-weight fix, tuned classical kernel match, classical approximation) were not done. The task (digits 0 against 1) is solved at 100% by the classical kernel at every size, so the accuracy column has no headroom to show anything but collapse.
- **E12.** Sound for what it covers. tket and BQSKit were in the title of the plan and are absent; one backend; fake device only.
- **E1.** One run on one task whose answer is at a known floor. The other two tasks also start from constructions that are at or near known optima, so the loop has nothing to find. Thread A has not produced evidence either way.
- **E4.** Version 1 is solved 29 of 29 with no tools and separates nothing.

### 2.6 Housekeeping

- The repository is public; project notes still say private.
- `docs/field-map.md` is dated 4 December and says "none has been rerun here".
- `envs/gpu/README.md` says "Not built yet" although Colab ran E6.
- The article list in the field map has seven entries with different numbers from the nine files in `book/articles/`.

## 3. Plan against actuals

| | Planned | State | Verdict |
|---|---|---|---|
| E1 | Referee kit, two models, three tasks | One run, one task, one model | Loop works. Tasks have no headroom. Redesign before more runs. |
| E2 | Reconcile 32× and 290× | Done, primary sources read | Sound. The strongest piece in the repo. |
| E3 | Four setups, two agents, three suites | One agent, one suite, 28 tasks | Underpowered. Fix wording. More runs only with a second model family. |
| E4 | 30 to 50 tasks, leaderboard | 29 tasks, saturated | Needs version 2. |
| E5 | d = 3, 5, 7, four baselines | d = 3, 5; all four baselines at d = 5 | Question answered. Fix wording. |
| E6 | Open models on Willow before and after fine-tuning | Classical rows solid; NTU row unvalidated; NVIDIA gated | Repair NTU row or withdraw it. |
| E7 | Rerun IBM code discovery | Not started | Skip for now. |
| E8 | IonQ head with fair baselines | Run, but the quantum head is broken | Repair. |
| E9 | Kernel collapse, fix, classical match, hardware | Collapse and one hardware job | Add repeats. Other parts optional. |
| E10 | Copula against Born machine | Not started | Skip. |
| E11 | Agent with a QPU cap | Three scripted circuits, invalid witness | Redo properly. |
| E12 | AI transpiler against Qiskit, tket, BQSKit | Qiskit only | Fine as is. |
| E13 | Calibration plots | Not started | Skip. |
| E14 | What the proofs prove | Not started (E2 touched the DeepMind library) | Later. |

Spend so far, from `results/ledger.jsonl`: $40.50 of agent usage (E3 $32.48), 5.9 Colab units, 24 QPU seconds.

## 4. What is worth doing, and what is not

**Worth it**

- **Repair E8, E6 and E11.** Highest value per hour, because each is already published and each is cheap to settle.
- **A positive-control rule.** Add to the house rules and to the `fair-baseline` skill: before a method is reported as failing, the harness must reproduce that method working somewhere (its published number, its own training distribution, or at least a fit to the training set). All three broken results would have been caught.
- **Decoder triage (new, call it E5b).** Tesseract takes 796 s for 2 million shots at distance 5; correlated matching takes 7.7 s. Send only the doubtful shots to Tesseract. Baseline: rank shots by a free signal (matching weight, or disagreement between plain and correlated matching). Learned arm: the existing network's score. Report accuracy against the fraction of shots escalated, on the existing 2 million held-out shots and on the Willow test sets. This uses only code and data already in the repo, runs on CPU, and is a question the literature's speed claims leave open at small scale. The learned arm must beat the free signal to count.
- **E4 version 2.** Authoring tasks costs no machine time and little agent usage. It is the only way thread B gets a benchmark that separates anything.
- **Hardware repeats** for E11 and E9, in one interleaved job each.

**Not worth it now**

- **More shots or a bigger network for E5.** Three times the data bought one point. Even a clear win over correlated matching would leave the model 19% behind Tesseract.
- **Residual on a correlated-matching base at 100M.** The 10M attempt learned nothing, and the ceiling is the same.
- **Distance 7 for E5.** It completes the original spec and tests "the gain shrinks with size", but it cannot change the conclusion. Run it only as filler when the GPU would otherwise sit idle, at 30M shots, one seed plus control.
- **E7.** Published runs cost $170 to $270 and 40 GPU hours. Outside every budget here.
- **E13.** The open calibration model needs the 96 GB runtime at about 10 units an hour.
- **E10.** A new JAX environment for a result (classical baselines match) that the field map already expects.
- **E14.** Cheap but slow reading work with no machine use. Good for a later quiet window, not for a ten-hour push.
- **E3 expansion on Claude alone.** It competes with the threads doing this plan for the same usage limit, which E3 has already hit twice. Expand only if Gemini is available.
- **E1 as designed.** Needs tasks where the best known circuit is not already optimal. A design note, not runs.
- **New articles.** None until the three repairs land.

## 5. The 10-hour plan

Times are hours from the moment implementation threads start (T). Every dispatched job gets a check-in every 15 to 30 minutes and one at its estimate, per the project rule. Sessions on the Ubuntu machine cannot schedule their own check-ins, so the coordinator schedules them.

### Budgets

| Resource | Allowed | Planned | Held back |
|---|---:|---:|---:|
| Colab units | 50 | 30 (15 for E6, 15 for E5 distance 7 extra seeds, the second only if seed 0 learns) | 20 |
| IBM QPU seconds | 240 | 135 (E11 90, E9 45) | 105, enough for one full rerun |
| Agent usage outside the threads | none set | at most about $10 at list price (E4 v2 scoring, E11 agent arm) | |

Before any hardware job: read the account's remaining allowance from IBM and compare with the ledger. The guard's per-job cap of 60 seconds stays.

### Workstreams

**W1. Correct the published text (cloud session, T+0 to T+1.5, no machines).**
Merge with the consistency review's fix list. From this review: mark E8's quantum rows and E6's NTU rows "under re-test" in the READMEs, root README and articles 5 and 6; retitle E11 and remove the entanglement certification sentence; fix the E3 README contradictions and call the result underpowered; fix the E5 "ties" wording and the "same held-out shots" sentence; state the sample difference in E9; update `envs/gpu/README.md`, the field-map date line and the article numbering. Add the positive-control rule to the house rules and the `fair-baseline` skill. Done when merged to main.

**W2. Repair E8 (Windows GPU in WSL, T+0 to T+2).**
1. Add training accuracy and loss to every run's output.
2. Find why the head does not generalise on the synthetic check in section 2.1: try unscaled inputs, a bounded angle map without wrap, mini-batches, weight decay on the projection. Acceptance for the harness: the no-entanglement head reaches within 3 points of logistic regression on the synthetic problem.
3. Read IonQ's paper for the actual circuit and encoding, and build that, not a generic ring.
4. Rerun 20 seeds at both training sizes with the same baselines and controls. About 30 minutes of GPU.
5. If step 2 fails after 90 minutes, stop, withdraw the quantum rows and keep only the 77-example variance finding.

**W3. Give E6 a positive control (Colab L4, T+0.5 to T+4, cap 15 units).**
1. Generate simulated distance-7 data with NTU's own generator and settings. Check that `d7.pth` reproduces its published logical error within the interval. Check that the non-buffer missing and unexpected key counts are zero, and write them to the result file.
2. Push the same simulated shots through the Willow mapper path. If accuracy falls to chance, the mapper is the defect. Fix it.
3. Only then rerun zero-shot and fine-tuning on Willow, with more training data pooled from the other Willow distance-7 round counts where the model accepts them.
4. Stop rule: if step 1 does not reproduce within two hours, withdraw the NTU rows and say why.
Optional, only if Chuck accepts the NVIDIA licence: add the gated model with the same positive control first.

**W4. Decoder triage, E5b (Ubuntu CPU, T+0 to T+6).**
1. T+0 to T+1: write `experiments/e05-honest-small-decoder/triage.py`. Inputs: the existing held-out shots, plain and correlated matching predictions with their weights, Tesseract predictions (rerun once and cache per shot, about 15 minutes on 12 workers).
2. T+1 to T+3: free-signal arm. Curves of logical error against the fraction escalated to Tesseract, for matching-weight gap and for decoder disagreement. Control: random escalation at the same fraction.
3. T+3 to T+5: learned arm, using a 100M checkpoint from W5 or retrained at 10M. Paired tests at fixed escalation fractions (1%, 5%, 20%).
4. T+5 to T+6: repeat the free-signal arm on the Willow distance-5 and distance-7 test sets (10,000 shots each, so expect wide intervals and say so).

**W5. GPU filler after W2 (Windows GPU, T+2 to T+9).**
In this order, each only if the previous has finished and nothing higher is waiting:
1. One 100M distance-5 run that saves its checkpoint for W4 (1.8 h).
2. Distance 3, X basis and p = 0.002, 10M shots, three seeds each (about 30 minutes total).
3. Distance 7, 30M shots, seed 0 plus shuffled control, with matching and correlated matching (estimate 2 to 3 hours each; measure on 300k shots first and report the estimate). Tesseract and belief matching at distance 7 run on the Ubuntu machine after W4 step 1.
If distance-7 seed 0 learns, seeds 1 and 2 go to Colab (cap 15 units).

**W6. Hardware (Windows machine, needs Chuck's IBM account, rehearsal T+1 to T+4, jobs between T+4 and T+7).**
1. E11 redo, one job, target 90 seconds: parity-oscillation fidelity (13 phase settings plus populations) for linear-from-the-middle, tree, and tree with decoupling, all at optimisation level 3, three interleaved repeats, 1,024 shots. Rehearse on Aer with the backend's current noise and get the usage estimate from the rehearsal circuit count before submitting. If the estimate exceeds 55 seconds per job, split into two jobs by repeat, not by arm.
2. Agent arm: three independent agent attempts get the target, the device's current calibration data and the cap, and each returns one circuit and layout. Their circuits ride in the same job as the scripted arms. This is the first real answer to E11's question.
3. E9 repeats, one job, target 45 seconds: 4, 6 and 8 qubits, the same 8 samples, two interleaved repeats, bootstrap intervals on the variance.
All through `BudgetGuard`. Follow the `qpu-guard` skill.

**W7. E4 version 2 (cloud session, T+0 to T+6).**
Write 15 to 20 tasks of the kinds the README lists (non-standard codes, custom noise, a circuit with a subtle fault, multi-step threshold estimates, size limits). Each with a reference solution, a checker, and a wrong-but-plausible solution the checker must reject. Score the bare setup once (about $2 to $3). If Gemini is installed, score it too. Done when `--self-test` passes and the first score is in the README.

**W8. Write-up (cloud session, T+7 to T+10).**
Update the READMEs, root table, articles 4, 5, 6 and 9 and the field map from the new results. Add a "what we got wrong" section to the root README listing each corrected claim. Merge to main as each piece is validated.

### Timeline

| Hours | Windows GPU | Ubuntu CPU | Colab | Cloud sessions | Chuck's hardware account |
|---|---|---|---|---|---|
| T+0 to T+2 | W2 E8 repair | W4 triage script, Tesseract cache | W3 positive control | W1 text fixes, W7 tasks | |
| T+2 to T+4 | W5.1 100M checkpoint | W4 free-signal arm | W3 Willow rerun | W7 tasks | W6 rehearsal |
| T+4 to T+6 | W5.2, then W5.3 start | W4 learned arm, Willow | idle or W5.3 seeds | W7 scoring | W6 jobs |
| T+6 to T+9 | W5.3 distance 7 | distance-7 Tesseract and belief matching | W5.3 seeds | W8 write-up | reserve rerun |
| T+9 to T+10 | finish, no new starts | finish | shut down runtimes | W8 final merge, ledger totals | |

### What Chuck must provide

Required:

1. Remote Control approval for the Windows machine (folder `C:\Users\Chuck\Claude`, work happens in WSL at `~/quantum`), and the machine kept awake.
2. IBM Quantum: a working saved account in WSL, and `QWB_ALLOW_QPU=1` set by him or his written permission for threads to set it for up to 240 seconds.
3. Colab: a current Google sign-in for the Colab command-line tool on the Windows machine.
4. Tailscale: one browser approval when a thread first connects to the Ubuntu machine (the approval lasts 12 hours).

Optional:

5. Gemini CLI installed and signed in on the Windows machine (second model family for E4 and later E3 and E1).
6. Hugging Face: accept the NVIDIA Open Model License for `nvidia/Ising-Decoder-SurfaceCode-1-Accurate` and run `hf auth login` in WSL.
7. A word on how much Claude usage he is willing to see spent on agent scoring.

Cloud sessions cannot reach IBM Quantum, Hugging Face or the PyTorch download site, so W2, W3 (model download), W5 and W6 all run through his machines.

## 6. After the ten hours

In order: finish E9's missing parts on a task with headroom; redesign E1 around a subroutine whose best known circuit is not optimal (low-precision arcsin ties it to E2); E3 with Gemini and the API-drift set; E14 as a reading project. E7, E10 and E13 stay parked until a result elsewhere makes one of them necessary.
