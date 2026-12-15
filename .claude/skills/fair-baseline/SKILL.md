---
name: fair-baseline
description: Checklist for comparing a learned or quantum method against a baseline in this repo. Use before writing any results table, and when reviewing a claim that one method beats another.
---

# Fair comparisons

A result in this repo is not finished until all of these are true. The rules cut both ways: they protect against a weak baseline, and equally against a weak new method written up as a negative result.

- **Same data.** Both methods are scored on identical held-out examples that neither saw during fitting or tuning. Fix the evaluation seed in code, and record a hash of the test set, the package versions and the git commit in the result file so "the same shots" can be checked later.
- **Paired test.** Use `qwb.referees.stats.mcnemar` on per-example outcomes. Two overlapping error bars are not a test. Do not pool repeated seeds on the same test examples into one test as if they were independent.
- **Tuned baseline.** The baseline gets the same tuning effort as the new method. For decoders that means correlated matching at least, not only plain matching. For quantum machine learning it means a tuned classical model of similar size, and a classical simulation of the quantum model where one exists.
- **Tuned new method.** The new method gets the same effort too. If the classical side had a learning-rate or C sweep, so does the quantum side. Report training loss and training accuracy for every learned model.
- **Positive control before any negative result.** Before reporting that a method fails or loses, show that the harness makes it work somewhere:
  - a released model reproduces its published number on the data it was trained for, through the same pipeline you use on new data;
  - a model you built learns an easy problem it should solve (for a classifier, within a few points of logistic regression on a separable synthetic set), and fits its training set in a way that carries over to held-out data;
  - a checkpoint loads with zero missing or unexpected non-buffer keys, and the counts are written to the result file (never a silent `strict=False`).
  If the positive control fails, the result is "our harness is broken", not "the method fails". Say so, and do not publish the comparison.
- **Valid outputs.** A referee checks the outputs before they are compared: both compilers' circuits in the same native gate set and equivalent to the input; a fidelity estimator or entanglement witness tested on a state it must reject (for example a product state); a simulator cross-checked against an independent one.
- **Negative control.** Train once on shuffled labels (`stats.permuted_labels`) or with the key component removed. The control must land at chance or at the baseline. If it does not, there is a leak. A method that scores the same as its own negative control has not been trained, and cannot be compared with anything.
- **Seeds.** At least three training seeds, all reported, not the best one. Seed before building the model, not only before training.
- **Power.** Before running, check that the test can detect the effect you care about (enough examples, enough discordant pairs). If it cannot, call it a pilot.
- **Cost.** Shots, wall time, device, tokens and dollars go in the ledger (`qwb.ledger`) and in the table. Record the device the run actually used.
- **Intervals.** Every rate has a Wilson interval; every "better" has a p-value or an interval on the difference.

Say plainly when the answer is "no measurable difference". That is a result. "We could not make the method work" is also a result, but it is a different one from "the method does not work".
