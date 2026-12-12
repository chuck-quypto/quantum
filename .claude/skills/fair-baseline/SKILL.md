---
name: fair-baseline
description: Checklist for comparing a learned or quantum method against a baseline in this repo. Use before writing any results table, and when reviewing a claim that one method beats another.
---

# Fair comparisons

A result in this repo is not finished until all of these are true.

- **Same data.** Both methods are scored on identical held-out examples that neither saw during fitting or tuning. Fix the evaluation seed in code.
- **Paired test.** Use `qwb.referees.stats.mcnemar` on per-example outcomes. Two overlapping error bars are not a test.
- **Tuned baseline.** The baseline gets the same tuning effort as the new method. For decoders that means correlated matching at least, not only plain matching. For quantum machine learning it means a tuned classical model of similar size, and a classical simulation of the quantum model where one exists.
- **Control.** Train once on shuffled labels (`stats.permuted_labels`) or with the key component removed. The control must land at chance or at the baseline. If it does not, there is a leak.
- **Seeds.** At least three training seeds, all reported, not the best one.
- **Cost.** Shots, wall time, device, tokens and dollars go in the ledger (`qwb.ledger`) and in the table.
- **Intervals.** Every rate has a Wilson interval; every "better" has a p-value or an interval on the difference.

Say plainly when the answer is "no measurable difference". That is a result.
