---
name: qpu-guard
description: Rules for sending any job to real quantum hardware from this repo. Use before writing or running code that touches qiskit-ibm-runtime, Braket or any other hardware backend.
---

# Hardware goes through the guard

Real quantum processor time is the scarcest resource here: about ten free minutes per 28 days on IBM's open plan. Never call a hardware backend directly.

- Wrap every submission in `qwb.qpu.BudgetGuard`. Call `guard.authorize(estimated_seconds)` first, or use `guard.run(experiment, run, estimated_seconds, submit)`, which also records the seconds actually used.
- The guard refuses unless the environment variable `QWB_ALLOW_QPU=1` is set. Only the person sets it. Do not set it yourself, and do not work around a refusal.
- The guard reads past usage from the ledger and keeps a reserve. If it raises `BudgetExceeded`, stop and report the estimate and the remaining budget.
- Before asking for hardware: run the same circuits on a noisy simulator (`qiskit-aer` with a backend noise model), confirm the analysis code works end to end, and estimate seconds as shots × circuits × per-shot time plus overhead.
- Never attach a pay-as-you-go instance or a paid provider. Free tiers only unless the person says otherwise in writing.
