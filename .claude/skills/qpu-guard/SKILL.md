---
name: qpu-guard
description: Rules for sending any job to real quantum hardware from this repo. Use before writing or running code that touches qiskit-ibm-runtime, Braket or any other hardware backend.
---

# Hardware goes through the guard

Real quantum processor time is the scarcest resource here: about ten free minutes per 28 days on IBM's open plan. Never call a hardware backend directly.

- Wrap every submission in `qwb.qpu.BudgetGuard.run(experiment, run, estimate_seconds, submit)`. `submit(max_execution_time)` must build its sampler with `qwb.qpu.capped_sampler(backend, max_execution_time)` and return the job; the guard waits for it and reads IBM's measured usage from `job.metrics()`.
- Never invent usage. `job.usage()` returns 0 until IBM finishes computing usage; the guard polls until it is final and raises `UsageUnavailable` (leaving the full cap charged) if it never is. Do not catch that error and substitute a number.
- Estimate with `qwb.qpu.estimate_sampler_seconds(transpiled_circuits, shots, backend)`, not a typed-in constant. The guard caps the job at about twice the estimate (never above `max_job_seconds`) and checks the cap, not the estimate, against the remaining budget.
- Pass `account_usage=lambda: qwb.qpu.account_usage_seconds(service)` so the guard also counts what IBM says the account has used, not only this checkout's ledger.
- The guard refuses unless the environment variable `QWB_ALLOW_QPU=1` is set. Only the person sets it. Do not set it yourself, and do not work around a refusal.
- The guard reads past usage from the ledger and keeps a reserve. If it raises `BudgetExceeded`, stop and report the estimate and the remaining budget.
- Before asking for hardware: run the same circuits on a noisy simulator (`qiskit-aer` with a backend noise model), confirm the analysis code works end to end, and then estimate with `estimate_sampler_seconds` and compare it with the measured usage the ledger records afterwards.
- Never attach a pay-as-you-go instance or a paid provider. Free tiers only unless the person says otherwise in writing.
