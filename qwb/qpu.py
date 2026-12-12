"""Hard budget guard for real quantum hardware.

No code path in this repo submits to a QPU without going through `BudgetGuard`.
The guard exists because a looping agent can burn a month of free hardware time in
minutes, or run up per-shot fees on a paid backend.

Rules it enforces:
  1. Hardware is off unless the environment variable QWB_ALLOW_QPU=1 is set by a person.
  2. Spend inside the rolling window may not exceed the budget, counting the
     estimate for the job about to be submitted.
  3. A single job may not exceed `max_job_seconds`.
  4. Every job is written to the ledger, with the estimate before and the actual after.

Defaults match the IBM Quantum Open Plan: 10 minutes per rolling 28 days.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Callable, TypeVar

from .ledger import Entry, Ledger

T = TypeVar("T")


class BudgetExceeded(RuntimeError):
    pass


class HardwareDisabled(RuntimeError):
    pass


@dataclass
class BudgetGuard:
    budget_seconds: float = 600.0
    window_days: int = 28
    max_job_seconds: float = 60.0
    reserve_seconds: float = 60.0  # never spend the last minute; leaves room for a rerun
    ledger: Ledger | None = None

    def __post_init__(self) -> None:
        self.ledger = self.ledger or Ledger()

    def spent(self) -> float:
        since = datetime.now(timezone.utc) - timedelta(days=self.window_days)
        return self.ledger.total("qpu_seconds", since=since)

    def remaining(self) -> float:
        return self.budget_seconds - self.reserve_seconds - self.spent()

    def authorize(self, estimate_seconds: float) -> None:
        if os.environ.get("QWB_ALLOW_QPU") != "1":
            raise HardwareDisabled("hardware is off; a person must set QWB_ALLOW_QPU=1 to enable it")
        if estimate_seconds <= 0:
            raise ValueError("estimate must be positive; use the backend's own estimate, never zero")
        if estimate_seconds > self.max_job_seconds:
            raise BudgetExceeded(f"job estimate {estimate_seconds:.1f}s exceeds per-job cap {self.max_job_seconds:.1f}s")
        if estimate_seconds > self.remaining():
            raise BudgetExceeded(
                f"job estimate {estimate_seconds:.1f}s exceeds remaining budget {self.remaining():.1f}s "
                f"({self.spent():.1f}s spent in the last {self.window_days} days)"
            )

    def run(self, experiment: str, run: str, estimate_seconds: float,
            submit: Callable[[], tuple[T, float]], *, backend: str = "") -> T:
        """Authorize, submit, and record. `submit` returns (result, actual_qpu_seconds)."""
        self.authorize(estimate_seconds)
        # Record the estimate first, so a crash mid-job still counts against the budget.
        self.ledger.add(Entry(experiment=experiment, run=run + ":reserved", model=backend,
                              qpu_seconds=estimate_seconds, note="reservation"))
        result, actual = submit()
        self.ledger.add(Entry(experiment=experiment, run=run, model=backend,
                              qpu_seconds=actual - estimate_seconds, note=f"actual {actual:.2f}s, settles reservation"))
        return result
