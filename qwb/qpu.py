"""Hard budget guard for real quantum hardware.

No code path in this repo submits to a QPU without going through `BudgetGuard`.
The guard exists because a looping agent can burn a month of free hardware time in
minutes, or run up per-shot fees on a paid backend.

Rules it enforces:
  1. Hardware is off unless the environment variable QWB_ALLOW_QPU=1 is set by a person.
  2. Every job gets a hard cap on QPU time. The cap is passed to `submit`, which must set it
     as the job's `max_execution_time`, so IBM cancels the job if it runs past it.
  3. The cap (the worst case, not the estimate) must fit inside the per-job limit and the
     remaining budget. Past spend is the larger of the ledger's total and, when given, the
     usage IBM reports for the account.
  4. The cap is reserved in the ledger before submission. After the job the reservation is
     settled with the usage IBM measured for that job. If IBM does not report usage, the
     guard records the job as unmeasured, leaves the full cap charged, and raises
     `UsageUnavailable`. There are no fallback numbers.

Defaults match the IBM Quantum Open Plan: 10 minutes per rolling 28 days.
"""
from __future__ import annotations

import math
import os
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from .ledger import Entry, Ledger


class BudgetExceeded(RuntimeError):
    pass


class HardwareDisabled(RuntimeError):
    pass


class UsageUnavailable(RuntimeError):
    """IBM did not report a final usage figure for a job. The job's full cap stays charged."""


# ---------------------------------------------------------------- reading real usage

def _usage_from_metrics(metrics: dict[str, Any]) -> float | None:
    """Final QPU seconds from a Qiskit Runtime `job.metrics()` dict, or None while pending."""
    usage = metrics.get("usage") or {}
    if usage.get("status", "pending") == "pending":
        return None
    for key in ("qpu_charge_time_seconds", "quantum_seconds"):
        val = usage.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and val >= 0:
            return float(val)
    return None


def read_job_usage(job: Any, *, timeout: float = 300.0, poll: float = 5.0,
                   sleep: Callable[[float], None] = time.sleep,
                   clock: Callable[[], float] = time.monotonic) -> float:
    """QPU seconds IBM charged for `job`, read from `job.metrics()["usage"]`.

    IBM computes usage after the job finishes, and `job.usage()` returns 0 until then, which
    is why the old code fell back to made-up constants. This polls the metrics until usage
    is final and raises `UsageUnavailable` if it never is.
    """
    deadline = clock() + timeout
    last: Any = None
    while True:
        try:
            last = job.metrics()
            val = _usage_from_metrics(last)
        except Exception as err:  # noqa: BLE001  network or API error: keep polling until the deadline
            last, val = repr(err), None
        if val is not None:
            return val
        if clock() >= deadline:
            raise UsageUnavailable(
                f"IBM reported no final usage for job {_job_id(job)} within {timeout:.0f}s; "
                f"last metrics: {last!r}")
        sleep(poll)


def _job_id(job: Any) -> str:
    try:
        return str(job.job_id())
    except Exception:  # noqa: BLE001
        return "<unknown>"


def account_usage_seconds(service: Any) -> float:
    """QPU seconds IBM says the active instance has consumed this period (`service.usage()`)."""
    usage = service.usage()
    val = usage.get("usage_consumed_seconds")
    if not isinstance(val, (int, float)) or isinstance(val, bool):
        raise UsageUnavailable(f"service.usage() has no usage_consumed_seconds: {usage!r}")
    return float(val)


# ---------------------------------------------------------------- estimating a job

def estimate_sampler_seconds(circuits: Iterable[Any], shots: int, backend: Any, *,
                             overhead_seconds: float = 2.0) -> float:
    """Estimate QPU seconds for a Sampler job from the backend's own timing data.

    Each shot costs the scheduled circuit duration (from the backend target) plus the
    backend's repetition delay; `overhead_seconds` covers job setup and loading. Compare the
    result with the measured usage the ledger records, and adjust the overhead if it is off.
    Raises if the backend does not expose the timing data, rather than guessing.
    """
    rep_delay = getattr(backend, "default_rep_delay", None)
    if rep_delay is None and hasattr(backend, "configuration"):
        rep_delay = getattr(backend.configuration(), "default_rep_delay", None)
    if rep_delay is None:
        raise ValueError(f"backend {getattr(backend, 'name', backend)!r} exposes no default_rep_delay")
    target = backend.target
    total = overhead_seconds
    for circ in circuits:
        duration = float(circ.estimate_duration(target, unit="s"))
        total += shots * (duration + float(rep_delay))
    return total


def capped_sampler(backend: Any, max_execution_time: int, **options: Any) -> Any:
    """A `SamplerV2` whose jobs IBM cancels after `max_execution_time` QPU seconds."""
    from qiskit_ibm_runtime import SamplerV2

    sampler = SamplerV2(mode=backend)
    sampler.options.max_execution_time = int(max_execution_time)
    for key, val in options.items():
        obj = sampler.options
        *path, last = key.split(".")
        for part in path:
            obj = getattr(obj, part)
        setattr(obj, last, val)
    return sampler


# ---------------------------------------------------------------- the guard

@dataclass
class QpuRun:
    result: Any
    job_id: str
    qpu_seconds: float  # measured by IBM
    cap_seconds: int
    estimate_seconds: float


@dataclass
class BudgetGuard:
    budget_seconds: float = 600.0
    window_days: int = 28
    max_job_seconds: float = 60.0
    reserve_seconds: float = 60.0  # never spend the last minute; leaves room for a rerun
    ledger: Ledger | None = None
    # Optional: returns QPU seconds IBM reports as already consumed (see account_usage_seconds).
    account_usage: Callable[[], float] | None = None
    cap_factor: float = 2.0   # job cap = max(estimate * cap_factor, estimate + cap_margin) ...
    cap_margin: float = 10.0  # ... rounded up, and never above max_job_seconds
    usage_timeout: float = 300.0

    def __post_init__(self) -> None:
        self.ledger = self.ledger or Ledger()

    def ledger_spent(self) -> float:
        since = datetime.now(UTC) - timedelta(days=self.window_days)
        return self.ledger.total("qpu_seconds", since=since)

    def spent(self) -> float:
        spent = self.ledger_spent()
        if self.account_usage is not None:
            spent = max(spent, float(self.account_usage()))
        return spent

    def remaining(self) -> float:
        return self.budget_seconds - self.reserve_seconds - self.spent()

    def cap_for(self, estimate_seconds: float) -> int:
        """The hard per-job cap (max_execution_time) for a job with this estimate."""
        if estimate_seconds <= 0:
            raise ValueError("estimate must be positive; use estimate_sampler_seconds, never zero")
        cap = math.ceil(max(estimate_seconds * self.cap_factor, estimate_seconds + self.cap_margin))
        return min(cap, math.floor(self.max_job_seconds))

    def authorize(self, estimate_seconds: float) -> int:
        """Check the job may run and return its cap. The cap, not the estimate, must fit."""
        if os.environ.get("QWB_ALLOW_QPU") != "1":
            raise HardwareDisabled("hardware is off; a person must set QWB_ALLOW_QPU=1 to enable it")
        if estimate_seconds <= 0:
            raise ValueError("estimate must be positive; use estimate_sampler_seconds, never zero")
        if estimate_seconds > self.max_job_seconds:
            raise BudgetExceeded(f"job estimate {estimate_seconds:.1f}s exceeds per-job cap {self.max_job_seconds:.1f}s")
        cap = self.cap_for(estimate_seconds)
        remaining = self.remaining()
        if cap > remaining:
            raise BudgetExceeded(
                f"job cap {cap}s (estimate {estimate_seconds:.1f}s) exceeds remaining budget {remaining:.1f}s "
                f"({self.spent():.1f}s spent of {self.budget_seconds:.0f}s, {self.reserve_seconds:.0f}s reserve)"
            )
        return cap

    def run(self, experiment: str, run: str, estimate_seconds: float,
            submit: Callable[[int], Any], *, backend: str = "") -> QpuRun:
        """Authorize, submit, wait, and record IBM's measured usage.

        `submit(max_execution_time)` must submit one job with that `max_execution_time`
        (use `capped_sampler`) and return the job. The guard calls `job.result()` itself.
        """
        cap = self.authorize(estimate_seconds)
        reservation = self.ledger.add(Entry(
            experiment=experiment, run=run + ":reserved", model=backend, qpu_seconds=float(cap),
            note=f"reservation: cap {cap}s (max_execution_time), estimate {estimate_seconds:.2f}s"))

        def settle(qpu_seconds: float, note: str) -> None:
            # Same timestamp as the reservation, so both always fall inside the same window.
            self.ledger.add(Entry(experiment=experiment, run=run, model=backend,
                                  qpu_seconds=qpu_seconds, note=note, ts=reservation.ts))

        try:
            job = submit(cap)
        except Exception as err:
            settle(-float(cap), f"submit failed before a job existed ({type(err).__name__}); releases reservation")
            raise
        job_id = _job_id(job)

        result, result_err = None, None
        try:
            result = job.result()
        except Exception as err:  # noqa: BLE001  e.g. cancelled at max_execution_time: still settle real usage
            result_err = err

        try:
            used = read_job_usage(job, timeout=self.usage_timeout)
        except UsageUnavailable as err:
            settle(0.0, f"UNMEASURED job {job_id}: IBM reported no usage; full cap {cap}s stays charged")
            raise UsageUnavailable(f"{err}. Ledger keeps the {cap}s cap charged for {run}.") from result_err

        over = " OVER CAP" if used > cap else ""
        settle(used - cap, f"measured {used:.3f}s (IBM qpu_charge_time_seconds) job {job_id}; "
                           f"estimate {estimate_seconds:.2f}s, cap {cap}s{over}; settles reservation")
        if result_err is not None:
            raise result_err
        return QpuRun(result=result, job_id=job_id, qpu_seconds=used, cap_seconds=cap,
                      estimate_seconds=estimate_seconds)
