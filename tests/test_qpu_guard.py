"""BudgetGuard: real usage, per-job caps, ledger anchoring. No network, no hardware."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from qwb import ledger as ledger_mod
from qwb.ledger import Entry, Ledger
from qwb.qpu import (
    BudgetExceeded,
    BudgetGuard,
    HardwareDisabled,
    UsageUnavailable,
    account_usage_seconds,
    read_job_usage,
)


class FakeJob:
    """Mimics RuntimeJobV2: usage is 'pending' for the first `pending_polls` metrics calls."""

    def __init__(self, usage=4.2, pending_polls=1, fail_result=None, never_final=False):
        self.usage_val, self.pending_polls = usage, pending_polls
        self.fail_result, self.never_final = fail_result, never_final
        self.calls = 0

    def job_id(self):
        return "job-abc"

    def result(self):
        if self.fail_result:
            raise self.fail_result
        return ["pub0"]

    def usage(self):  # what the old code read: 0 until final
        return 0

    def metrics(self):
        self.calls += 1
        if self.never_final or self.calls <= self.pending_polls:
            return {"usage": {"status": "pending"}}
        return {"usage": {"status": "completed", "qpu_charge_time_seconds": self.usage_val}}


@pytest.fixture
def guard(tmp_path, monkeypatch):
    monkeypatch.setenv("QWB_ALLOW_QPU", "1")
    return BudgetGuard(budget_seconds=240, reserve_seconds=60, max_job_seconds=60,
                       ledger=Ledger(tmp_path / "l.jsonl"), usage_timeout=0.05)


def test_run_records_measured_usage_and_passes_cap(guard, monkeypatch):
    monkeypatch.setattr("qwb.qpu.time.sleep", lambda s: None)
    seen = {}

    def submit(cap):
        seen["cap"] = cap
        return FakeJob(usage=4.2, pending_polls=1)

    out = guard.run("e", "r", 5.0, submit, backend="ibm_x")
    assert seen["cap"] == 15  # max(5*2, 5+10)
    assert out.qpu_seconds == pytest.approx(4.2) and out.job_id == "job-abc" and out.result == ["pub0"]
    entries = guard.ledger.entries()
    assert [e.qpu_seconds for e in entries] == [15.0, pytest.approx(4.2 - 15)]
    assert entries[0].ts == entries[1].ts  # settlement shares the reservation's window
    assert "measured 4.200s" in entries[1].note
    assert guard.ledger_spent() == pytest.approx(4.2)


def test_missing_usage_fails_loudly_and_keeps_cap_charged(guard):
    with pytest.raises(UsageUnavailable):
        guard.run("e", "r", 5.0, lambda cap: FakeJob(never_final=True))
    entries = guard.ledger.entries()
    assert "UNMEASURED" in entries[-1].note
    assert guard.ledger_spent() == 15.0


def test_failed_job_still_settles_real_usage(guard, monkeypatch):
    monkeypatch.setattr("qwb.qpu.time.sleep", lambda s: None)
    job = FakeJob(usage=15.0, pending_polls=0, fail_result=RuntimeError("cancelled: max_execution_time"))
    with pytest.raises(RuntimeError, match="cancelled"):
        guard.run("e", "r", 5.0, lambda cap: job)
    assert guard.ledger_spent() == pytest.approx(15.0)


def test_submit_error_releases_reservation(guard):
    def submit(cap):
        raise ValueError("bad option")
    with pytest.raises(ValueError):
        guard.run("e", "r", 5.0, submit)
    assert guard.ledger_spent() == 0.0


def test_cap_must_fit_remaining_budget(guard):
    guard.ledger.add(Entry(experiment="old", run="x", qpu_seconds=170))  # 10 s left before reserve
    with pytest.raises(BudgetExceeded, match="cap 15s"):
        guard.authorize(5.0)  # estimate fits, cap does not
    assert guard.cap_for(55.0) == 60  # never above max_job_seconds


def test_account_usage_overrides_lower_ledger(guard):
    guard.account_usage = lambda: 175.0
    with pytest.raises(BudgetExceeded):
        guard.authorize(5.0)
    guard.account_usage = lambda: 0.0
    assert guard.authorize(5.0) == 15


def test_account_usage_seconds_requires_field():
    class Svc:
        def __init__(self, d): self.d = d
        def usage(self): return self.d
    assert account_usage_seconds(Svc({"usage_consumed_seconds": 12})) == 12.0
    with pytest.raises(UsageUnavailable):
        account_usage_seconds(Svc({}))


def test_hardware_off_by_default(guard, monkeypatch):
    monkeypatch.delenv("QWB_ALLOW_QPU")
    with pytest.raises(HardwareDisabled):
        guard.run("e", "r", 5.0, lambda cap: FakeJob())
    assert guard.ledger.entries() == []


def test_read_job_usage_waits_for_final():
    job = FakeJob(usage=0.0, pending_polls=3)
    assert read_job_usage(job, timeout=10, sleep=lambda s: None) == 0.0
    assert job.calls == 4


def test_old_settlement_outside_window_ignored(tmp_path):
    led = Ledger(tmp_path / "l.jsonl")
    old = (datetime.now(UTC) - timedelta(days=40)).isoformat(timespec="seconds")
    led.add(Entry(experiment="e", run="a", qpu_seconds=20, ts=old))
    led.add(Entry(experiment="e", run="a", qpu_seconds=-10, ts=old))
    g = BudgetGuard(ledger=led)
    assert g.ledger_spent() == 0.0


def test_ledger_default_is_anchored_to_repo(tmp_path, monkeypatch):
    monkeypatch.delenv("QWB_LEDGER", raising=False)
    monkeypatch.chdir(tmp_path)
    assert Ledger().path == ledger_mod.REPO_LEDGER
    assert ledger_mod.REPO_LEDGER.is_absolute()
    monkeypatch.setenv("QWB_LEDGER", "rel/l.jsonl")
    assert Ledger().path == (tmp_path / "rel" / "l.jsonl").resolve()


def test_estimate_from_backend_timing():
    pytest.importorskip("qiskit_ibm_runtime")
    from qiskit import QuantumCircuit
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
    from qiskit_ibm_runtime.fake_provider import FakeFez

    from qwb.qpu import estimate_sampler_seconds

    b = FakeFez()
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure_all()
    t = generate_preset_pass_manager(optimization_level=1, backend=b).run(qc)
    est = estimate_sampler_seconds([t], 1000, b, overhead_seconds=0.0)
    assert est == pytest.approx(1000 * (t.estimate_duration(b.target) + b.configuration().default_rep_delay))
