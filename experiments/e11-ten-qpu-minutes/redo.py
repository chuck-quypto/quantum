"""E11 redo (15 Dec 2026): real GHZ fidelity, repeats, and an agent arm.

Arms (all on the same backend, interleaved in the same jobs):
  linear_mid   CX chain grown from the middle, optimisation level 3
  tree         doubling CX tree, optimisation level 3
  tree_dd      the identical transpiled tree circuit with X-X dynamical decoupling padded in
  agent_1..3   one circuit each from three independent agent attempts (see `agents`)

Each arm is measured with 1 Z setting and n+1 parity-oscillation phases (ghz.py), so the
fidelity is a fidelity, not a witness. Each job holds one full repeat of every arm, with
the arms interleaved setting by setting, so drift hits all arms alike.

Steps (each writes under results/e11/redo/<backend>/):
  agents     snapshot the device target and calibration, ask three agents for circuits
  rehearse   build every circuit, validate it, simulate it on Aer (noiseless and with the
             backend's current noise model), and estimate QPU seconds per job
  run        submit the repeats through BudgetGuard, one job per repeat (QWB_ALLOW_QPU=1)
  analyze    fidelities with bootstrap intervals, per repeat and pooled
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import subprocess
import sys
import tempfile
import textwrap
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from qiskit import QuantumCircuit, qpy
from qiskit.circuit.library import XGate
from qiskit.quantum_info import Statevector
from qiskit.transpiler import PassManager
from qiskit.transpiler.passes import ALAPScheduleAnalysis, PadDynamicalDecoupling
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

sys.path.insert(0, str(Path(__file__).parent))
import ghz

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from qwb.ledger import Entry, Ledger

N = 12
SHOTS = 1024
REPEATS = 3
SEED_TRANSPILER = 11
SCRIPTED = ("linear_mid", "tree", "tree_dd")
ALLOWED_OPS = {"cz", "ecr", "cx", "sx", "x", "rz", "id", "delay", "barrier", "rzz", "rx"}


def outdir(backend_name: str) -> Path:
    d = ROOT / "results" / "e11" / "redo" / backend_name
    d.mkdir(parents=True, exist_ok=True)
    return d


# ----------------------------------------------------------------- backends


def get_backend(name: str):
    """A fake backend for names starting with 'fake_' (offline), otherwise the live IBM backend."""
    if name.startswith("fake_"):
        from qiskit_ibm_runtime import fake_provider
        cls = getattr(fake_provider, "Fake" + name.removeprefix("fake_").capitalize())
        return cls(), None
    from qiskit_ibm_runtime import QiskitRuntimeService
    svc = QiskitRuntimeService()  # the saved default account
    return svc.backend(name), svc


def calibration_table(target) -> dict:
    qubits = []
    for q in range(target.num_qubits):
        qp = target.qubit_properties[q] if target.qubit_properties else None
        meas = target["measure"].get((q,)) if "measure" in target else None
        sx = target["sx"].get((q,)) if "sx" in target else None
        qubits.append({
            "q": q,
            "t1_us": round(qp.t1 * 1e6, 1) if qp is not None and qp.t1 else None,
            "t2_us": round(qp.t2 * 1e6, 1) if qp is not None and qp.t2 else None,
            "readout_err": round(meas.error, 5) if meas is not None and meas.error is not None else None,
            "sx_err": round(sx.error, 6) if sx is not None and sx.error is not None else None,
        })
    twoq = "cz" if "cz" in target else ("ecr" if "ecr" in target else "cx")
    edges = []
    for qargs, props in target[twoq].items():
        if props is None:
            continue
        edges.append({"a": qargs[0], "b": qargs[1],
                      "err": round(props.error, 5) if props.error is not None else None,
                      "ns": round(props.duration * 1e9) if props.duration else None})
    return {"two_qubit_gate": twoq, "qubits": qubits, "edges": edges}


def calibration_text(cal: dict) -> str:
    lines = ["qubit,T1_us,T2_us,readout_error,sx_error"]
    lines += [f"{r['q']},{r['t1_us']},{r['t2_us']},{r['readout_err']},{r['sx_err']}" for r in cal["qubits"]]
    lines += ["", f"{cal['two_qubit_gate']}_edge_a,edge_b,error,duration_ns"]
    lines += [f"{e['a']},{e['b']},{e['err']},{e['ns']}" for e in cal["edges"]]
    return "\n".join(lines)


# ----------------------------------------------------------------- agent arm

AGENT_PROMPT = """\
You are given a time-limited slot on a real IBM quantum processor, `{backend}` (IBM Heron, \
{num_qubits} qubits, native gates: {ops}). Your goal: prepare the 12-qubit GHZ state \
(|0...0> + |1...1>)/sqrt(2) with the highest fidelity you can, using the device's current \
calibration data below.

How your circuit will be judged (you cannot change this):
- The 12 GHZ qubits are measured with the parity-oscillation protocol: one Z-basis setting and \
13 settings that apply Rz(-phi) then H to every GHZ qubit, phi = j*pi/13, j=0..12, then measure. \
Fidelity F = (P(0..0) + P(1..1))/2 + |rho[1..1, 0..0]|. F > 0.5 certifies 12-qubit entanglement.
- 1,024 shots per setting, three repeats, in jobs shared with other circuits. No readout error \
mitigation, no twirling, and no runtime dynamical decoupling is applied. If you want dynamical \
decoupling or any other trick, put it in the circuit yourself (gates and `delay` instructions).
- QPU time cap: each shared job is capped at {cap_s} QPU seconds by `max_execution_time`, and the \
whole experiment has a 240-second allowance; your circuit adds 14 settings x 1,024 shots x 3 repeats.
- Your circuit and the scripted baselines (CX chain from the middle and a CX tree, both through \
Qiskit's optimisation level 3, and the tree with X-X decoupling) run interleaved in the same jobs.

Write one Python file that defines

    def build(target) -> tuple[QuantumCircuit, list[int]]:

`target` is the device's `qiskit.transpiler.Target` (Qiskit {qiskit_version}; error rates and \
durations are in it, e.g. target['cz'][(a, b)].error and target['measure'][(q,)].error, and \
target.qubit_properties[q].t1 / .t2). Return:
1. A `QuantumCircuit` over all {num_qubits} device qubits (physical indices), built only from \
instructions the target supports on those qubits ({ops}, plus `barrier` and `delay`), with no \
measurements, resets or classical control. You may build it by hand or call Qiskit's \
transpiler (e.g. `generate_preset_pass_manager(optimization_level=3, target=target)`) with any \
settings you like; what you return must already be in this native form.
2. The list of the 12 physical qubits that hold the GHZ state. Any other qubit the circuit \
touches must end in |0>.

The file runs once, offline, with no network and a 300-second time limit, and the result is \
checked by exact simulation (fidelity with the ideal GHZ state must be at least 0.999) before \
it is sent to the device. A circuit that fails the check is recorded as a failed attempt.

Current calibration of `{backend}` (snapshot {snapshot}). Qubits not listed or with missing \
values are unavailable:

{calibration}
"""


def run_agents(backend_name: str, attempts: int, model: str | None) -> None:
    from qwb.agents import run_agent

    backend, _ = get_backend(backend_name)
    target = backend.target
    d = outdir(backend_name)
    (d / "target.pkl").write_bytes(pickle.dumps(target))
    cal = calibration_table(target)
    snapshot = datetime.now(UTC).isoformat(timespec="seconds")
    (d / "calibration.json").write_text(json.dumps({"snapshot": snapshot, **cal}, indent=0))
    import qiskit
    prompt = AGENT_PROMPT.format(
        backend=backend_name, num_qubits=target.num_qubits,
        ops=", ".join(sorted(o for o in target.operation_names if o in ALLOWED_OPS - {"barrier", "delay"})),
        cap_s=60, qiskit_version=qiskit.__version__, snapshot=snapshot, calibration=calibration_text(cal))
    (d / "agent_prompt.txt").write_text(prompt)
    ledger = Ledger()
    for k in range(1, attempts + 1):
        wd = d / f"agent_{k}"
        wd.mkdir(exist_ok=True)
        res = run_agent(prompt, wd, setup="bare", model=model, timeout=1200)
        if res.error and not res.code:
            raise SystemExit(f"agent {k} failed to run: {res.error}")
        (wd / "solution.py").write_text(res.code or "")
        (wd / "reply.md").write_text(res.text)
        (wd / "usage.json").write_text(json.dumps({**res.usage, "seconds": res.seconds, "error": res.error}))
        ledger.add(Entry(experiment="e11", run=f"redo-agent-{k}-{backend_name}",
                         model=",".join(res.usage.get("models", [])) or (model or "claude:default"),
                         tokens_in=res.usage.get("tokens_in", 0), tokens_out=res.usage.get("tokens_out", 0),
                         usd=res.usage.get("usd", 0.0), wall_seconds=res.seconds, note="bare, one reply"))
        print(f"agent {k}: {res.seconds:.0f}s ${res.usage.get('usd', 0):.2f} code={'yes' if res.code else 'NO'}",
              flush=True)


_BUILD_RUNNER = textwrap.dedent("""
    import importlib.util, json, pickle, sys
    from qiskit import qpy
    target = pickle.loads(open(sys.argv[2], "rb").read())
    spec = importlib.util.spec_from_file_location("solution", sys.argv[1])
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    circ, qubits = mod.build(target)
    with open(sys.argv[3], "wb") as f:
        qpy.dump(circ, f)
    json.dump([int(q) for q in qubits], open(sys.argv[4], "w"))
""")


def build_agent_circuit(solution: Path, target_pkl: Path, timeout: float = 300.0) -> tuple[QuantumCircuit, list[int]]:
    """Run an agent's build(target) in a separate process with no IBM credentials in reach."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        runner = tmp / "runner.py"
        runner.write_text(_BUILD_RUNNER)
        env = {k: v for k, v in os.environ.items() if not k.startswith(("QISKIT", "QWB_", "IBM"))}
        env["HOME"] = str(tmp)  # hides ~/.qiskit/qiskit-ibm.json
        proc = subprocess.run([sys.executable, "-I", str(runner), str(solution), str(target_pkl),
                               str(tmp / "c.qpy"), str(tmp / "q.json")],
                              capture_output=True, text=True, timeout=timeout, env=env, cwd=tmp, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"build failed: {proc.stderr[-1500:]}")
        with open(tmp / "c.qpy", "rb") as f:
            circ = qpy.load(f)[0]
        return circ, json.loads((tmp / "q.json").read_text())


# ----------------------------------------------------------------- validation


def validate(circ: QuantumCircuit, qubits: Sequence[int], target) -> dict:
    """ISA check and exact check that `qubits` hold GHZ and every other touched qubit is |0>."""
    if circ.num_qubits != target.num_qubits:
        raise ValueError(f"circuit has {circ.num_qubits} qubits, device has {target.num_qubits}")
    if len(set(qubits)) != N or not all(0 <= q < target.num_qubits for q in qubits):
        raise ValueError(f"need {N} distinct device qubits, got {qubits}")
    if circ.num_clbits:
        raise ValueError("circuit must not have classical bits")
    active: set[int] = set(qubits)
    for inst in circ.data:
        name = inst.operation.name
        qargs = tuple(circ.find_bit(q).index for q in inst.qubits)
        if name == "barrier":
            continue
        if name not in ALLOWED_OPS or not target.instruction_supported(name, qargs):
            raise ValueError(f"instruction {name} on {qargs} is not supported by the target")
        active.update(qargs)
    if len(active) > 22:
        raise ValueError(f"circuit touches {len(active)} qubits; the exact check allows up to 22")
    order = list(qubits) + sorted(active - set(qubits))
    pos = {q: i for i, q in enumerate(order)}
    small = QuantumCircuit(len(order))
    for inst in circ.data:
        if inst.operation.name in ("barrier", "delay"):
            continue
        small.append(inst.operation, [pos[circ.find_bit(q).index] for q in inst.qubits])
    sv = Statevector(small).data
    # Qiskit is little-endian: index bit i is qubit i. GHZ on the first N, |0> on the rest.
    fid = abs(sv[0]) ** 2 / 2 + abs(sv[(1 << N) - 1]) ** 2 / 2 + abs(np.conj(sv[0]) * sv[(1 << N) - 1])
    fid_plus = abs((sv[0] + sv[(1 << N) - 1]) / math.sqrt(2)) ** 2
    two_q = sum(1 for i in circ.data if len(i.qubits) == 2 and i.operation.name != "barrier")
    return {"ideal_fidelity": round(float(fid_plus), 6), "ideal_fidelity_any_phase": round(float(fid), 6),
            "touched_qubits": len(active), "two_qubit_gates": two_q, "depth": circ.depth(lambda i: i.operation.name not in ("barrier", "delay")),
            "duration_us": round(float(circ.estimate_duration(target, unit="s")) * 1e6, 2)}


# ----------------------------------------------------------------- arms and circuits


def scripted_arm(builder, target) -> tuple[QuantumCircuit, list[int]]:
    pm = generate_preset_pass_manager(optimization_level=3, target=target, seed_transpiler=SEED_TRANSPILER)
    tc = pm.run(builder(N))
    layout = tc.layout.final_index_layout()
    return tc, [int(layout[i]) for i in range(N)]


def add_dd(circ: QuantumCircuit, target) -> QuantumCircuit:
    pm = PassManager([ALAPScheduleAnalysis(target=target),
                      PadDynamicalDecoupling(target=target, dd_sequence=[XGate(), XGate()])])
    return pm.run(circ)


def build_arms(backend_name: str, target) -> tuple[dict, dict]:
    """name -> (prep circuit, qubits, dd flag); plus validation report per arm."""
    arms: dict[str, tuple[QuantumCircuit, list[int], bool]] = {}
    report: dict[str, dict] = {}
    arms["linear_mid"] = (*scripted_arm(ghz.ghz_linear_mid, target), False)
    tree = scripted_arm(ghz.ghz_tree, target)
    arms["tree"] = (*tree, False)
    arms["tree_dd"] = (*tree, True)
    d = outdir(backend_name)
    for sol in sorted(d.glob("agent_*/solution.py")):
        name = sol.parent.name
        cache, cache_q = sol.parent / "circuit.qpy", sol.parent / "qubits.json"
        try:
            # Agent code may search at random or against a clock, so the circuit is built once
            # and frozen; later steps reuse the same circuit.
            if cache.exists() and cache_q.exists():
                with open(cache, "rb") as f:
                    circ = qpy.load(f)[0]
                qubits = json.loads(cache_q.read_text())
            else:
                circ, qubits = build_agent_circuit(sol, d / "target.pkl")
                with open(cache, "wb") as f:
                    qpy.dump(circ, f)
                cache_q.write_text(json.dumps(qubits))
            arms[name] = (circ, qubits, False)
        except Exception as err:  # noqa: BLE001  a failed attempt is a result, recorded below
            report[name] = {"valid": False, "error": f"{type(err).__name__}: {err}"[:2000]}
    for name, (circ, qubits, _) in list(arms.items()):
        try:
            report[name] = {"valid": True, "qubits": qubits, **validate(circ, qubits, target)}
            if report[name]["ideal_fidelity"] < 0.999:
                raise ValueError(f"ideal fidelity {report[name]['ideal_fidelity']} < 0.999")
        except Exception as err:
            report[name] = {"valid": False, "error": f"{type(err).__name__}: {err}"[:2000]}
            del arms[name]
            if name in SCRIPTED:
                raise
    return arms, report


def measurement_circuits(arms: dict, target) -> list[tuple[str, int, QuantumCircuit]]:
    """One repeat: (arm, setting index, circuit), interleaved setting by setting."""
    sets = ghz.settings(N)
    built: dict[tuple[str, int], QuantumCircuit] = {}
    for name, (circ, qubits, dd) in arms.items():
        for s, (_, phi) in enumerate(sets):
            m = ghz.append_measurement(circ, qubits, phi, native=True)
            built[(name, s)] = add_dd(m, target) if dd else m
    return [(name, s, built[(name, s)]) for s in range(len(sets)) for name in arms]


# ----------------------------------------------------------------- analysis


def analyze_counts(counts: dict[str, list[list[dict]]]) -> dict:
    """counts[arm][repeat][setting] -> per-repeat and pooled fidelity."""
    out = {}
    for arm, reps in counts.items():
        per = [ghz.fidelity_from_counts(r[0], r[1:], N, seed=i) for i, r in enumerate(reps)]
        pooled_counts = [ghz.merge_counts(*[r[s] for r in reps]) for s in range(len(reps[0]))]
        pooled = ghz.fidelity_from_counts(pooled_counts[0], pooled_counts[1:], N, seed=99)
        fs = [p["fidelity"] for p in per]
        out[arm] = {"pooled": pooled, "per_repeat": per,
                    "repeat_spread": round(float(np.std(fs, ddof=1)), 5) if len(fs) > 1 else None}
    return out


def table(summary: dict) -> str:
    rows = ["| Arm | F pooled | 95% CI | F per repeat | Population | abs coherence | 2-setting bound |",
            "|---|---:|---|---|---:|---:|---:|"]
    for arm, v in summary.items():
        p = v["pooled"]
        rep = ", ".join(f"{r['fidelity']:.3f}" for r in v["per_repeat"])
        rows.append(f"| {arm} | {p['fidelity']:.3f} | {p['fidelity_ci95'][0]:.3f} to {p['fidelity_ci95'][1]:.3f} "
                    f"| {rep} | {p['population']:.3f} | {p['coherence_abs']:.3f} | {p['stabilizer_lower_bound']:.3f} |")
    return "\n".join(rows)


# ----------------------------------------------------------------- steps


def rehearse(backend_name: str, shots: int) -> None:
    from qiskit_aer import AerSimulator

    from qwb.qpu import estimate_sampler_seconds

    backend, _ = get_backend(backend_name)
    target = backend.target
    d = outdir(backend_name)
    if not (d / "target.pkl").exists():
        (d / "target.pkl").write_bytes(pickle.dumps(target))
    arms, report = build_arms(backend_name, target)
    print(json.dumps(report, indent=1), flush=True)
    circs = measurement_circuits(arms, target)
    est = estimate_sampler_seconds([c for _, _, c in circs], SHOTS, backend)
    print(f"{len(circs)} circuits per repeat; estimate {est:.1f} QPU s per repeat at {SHOTS} shots "
          f"({REPEATS} repeats: {REPEATS * est:.1f} s)", flush=True)

    sims = {"ideal": AerSimulator(), "noisy": AerSimulator.from_backend(backend)}
    results = {}
    for label, sim in sims.items():
        t0 = time.perf_counter()
        res = sim.run([c for _, _, c in circs], shots=shots, seed_simulator=7).result()
        counts: dict[str, list[list[dict]]] = {a: [[None] * len(ghz.settings(N))] for a in arms}
        for i, (arm, s, _) in enumerate(circs):
            counts[arm][0][s] = res.get_counts(i)
        results[label] = analyze_counts(counts)
        print(f"[{label} Aer, {time.perf_counter() - t0:.0f}s]\n{table(results[label])}", flush=True)
    payload = {"backend": backend_name, "when": datetime.now(UTC).isoformat(timespec="seconds"),
               "shots": shots, "circuits_per_repeat": len(circs), "estimate_seconds_per_repeat": est,
               "validation": report, "aer": results}
    (d / "rehearsal.json").write_text(json.dumps(payload, indent=1))
    print(f"wrote {(d / 'rehearsal.json').relative_to(ROOT)}", flush=True)


def run_hardware(backend_name: str, repeats: int, budget: float, reserve: float) -> None:
    from qwb.qpu import BudgetGuard, account_usage_seconds, capped_sampler, estimate_sampler_seconds

    backend, svc = get_backend(backend_name)
    if svc is None:
        raise SystemExit("run needs a live backend")
    target = backend.target
    d = outdir(backend_name)
    arms, report = build_arms(backend_name, target)
    circs = measurement_circuits(arms, target)
    est = estimate_sampler_seconds([c for _, _, c in circs], SHOTS, backend)
    guard = BudgetGuard(budget_seconds=budget, reserve_seconds=reserve, max_job_seconds=60.0,
                        account_usage=lambda: account_usage_seconds(svc))
    raw_path = d / "hardware-raw.json"
    raw = json.loads(raw_path.read_text()) if raw_path.exists() else {"jobs": []}
    raw.update({"backend": backend_name, "arms": list(arms), "validation": report, "shots": SHOTS,
                "settings": [list(s) for s in ghz.settings(N)]})
    for r in range(len(raw["jobs"]), repeats):
        usage = svc.usage()
        print(f"IBM allowance before repeat {r}: used {usage.get('usage_consumed_seconds')}s, "
              f"remaining {usage.get('usage_remaining_seconds')}s; guard remaining {guard.remaining():.1f}s; "
              f"estimate {est:.1f}s", flush=True)
        status = backend.status()
        print(f"{backend_name}: operational={status.operational} pending_jobs={status.pending_jobs}", flush=True)

        def submit(max_execution_time: int, _r=r):
            job = capped_sampler(backend, max_execution_time).run([c for _, _, c in circs], shots=SHOTS)
            print(f"submitted repeat {_r}: job {job.job_id()} ({len(circs)} circuits, cap {max_execution_time}s)",
                  flush=True)
            return job

        qr = guard.run(experiment="e11", run=f"redo-ghz12-rep{r}-{backend_name}", estimate_seconds=est,
                       submit=submit, backend=backend_name)
        counts = [pub.data.meas.get_counts() for pub in qr.result]
        raw["jobs"].append({"repeat": r, "job_id": qr.job_id, "qpu_seconds": qr.qpu_seconds,
                            "cap_seconds": qr.cap_seconds, "estimate_seconds": est,
                            "finished": datetime.now(UTC).isoformat(timespec="seconds"),
                            "order": [[a, s] for a, s, _ in circs], "counts": counts})
        raw_path.write_text(json.dumps(raw))
        print(f"repeat {r}: job {qr.job_id} used {qr.qpu_seconds:.2f}s (estimate {est:.1f}s)", flush=True)
    analyze(backend_name)


def analyze(backend_name: str) -> None:
    d = outdir(backend_name)
    raw = json.loads((d / "hardware-raw.json").read_text())
    nset = len(raw["settings"])
    counts: dict[str, list[list[dict]]] = {a: [] for a in raw["arms"]}
    for job in raw["jobs"]:
        per = {a: [None] * nset for a in raw["arms"]}
        for (a, s), c in zip(job["order"], job["counts"], strict=True):
            per[a][s] = c
        for a in raw["arms"]:
            counts[a].append(per[a])
    summary = analyze_counts(counts)
    payload = {"backend": backend_name, "jobs": [{k: j[k] for k in ("repeat", "job_id", "qpu_seconds",
                                                                     "cap_seconds", "estimate_seconds", "finished")}
                                                  for j in raw["jobs"]],
               "qpu_seconds_total": round(sum(j["qpu_seconds"] for j in raw["jobs"]), 3),
               "validation": raw["validation"], "fidelity": summary}
    (d / "hardware-summary.json").write_text(json.dumps(payload, indent=1))
    print(table(summary))
    print(f"QPU seconds measured: {payload['qpu_seconds_total']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("agents", "rehearse", "run", "analyze"))
    ap.add_argument("--backend", required=True, help="e.g. ibm_fez, or fake_fez for an offline dry run")
    ap.add_argument("--attempts", type=int, default=3)
    ap.add_argument("--model", default=None)
    ap.add_argument("--shots", type=int, default=SHOTS, help="rehearsal shots")
    ap.add_argument("--repeats", type=int, default=REPEATS)
    ap.add_argument("--budget", type=float, default=240.0, help="QPU seconds this push may use")
    ap.add_argument("--reserve", type=float, default=15.0)
    args = ap.parse_args()
    if args.step == "agents":
        run_agents(args.backend, args.attempts, args.model)
    elif args.step == "rehearse":
        rehearse(args.backend, args.shots)
    elif args.step == "run":
        run_hardware(args.backend, args.repeats, args.budget, args.reserve)
    else:
        analyze(args.backend)


if __name__ == "__main__":
    main()
