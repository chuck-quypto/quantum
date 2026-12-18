"""E11 crossover (18 Dec 2026): is it the circuit or the qubits?

The 15 December redo found the plain CX chain (`linear_mid`, Qiskit level 3, qubits 105 to 146)
beat all three agent circuits (qubits 1 to 24) on ibm_fez, while a noise model built from the same
calibration snapshot ranked them the other way. Circuit and location were confounded. This
follow-up moves each circuit onto the other's qubits and measures all combinations in the same
jobs.

Arms: two frozen circuits x three locations, 14 settings each, interleaved setting by setting.

  circuits   chain    the 15 Dec linear_mid circuit (CX chain from the middle, level 3)
             agent1   the 15 Dec agent_1 circuit, the best agent on hardware (frozen QPY)
  locations  Q        the qubits Qiskit chose on 15 Dec (105..143)
             A        the qubits agent_1 chose on 15 Dec (2..24)
             T        the qubits Qiskit's level-3 layout picks for the chain today, unless they
                      overlap Q or A by 4 or more qubits; then a fixed mid-chip region (closest
                      to qubit 68 by graph distance)

A circuit is moved by a subgraph embedding of its two-qubit interaction graph into the device
coupling graph: the gate list is unchanged, only physical qubit indices change. Among all
embeddings the one with the largest overlap with the location's reference qubit set wins; ties go
to the lexicographically smallest sorted qubit tuple. Only availability enters the choice: qubits
and couplers IBM reports with error >= 0.5 (dead) are left out. No other calibration number is used,
so the move does not pick good qubits by itself.

Steps (results under results/e11/crossover/<backend>/):
  design    snapshot target and calibration, build and validate the six arms, write design.json
  predict   noisy-Aer prediction per arm from today's calibration, plus an ESP (product of
            gate and readout success) score; written before any hardware run (predictions.json)
  run       three repeats through BudgetGuard, one job each (QWB_ALLOW_QPU=1)
  analyze   per-arm fidelity, the 2x3 table, location and circuit effects with intervals
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import rustworkx as rx
from qiskit import QuantumCircuit, qpy

sys.path.insert(0, str(Path(__file__).parent))
import ghz
import redo

ROOT = redo.ROOT
N = redo.N
SHOTS = redo.SHOTS
REPEATS = 3
SEED = redo.SEED_TRANSPILER
CIRCUITS = ("chain", "agent1")
LOCATIONS = ("Q", "A", "T")
# 15 Dec redo, results/e11/redo/ibm_fez/rehearsal.json (logical GHZ index -> physical qubit)
Q_LAYOUT_1215 = [107, 106, 105, 117, 125, 124, 123, 136, 143, 142, 141, 140]
MID_QUBIT = 68
OVERLAP_LIMIT = 4
MIN_PREDICTED = 0.4  # refuse to run if any arm's noisy-Aer prediction is below this


def outdir(backend_name: str) -> Path:
    d = ROOT / "results" / "e11" / "crossover" / backend_name
    d.mkdir(parents=True, exist_ok=True)
    return d


def redo_dir() -> Path:
    return ROOT / "results" / "e11" / "redo" / "ibm_fez"


# ----------------------------------------------------------------- moving a circuit


def touched(circ: QuantumCircuit) -> list[int]:
    out = set()
    for inst in circ.data:
        if inst.operation.name == "barrier":
            continue
        out.update(circ.find_bit(q).index for q in inst.qubits)
    return sorted(out)


def interaction_graph(circ: QuantumCircuit) -> tuple[rx.PyGraph, list[int]]:
    nodes = touched(circ)
    idx = {q: i for i, q in enumerate(nodes)}
    g = rx.PyGraph()
    g.add_nodes_from(nodes)
    seen = set()
    for inst in circ.data:
        if len(inst.qubits) == 2 and inst.operation.name != "barrier":
            a, b = (idx[circ.find_bit(q).index] for q in inst.qubits)
            if (min(a, b), max(a, b)) not in seen:
                seen.add((min(a, b), max(a, b)))
                g.add_edge(a, b, None)
    return g, nodes


BROKEN = 0.5  # a qubit or coupler with error at or above this is treated as unavailable


def broken_qubits(target) -> set[int]:
    """Qubits IBM reports as unusable (sx or readout error >= BROKEN). Availability, not quality."""
    bad = set()
    for name in ("sx", "measure"):
        if name not in target:
            continue
        for qargs, props in target[name].items():
            if props is not None and props.error is not None and props.error >= BROKEN:
                bad.add(qargs[0])
    return bad


def coupling_graph(target) -> rx.PyGraph:
    """Device coupling graph without broken qubits and couplers."""
    twoq = "cz" if "cz" in target else "ecr"
    bad = broken_qubits(target)
    g = rx.PyGraph()
    g.add_nodes_from(range(target.num_qubits))
    seen = set()
    for (a, b), props in target[twoq].items():
        if props is None or a in bad or b in bad or (props.error is not None and props.error >= BROKEN):
            continue
        key = (min(a, b), max(a, b))
        if key not in seen:
            seen.add(key)
            g.add_edge(a, b, None)
    return g


def ball(g: rx.PyGraph, centre: list[int], radius: int) -> list[int]:
    out = set()
    for c in centre:
        d = rx.dijkstra_shortest_path_lengths(g, c, lambda _: 1.0)
        out.add(c)
        out.update(k for k, v in d.items() if v <= radius)
    return sorted(out)


def embeddings(circ: QuantumCircuit, target, near: list[int], radius: int = 3,
               limit: int = 2_000_000) -> list[dict[int, int]]:
    """All embeddings (old qubit -> new qubit) of circ's interaction graph within `radius` of `near`."""
    pattern, nodes = interaction_graph(circ)
    dev = coupling_graph(target)
    bad = broken_qubits(target)
    region = [q for q in ball(dev, near, radius) if q not in bad]
    sub = dev.subgraph(region)
    out = []
    # vf2_mapping(first, second, subgraph=True) yields first-node -> second-node for second ⊆ first
    for k, m in enumerate(rx.vf2_mapping(sub, pattern, subgraph=True, induced=False, id_order=True)):
        if k >= limit:
            raise RuntimeError("too many embeddings; shrink the radius")
        out.append({nodes[p]: region[s] for s, p in m.items()})
    return out


def best_embedding(circ: QuantumCircuit, ghz_qubits: list[int], target, reference: list[int],
                   key_extra=None, radius: int = 3) -> dict[int, int]:
    """Largest overlap of moved GHZ qubits with `reference`; ties -> smallest sorted tuple."""
    ref = set(reference)
    cands = embeddings(circ, target, reference, radius)
    if not cands:
        raise RuntimeError(f"no embedding near {reference}")

    def key(m):
        image = [m[q] for q in ghz_qubits]
        extra = key_extra(m) if key_extra else 0
        return (-len(ref & set(image)), extra, tuple(sorted(m.values())))

    return min(cands, key=key)


def remap(circ: QuantumCircuit, mapping: dict[int, int], target) -> QuantumCircuit:
    out = QuantumCircuit(target.num_qubits)
    for inst in circ.data:
        qs = [mapping[circ.find_bit(q).index] for q in inst.qubits]
        if inst.operation.name == "barrier":
            continue
        name = inst.operation.name
        if len(qs) == 2 and not target.instruction_supported(name, tuple(qs)):
            if name == "cz" and target.instruction_supported(name, tuple(qs[::-1])):
                qs = qs[::-1]  # CZ is symmetric
            else:
                raise ValueError(f"{name} on {qs} not supported after remap")
        out.append(inst.operation, qs)
    return out


# ----------------------------------------------------------------- arms


def chain_at_q(target) -> tuple[QuantumCircuit, list[int]]:
    """The 15 Dec linear_mid circuit, rebuilt on its 15 Dec qubits (no routing needed: it is a path)."""
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
    pm = generate_preset_pass_manager(optimization_level=3, target=target, seed_transpiler=SEED,
                                      initial_layout=Q_LAYOUT_1215)
    tc = pm.run(ghz.ghz_linear_mid(N))
    layout = tc.layout.final_index_layout()
    qubits = [int(layout[i]) for i in range(N)]
    if qubits != Q_LAYOUT_1215:
        raise RuntimeError(f"chain moved off its 15 Dec layout: {qubits}")
    return tc, qubits


def agent1_at_a() -> tuple[QuantumCircuit, list[int]]:
    d = redo_dir() / "agent_1"
    with open(d / "circuit.qpy", "rb") as f:
        circ = qpy.load(f)[0]
    return circ, json.loads((d / "qubits.json").read_text())


def todays_pick(target) -> list[int]:
    _, qubits = redo.scripted_arm(ghz.ghz_linear_mid, target)
    return qubits


def build_arms(target) -> tuple[dict, dict]:
    """arm name -> (circuit, ghz qubits); and a design record."""
    chain, q_chain = chain_at_q(target)
    agent, q_agent = agent1_at_a()
    base = {"chain": (chain, q_chain), "agent1": (agent, q_agent)}
    dev = coupling_graph(target)
    pick = todays_pick(target)
    ov_q, ov_a = len(set(pick) & set(q_chain)), len(set(pick) & set(q_agent))
    if max(ov_q, ov_a) >= OVERLAP_LIMIT:
        dist = dict(rx.dijkstra_shortest_path_lengths(dev, MID_QUBIT, lambda _: 1.0))
        dist[MID_QUBIT] = 0.0
        t_ref, t_rule = [MID_QUBIT], f"fallback: today's pick overlaps Q by {ov_q}, A by {ov_a}; mid-chip near {MID_QUBIT}"
        t_extra = lambda m: sum(dist.get(v, 99) for v in m.values())
    else:
        t_ref, t_rule, t_extra = pick, f"today's level-3 pick (overlap Q {ov_q}, A {ov_a})", None
    refs = {"Q": (q_chain, None), "A": (q_agent, None), "T": (t_ref, t_extra)}
    arms, design = {}, {"todays_pick": pick, "T_rule": t_rule, "arms": {}}
    for cname, (circ, ghz_q) in base.items():
        for loc, (ref, extra) in refs.items():
            native = (cname == "chain" and loc == "Q") or (cname == "agent1" and loc == "A")
            if native:
                new, new_q = circ, ghz_q
            else:
                if loc == "T" and extra is not None:
                    # mid-chip fallback: closest embedding to MID_QUBIT (reference set is one qubit)
                    m = best_embedding(circ, ghz_q, target, ref, key_extra=extra, radius=8)
                else:
                    m = best_embedding(circ, ghz_q, target, ref)
                new, new_q = remap(circ, m, target), [m[q] for q in ghz_q]
            name = f"{cname}@{loc}"
            arms[name] = (new, new_q)
            design["arms"][name] = {"circuit": cname, "location": loc, "native": native, "qubits": new_q,
                                    "touched": touched(new),
                                    "overlap_with_reference": len(set(new_q) & set(ref)),
                                    **redo.validate(new, new_q, target)}
            if design["arms"][name]["ideal_fidelity"] < 0.999:
                raise RuntimeError(f"{name}: ideal fidelity {design['arms'][name]['ideal_fidelity']}")
    return arms, design


def measurement_circuits(arms: dict) -> list[tuple[str, int, QuantumCircuit]]:
    sets = ghz.settings(N)
    return [(name, s, ghz.append_measurement(circ, qubits, phi, native=True))
            for s, (_, phi) in enumerate(sets) for name, (circ, qubits) in arms.items()]


def load_arms(backend_name: str) -> tuple[dict, dict]:
    """The frozen arms written by `design` (so later steps never re-pick qubits)."""
    d = outdir(backend_name)
    design = json.loads((d / "design.json").read_text())
    with open(d / "arms.qpy", "rb") as f:
        circs = qpy.load(f)
    arms = {name: (c, design["arms"][name]["qubits"]) for name, c in zip(design["order"], circs, strict=True)}
    return arms, design


# ----------------------------------------------------------------- steps


def design_step(backend_name: str) -> None:
    backend, _ = redo.get_backend(backend_name)
    target = backend.target
    d = outdir(backend_name)
    (d / "target.pkl").write_bytes(pickle.dumps(target))
    cal = redo.calibration_table(target)
    snapshot = datetime.now(UTC).isoformat(timespec="seconds")
    (d / "calibration.json").write_text(json.dumps({"snapshot": snapshot, **cal}, indent=0))
    arms, design = build_arms(target)
    design.update({"backend": backend_name, "snapshot": snapshot, "order": list(arms)})
    with open(d / "arms.qpy", "wb") as f:
        qpy.dump([c for c, _ in arms.values()], f)
    from qwb.qpu import estimate_sampler_seconds
    circs = measurement_circuits(arms)
    design["circuits_per_job"] = len(circs)
    design["estimate_seconds_per_job"] = round(estimate_sampler_seconds([c for _, _, c in circs], SHOTS, backend), 2)
    (d / "design.json").write_text(json.dumps(design, indent=1))
    for name, a in design["arms"].items():
        print(f"{name:10s} qubits {a['qubits']} 2q={a['two_qubit_gates']} dur={a['duration_us']}us "
              f"overlap={a['overlap_with_reference']} ideal={a['ideal_fidelity']}")
    print(f"T: {design['T_rule']}; today's pick {design['todays_pick']}")
    print(f"{len(circs)} circuits per job; estimate {design['estimate_seconds_per_job']} s per job")


def esp(circ: QuantumCircuit, qubits: list[int], target) -> float:
    """Estimated success probability from the snapshot: product of (1 - error) over gates and readouts."""
    p = 1.0
    for inst in circ.data:
        name = inst.operation.name
        if name in ("barrier", "delay"):
            continue
        qs = tuple(circ.find_bit(q).index for q in inst.qubits)
        props = target[name].get(qs) if name in target else None
        if props is not None and props.error is not None:
            p *= 1 - props.error
    for q in qubits:
        props = target["measure"].get((q,))
        if props is not None and props.error is not None:
            p *= 1 - props.error
    return p


def predict_step(backend_name: str, shots: int) -> None:
    from qiskit_aer import AerSimulator
    backend, _ = redo.get_backend(backend_name)
    d = outdir(backend_name)
    target = pickle.loads((d / "target.pkl").read_bytes())
    arms, design = load_arms(backend_name)
    circs = measurement_circuits(arms)
    out = {"backend": backend_name, "snapshot": design["snapshot"], "shots": shots, "arms": {}}
    sims = {"ideal": AerSimulator(), "noisy": AerSimulator.from_backend(backend)}
    for label, sim in sims.items():
        t0 = time.perf_counter()
        res = sim.run([c for _, _, c in circs], shots=shots, seed_simulator=7).result()
        counts = {a: [[None] * len(ghz.settings(N))] for a in arms}
        for i, (arm, s, _) in enumerate(circs):
            counts[arm][0][s] = res.get_counts(i)
        summ = redo.analyze_counts(counts)
        for a in arms:
            out["arms"].setdefault(a, {})[f"aer_{label}"] = summ[a]["pooled"]["fidelity"]
        print(f"[{label} Aer {time.perf_counter() - t0:.0f}s] " +
              ", ".join(f"{a}={summ[a]['pooled']['fidelity']:.3f}" for a in arms), flush=True)
    for a, (c, q) in arms.items():
        out["arms"][a]["esp"] = round(esp(c, q, target), 4)
    out["written"] = datetime.now(UTC).isoformat(timespec="seconds")
    (d / "predictions.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["arms"], indent=1))


def run_step(backend_name: str, repeats: int, budget: float, reserve: float, force: bool = False) -> None:
    from qwb.qpu import BudgetGuard, account_usage_seconds, capped_sampler, estimate_sampler_seconds
    backend, svc = redo.get_backend(backend_name)
    if svc is None:
        raise SystemExit("run needs a live backend")
    d = outdir(backend_name)
    if not (d / "predictions.json").exists():
        raise SystemExit("run `predict` first: predictions are recorded before hardware")
    arms, _ = load_arms(backend_name)
    pred = json.loads((d / "predictions.json").read_text())["arms"]
    weak = {a: v["aer_noisy"] for a, v in pred.items() if v["aer_noisy"] < MIN_PREDICTED}
    if weak and not force:
        raise SystemExit(f"arms predicted below {MIN_PREDICTED} on today's noise model: {weak}. A broken qubit or "
                         "coupler would dominate the comparison; check calibration.json before spending QPU time.")
    target = backend.target
    for c, q in arms.values():  # the live target must still accept every frozen arm
        redo.validate(c, q, target)
    circs = measurement_circuits(arms)
    est = estimate_sampler_seconds([c for _, _, c in circs], SHOTS, backend)
    guard = BudgetGuard(budget_seconds=budget, reserve_seconds=reserve, max_job_seconds=60.0,
                        account_usage=lambda: account_usage_seconds(svc))
    raw_path = d / "hardware-raw.json"
    raw = json.loads(raw_path.read_text()) if raw_path.exists() else {"jobs": []}
    raw.update({"backend": backend_name, "arms": list(arms), "shots": SHOTS,
                "settings": [list(s) for s in ghz.settings(N)]})
    for r in range(len(raw["jobs"]), repeats):
        usage = svc.usage()
        print(f"IBM allowance before repeat {r}: used {usage.get('usage_consumed_seconds')}s, "
              f"remaining {usage.get('usage_remaining_seconds')}s; guard remaining {guard.remaining():.1f}s; "
              f"estimate {est:.1f}s cap {guard.cap_for(est)}s", flush=True)
        status = backend.status()
        print(f"{backend_name}: operational={status.operational} pending_jobs={status.pending_jobs}", flush=True)

        def submit(max_execution_time: int, _r=r):
            job = capped_sampler(backend, max_execution_time).run([c for _, _, c in circs], shots=SHOTS)
            print(f"submitted repeat {_r}: job {job.job_id()} ({len(circs)} circuits, cap {max_execution_time}s)",
                  flush=True)
            return job

        qr = guard.run(experiment="e11", run=f"crossover-ghz12-rep{r}-{backend_name}", estimate_seconds=est,
                       submit=submit, backend=backend_name)
        counts = [pub.data.meas.get_counts() for pub in qr.result]
        raw["jobs"].append({"repeat": r, "job_id": qr.job_id, "qpu_seconds": qr.qpu_seconds,
                            "cap_seconds": qr.cap_seconds, "estimate_seconds": est,
                            "finished": datetime.now(UTC).isoformat(timespec="seconds"),
                            "order": [[a, s] for a, s, _ in circs], "counts": counts})
        raw_path.write_text(json.dumps(raw))
        print(f"repeat {r}: job {qr.job_id} used {qr.qpu_seconds:.2f}s (estimate {est:.1f}s)", flush=True)
    analyze_step(backend_name)


def _se(p: dict) -> float:
    lo, hi = p["fidelity_ci95"]
    return (hi - lo) / 3.92


def effects(summary: dict) -> dict:
    """Location effects (same circuit, two places) and circuit effects (same place, two circuits)."""
    out = {}

    def diff(a, b):
        pa, pb = summary[a]["pooled"], summary[b]["pooled"]
        dlt = pa["fidelity"] - pb["fidelity"]
        se = math.hypot(_se(pa), _se(pb))
        return {"diff": round(dlt, 4), "ci95": [round(dlt - 1.96 * se, 4), round(dlt + 1.96 * se, 4)]}

    for c in CIRCUITS:
        out[f"{c}: Q - A"] = diff(f"{c}@Q", f"{c}@A")
        out[f"{c}: Q - T"] = diff(f"{c}@Q", f"{c}@T")
        out[f"{c}: T - A"] = diff(f"{c}@T", f"{c}@A")
    for loc in LOCATIONS:
        out[f"@{loc}: chain - agent1"] = diff(f"chain@{loc}", f"agent1@{loc}")
    return out


def spearman(x: list[float], y: list[float]) -> float:
    rx_ = np.argsort(np.argsort(x))
    ry_ = np.argsort(np.argsort(y))
    return float(np.corrcoef(rx_, ry_)[0, 1])


def analyze_step(backend_name: str) -> None:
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
    summary = redo.analyze_counts(counts)
    eff = effects(summary)
    payload = {"backend": backend_name,
               "jobs": [{k: j[k] for k in ("repeat", "job_id", "qpu_seconds", "cap_seconds", "estimate_seconds",
                                           "finished")} for j in raw["jobs"]],
               "qpu_seconds_total": round(sum(j["qpu_seconds"] for j in raw["jobs"]), 3),
               "fidelity": summary, "effects": eff}
    pred_path = d / "predictions.json"
    if pred_path.exists():
        pred = json.loads(pred_path.read_text())["arms"]
        arms = raw["arms"]
        hw = [summary[a]["pooled"]["fidelity"] for a in arms]
        payload["prediction_rank_corr"] = {
            k: round(spearman([pred[a][k] for a in arms], hw), 3) for k in ("aer_noisy", "esp")}
    (d / "hardware-summary.json").write_text(json.dumps(payload, indent=1))
    print(redo.table(summary))
    print("\n| Comparison | Difference | 95% CI |\n|---|---:|---|")
    for k, v in eff.items():
        print(f"| {k} | {v['diff']:+.3f} | {v['ci95'][0]:+.3f} to {v['ci95'][1]:+.3f} |")
    if "prediction_rank_corr" in payload:
        print(f"Spearman rank correlation of predictions with hardware: {payload['prediction_rank_corr']}")
    print(f"QPU seconds measured: {payload['qpu_seconds_total']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("design", "predict", "run", "analyze"))
    ap.add_argument("--backend", required=True, help="ibm_fez, or fake_fez for an offline dry run")
    ap.add_argument("--shots", type=int, default=SHOTS, help="prediction shots")
    ap.add_argument("--repeats", type=int, default=REPEATS)
    ap.add_argument("--budget", type=float, required=False, default=None,
                    help="total QPU seconds the guard may count in the 28-day window")
    ap.add_argument("--reserve", type=float, default=0.0)
    ap.add_argument("--force", action="store_true", help="run even if an arm is predicted below MIN_PREDICTED")
    a = ap.parse_args()
    if a.step == "design":
        design_step(a.backend)
    elif a.step == "predict":
        predict_step(a.backend, a.shots)
    elif a.step == "run":
        if a.budget is None:
            raise SystemExit("--budget is required for run")
        run_step(a.backend, a.repeats, a.budget, a.reserve, a.force)
    else:
        analyze_step(a.backend)


if __name__ == "__main__":
    main()
