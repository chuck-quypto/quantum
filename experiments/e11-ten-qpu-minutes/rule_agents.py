"""E11 rule agents (18 Dec 2026): does an agent told what the hardware rewards out-pick Qiskit?

The crossover found that on ibm_fez the summed calibrated CZ error of the gates a GHZ circuit uses
predicts its hardware fidelity (r = -0.96 over six arms, and the right order on the four 15 Dec
arms it was not fitted on), far better than a noisy simulation or readout and T1 figures. Here
three independent one-shot agents get the 15 Dec prompt plus that finding, and their circuits are
scored offline against:

  qiskit_chain   Qiskit level 3, CX chain from the middle (the 15 and 18 Dec winner's recipe)
  qiskit_tree    Qiskit level 3, doubling tree
  search         a 20-line greedy search: grow a 12-qubit tree from every qubit, always adding
                 the lowest-error CZ edge, keep the tree with the lowest summed error, then lay
                 out the GHZ CNOTs along it (a no-AI baseline for the same rule)

Scores (no QPU): summed CZ error, the 18 Dec linear fit F = a + b * summed CZ error (fitted on the
six crossover arms, so a prediction, not a measurement), ESP, noisy Aer from today's calibration,
two-qubit depth and duration. The only real test is hardware; `crossover.py`-style guarded jobs
can follow if a pick looks worth it (42 QPU seconds remain).

Steps (results under results/e11/rule-agents/<backend>/):
  agents    snapshot target and calibration, ask the agents (counts against the Claude plan)
  score     build, validate and score every arm; writes scores.json
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from qiskit import QuantumCircuit, qpy

sys.path.insert(0, str(Path(__file__).parent))
import crossover
import ghz
import redo

ROOT = redo.ROOT
N = redo.N

RULE = """
What earlier hardware runs on this device found (use it or not, as you judge):
- On ibm_fez on 15 and 18 December 2026, twelve 12-qubit GHZ circuits were measured with exactly \
the protocol above. Their hardware fidelity tracked the SUM of the calibrated two-qubit (CZ) gate \
errors over the gates each circuit used: correlation -0.96, about 0.05 fidelity lost per 0.01 of \
summed CZ error. Circuits whose qubits had the best readout error and T1 did not do better, and a \
noisy simulation built from the calibration ranked the circuits wrongly (it charges far too little \
for two-qubit error).
- The best circuit so far (fidelity 0.76) was a CX chain grown from the middle, 11 two-qubit gates, \
on qubits whose 11 couplers summed to 0.021 CZ error. A GHZ state on 12 qubits needs at least 11 \
two-qubit gates, so choosing which 11 couplers to use is most of the game.
"""


def outdir(backend_name: str) -> Path:
    d = ROOT / "results" / "e11" / "rule-agents" / backend_name
    d.mkdir(parents=True, exist_ok=True)
    return d


def cz_errors(target) -> dict[tuple[int, int], float]:
    twoq = "cz" if "cz" in target else "ecr"
    out = {}
    for (a, b), p in target[twoq].items():
        if p is not None and p.error is not None:
            out[(a, b)] = p.error
    return out


def summed_cz(circ: QuantumCircuit, target) -> float:
    err = cz_errors(target)
    tot = 0.0
    for inst in circ.data:
        if len(inst.qubits) == 2 and inst.operation.name not in ("barrier",):
            t = tuple(circ.find_bit(q).index for q in inst.qubits)
            tot += err.get(t, err.get(t[::-1], 1.0))
    return tot


def twoq_depth(circ: QuantumCircuit) -> int:
    return circ.depth(lambda i: len(i.qubits) == 2 and i.operation.name != "barrier")


# ----------------------------------------------------------------- the no-AI baseline


def greedy_tree(target, n: int = N) -> tuple[list[int], list[tuple[int, int]]]:
    """Lowest summed-error n-qubit tree found by greedy growth from every start qubit."""
    err = cz_errors(target)
    bad = crossover.broken_qubits(target)
    adj: dict[int, dict[int, float]] = {}
    for (a, b), e in err.items():
        if a in bad or b in bad or e >= crossover.BROKEN:
            continue
        adj.setdefault(a, {})[b] = min(e, adj.get(a, {}).get(b, 1.0))
        adj.setdefault(b, {})[a] = min(e, adj.get(b, {}).get(a, 1.0))
    best = (float("inf"), [], [])
    for start in sorted(adj):
        nodes, edges, tot = [start], [], 0.0
        while len(nodes) < n:
            cands = [(adj[u][v], u, v) for u in nodes for v in adj[u] if v not in nodes]
            if not cands:
                break
            e, u, v = min(cands)
            nodes.append(v)
            edges.append((u, v))
            tot += e
        if len(nodes) == n and tot < best[0]:
            best = (tot, nodes, edges)
    return best[1], best[2]


def tree_circuit(target, nodes: list[int], edges: list[tuple[int, int]]) -> tuple[QuantumCircuit, list[int]]:
    """GHZ along a given tree, rooted at its centre (shallowest), compiled at level 1 on fixed qubits."""
    import rustworkx as rx
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
    g = rx.PyGraph()
    idx = {q: g.add_node(q) for q in nodes}
    for u, v in edges:
        g.add_edge(idx[u], idx[v], None)
    ecc = {q: max(rx.dijkstra_shortest_path_lengths(g, idx[q], lambda _: 1.0).values()) for q in nodes}
    root = min(nodes, key=lambda q: (ecc[q], q))
    order = [root] + [q for q in nodes if q != root]
    pos = {q: i for i, q in enumerate(order)}
    logical = QuantumCircuit(N)
    logical.h(0)
    # breadth-first from the root, so CNOT layers overlap
    seen, frontier = {root}, [root]
    while frontier:
        nxt = []
        for u in frontier:
            for v in g.neighbors(idx[u]):
                q = g[v]
                if q not in seen:
                    logical.cx(pos[u], pos[q])
                    seen.add(q)
                    nxt.append(q)
        frontier = nxt
    pm = generate_preset_pass_manager(optimization_level=1, target=target, initial_layout=order,
                                      seed_transpiler=redo.SEED_TRANSPILER, routing_method="none")
    tc = pm.run(logical)
    layout = tc.layout.final_index_layout()
    return tc, [int(layout[i]) for i in range(N)]


# ----------------------------------------------------------------- steps


def agents_step(backend_name: str, attempts: int, model: str | None) -> None:
    import qiskit

    from qwb.agents import run_agent
    from qwb.ledger import Entry, Ledger
    backend, _ = redo.get_backend(backend_name)
    target = backend.target
    d = outdir(backend_name)
    (d / "target.pkl").write_bytes(pickle.dumps(target))
    cal = redo.calibration_table(target)
    snapshot = datetime.now(UTC).isoformat(timespec="seconds")
    (d / "calibration.json").write_text(json.dumps({"snapshot": snapshot, **cal}, indent=0))
    prompt = redo.AGENT_PROMPT.format(
        backend=backend_name, num_qubits=target.num_qubits,
        ops=", ".join(sorted(o for o in target.operation_names if o in redo.ALLOWED_OPS - {"barrier", "delay"})),
        cap_s=60, qiskit_version=qiskit.__version__, snapshot=snapshot, calibration=redo.calibration_text(cal))
    marker = "Current calibration of"
    prompt = prompt.replace(marker, RULE.strip() + "\n\n" + marker, 1)
    (d / "agent_prompt.txt").write_text(prompt)
    ledger = Ledger()
    for k in range(1, attempts + 1):
        wd = d / f"agent_{k}"
        wd.mkdir(exist_ok=True)
        res = run_agent(prompt, wd, setup="bare", model=model, timeout=1200)
        (wd / "solution.py").write_text(res.code or "")
        (wd / "reply.md").write_text(res.text)
        (wd / "usage.json").write_text(json.dumps({**res.usage, "seconds": res.seconds, "error": res.error}))
        ledger.add(Entry(experiment="e11", run=f"rule-agent-{k}-{backend_name}",
                         model=",".join(res.usage.get("models", [])) or (model or "claude:default"),
                         tokens_in=res.usage.get("tokens_in", 0), tokens_out=res.usage.get("tokens_out", 0),
                         usd=res.usage.get("usd", 0.0), wall_seconds=res.seconds, note="bare, one reply, with CZ rule"))
        print(f"agent {k}: {res.seconds:.0f}s ${res.usage.get('usd', 0):.2f} code={'yes' if res.code else 'NO'} "
              f"err={res.error}", flush=True)


def fit_line() -> tuple[float, float]:
    """F = a + b * summed CZ error, fitted on the six 18 Dec crossover arms."""
    d = ROOT / "results" / "e11" / "crossover" / "ibm_fez"
    cal = json.loads((d / "calibration.json").read_text())
    err = {(e["a"], e["b"]): e["err"] for e in cal["edges"]}
    design = json.loads((d / "design.json").read_text())
    summ = json.loads((d / "hardware-summary.json").read_text())["fidelity"]
    with open(d / "arms.qpy", "rb") as f:
        circs = dict(zip(design["order"], qpy.load(f), strict=True))
    xs, ys = [], []
    for name, c in circs.items():
        s = 0.0
        for inst in c.data:
            if len(inst.qubits) == 2:
                t = tuple(c.find_bit(q).index for q in inst.qubits)
                s += err.get(t, err.get(t[::-1]))
        xs.append(s)
        ys.append(summ[name]["pooled"]["fidelity"])
    b, a = np.polyfit(xs, ys, 1)
    return float(a), float(b)


def score_step(backend_name: str, shots: int, sim: bool) -> None:
    d = outdir(backend_name)
    target = pickle.loads((d / "target.pkl").read_bytes())
    arms: dict[str, tuple[QuantumCircuit, list[int]]] = {}
    report: dict[str, dict] = {}
    arms["qiskit_chain"] = redo.scripted_arm(ghz.ghz_linear_mid, target)
    arms["qiskit_tree"] = redo.scripted_arm(ghz.ghz_tree, target)
    nodes, edges = greedy_tree(target)
    arms["search"] = tree_circuit(target, nodes, edges)
    for sol in sorted(d.glob("agent_*/solution.py")):
        name = sol.parent.name
        cache, cache_q = sol.parent / "circuit.qpy", sol.parent / "qubits.json"
        try:
            if cache.exists() and cache_q.exists():
                with open(cache, "rb") as f:
                    circ = qpy.load(f)[0]
                q = json.loads(cache_q.read_text())
            else:
                circ, q = redo.build_agent_circuit(sol, d / "target.pkl")
                with open(cache, "wb") as f:
                    qpy.dump(circ, f)
                cache_q.write_text(json.dumps(q))
            arms[name] = (circ, q)
        except Exception as err:  # noqa: BLE001  a failed attempt is a result
            report[name] = {"valid": False, "error": f"{type(err).__name__}: {err}"[:2000]}
    a, b = fit_line()
    for name, (circ, q) in list(arms.items()):
        try:
            v = redo.validate(circ, q, target)
            if v["ideal_fidelity"] < 0.999:
                raise ValueError(f"ideal fidelity {v['ideal_fidelity']}")
        except Exception as err:  # noqa: BLE001
            report[name] = {"valid": False, "error": f"{type(err).__name__}: {err}"[:2000]}
            del arms[name]
            continue
        s = summed_cz(circ, target)
        report[name] = {"valid": True, "qubits": q, **v, "summed_cz_error": round(s, 5),
                        "predicted_F_from_fit": round(a + b * s, 3), "esp": round(crossover.esp(circ, q, target), 4),
                        "twoq_depth": twoq_depth(circ)}
    if sim:
        from qiskit_aer import AerSimulator
        backend, _ = redo.get_backend(backend_name)
        noisy = AerSimulator.from_backend(backend)
        circs = [(name, s, ghz.append_measurement(c, q, phi, native=True))
                 for s, (_, phi) in enumerate(ghz.settings(N)) for name, (c, q) in arms.items()]
        t0 = time.perf_counter()
        res = noisy.run([c for _, _, c in circs], shots=shots, seed_simulator=7).result()
        counts = {n: [[None] * len(ghz.settings(N))] for n in arms}
        for i, (n, s, _) in enumerate(circs):
            counts[n][0][s] = res.get_counts(i)
        summ = redo.analyze_counts(counts)
        for n in arms:
            report[n]["aer_noisy"] = summ[n]["pooled"]["fidelity"]
        print(f"noisy Aer {time.perf_counter() - t0:.0f}s", flush=True)
    out = {"backend": backend_name, "snapshot": json.loads((d / "calibration.json").read_text())["snapshot"],
           "fit": {"a": round(a, 4), "b": round(b, 3), "on": "18 Dec crossover, 6 arms"},
           "search_tree": {"nodes": nodes, "edges": edges}, "arms": report,
           "written": datetime.now(UTC).isoformat(timespec="seconds")}
    (d / "scores.json").write_text(json.dumps(out, indent=1))
    print("| Arm | Qubits | Summed CZ error | Predicted F (fit) | ESP | Noisy Aer | 2q gates | 2q depth | us |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for n, r in sorted(report.items(), key=lambda kv: kv[1].get("summed_cz_error", 9)):
        if not r["valid"]:
            print(f"| {n} | invalid: {r['error'][:80]} |")
            continue
        print(f"| {n} | {min(r['qubits'])}..{max(r['qubits'])} | {r['summed_cz_error']:.4f} | "
              f"{r['predicted_F_from_fit']:.3f} | {r['esp']:.3f} | {r.get('aer_noisy', float('nan')):.3f} | "
              f"{r['two_qubit_gates']} | {r['twoq_depth']} | {r['duration_us']} |")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("agents", "score"))
    ap.add_argument("--backend", required=True)
    ap.add_argument("--attempts", type=int, default=3)
    ap.add_argument("--model", default=None)
    ap.add_argument("--shots", type=int, default=redo.SHOTS)
    ap.add_argument("--no-sim", action="store_true")
    a = ap.parse_args()
    if a.step == "agents":
        agents_step(a.backend, a.attempts, a.model)
    else:
        score_step(a.backend, a.shots, not a.no_sim)


if __name__ == "__main__":
    main()
