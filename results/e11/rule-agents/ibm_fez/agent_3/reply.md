```python
import math

from qiskit import QuantumCircuit

N_GHZ = 12
BEAM = 3000
W_CZ = 5.0        # fidelity lost per unit of summed CZ error (earlier hardware finding)
W_RO = 1.0        # fidelity lost per unit of summed readout error
IDLE_S = 0.6e-6   # rough time a qubit spends waiting inside the GHZ state


def _err(props):
    if props is None:
        return None
    e = getattr(props, "error", None)
    if e is None or (isinstance(e, float) and math.isnan(e)):
        return None
    return float(e)


def _node_costs(target):
    n = target.num_qubits
    qprops = target.qubit_properties
    costs = {}
    for q in range(n):
        try:
            ro = _err(target["measure"][(q,)])
            sx = _err(target["sx"][(q,)])
        except Exception:
            continue
        if ro is None or sx is None or ro > 0.15 or sx > 0.01:
            continue
        t2 = None
        if qprops is not None and qprops[q] is not None:
            t2 = getattr(qprops[q], "t2", None)
            if t2 is None or (isinstance(t2, float) and math.isnan(t2)):
                t2 = getattr(qprops[q], "t1", None)
        if t2 is None or (isinstance(t2, float) and math.isnan(t2)) or t2 <= 0:
            continue
        costs[q] = W_RO * ro + 0.5 * IDLE_S / t2 + 4 * W_CZ * sx * 0.2
    return costs


def _edges(target, node_cost):
    edges = {}   # (min, max) -> (error, (a, b) direction present in target)
    for qargs, props in target["cz"].items():
        if qargs is None or len(qargs) != 2:
            continue
        a, b = qargs
        if a not in node_cost or b not in node_cost:
            continue
        e = _err(props)
        if e is None or e > 0.05:
            continue
        key = (min(a, b), max(a, b))
        if key not in edges or e < edges[key][0]:
            edges[key] = (e, (a, b))
    return edges


def _best_tree(node_cost, edges):
    adj = {}
    for (a, b), (e, _) in edges.items():
        adj.setdefault(a, []).append((b, e))
        adj.setdefault(b, []).append((a, e))

    # beam search over connected subtrees
    states = {}
    for q in node_cost:
        if q in adj:
            states[frozenset()if False else (frozenset([q]), frozenset())] = node_cost[q]
    best = None
    for _ in range(N_GHZ - 1):
        new = {}
        for (nodes, es), c in states.items():
            for u in nodes:
                for v, e in adj[u]:
                    if v in nodes:
                        continue
                    key = (nodes | {v}, es | {(min(u, v), max(u, v))})
                    nc = c + W_CZ * e + node_cost[v]
                    if key not in new or nc < new[key]:
                        new[key] = nc
        if not new:
            break
        ranked = sorted(new.items(), key=lambda kv: kv[1])[:BEAM]
        states = dict(ranked)
    for (nodes, es), c in states.items():
        if len(nodes) == N_GHZ and (best is None or c < best[0]):
            best = (c, nodes, es)
    if best is None:
        raise RuntimeError("no connected 12-qubit tree found")
    return sorted(best[1]), sorted(best[2])


def _schedule(nodes, tree_edges):
    tadj = {q: [] for q in nodes}
    for a, b in tree_edges:
        tadj[a].append(b)
        tadj[b].append(a)

    def height(u, parent):
        hs = sorted((height(v, u) for v in tadj[u] if v != parent), reverse=True)
        return max((i + 1 + h for i, h in enumerate(hs)), default=0)

    root = min(nodes, key=lambda r: (height(r, None), r))

    gates = []   # (layer, parent, child)

    def assign(u, parent, t):
        kids = [v for v in tadj[u] if v != parent]
        kids.sort(key=lambda v: (-height(v, u), v))
        for i, v in enumerate(kids):
            gates.append((t + i + 1, u, v))
            assign(v, u, t + i + 1)

    assign(root, None, 0)
    return root, gates


def _h(qc, q):
    qc.rz(math.pi / 2, q)
    qc.sx(q)
    qc.rz(math.pi / 2, q)


def build(target):
    node_cost = _node_costs(target)
    edges = _edges(target, node_cost)
    nodes, tree_edges = _best_tree(node_cost, edges)
    root, gates = _schedule(nodes, tree_edges)

    qc = QuantumCircuit(target.num_qubits)
    layers = {}
    for t, p, c in gates:
        layers.setdefault(t, []).append((p, c))

    for t in sorted(layers):
        # barrier keeps each target's Hadamard right next to its CZ
        qc.barrier(nodes)
        if t == 1:
            _h(qc, root)
        for p, c in layers[t]:
            _h(qc, c)
        for p, c in layers[t]:
            a, b = edges[(min(p, c), max(p, c))][1]
            qc.cz(a, b)
        for p, c in layers[t]:
            _h(qc, c)

    return qc, list(nodes)
```