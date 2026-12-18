```python
"""12-qubit GHZ on a heavy-hex device: choose the tree of couplers that
minimises (weighted) summed CZ error plus per-qubit readout/decoherence cost,
then build a hand-written native-gate fan-out circuit with minimal depth."""
import math
import time

from qiskit import QuantumCircuit

N_GHZ = 12
W_CZ = 5.0        # earlier hardware runs: ~0.05 fidelity lost per 0.01 summed CZ error
W_NODE = 1.0      # readout error + idle decoherence, roughly 1:1 in fidelity
W_DEPTH = 0.004   # small penalty per CZ layer
TAU = 0.5e-6      # rough circuit duration used for the decoherence term (s)
TIME_BUDGET = 150.0


def _err(target, name, qargs):
    try:
        props = target[name][qargs]
    except Exception:
        return None
    if props is None:
        return None
    return props.error


def _collect(target):
    n = target.num_qubits
    qprops = getattr(target, "qubit_properties", None)

    node_cost = {}
    for q in range(n):
        ro = _err(target, "measure", (q,))
        sxe = _err(target, "sx", (q,))
        if ro is None or sxe is None or ro >= 0.5 or sxe >= 0.05:
            continue
        t1 = t2 = 100e-6
        if qprops is not None:
            qp = qprops[q]
            if qp is None:
                continue
            t1 = getattr(qp, "t1", None)
            t2 = getattr(qp, "t2", None)
            if t1 is None or t2 is None or t1 <= 0 or t2 <= 0:
                continue
        node_cost[q] = ro + 2.0 * sxe + TAU / t2 + 0.5 * TAU / t1

    w = {}
    direction = {}
    for qargs, props in target["cz"].items():
        if qargs is None or len(qargs) != 2:
            continue
        a, b = qargs
        if a not in node_cost or b not in node_cost:
            continue
        e = None if props is None else props.error
        if e is None or e >= 0.3:
            continue
        key = (min(a, b), max(a, b))
        if key not in w or e < w[key]:
            w[key] = e
            direction[key] = (a, b)

    adj = {q: set() for q in node_cost}
    for (a, b) in w:
        adj[a].add(b)
        adj[b].add(a)
    return node_cost, w, direction, adj


def _mst(S, w, adj):
    """Minimum spanning tree of the subgraph induced by S (None if disconnected)."""
    edges = []
    for a in S:
        for b in adj[a]:
            if a < b and b in S:
                edges.append((w[(a, b)], a, b))
    edges.sort()
    parent = {q: q for q in S}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    total = 0.0
    chosen = []
    for e, a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
            total += e
            chosen.append((a, b))
    if len(chosen) != len(S) - 1:
        return None
    return total, chosen


def _schedule(tree_edges, nodes):
    """Best root and child ordering: returns (depth, root, layers)."""
    tadj = {q: [] for q in nodes}
    for a, b in tree_edges:
        tadj[a].append(b)
        tadj[b].append(a)

    def btime(v, par, order):
        kids = []
        for c in tadj[v]:
            if c != par:
                kids.append((btime(c, v, order), c))
        kids.sort(key=lambda x: (-x[0], x[1]))
        order[v] = [c for _, c in kids]
        best = 0
        for i, (bc, _) in enumerate(kids, 1):
            best = max(best, i + bc)
        return best

    best = None
    for r in sorted(nodes):
        order = {}
        d = btime(r, None, order)
        if best is None or d < best[0]:
            best = (d, r, order)
    depth, root, order = best

    layers = {}

    def assign(v, t):
        for i, c in enumerate(order[v], 1):
            layers.setdefault(t + i, []).append((v, c))
            assign(c, t + i)

    assign(root, 0)
    return depth, root, [layers[k] for k in sorted(layers)]


def _choose(target):
    t0 = time.time()
    node_cost, w, direction, adj = _collect(target)
    cache = {}

    def cost(S):
        fs = frozenset(S)
        if fs in cache:
            return cache[fs]
        m = _mst(fs, w, adj)
        c = math.inf if m is None else W_CZ * m[0] + W_NODE * sum(node_cost[q] for q in fs)
        cache[fs] = c
        return c

    def grow(seed):
        S = {seed}
        while len(S) < N_GHZ:
            best = None
            for x in S:
                for u in adj[x]:
                    if u in S:
                        continue
                    c = W_CZ * w[(min(x, u), max(x, u))] + W_NODE * node_cost[u]
                    if best is None or c < best[0]:
                        best = (c, u)
            if best is None:
                return None
            S.add(best[1])
        return frozenset(S)

    def improve(S):
        cur = cost(S)
        while time.time() - t0 < TIME_BUDGET:
            best = None
            for v in S:
                R = S - {v}
                if _mst(R, w, adj) is None:
                    continue
                bnd = set()
                for x in R:
                    bnd |= adj[x]
                bnd -= S
                for u in bnd:
                    T = R | {u}
                    c = cost(T)
                    if best is None or c < best[0]:
                        best = (c, T)
            if best is None or best[0] >= cur - 1e-12:
                break
            cur, S = best
        return S

    starts = set()
    for seed in sorted(node_cost):
        S = grow(seed)
        if S is not None and cost(S) < math.inf:
            starts.add(S)
    if not starts:
        raise RuntimeError("no connected 12-qubit region found")

    finals = set()
    for S in sorted(starts, key=cost):
        if time.time() - t0 > TIME_BUDGET:
            finals.add(S)
            continue
        finals.add(improve(S))

    best = None
    for S in finals:
        c = cost(S)
        if c == math.inf:
            continue
        _, edges = _mst(S, w, adj)
        depth, root, layers = _schedule(edges, S)
        score = c + W_DEPTH * depth
        if best is None or score < best[0]:
            best = (score, S, root, layers)
    _, S, root, layers = best
    return S, root, layers, direction


def _h(qc, q):
    qc.rz(math.pi / 2, q)
    qc.sx(q)
    qc.rz(math.pi / 2, q)


def build(target):
    S, root, layers, direction = _choose(target)
    ghz = sorted(S)
    qc = QuantumCircuit(target.num_qubits)

    _h(qc, root)
    for i, layer in enumerate(layers):
        if i > 0:
            # keep not-yet-entangled targets in |0> until their own layer
            qc.barrier(*ghz)
        for ctrl, tgt in layer:
            _h(qc, tgt)
            a, b = direction[(min(ctrl, tgt), max(ctrl, tgt))]
            qc.cz(a, b)
            _h(qc, tgt)
    return qc, ghz
```