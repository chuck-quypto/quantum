```python
import math

from qiskit import QuantumCircuit

N_GHZ = 12
IDLE_T = 0.5e-6  # rough time (s) a qubit spends in superposition before readout


def _calibration(target):
    n = target.num_qubits
    names = set(target.operation_names)

    def err(op, qargs):
        if op not in names:
            return 0.0
        try:
            props = target[op].get(qargs)
        except Exception:
            return None
        if props is None:
            return 0.0
        e = getattr(props, "error", None)
        return 0.0 if e is None else e

    def supported(op, qargs):
        try:
            return op in names and qargs in target[op]
        except Exception:
            return False

    qprops = getattr(target, "qubit_properties", None)
    node_cost = {}
    for q in range(n):
        if not (supported("sx", (q,)) and supported("rz", (q,))):
            continue
        ro = err("measure", (q,))
        sx = err("sx", (q,))
        if ro is None or sx is None or ro >= 0.3 or sx >= 0.1:
            continue
        t1 = t2 = None
        if qprops is not None and q < len(qprops) and qprops[q] is not None:
            t1 = getattr(qprops[q], "t1", None)
            t2 = getattr(qprops[q], "t2", None)
            if t1 is None or t2 is None or t1 <= 0 or t2 <= 0:
                continue
        cost = ro + 3.0 * sx
        if t1 and t2:
            cost += IDLE_T * (0.5 / t1 + 0.5 / t2)
        node_cost[q] = cost

    edge_cost = {}
    if "cz" in names:
        for qargs, props in target["cz"].items():
            if qargs is None or len(qargs) != 2:
                continue
            a, b = qargs
            if a not in node_cost or b not in node_cost:
                continue
            e = 0.0 if props is None or props.error is None else props.error
            if e >= 0.3:
                continue
            key = (min(a, b), max(a, b))
            if key not in edge_cost or e < edge_cost[key]:
                edge_cost[key] = e
    adj = {q: set() for q in node_cost}
    for a, b in edge_cost:
        adj[a].add(b)
        adj[b].add(a)
    return node_cost, edge_cost, adj


def _mst(nodes, edge_cost, adj):
    """Kruskal on the induced subgraph. Returns (cost, edges) or (inf, None)."""
    nodes = set(nodes)
    edges = []
    for a in nodes:
        for b in adj[a]:
            if b in nodes and a < b:
                edges.append((edge_cost[(a, b)], a, b))
    edges.sort()
    parent = {q: q for q in nodes}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    total = 0.0
    chosen = []
    for c, a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
            total += c
            chosen.append((a, b))
    if len(chosen) != len(nodes) - 1:
        return math.inf, None
    return total, chosen


def _score(nodes, node_cost, edge_cost, adj):
    c, _ = _mst(nodes, edge_cost, adj)
    if c == math.inf:
        return math.inf
    return c + sum(node_cost[q] for q in nodes)


def _greedy(seed, node_cost, edge_cost, adj):
    s = {seed}
    while len(s) < N_GHZ:
        best = None
        for a in s:
            for b in adj[a]:
                if b in s:
                    continue
                c = node_cost[b] + edge_cost[(min(a, b), max(a, b))]
                if best is None or c < best[0]:
                    best = (c, b)
        if best is None:
            return None
        s.add(best[1])
    return s


def _local_search(s, node_cost, edge_cost, adj):
    s = set(s)
    cur = _score(s, node_cost, edge_cost, adj)
    for _ in range(200):
        best = None
        for r in list(s):
            rest = s - {r}
            cands = set()
            for a in rest:
                cands |= adj[a]
            cands -= s
            for v in cands:
                t = rest | {v}
                sc = _score(t, node_cost, edge_cost, adj)
                if sc < cur - 1e-12 and (best is None or sc < best[0]):
                    best = (sc, t)
        if best is None:
            break
        cur, s = best
    return cur, s


def _schedule(root, tree_adj):
    """Layers of (parent, child) pairs; each qubit does one CZ per layer."""
    children = {}
    order = [root]
    seen = {root}
    for v in order:
        children[v] = [w for w in tree_adj[v] if w not in seen]
        for w in children[v]:
            seen.add(w)
            order.append(w)
    btime = {}
    for v in reversed(order):
        ch = sorted(children[v], key=lambda w: -btime[w])
        children[v] = ch
        btime[v] = max([i + 1 + btime[w] for i, w in enumerate(ch)], default=0)
    layers = []
    active = [root]
    ptr = {v: 0 for v in order}
    done_time = {root: 0}
    while len(done_time) < len(order):
        layer = []
        for v in list(active):
            if ptr[v] < len(children[v]):
                w = children[v][ptr[v]]
                ptr[v] += 1
                layer.append((v, w))
        for _, w in layer:
            active.append(w)
            done_time[w] = len(layers) + 1
        layers.append(layer)
    depth = len(layers)
    idle = sum(depth - t for t in done_time.values())
    return depth, idle, layers


def build(target):
    node_cost, edge_cost, adj = _calibration(target)

    starts = []
    for seed in node_cost:
        s = _greedy(seed, node_cost, edge_cost, adj)
        if s is not None:
            starts.append((_score(s, node_cost, edge_cost, adj), sorted(s)))
    starts.sort()
    uniq = []
    for sc, s in starts:
        if all(s != u for u in uniq):
            uniq.append(s)
    best = None
    for s in uniq[:40]:
        sc, t = _local_search(s, node_cost, edge_cost, adj)
        if best is None or sc < best[0]:
            best = (sc, t)
    nodes = best[1]

    _, tree_edges = _mst(nodes, edge_cost, adj)
    tree_adj = {q: [] for q in nodes}
    for a, b in tree_edges:
        tree_adj[a].append(b)
        tree_adj[b].append(a)

    plan = None
    for root in sorted(nodes):
        depth, idle, layers = _schedule(root, tree_adj)
        key = (depth, idle)
        if plan is None or key < plan[0]:
            plan = (key, root, layers)
    _, root, layers = plan

    ghz = sorted(nodes)
    qc = QuantumCircuit(target.num_qubits)

    def h(q):
        qc.rz(math.pi / 2, q)
        qc.sx(q)
        qc.rz(math.pi / 2, q)

    cz_pairs = set(target["cz"].keys())
    pending = []
    first = True
    for layer in layers:
        for q in pending:
            h(q)
        if first:
            h(root)
            first = False
        for _, c in layer:
            h(c)
        qc.barrier(ghz)
        for p, c in layer:
            if (p, c) in cz_pairs:
                qc.cz(p, c)
            else:
                qc.cz(c, p)
        qc.barrier(ghz)
        pending = [c for _, c in layer]
    for q in pending:
        h(q)

    return qc, ghz
```