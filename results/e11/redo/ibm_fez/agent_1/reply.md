```python
import math
import random
import time

from qiskit import QuantumCircuit

N_GHZ = 12
INF = float("inf")


def _get(target, name, qargs):
    try:
        return target[name].get(qargs)
    except Exception:
        return None


def _collect(target):
    n = target.num_qubits
    dt = getattr(target, "dt", None)
    if dt:
        unit, unit_name = float(dt), "dt"
        pa = int(getattr(target, "pulse_alignment", 1) or 1)
        gr = int(getattr(target, "granularity", 1) or 1)
        g = pa * gr // math.gcd(pa, gr)
    else:
        unit, unit_name, g = 1e-9, "ns", 1

    def todur(sec, default):
        if sec is None:
            sec = default
        return max(1, int(round(float(sec) / unit)))

    try:
        qprops = target.qubit_properties
    except Exception:
        qprops = None

    usable = set()
    ro, sxe, sxd, xd, xok, t1, t2 = {}, {}, {}, {}, {}, {}, {}
    for q in range(n):
        ps = _get(target, "sx", (q,))
        pm = _get(target, "measure", (q,))
        if ps is None or ps.error is None or ps.error >= 0.01:
            continue
        if pm is None or pm.error is None or pm.error >= 0.15:
            continue
        ro[q] = float(pm.error)
        sxe[q] = float(ps.error)
        sxd[q] = todur(ps.duration, 24e-9)
        px = _get(target, "x", (q,))
        xok[q] = px is not None
        xd[q] = todur(px.duration if px is not None else None, sxd[q] * unit)
        a = b = None
        if qprops is not None and q < len(qprops) and qprops[q] is not None:
            a = getattr(qprops[q], "t1", None)
            b = getattr(qprops[q], "t2", None)
        t1[q] = float(a) if a else 100e-6
        t2[q] = float(b) if b else 40e-6
        usable.add(q)

    adj = {q: {} for q in usable}
    czd = {}
    czdir = set()
    try:
        items = list(target["cz"].items())
    except Exception:
        items = []
    for qargs, p in items:
        if qargs is None or len(qargs) != 2:
            continue
        a, b = int(qargs[0]), int(qargs[1])
        if a not in usable or b not in usable:
            continue
        if p is None or p.error is None or p.error >= 0.05:
            continue
        czdir.add((a, b))
        e = float(p.error)
        d = todur(p.duration, 68e-9)
        if b not in adj[a] or e < adj[a][b]:
            adj[a][b] = e
            adj[b][a] = e
        czd[(a, b)] = max(d, czd.get((a, b), 0))
        czd[(b, a)] = czd[(a, b)]
    return dict(
        n=n, unit=unit, unit_name=unit_name, g=g, usable=usable, ro=ro, sxe=sxe,
        sxd=sxd, xd=xd, xok=xok, t1=t1, t2=t2, adj=adj, czd=czd, czdir=czdir,
    )


def _mst(S, adj):
    S = set(S)
    if not S:
        return INF, None
    start = next(iter(S))
    inset = {start}
    edges = []
    cost = 0.0
    while len(inset) < len(S):
        best = None
        for u in inset:
            for v, w in adj[u].items():
                if v in S and v not in inset and (best is None or w < best[0]):
                    best = (w, u, v)
        if best is None:
            return INF, None
        cost += best[0]
        edges.append((best[1], best[2]))
        inset.add(best[2])
    return cost, edges


def _schedule(tree, root, D):
    """ALAP schedule of the GHZ fan-out tree. Returns (events, T)."""
    sxd, czd = D["sxd"], D["czd"]
    b, kids = {}, {}

    def calc(v, p):
        ch = [c for c in tree[v] if c != p]
        for c in ch:
            calc(c, v)
        ch.sort(key=lambda c: -(sxd[c] + b[c]))
        t = 0
        m = 0
        for c in ch:
            t += czd[(v, c)]
            m = max(m, t + sxd[c] + b[c])
        b[v] = max(t, m)
        kids[v] = ch

    calc(root, None)
    events = []
    T = b[root] + 10 * max(sxd.values()) + 1000

    def assign(v):
        cur = T
        for c in reversed(kids[v]):
            d = czd[(v, c)]
            e = min(cur, T - sxd[c] - b[c])
            s = e - d
            events.append((s - sxd[c], sxd[c], "h", (c,)))
            events.append((s, d, "cz", (v, c)))
            events.append((e, sxd[c], "h", (c,)))
            cur = s
            assign(c)
        return cur

    cur = assign(root)
    events.append((cur - sxd[root], sxd[root], "h", (root,)))
    tmin = min(e[0] for e in events)
    events = [(e[0] - tmin, e[1], e[2], e[3]) for e in events]
    return events, T - tmin


def _timelines(events, qubits):
    tl = {q: [] for q in qubits}
    for s, d, kind, qs in events:
        for q in qs:
            tl[q].append((s, d))
    for q in tl:
        tl[q].sort()
    return tl


def _full_eval(S, D):
    adj = D["adj"]
    mcost, edges = _mst(S, adj)
    if edges is None:
        return None
    tree = {q: [] for q in S}
    for u, v in edges:
        tree[u].append(v)
        tree[v].append(u)
    base = mcost + sum(1.5 * D["ro"][q] + 3 * D["sxe"][q] for q in S)
    best = None
    for root in sorted(S):
        events, T = _schedule(tree, root, D)
        tl = _timelines(events, S)
        idle_cost = 0.0
        for q in S:
            busy = sum(d for _, d in tl[q])
            idle = (T - tl[q][0][0]) - busy
            idle_cost += idle * D["unit"] * (0.5 / D["t2"][q] + 0.25 / D["t1"][q])
        c = base + idle_cost
        if best is None or c < best[0]:
            best = (c, events, T, root)
    return best


def build(target):
    t_start = time.time()
    D = _collect(target)
    adj, usable = D["adj"], D["usable"]
    node = {q: 1.5 * D["ro"][q] + 3 * D["sxe"][q] for q in usable}
    rng = random.Random(1234)

    def cost(S):
        m, _ = _mst(S, adj)
        if m == INF:
            return INF
        return m + sum(node[q] for q in S)

    def grow(start, noise):
        S = {start}
        front = {}
        for v, w in adj[start].items():
            front[v] = w
        while len(S) < N_GHZ:
            if not front:
                return None
            bestv, bests = None, INF
            for v, w in front.items():
                sc = w + node[v]
                if noise:
                    sc *= 1.0 + noise * rng.random()
                if sc < bests:
                    bests, bestv = sc, v
            S.add(bestv)
            del front[bestv]
            for v, w in adj[bestv].items():
                if v not in S:
                    front[v] = min(front.get(v, INF), w)
        return S

    def improve(S):
        S = set(S)
        cur = cost(S)
        while True:
            best = None
            for r in list(S):
                S2 = S - {r}
                m, _ = _mst(S2, adj)
                if m == INF:
                    continue
                base = m + sum(node[q] for q in S2)
                front = {}
                for u in S2:
                    for v, w in adj[u].items():
                        if v not in S2 and v != r:
                            front[v] = min(front.get(v, INF), w)
                for v, w in front.items():
                    c = base + w + node[v]
                    if c < cur - 1e-9 and (best is None or c < best[0]):
                        best = (c, r, v)
            if best is None:
                break
            S.remove(best[1])
            S.add(best[2])
            cur = cost(S)
        return S, cur

    results = {}
    for s in sorted(usable):
        if time.time() - t_start > 60:
            break
        S = grow(s, 0.0)
        if S is None:
            continue
        S, c = improve(S)
        results[frozenset(S)] = c
    ulist = sorted(usable)
    while time.time() - t_start < 25 and ulist:
        S = grow(rng.choice(ulist), 0.8)
        if S is None:
            continue
        S, c = improve(S)
        results[frozenset(S)] = c

    if not results:
        raise RuntimeError("no connected 12-qubit set found")

    ranked = sorted(results.items(), key=lambda kv: kv[1])[:40]
    best = None
    for S, _ in ranked:
        r = _full_eval(set(S), D)
        if r is not None and (best is None or r[0] < best[0]):
            best = r + (set(S),)
    _, events, T, root, S = best

    # ---- emit circuit with a fully explicit timeline ----
    unit, uname, g = D["unit"], D["unit_name"], D["g"]
    qc = QuantumCircuit(D["n"])
    ops = []  # (start, kind, qubits, duration)
    for s, d, kind, qs in events:
        ops.append((s, kind, qs, d))

    tl = _timelines(events, S)
    dd_min = 400e-9
    for q in S:
        ev = tl[q]
        if ev[0][0] > 0:
            ops.append((0, "delay", (q,), ev[0][0]))
        gaps = []
        for i in range(len(ev)):
            end = ev[i][0] + ev[i][1]
            nxt = ev[i + 1][0] if i + 1 < len(ev) else T
            if nxt > end:
                gaps.append((end, nxt - end))
        for st, W in gaps:
            x = D["xd"][q]
            a = W - 2 * x
            if D["xok"][q] and W * unit >= dd_min and a >= 4 * g:
                d1 = (a // 4 // g) * g
                d2 = (a // 2 // g) * g
                d3 = a - d1 - d2
                t = st
                if d1 > 0:
                    ops.append((t, "delay", (q,), d1))
                t += d1
                ops.append((t, "x", (q,), x))
                t += x
                if d2 > 0:
                    ops.append((t, "delay", (q,), d2))
                t += d2
                ops.append((t, "x", (q,), x))
                t += x
                if d3 > 0:
                    ops.append((t, "delay", (q,), d3))
            else:
                ops.append((st, "delay", (q,), W))

    ops = [(o[0], i, o[1], o[2], o[3]) for i, o in enumerate(ops)]
    ops.sort(key=lambda o: (o[0], o[1]))
    for _, _, kind, qs, d in ops:
        if kind == "h":
            q = qs[0]
            qc.rz(math.pi / 2, q)
            qc.sx(q)
            qc.rz(math.pi / 2, q)
        elif kind == "cz":
            a, b = qs
            if (a, b) in D["czdir"]:
                qc.cz(a, b)
            else:
                qc.cz(b, a)
        elif kind == "x":
            qc.x(qs[0])
        elif kind == "delay":
            qc.delay(int(d), qs[0], unit=uname)

    return qc, sorted(int(q) for q in S)
```