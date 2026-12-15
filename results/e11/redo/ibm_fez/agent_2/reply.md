```python
import heapq
import math
import random
import time

from qiskit import QuantumCircuit

N_GHZ = 12
MAX_RELAYS = 6
DD_MIN_SECONDS = 300e-9
INF = float("inf")


def _e(a, b):
    return (a, b) if a < b else (b, a)


class _Data:
    pass


def _data(target):
    D = _Data()
    n = target.num_qubits
    dt, unit = target.dt, "dt"
    if not dt:
        dt, unit = 1e-9, "ns"
    D.n, D.dt, D.unit = n, dt, unit
    g = 1
    for attr in ("granularity", "pulse_alignment"):
        try:
            g = max(g, int(getattr(target, attr, 1) or 1))
        except Exception:
            pass
    D.g = g
    names = set(target.operation_names)
    sxp = target["sx"]
    xp = target["x"] if "x" in names else {}
    mp = target["measure"] if "measure" in names else {}
    qprops = target.qubit_properties

    def dur(p, default):
        d = getattr(p, "duration", None)
        if d is None:
            d = default
        return int(round(d / dt))

    D.ro, D.sxe, D.dsx, D.dx, D.t1, D.t2 = {}, {}, {}, {}, {}, {}
    ok = set()
    for q in range(n):
        p = sxp.get((q,))
        if p is None or p.error is None or p.error >= 0.01:
            continue
        if mp:
            m = mp.get((q,))
            r = m.error if m is not None else None
            if r is None or r >= 0.5:
                continue
        else:
            r = 0.01
        T1 = T2 = 100e-6
        if qprops is not None:
            qq = qprops[q]
            a = getattr(qq, "t1", None)
            b = getattr(qq, "t2", None)
            if b is None or not (b > 0):
                continue
            T2 = b
            T1 = a if a else b
        ok.add(q)
        D.ro[q], D.sxe[q], D.dsx[q] = r, p.error, dur(p, 24e-9)
        D.t1[q], D.t2[q] = T1, T2
        px = xp.get((q,)) if xp else None
        if px is not None:
            D.dx[q] = dur(px, 24e-9)
    D.ok = ok
    D.cze, D.dcz = {}, {}
    D.gadj = {q: set() for q in ok}
    for qargs, p in target["cz"].items():
        if qargs is None or p is None or p.error is None or p.error >= 0.03:
            continue
        a, b = qargs
        if a not in ok or b not in ok:
            continue
        k = _e(a, b)
        D.cze[k] = max(D.cze.get(k, 0.0), p.error)
        D.dcz[k] = max(D.dcz.get(k, 0), dur(p, 68e-9))
        D.gadj[a].add(b)
        D.gadj[b].add(a)
    D.rbase = {q: 4 * D.sxe[q] + 0.3e-6 / D.t2[q] + 0.0015 for q in ok}
    D.mcost = {q: 1.5 * D.ro[q] + 0.35e-6 / D.t2[q] + 3 * D.sxe[q] for q in ok}
    return D


def _plan(D, tadj, members, root):
    parent = {root: None}
    depth = {root: 0}
    order = [root]
    i = 0
    while i < len(order):
        u = order[i]
        i += 1
        for v in sorted(tadj[u]):
            if v not in parent:
                parent[v] = u
                depth[v] = depth[u] + 1
                order.append(v)
    kids = {u: [] for u in order}
    for v in order[1:]:
        kids[parent[v]].append(v)
    need = {}
    for u in reversed(order):
        ch = sorted(kids[u], key=lambda c: -need[c])
        kids[u] = ch
        nd, t = 0, 0
        for c in ch:
            t += D.dcz[_e(u, c)]
            nd = max(nd, t + D.dsx[c] + need[c])
        need[u] = nd
    free = {root: D.dsx[root]}
    ent = {root: 0}
    busy = {}
    ops = []
    cost = 0.0
    for u in order:
        t = free[u]
        for c in kids[u]:
            s = max(t, D.dsx[c])
            k = _e(u, c)
            ops.append((s, 0, u, c))
            t = s + D.dcz[k]
            free[c] = t + D.dsx[c]
            ent[c] = s
            cost += D.cze[k]
        busy[u] = t
    relays = [u for u in order if u not in members]
    endt = {}
    for lev in sorted({depth[r] for r in relays}, reverse=True):
        for r in sorted((r for r in relays if depth[r] == lev),
                        key=lambda r: (busy[r], r)):
            p = parent[r]
            k = _e(p, r)
            s = max(busy[r] + D.dsx[r], busy[p])
            ops.append((s, 1, p, r))
            busy[p] = s + D.dcz[k]
            busy[r] = busy[p] + D.dsx[r]
            endt[r] = busy[r]
            cost += D.cze[k]
    tend = max(busy.values())
    for u in order:
        rate = 1.0 / D.t2[u] + 0.25 / D.t1[u]
        if u in members:
            cost += 1.5 * D.ro[u] + (1 if u == root else 2) * D.sxe[u]
            cost += (tend - ent[u]) * D.dt * rate
        else:
            cost += 4 * D.sxe[u] + (endt[u] - ent[u]) * D.dt * rate
    return cost, ops, tend


def _eval(D, sol):
    members, relays, tadj = sol
    if len(members) != N_GHZ or len(relays) > MAX_RELAYS:
        return INF, None
    best, broot = INF, None
    for r in sorted(members):
        c = _plan(D, tadj, members, r)[0]
        if c < best:
            best, broot = c, r
    return best, broot


def _grow(D, sol, rng, noise, forbid=()):
    members, relays, tadj = sol
    while len(members) < N_GHZ:
        tree = set(tadj)
        dist = {v: 0.0 for v in tree}
        prev = {}
        heap = [(0.0, v) for v in tree]
        heapq.heapify(heap)
        done = set()
        while heap:
            d, u = heapq.heappop(heap)
            if u in done or d > dist[u]:
                continue
            done.add(u)
            pen = 0.0
            if u not in tree:
                pen = D.cze[_e(prev[u], u)] + D.rbase[u]
            for v in D.gadj[u]:
                if v in tree:
                    continue
                nd = d + pen + D.cze[_e(u, v)]
                if nd < dist.get(v, INF):
                    dist[v] = nd
                    prev[v] = u
                    heapq.heappush(heap, (nd, v))
        best, bv = INF, None
        for v in sorted(dist):
            if v in tree or v in forbid:
                continue
            sc = dist[v] + D.mcost[v]
            if noise:
                sc *= 1 + noise * rng.uniform(-1, 1)
            if sc < best:
                best, bv = sc, v
        for x in sorted(relays):
            if x in forbid:
                continue
            sc = D.mcost[x] - (min(D.cze[_e(x, y)] for y in tadj[x]) + D.rbase[x])
            if noise:
                sc *= 1 + noise * rng.uniform(-1, 1)
            if sc < best:
                best, bv = sc, x
        if bv is None:
            return False
        if bv in relays:
            relays.discard(bv)
            members.add(bv)
            continue
        members.add(bv)
        tadj[bv] = set()
        cur = bv
        while cur not in tree:
            p = prev[cur]
            if p not in tree and p not in tadj:
                tadj[p] = set()
                relays.add(p)
            tadj[cur].add(p)
            tadj[p].add(cur)
            cur = p
    return True


def _copy(sol):
    m, r, t = sol
    return set(m), set(r), {k: set(v) for k, v in t.items()}


def _drop(sol, m):
    members, relays, tadj = _copy(sol)
    if len(tadj[m]) <= 1:
        nb = list(tadj[m])
        del tadj[m]
        members.discard(m)
        for y in nb:
            tadj[y].discard(m)
        cur = nb[0] if nb else None
        while cur is not None and cur in relays and len(tadj[cur]) <= 1:
            nb2 = list(tadj[cur])
            del tadj[cur]
            relays.discard(cur)
            for y in nb2:
                tadj[y].discard(cur)
            cur = nb2[0] if nb2 else None
    else:
        members.discard(m)
        relays.add(m)
    return members, relays, tadj


def _key(sol):
    return (frozenset(sol[0]), frozenset(sol[1]),
            frozenset(_e(a, b) for a in sol[2] for b in sol[2][a]))


def _search(D, t0):
    rng = random.Random(12345)
    pool = {}

    def consider(sol):
        k = _key(sol)
        if k in pool:
            return
        c, _ = _eval(D, sol)
        if c < INF:
            pool[k] = (c, sol)

    seeds = sorted(D.ok, key=lambda q: (D.ro[q], q))
    for s in seeds:
        sol = ({s}, set(), {s: set()})
        if _grow(D, sol, rng, 0.0):
            consider(sol)
    good = [s for s in seeds if D.ro[s] < 0.03] or seeds
    while time.time() - t0 < 25:
        s = rng.choice(good)
        sol = ({s}, set(), {s: set()})
        if _grow(D, sol, rng, rng.choice((0.15, 0.3, 0.5))):
            consider(sol)
    if not pool:
        raise RuntimeError("no GHZ layout found")
    top = sorted(pool.values(), key=lambda cs: cs[0])[:8]
    best_c, best_sol = top[0]
    for c, sol in top:
        improved = True
        while improved and time.time() - t0 < 70:
            improved = False
            for m in sorted(sol[0]):
                cand = _drop(sol, m)
                if not _grow(D, cand, rng, 0.0, forbid=(m,)):
                    continue
                cc, _ = _eval(D, cand)
                if cc < c - 1e-9:
                    c, sol = cc, cand
                    improved = True
                    break
                if time.time() - t0 > 70:
                    break
        if c < best_c:
            best_c, best_sol = c, sol
    return best_sol


def _emit(D, sol, root):
    members, relays, tadj = sol
    _, ops, tend = _plan(D, tadj, members, root)
    qc = QuantumCircuit(D.n)
    clock = {q: 0 for q in tadj}
    live = set()
    hp = math.pi / 2
    min_dd = DD_MIN_SECONDS / D.dt

    def pad(q, to):
        gap = to - clock[q]
        if gap < 0:
            raise RuntimeError("scheduling conflict")
        if gap == 0:
            return
        if q in live and q in D.dx and gap >= min_dd and gap > 2 * D.dx[q] + 4 * D.g:
            tau = gap - 2 * D.dx[q]
            a = (tau // 4) // D.g * D.g
            b = (tau // 2) // D.g * D.g
            c = tau - a - b
            if a > 0:
                qc.delay(a, q, D.unit)
            qc.x(q)
            if b > 0:
                qc.delay(b, q, D.unit)
            qc.x(q)
            if c > 0:
                qc.delay(c, q, D.unit)
        else:
            qc.delay(gap, q, D.unit)
        clock[q] = to

    def h(q):
        qc.rz(hp, q)
        qc.sx(q)
        qc.rz(hp, q)

    qc.sx(root)
    qc.rz(hp, root)
    clock[root] = D.dsx[root]
    live.add(root)
    for s, typ, u, c in sorted(ops):
        dz = D.dcz[_e(u, c)]
        pad(c, s - D.dsx[c])
        if typ == 0:
            qc.sx(c)
            qc.rz(hp, c)
        else:
            h(c)
        clock[c] = s
        pad(u, s)
        qc.cz(u, c)
        clock[u] = clock[c] = s + dz
        h(c)
        clock[c] += D.dsx[c]
        if typ == 0:
            live.add(c)
        else:
            live.discard(c)
    for m in sorted(members):
        pad(m, tend)
    return qc


def _amps(qc, members):
    from qiskit.quantum_info import Statevector

    used = sorted({qc.find_bit(q).index for inst in qc.data for q in inst.qubits})
    idx = {q: i for i, q in enumerate(used)}
    small = QuantumCircuit(len(used))
    for inst in qc.data:
        if inst.operation.name in ("delay", "barrier"):
            continue
        small.append(inst.operation,
                     [idx[qc.find_bit(q).index] for q in inst.qubits])
    sv = Statevector(small).data
    ones = sum(1 << idx[m] for m in members)
    return sv[0], sv[ones]


def build(target):
    t0 = time.time()
    D = _data(target)
    sol = _search(D, t0)
    _, root = _eval(D, sol)
    qc = _emit(D, sol, root)
    members = sorted(sol[0])
    try:
        a0, a1 = _amps(qc, members)
        fid = abs((a0 + a1) / math.sqrt(2)) ** 2
        if fid < 0.9995 and abs(a0) > 0.1 and abs(a1) > 0.1:
            import cmath

            phi = cmath.phase(a1 / a0)
            qc.rz(-phi, members[0])
    except Exception:
        pass
    return qc, members
```