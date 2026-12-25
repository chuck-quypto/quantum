import numpy as np
import stim
from concurrent.futures import ThreadPoolExecutor

CIRCUIT = """
R 0 1 2 3 4 5 6 7 8 9 10 11 12 13
DEPOLARIZE1(0.01) 0 1 2 3 4 5 6 7 8 9 10 11 12 13
MPP(0.005) Z0*Z1*Z2*Z3 Z1*Z2*Z4*Z5 Z2*Z3*Z5*Z6 X0*X1*X2*X3 X1*X2*X4*X5 X2*X3*X5*X6 Z7*Z8*Z9*Z10 Z8*Z9*Z11*Z12 Z9*Z10*Z12*Z13 X7*X8*X9*X10 X8*X9*X11*X12 X9*X10*X12*X13
DETECTOR rec[-12]
DETECTOR rec[-6]
DETECTOR rec[-11]
DETECTOR rec[-5]
DETECTOR rec[-10]
DETECTOR rec[-4]
CX 0 7 1 8 2 9 3 10 4 11 5 12 6 13
DEPOLARIZE2(0.01) 0 7 1 8 2 9 3 10 4 11 5 12 6 13
DEPOLARIZE1(0.01) 0 1 2 3 4 5 6 7 8 9 10 11 12 13
MPP(0.005) Z0*Z1*Z2*Z3 Z1*Z2*Z4*Z5 Z2*Z3*Z5*Z6 X0*X1*X2*X3 X1*X2*X4*X5 X2*X3*X5*X6 Z7*Z8*Z9*Z10 Z8*Z9*Z11*Z12 Z9*Z10*Z12*Z13 X7*X8*X9*X10 X8*X9*X11*X12 X9*X10*X12*X13
DETECTOR rec[-12] rec[-24]
DETECTOR rec[-6] rec[-18] rec[-24]
DETECTOR rec[-9] rec[-21] rec[-15]
DETECTOR rec[-3] rec[-15]
DETECTOR rec[-11] rec[-23]
DETECTOR rec[-5] rec[-17] rec[-23]
DETECTOR rec[-8] rec[-20] rec[-14]
DETECTOR rec[-2] rec[-14]
DETECTOR rec[-10] rec[-22]
DETECTOR rec[-4] rec[-16] rec[-22]
DETECTOR rec[-7] rec[-19] rec[-13]
DETECTOR rec[-1] rec[-13]
CX 0 7 1 8 2 9 3 10 4 11 5 12 6 13
DEPOLARIZE2(0.01) 0 7 1 8 2 9 3 10 4 11 5 12 6 13
DEPOLARIZE1(0.01) 0 1 2 3 4 5 6 7 8 9 10 11 12 13
MPP(0.005) Z0*Z1*Z2*Z3 Z1*Z2*Z4*Z5 Z2*Z3*Z5*Z6 X0*X1*X2*X3 X1*X2*X4*X5 X2*X3*X5*X6 Z7*Z8*Z9*Z10 Z8*Z9*Z11*Z12 Z9*Z10*Z12*Z13 X7*X8*X9*X10 X8*X9*X11*X12 X9*X10*X12*X13
DETECTOR rec[-12] rec[-24]
DETECTOR rec[-6] rec[-18] rec[-24]
DETECTOR rec[-9] rec[-21] rec[-15]
DETECTOR rec[-3] rec[-15]
DETECTOR rec[-11] rec[-23]
DETECTOR rec[-5] rec[-17] rec[-23]
DETECTOR rec[-8] rec[-20] rec[-14]
DETECTOR rec[-2] rec[-14]
DETECTOR rec[-10] rec[-22]
DETECTOR rec[-4] rec[-16] rec[-22]
DETECTOR rec[-7] rec[-19] rec[-13]
DETECTOR rec[-1] rec[-13]
M 0 1 2 3 4 5 6 7 8 9 10 11 12 13
DETECTOR rec[-14] rec[-13] rec[-12] rec[-11] rec[-26]
DETECTOR rec[-13] rec[-12] rec[-10] rec[-9] rec[-25]
DETECTOR rec[-12] rec[-11] rec[-9] rec[-8] rec[-24]
DETECTOR rec[-7] rec[-6] rec[-5] rec[-4] rec[-20]
DETECTOR rec[-6] rec[-5] rec[-3] rec[-2] rec[-19]
DETECTOR rec[-5] rec[-4] rec[-2] rec[-1] rec[-18]
OBSERVABLE_INCLUDE(0) rec[-14] rec[-13] rec[-12] rec[-11] rec[-10] rec[-9] rec[-8]
OBSERVABLE_INCLUDE(1) rec[-7] rec[-6] rec[-5] rec[-4] rec[-3] rec[-2] rec[-1]
"""

NOISE = ("DEPOLARIZE1", "DEPOLARIZE2")


def _groups(targets):
    groups = []
    joined = False
    for t in targets:
        if t.is_combiner:
            joined = True
            continue
        if joined:
            groups[-1].append(t)
        else:
            groups.append([t])
        joined = False
    return groups


def _join(group):
    out = []
    for i, t in enumerate(group):
        if i:
            out.append(stim.target_combiner())
        out.append(t)
    return out


def _channels():
    circ = stim.Circuit(CIRCUIT).flattened()
    insts = list(circ)
    nd = circ.num_detectors

    def clean(part):
        c = stim.Circuit()
        for inst in part:
            if inst.name in NOISE:
                continue
            if inst.name == "MPP":
                c.append("MPP", inst.targets_copy())
            else:
                c.append(inst)
        return c

    def effect(c):
        mask = 0
        for e in c.detector_error_model().flattened():
            if e.type == "error":
                for t in e.targets_copy():
                    if t.is_relative_detector_id():
                        mask ^= 1 << t.val
                    elif t.is_logical_observable_id():
                        mask ^= 1 << (nd + t.val)
        return mask

    channels = []  # (J[zpattern, xpattern], x basis masks, z basis masks)
    for i, inst in enumerate(insts):
        args = inst.gate_args_copy()
        if inst.name in NOISE:
            p = args[0]
            k = 1 if inst.name == "DEPOLARIZE1" else 2
            qs = [t.value for t in inst.targets_copy()]
            before, after = clean(insts[:i]), clean(insts[i + 1:])
            for a in range(0, len(qs), k):
                basis = {}
                for kind in "XZ":
                    basis[kind] = []
                    for q in qs[a:a + k]:
                        c = before.copy()
                        c.append(kind + "_ERROR", [q], 0.25)
                        c += after
                        basis[kind].append(effect(c))
                J = np.full((1 << k, 1 << k), p / (4 ** k - 1))
                J[0, 0] = 1 - p
                channels.append((J, basis["X"], basis["Z"]))
        elif inst.name == "MPP" and args:
            p = args[0]
            groups = _groups(inst.targets_copy())
            before, after = clean(insts[:i]), clean(insts[i + 1:])
            for j, g in enumerate(groups):
                c = before.copy()
                for m, h in enumerate(groups):
                    if m == j:
                        c.append("MPP", _join(h), 0.25)
                    else:
                        c.append("MPP", _join(h))
                c += after
                mask = effect(c)
                if g[0].is_z_target:
                    channels.append((np.array([[1 - p, p]]), [mask], []))
                else:
                    channels.append((np.array([[1 - p], [p]]), [], [mask]))
    return channels, nd


def _span(basis):
    out = [0]
    for b in basis:
        out += [v ^ b for v in out]
    return out


def _hadamard(a):
    a = a.copy()
    h = 1
    while h < a.size:
        v = a.reshape(-1, 2, h)
        x = v[:, 0, :].copy()
        y = v[:, 1, :].copy()
        v[:, 0, :] = x + y
        v[:, 1, :] = x - y
        h *= 2
    return a


def solve():
    channels, nd = _channels()
    xmask_all = 0
    zmask_all = 0
    for _, xb, zb in channels:
        for m in xb:
            xmask_all |= m
        for m in zb:
            zmask_all |= m
    zdets = [d for d in range(nd) if xmask_all >> d & 1]  # see X errors
    xdets = [d for d in range(nd) if zmask_all >> d & 1]  # see Z errors
    assert not set(zdets) & set(xdets)

    # Exact posterior of each channel's Z part for every X-detector syndrome
    size = 1 << len(xdets)
    idx = np.arange(size)

    def compress(mask):
        return sum(1 << i for i, d in enumerate(xdets) if mask >> d & 1)

    info = []
    total = np.ones(size)
    for J, xb, zb in channels:
        pz = J.sum(axis=1)
        zm = [compress(m) for m in _span(zb)]
        v = np.zeros(size)
        for p, m in zip(pz, zm):
            v[m] += p
        f = _hadamard(v)
        total *= f
        info.append((pz, zm, f))
    D = np.maximum(_hadamard(total) / size, 1e-300)

    ops = []  # (masks over detector/obs bits, table[sx, xpattern])
    for (J, xb, zb), (pz, zm, f) in zip(channels, info):
        masks = _span(xb)
        if not any(masks):
            continue
        rest = np.maximum(_hadamard(total / f) / size, 0)
        W = np.stack([p * rest[idx ^ m] for p, m in zip(pz, zm)], axis=1)
        W /= np.maximum(W.sum(axis=1, keepdims=True), 1e-300)
        Q = W @ (J / pz[:, None])
        ops.append((masks, Q.astype(np.float32)))

    # Trellis schedule over Z detectors and observables
    last = {}
    for n, (masks, _) in enumerate(ops):
        for m in masks:
            for b in range(nd + 2):
                if m >> b & 1:
                    last[b] = n
    active = []
    plan = []
    for n, (masks, Q) in enumerate(ops):
        opened = 0
        for b in range(nd + 2):
            if any(m >> b & 1 for m in masks) and b not in active:
                active.append(b)
                opened += 1
        local = [sum(1 << j for j, b in enumerate(active) if m >> b & 1)
                 for m in masks]
        states = np.arange(1 << len(active))
        perms = [states ^ m for m in local]
        closes = []
        for b in [b for b in active if b < nd and last[b] == n]:
            j = active.index(b)
            closes.append((j, b))
            active.pop(j)
        plan.append((opened, perms, Q, closes))
    final_bits = list(active)

    def run(dets, sx):
        B = len(dets)
        a = np.ones((B, 1), dtype=np.float32)
        for opened, perms, Q, closes in plan:
            for _ in range(opened):
                a = np.concatenate([a, np.zeros_like(a)], axis=1)
            q = Q[sx]
            new = a * q[:, :1]
            for k in range(1, len(perms)):
                t = np.take(a, perms[k], axis=1)
                t *= q[:, k:k + 1]
                new += t
            a = new
            for j, b in closes:
                v = a.reshape(B, -1, 2, 1 << j)
                a = np.where(dets[:, b][:, None, None],
                             v[:, :, 1, :], v[:, :, 0, :]).reshape(B, -1)
            if closes:
                a /= np.maximum(a.max(axis=1, keepdims=True), 1e-30)
        best = np.argmax(a, axis=1)
        out = np.zeros((B, 2), dtype=bool)
        for j, b in enumerate(final_bits):
            out[:, b - nd] = (best >> j) & 1
        return out

    weights = 1 << np.arange(len(xdets))

    def decoder(det):
        det = np.asarray(det, dtype=bool)
        uniq, inv = np.unique(det, axis=0, return_inverse=True)
        inv = np.asarray(inv).reshape(-1)
        sx = uniq[:, xdets].astype(np.int64) @ weights
        step = 128
        with ThreadPoolExecutor(4) as pool:
            parts = list(pool.map(
                lambda s: run(uniq[s:s + step], sx[s:s + step]),
                range(0, len(uniq), step)))
        return np.concatenate(parts)[inv]

    return decoder
