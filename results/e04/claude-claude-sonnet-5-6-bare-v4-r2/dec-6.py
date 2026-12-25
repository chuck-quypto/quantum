import numpy as np
import stim

try:
    CIRCUIT
except NameError:
    CIRCUIT = ""


def solve():
    # Split the circuit into a noiseless version plus a list of noise locations.
    lines = []
    noise = []  # (kind, line position, probability, targets)
    for raw in CIRCUIT.strip().splitlines():
        parts = raw.split()
        if not parts:
            continue
        head = parts[0]
        name = head.split("(")[0]
        p = float(head.split("(")[1].rstrip(")")) if name.startswith(("DEPOL", "MPP")) else 0.0
        if name == "DEPOLARIZE1":
            for q in parts[1:]:
                noise.append(("D1", len(lines), p, [q]))
        elif name == "DEPOLARIZE2":
            for a, b in zip(parts[1::2], parts[2::2]):
                noise.append(("D2", len(lines), p, [a, b]))
        elif name == "MPP":
            for prod in parts[1:]:
                noise.append(("M", len(lines), p, [prod]))
                lines.append("MPP " + prod)
        else:
            lines.append(raw.strip())

    num_det = stim.Circuit("\n".join(lines)).num_detectors

    def effect(new_lines):
        dets, obs = set(), set()
        dem = stim.Circuit("\n".join(new_lines)).detector_error_model().flattened()
        for inst in dem:
            if inst.type == "error":
                for t in inst.targets_copy():
                    if t.is_relative_detector_id():
                        dets ^= {t.val}
                    elif t.is_logical_observable_id():
                        obs ^= {t.val}
        return frozenset(dets), frozenset(obs)

    empty = (frozenset(), frozenset())

    def xor(u, v):
        return (u[0] ^ v[0], u[1] ^ v[1])

    # Each location: list of (probability, x_type_effect, z_type_effect).
    # x_type: flips Z-check detectors and observables. z_type: flips X-check detectors.
    raw_locs = []
    for kind, pos, p, targets in noise:
        if kind == "M":
            noisy = list(lines)
            noisy[pos] = f"MPP({p}) {targets[0]}"
            e = effect(noisy)
            if targets[0][0] == "Z":
                raw_locs.append([(1 - p, empty, empty), (p, e, empty)])
            else:
                raw_locs.append([(1 - p, empty, empty), (p, empty, e)])
            continue
        per_qubit = []
        for q in targets:
            ex = effect(lines[:pos] + [f"X_ERROR(0.1) {q}"] + lines[pos:])
            ez = effect(lines[:pos] + [f"Z_ERROR(0.1) {q}"] + lines[pos:])
            per_qubit.append([(empty, empty), (ex, empty), (ex, ez), (empty, ez)])
        if kind == "D1":
            combos = per_qubit[0]
        else:
            combos = [(xor(a[0], b[0]), xor(a[1], b[1])) for a in per_qubit[0] for b in per_qubit[1]]
        n = len(combos) - 1
        outs = [(1 - p, empty, empty)]
        outs += [(p / n, a, b) for a, b in combos[1:]]
        raw_locs.append(outs)

    z_dets = sorted({d for loc in raw_locs for _, a, _ in loc for d in a[0]})
    x_dets = sorted({d for loc in raw_locs for _, _, b in loc for d in b[0]})
    assert not set(z_dets) & set(x_dets)
    zi = {d: i for i, d in enumerate(z_dets)}
    xi = {d: i for i, d in enumerate(x_dets)}
    nz, nx = len(z_dets), len(x_dets)

    def amask(a):
        return sum(1 << zi[d] for d in a[0]) + sum(1 << (nz + o) for o in a[1])

    def bmask(b):
        return sum(1 << xi[d] for d in b[0])

    # Exact inference on the X-check sector (small: 2**nx syndromes).
    size = 1 << nx
    states = np.arange(size)

    def wht(v):
        v = v.copy()
        h = 1
        while h < size:
            w = v.reshape(-1, 2, h)
            a = w[:, 0, :].copy()
            b = w[:, 1, :].copy()
            w[:, 0, :] = a + b
            w[:, 1, :] = a - b
            h *= 2
        return v

    parity = np.zeros(size, dtype=np.int64)
    for i in range(nx):
        parity ^= (states >> i) & 1

    tables = []
    total = np.ones(size)
    for loc in raw_locs:
        joint = {}
        for p, a, b in loc:
            key = (amask(a), bmask(b))
            joint[key] = joint.get(key, 0.0) + p
        avals = sorted({k[0] for k in joint})
        bvals = sorted({k[1] for k in joint})
        J = np.zeros((len(avals), len(bvals)))
        for (a, b), p in joint.items():
            J[avals.index(a), bvals.index(b)] += p
        pb = J.sum(0)
        f = np.zeros(size)
        for j, b in enumerate(bvals):
            f += pb[j] * (1 - 2 * parity[states & b])
        total *= f
        tables.append((avals, bvals, J, pb, f))

    Q = np.maximum(wht(total) / size, 1e-300)
    locs = []  # (x-type masks, probabilities of shape (num_masks, 2**nx))
    for avals, bvals, J, pb, f in tables:
        if avals == [0]:
            continue
        Qrest = np.maximum(wht(total / f) / size, 0)
        post = np.stack([pb[j] * Qrest[states ^ b] / Q for j, b in enumerate(bvals)])
        post /= np.maximum(post.sum(0, keepdims=True), 1e-300)
        pa = (J / pb[None, :]) @ post
        locs.append((avals, pa.astype(np.float32)))

    # Elimination order: greedily keep the set of open bits small.
    def bits(masks):
        u = 0
        for m in masks:
            u |= m
        return {i for i in range(nz + 2) if u >> i & 1}

    supports = [bits(l[0]) for l in locs]
    remaining = list(range(len(locs)))
    count = {}
    for s in supports:
        for i in s:
            count[i] = count.get(i, 0) + 1

    active = []  # label of each bit position
    plan = []
    while remaining:
        def score(k):
            new = set(active) | supports[k]
            closed = sum(1 for i in supports[k] if i < nz and count[i] == 1)
            return (len(new) - closed, len(new), k)

        k = min(remaining, key=score)
        remaining.remove(k)
        added = [i for i in sorted(supports[k]) if i not in active]
        active.extend(added)
        masks = [sum(1 << active.index(i) for i in range(nz + 2) if m >> i & 1) for m in locs[k][0]]
        for i in supports[k]:
            count[i] -= 1
        closes = []
        for i in sorted(supports[k]):
            if i < nz and count[i] == 0:
                pos = active.index(i)
                idx = np.arange(1 << len(active))
                keep0 = idx[(idx >> pos) & 1 == 0]
                closes.append((i, keep0, keep0 | (1 << pos)))
                active.pop(pos)
        plan.append((k, len(added), masks, closes))
    final_active = list(active)

    def run(sz, sx):
        n = len(sx)
        arr = np.ones((1, n), dtype=np.float32)
        for k, nadd, masks, closes in plan:
            if nadd:
                big = np.zeros((arr.shape[0] << nadd, n), dtype=np.float32)
                big[: arr.shape[0]] = arr
                arr = big
            pa = locs[k][1][:, sx]
            idx = np.arange(arr.shape[0])
            new = None
            for j, m in enumerate(masks):
                term = arr.copy() if m == 0 else arr.take(idx ^ m, axis=0)
                term *= pa[j]
                if new is None:
                    new = term
                else:
                    new += term
            arr = new
            for det, rows0, rows1 in closes:
                a0 = arr.take(rows0, axis=0)
                a1 = arr.take(rows1, axis=0)
                np.copyto(a0, a1, where=sz[:, det][None, :])
                arr = a0
            if closes:
                arr /= np.maximum(arr.max(axis=0, keepdims=True), 1e-30)
        scores = np.zeros((4, n))
        for s in range(arr.shape[0]):
            o = 0
            for pos, label in enumerate(final_active):
                if label >= nz and s >> pos & 1:
                    o |= 1 << (label - nz)
            scores[o] += arr[s]
        best = scores.argmax(0)
        return np.stack([best & 1, best >> 1], axis=1).astype(bool)

    def decode(dets):
        dets = np.asarray(dets, dtype=bool)
        assert dets.shape[1] == num_det
        uniq, inverse = np.unique(dets, axis=0, return_inverse=True)
        sz = uniq[:, z_dets]
        sx = uniq[:, x_dets].astype(np.int64) @ (1 << np.arange(nx, dtype=np.int64))
        out = np.zeros((len(uniq), 2), dtype=bool)
        chunk = 256
        for start in range(0, len(uniq), chunk):
            sl = slice(start, start + chunk)
            out[sl] = run(sz[sl], sx[sl])
        return out[np.asarray(inverse).reshape(-1)]

    return decode
