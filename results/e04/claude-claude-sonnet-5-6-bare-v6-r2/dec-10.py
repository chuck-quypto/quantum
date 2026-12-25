import time
import multiprocessing as mp

import numpy as np
import stim
import pymatching

K_FIRST = 600
K_SECOND = 1500
CUTOFF = 16.0
ALPHA = 0.7
TIME_BUDGET = 850.0

_G = {}


def _circuit():
    base = stim.Circuit.generated(
        "surface_code:rotated_memory_x", distance=7, rounds=7,
        after_clifford_depolarization=0.001,
        before_round_data_depolarization=0.015,
        before_measure_flip_probability=0.002)
    return stim.Circuit(str(base).replace(
        "DEPOLARIZE1(0.015)", "PAULI_CHANNEL_1(0.000375, 0.015, 0.000375)"))


def _mechanisms(dem):
    merged = {}
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        p = inst.args_copy()[0]
        dets, obs = set(), 0
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                dets ^= {t.val}
            elif t.is_logical_observable_id():
                obs ^= 1
        if p <= 0 or (not dets and not obs):
            continue
        key = (tuple(sorted(dets)), obs)
        q = merged.get(key, 0.0)
        merged[key] = q * (1 - p) + p * (1 - q)
    return [(d, o, p) for (d, o), p in merged.items() if d]


def _plan(mechs, position):
    mechs = sorted(mechs, key=lambda m: (min(position[d] for d in m[0]),
                                         max(position[d] for d in m[0])))
    # remaining flip probability of each detector before and after each mechanism
    q = {}
    before_after = [None] * len(mechs)
    for i in range(len(mechs) - 1, -1, -1):
        dets, _, p = mechs[i]
        entry = []
        for d in dets:
            after = q.get(d, 0.0)
            before = after * (1 - p) + p * (1 - after)
            q[d] = before
            entry.append((before, after))
        before_after[i] = entry

    def weight(x):
        return ALPHA * float(np.log(x / (1 - x)))

    slot_of = {}
    free = []
    n_slots = 1  # slot 0 holds the observable
    steps = []
    for (dets, obs, p), entry in zip(mechs, before_after):
        new, ops, released = [], [], []
        for d, (before, after) in zip(dets, entry):
            if d not in slot_of:
                if free:
                    slot_of[d] = free.pop()
                else:
                    slot_of[d] = n_slots
                    n_slots += 1
                new.append((d, slot_of[d]))
            s = slot_of[d]
            closing = after == 0.0
            ops.append((s, weight(before), None if closing else weight(after)))
            if closing:
                released.append(d)
        slots = [slot_of[d] for d in dets] + ([0] if obs else [])
        steps.append((new, ops, slots, float(np.log(p / (1 - p)))))
        for d in released:
            free.append(slot_of.pop(d))

    n_words = (n_slots + 63) // 64
    zob = np.random.default_rng(12345).integers(
        0, 2**63, size=n_slots, dtype=np.uint64)

    compiled = []
    for new, ops, slots, lp in steps:
        mask = np.zeros(n_words, dtype=np.uint64)
        h = 0
        for s in slots:
            mask[s // 64] |= np.uint64(1 << (s % 64))
            h ^= int(zob[s])
        new_c = [(d, s // 64, np.uint64(1 << (s % 64)), np.uint64(zob[s]))
                 for d, s in new]
        ops_c = [(s // 64, np.uint64(1 << (s % 64)), wb, wa)
                 for s, wb, wa in ops]
        compiled.append((new_c, ops_c, mask[:, None], np.uint64(h), lp))
    return compiled, n_words


def _beam(plan, syndrome, K):
    steps, n_words = plan
    st = np.zeros((n_words, 1), dtype=np.uint64)
    key = np.zeros(1, dtype=np.uint64)
    rank = np.zeros(1)
    best = 0.0
    for new, ops, mask, h, lp in steps:
        for d, w, bit, z in new:
            if syndrome[d]:
                st[w] ^= bit
                key ^= z
        n = rank.size
        d0 = np.zeros(n)
        d1 = np.full(n, lp)
        keep0 = None
        keep1 = None
        for w, bit, wb, wa in ops:
            b = (st[w] & bit) != 0
            if wa is None:
                d1 -= wb
                if keep0 is None:
                    keep0 = ~b
                    keep1 = b
                else:
                    keep0 &= ~b
                    keep1 &= b
            else:
                x = b * (wa - wb)
                d0 += x
                d1 += wa
                d1 -= b * (wa + wb)
        r0 = rank + d0
        r1 = rank + d1
        if keep0 is not None:
            r0[~keep0] = -np.inf
            r1[~keep1] = -np.inf
        best = max(r0.max(), r1.max())
        if best == -np.inf:
            return None
        thr = best - CUTOFF
        sel = (r1 > thr).nonzero()[0]
        alive = r0 > thr
        if np.count_nonzero(alive) != n:
            idx = alive.nonzero()[0]
            new_st = st.take(idx, axis=1)
            new_key = key.take(idx)
            new_rank = r0.take(idx)
        else:
            new_st, new_key, new_rank = st, key, r0
        if sel.size:
            m = new_rank.size
            new_st = np.concatenate((new_st, st.take(sel, axis=1) ^ mask), axis=1)
            new_key = np.concatenate((new_key, key.take(sel) ^ h))
            new_rank = np.concatenate((new_rank, r1.take(sel)))
            if m:
                order = new_key.argsort()
                sk = new_key.take(order)
                dup = (sk[1:] == sk[:-1]).nonzero()[0]
                if dup.size:
                    a = order.take(dup)
                    b = order.take(dup + 1)
                    new_rank[a] = np.logaddexp(new_rank[a], new_rank[b])
                    good = np.ones(new_rank.size, dtype=bool)
                    good[b] = False
                    idx = good.nonzero()[0]
                    new_st = new_st.take(idx, axis=1)
                    new_key = new_key.take(idx)
                    new_rank = new_rank.take(idx)
            if new_rank.size > K:
                idx = np.argpartition(new_rank, -K)[-K:]
                new_st = new_st.take(idx, axis=1)
                new_key = new_key.take(idx)
                new_rank = new_rank.take(idx)
        st, key, rank = new_st, new_key, new_rank
    odd = (st[0] & np.uint64(1)) != 0
    l1 = np.logaddexp.reduce(rank[odd]) if odd.any() else -np.inf
    l0 = np.logaddexp.reduce(rank[~odd]) if (~odd).any() else -np.inf
    return float(np.clip(l1 - l0, -50.0, 50.0))


def _work(task):
    index, syndrome, fallback, deadline = task
    if time.time() > deadline:
        return index, fallback
    syn = syndrome.tolist()
    first = _beam(_G["fwd"], syn, K_FIRST)
    if first is not None and abs(first) > 3.0 and (first > 0) == fallback:
        return index, first > 0
    second = _beam(_G["bwd"], syn, K_FIRST if first is not None else K_SECOND)
    vals = [v for v in (first, second) if v is not None]
    if not vals:
        return index, fallback
    score = sum(vals) / len(vals)
    if abs(score) < 1.5 and time.time() < deadline:
        more = [v for v in (_beam(_G["fwd"], syn, K_SECOND),
                            _beam(_G["bwd"], syn, K_SECOND)) if v is not None]
        if more:
            score = sum(more) / len(more)
    return index, score > 0


def _gap_matcher(circuit):
    dem = circuit.detector_error_model(
        decompose_errors=True, approximate_disjoint_errors=True).flattened()
    extra = circuit.num_detectors
    out = stim.DetectorErrorModel()
    for inst in dem:
        if inst.type != "error":
            out.append(inst)
            continue
        parts = [[]]
        for t in inst.targets_copy():
            if t.is_separator():
                parts.append([])
            else:
                parts[-1].append(t)
        targets = []
        for i, part in enumerate(parts):
            if i:
                targets.append(stim.target_separator())
            targets.extend(part)
            flips = sum(t.is_logical_observable_id() for t in part) % 2
            ndet = sum(t.is_relative_detector_id() for t in part)
            if flips and ndet <= 1:
                targets.append(stim.target_relative_detector_id(extra))
        out.append("error", inst.args_copy(), targets)
    return pymatching.Matching.from_detector_error_model(
        out, enable_correlations=True)


def solve():
    circuit = _circuit()
    n_det = circuit.num_detectors
    dem = circuit.detector_error_model(approximate_disjoint_errors=True)
    mechs = _mechanisms(dem)
    coords = circuit.get_detector_coordinates()
    order = sorted(range(n_det),
                   key=lambda d: (coords[d][2], coords[d][0], coords[d][1]))
    fwd = {d: i for i, d in enumerate(order)}
    bwd = {d: -i for i, d in enumerate(order)}
    _G["fwd"] = _plan(mechs, fwd)
    _G["bwd"] = _plan(mechs, bwd)
    matcher = _gap_matcher(circuit)

    def decode(dets):
        start = time.time()
        dets = np.asarray(dets, dtype=bool)
        shots = dets.shape[0]
        weights = []
        for value in (0, 1):
            full = np.zeros((shots, n_det + 1), dtype=np.uint8)
            full[:, :n_det] = dets
            full[:, n_det] = value
            _, w = matcher.decode_batch(
                full, return_weights=True, enable_correlations=True)
            weights.append(np.asarray(w, dtype=float))
        pred = weights[1] < weights[0]
        gap = np.abs(weights[1] - weights[0])

        hard = np.argsort(gap, kind="stable")
        limit = max(1, int(0.15 * shots))
        hard = hard[gap[hard] < 9.0][:limit]
        deadline = start + TIME_BUDGET
        tasks = [(int(i), dets[i].copy(), bool(pred[i]), deadline) for i in hard]
        if tasks:
            with mp.get_context("fork").Pool(4) as pool:
                for i, value in pool.imap_unordered(_work, tasks, chunksize=4):
                    pred[i] = value
        return np.asarray(pred, dtype=bool)

    return decode
