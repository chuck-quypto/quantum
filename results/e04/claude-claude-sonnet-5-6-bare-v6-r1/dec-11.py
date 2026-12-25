import heapq
import math
import multiprocessing as mp
import time

import numpy as np
import stim

_G = {}


def _bits(x):
    while x:
        low = x & -x
        yield low.bit_length() - 1
        x ^= low


def _build():
    c = stim.Circuit.generated(
        "color_code:memory_xyz",
        distance=7,
        rounds=7,
        after_clifford_depolarization=0.0015,
        before_round_data_depolarization=0.0015,
        before_measure_flip_probability=0.0015,
        after_reset_flip_probability=0.0015,
    )
    dem = c.detector_error_model().flattened()
    merged = {}
    for inst in dem:
        if inst.type != "error":
            continue
        p = inst.args_copy()[0]
        mask = 0
        obs = 0
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                mask ^= 1 << t.val
            elif t.is_logical_observable_id():
                obs ^= 1
        if mask == 0 or p <= 0:
            continue
        q = merged.get((mask, obs), 0.0)
        merged[(mask, obs)] = q * (1 - p) + p * (1 - q)

    n = dem.num_detectors
    by_det = [[] for _ in range(n)]
    for i, ((mask, obs), p) in enumerate(merged.items()):
        w = math.log((1 - p) / p)
        size = mask.bit_count()
        rec = (w / size, w, mask, obs, 1 << i)
        for d in _bits(mask):
            by_det[d].append(rec)
    for lst in by_det:
        lst.sort(key=lambda r: r[0])
    _G["n"] = n
    _G["by_det"] = by_det
    _G["base"] = [lst[0][0] if lst else 0.0 for lst in by_det]


def _heuristic(syn, blocked):
    by_det = _G["by_det"]
    total = 0.0
    costs = {}
    s = syn
    while s:
        low = s & -s
        d = low.bit_length() - 1
        s ^= low
        best = 1e9
        for lb, w, mask, _, bit in by_det[d]:
            if lb >= best:
                break
            if blocked & bit:
                continue
            v = w / (mask & syn).bit_count()
            if v < best:
                best = v
        if best >= 1e9:
            return None, None
        costs[d] = best
        total += best
    return total, costs


def _search(syndrome, reverse, beam, max_nodes, margin, extra_nodes):
    """A* over error sets. Returns (best_cost, [weight_obs0, weight_obs1])."""
    by_det = _G["by_det"]
    base = _G["base"]
    best_cost = None
    mass = [0.0, 0.0]
    # (priority, tiebreak, exact, cost, syndrome, blocked, obs, per-detector costs)
    heap = [(0.0, 0, False, 0.0, syndrome, 0, 0, None)]
    counter = 0
    expanded = 0
    stop_at = max_nodes
    min_active = syndrome.bit_count()
    seen = set()
    while heap:
        f, _, exact, g, syn, blocked, obs, costs = heapq.heappop(heap)
        if best_cost is not None and f > best_cost + margin:
            break
        if syn == 0:
            if best_cost is None:
                best_cost = g
                stop_at = min(max_nodes, expanded + extra_nodes)
            mass[obs] += math.exp(min(best_cost - g, 30.0))
            continue
        if not exact:
            h, costs = _heuristic(syn, blocked)
            if h is None:
                continue
            nf = g + h
            if heap and nf > heap[0][0]:
                counter += 1
                heapq.heappush(heap, (nf, counter, True, g, syn, blocked, obs, costs))
                continue
            f = nf
        active = syn.bit_count()
        if active > min_active + beam:
            continue
        key = (syn, obs)
        if key in seen:
            continue
        seen.add(key)
        if active < min_active:
            min_active = active
        expanded += 1
        if expanded > stop_at:
            break
        if reverse:
            pivot = syn.bit_length() - 1
        else:
            pivot = (syn & -syn).bit_length() - 1
        h = f - g
        limit = min_active + beam
        block = blocked
        for _, w, mask, eobs, bit in by_det[pivot]:
            if block & bit:
                continue
            block |= bit
            child = syn ^ mask
            if child.bit_count() > limit:
                continue
            ng = g + w
            est = 0.0
            if child:
                est = h
                m = mask
                while m:
                    low = m & -m
                    d = low.bit_length() - 1
                    m ^= low
                    if syn & low:
                        est -= costs[d]
                    else:
                        est += base[d]
                if est < 0.0:
                    est = 0.0
            counter += 1
            heapq.heappush(
                heap,
                (ng + est, counter, child == 0, ng, child, block, obs ^ eobs, None),
            )
    return best_cost, mass


def _decode_one(syndrome):
    if syndrome == 0:
        return False
    remaining = _G["deadline"] - time.time()
    if remaining > 400:
        beam, nodes, extra = 10, 20000, 150
    elif remaining > 150:
        beam, nodes, extra = 6, 3000, 30
    else:
        beam, nodes, extra = 4, 300, 0
    results = []
    for reverse in (False, True):
        cost, mass = _search(syndrome, reverse, beam, nodes, 2.5, extra)
        if cost is not None:
            results.append((cost, mass))
    if not results:
        cost, mass = _search(syndrome, False, beam + 8, nodes * 3, 0.0, 0)
        if cost is None:
            return False
        results.append((cost, mass))
    # Use the search order that captured the most probability.
    best = min(r[0] for r in results)
    mass = max(
        (r for r in results),
        key=lambda r: (r[1][0] + r[1][1]) * math.exp(min(best - r[0], 0.0)),
    )[1]
    return mass[1] > mass[0]


def solve():
    _build()

    def decoder(dets):
        dets = np.asarray(dets, dtype=bool)
        _G["deadline"] = time.time() + 1000
        packed = np.packbits(dets, axis=1, bitorder="little")
        uniq, inverse = np.unique(packed, axis=0, return_inverse=True)
        syndromes = [int.from_bytes(row.tobytes(), "little") for row in uniq]
        # Shuffle so hard syndromes are spread evenly over time and workers.
        order = np.random.default_rng(0).permutation(len(syndromes))
        work = [syndromes[i] for i in order]
        with mp.get_context("fork").Pool(4) as pool:
            out = pool.map(_decode_one, work, chunksize=32)
        preds = np.zeros(len(syndromes), dtype=bool)
        preds[order] = out
        return preds[inverse.reshape(-1)]

    return decoder
