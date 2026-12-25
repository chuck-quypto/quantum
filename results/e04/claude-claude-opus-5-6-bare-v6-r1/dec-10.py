import math
import multiprocessing as mp
import threading
import time

import numpy as np
import pymatching
import stim

# Approximate maximum-likelihood decoding.
#  1. Matching with a forced observable gives a cheap prediction and a gap.
#  2. Low-gap shots go to a beam search over syndrome-frontier states. It uses
#     the full hypergraph error model and sums (not maximises) the
#     probabilities of merged states.
#  3. Shots that are still ambiguous are redone with a much wider beam.

SECONDS_PER_SHOT = 0.009
MAX_SECONDS = 900.0
WORKERS = 4
CLOSED = 1.0e4
U = np.uint64


def make_circuit():
    return stim.Circuit(str(stim.Circuit.generated(
        "surface_code:rotated_memory_x", distance=7, rounds=7,
        after_clifford_depolarization=0.001,
        before_round_data_depolarization=0.015,
        before_measure_flip_probability=0.002,
    )).replace("DEPOLARIZE1(0.015)",
               "PAULI_CHANNEL_1(0.000375, 0.015, 0.000375)"))


def add_prob(table, key, p):
    q = table.get(key, 0.0)
    table[key] = q * (1 - p) + p * (1 - q)


def build_matching(circuit):
    """Matching graph in which the observable is an additional detector."""
    n = circuit.num_detectors
    dem = circuit.detector_error_model(
        decompose_errors=True, approximate_disjoint_errors=True).flattened()
    edges = {}
    for inst in dem:
        if inst.type != "error":
            continue
        p = inst.args_copy()[0]
        parts = [set()]
        for t in inst.targets_copy():
            if t.is_separator():
                parts.append(set())
            elif t.is_relative_detector_id():
                parts[-1] ^= {t.val}
            else:
                parts[-1] ^= {n}
        for part in parts:
            if 1 <= len(part) <= 2:
                add_prob(edges, tuple(sorted(part)), p)
    m = pymatching.Matching()
    for key, p in edges.items():
        if p <= 0:
            continue
        w = math.log((1 - p) / p)
        if len(key) == 2:
            m.add_edge(key[0], key[1], weight=w)
        else:
            m.add_boundary_edge(key[0], weight=w)
    return m


def build_program(circuit):
    """Compile the error model into a list of beam-search steps."""
    dem = circuit.detector_error_model(
        decompose_errors=False, approximate_disjoint_errors=True).flattened()
    errs = {}
    for inst in dem:
        if inst.type != "error":
            continue
        dets, obs = set(), 0
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                dets ^= {t.val}
            elif t.is_logical_observable_id():
                obs ^= 1
        if dets:
            add_prob(errs, (tuple(sorted(dets)), obs), inst.args_copy()[0])

    coords = circuit.get_detector_coordinates()
    ordered = sorted(range(circuit.num_detectors),
                     key=lambda d: (coords[d][2], coords[d][0], coords[d][1]))
    pos = {d: i for i, d in enumerate(ordered)}
    items = [(k[0], k[1], p) for k, p in errs.items() if p > 0]
    items.sort(key=lambda e: (min(pos[d] for d in e[0]), -e[2]))

    incident = {}
    for j, (dets, _, _) in enumerate(items):
        for d in dets:
            incident.setdefault(d, []).append(j)

    # cost[d][k]: penalty of an unexplained detector d once k of its incident
    # errors have been processed (an estimate of the future likelihood).
    cost = {}
    for d, js in incident.items():
        c = [0.0] * (len(js) + 1)
        c[len(js)] = CLOSED
        prod, low = 1.0, float("inf")
        for k in range(len(js) - 1, -1, -1):
            dets, _, p = items[js[k]]
            prod *= 1 - 2 * p
            low = min(low, math.log((1 - p) / p) / len(dets))
            q = (1 - prod) / 2
            c[k] = max(0.0, min(0.55 * math.log((1 - q) / q), 1.5 * low))
        cost[d] = c

    free, next_slot = [], 1  # slot 0 holds the observable
    slot, seen = {}, {}
    raw = []
    for j, (dets, obs, p) in enumerate(items):
        opens = []
        for d in dets:
            if d not in slot:
                if free:
                    free.sort()
                    slot[d] = free.pop(0)
                else:
                    slot[d] = next_slot
                    next_slot += 1
                opens.append((d, slot[d]))
                seen[d] = 0
        old = [cost[d][seen[d]] for d in dets]
        new = [cost[d][seen[d] + 1] for d in dets]
        size = 1 << len(dets)
        t0 = np.zeros(size, dtype=np.float32)
        t1 = np.zeros(size, dtype=np.float32)
        lo = math.log(p / (1 - p))
        for pat in range(size):
            a, b = 0.0, lo
            for k in range(len(dets)):
                if pat >> k & 1:
                    a -= new[k] - old[k]
                    b += old[k]
                else:
                    b -= new[k]
            t0[pat] = a
            t1[pat] = b
        slots = [slot[d] for d in dets]
        closes = []
        for d in dets:
            seen[d] += 1
            if seen[d] == len(incident[d]):
                closes.append(slot[d])
                free.append(slot[d])
        raw.append((opens, slots, obs, t0, t1, closes))

    words = (next_slot + 63) // 64
    full = (1 << 64) - 1
    program = []
    since = 0
    for opens, slots, obs, t0, t1, closes in raw:
        flips = [0] * words
        for s in slots:
            flips[s // 64] ^= 1 << (s % 64)
        if obs:
            flips[0] ^= 1
        clear = [0] * words
        for s in closes:
            clear[s // 64] |= 1 << (s % 64)
        extract = []
        for k, s in enumerate(slots):
            shift = s % 64 - k
            extract.append((s // 64, shift >= 0, U(abs(shift)), U(1 << k)))
        since += 1
        do_merge = bool(closes) or since >= 8
        if do_merge:
            since = 0
        program.append((
            [(d, s // 64, U(s % 64)) for d, s in opens],
            extract, t0, t1,
            [(w, U(f)) for w, f in enumerate(flips) if f],
            [(w, U(full ^ c)) for w, c in enumerate(clear) if c],
            do_merge))
    return program, words


def beam_decode(program, words, dets, cap, delta):
    """Log-likelihood ratios log P(obs=1)/P(obs=0); NaN if the beam failed."""
    B = dets.shape[0]
    assert B < 1024
    syn = np.ascontiguousarray(dets.T).astype(np.uint64)
    size = max(4096, 4 * B)
    S = [np.zeros(size, dtype=np.uint64) for _ in range(words)]
    shot = np.zeros(size, dtype=np.int64)
    score = np.zeros(size, dtype=np.float32)
    shot[:B] = np.arange(B)
    n = B
    failed = np.zeros(B, dtype=bool)
    thr = np.float32(-(delta + 3.0))
    C1, C2 = U(0x9E3779B97F4A7C15), U(0xBF58476D1CE4E5B9)
    C3 = U(0x94D049BB133111EB)

    def merge(n):
        h = S[0][:n] * C1
        h ^= h >> U(32)
        for w in range(1, words):
            h += S[w][:n] * C3
            h ^= h >> U(29)
        h *= C2
        h >>= U(10)
        h |= shot[:n].astype(np.uint64) << U(54)
        order = np.argsort(h)
        k = h[order]
        sc = score[:n][order]
        sh = (k >> U(54)).astype(np.int64)
        # Every shot always keeps at least one state.
        starts = np.searchsorted(sh, np.arange(B))
        mx = np.maximum.reduceat(sc, starts)
        failed[mx < -1000] = True
        sc -= mx[sh]
        isnew = np.empty(n, dtype=bool)
        isnew[0] = True
        np.not_equal(k[1:], k[:-1], out=isnew[1:])
        st = np.flatnonzero(isnew)
        ms = np.log(np.add.reduceat(np.exp(sc), st))
        msh = sh[st]
        starts = np.searchsorted(msh, np.arange(B))
        ms -= np.maximum.reduceat(ms, starts)[msh]
        keep = ms >= -delta
        counts = np.add.reduceat(keep.astype(np.int64), starts)
        for b in np.flatnonzero(counts > cap):
            a = starts[b]
            e = starts[b + 1] if b + 1 < B else len(ms)
            seg = ms[a:e]
            r = len(seg) - cap
            keep[a:e] &= seg >= np.partition(seg, r)[r]
        kept = np.flatnonzero(keep)
        idx = order[st[kept]]
        m = len(idx)
        for w in range(words):
            S[w][:m] = S[w][:n][idx]
        shot[:m] = msh[kept]
        score[:m] = ms[kept]
        return m

    with np.errstate(all="ignore"):
        last = n
        for opens, extract, t0, t1, flips, clears, do_merge in program:
            for d, w, b in opens:
                S[w][:n] |= syn[d][shot[:n]] << b
            pat = None
            for w, right, shift, mask in extract:
                s = S[w][:n]
                x = (s >> shift) if right else (s << shift)
                x &= mask
                if pat is None:
                    pat = x
                else:
                    pat |= x
            pat = pat.view(np.int64)
            child = t1[pat]
            child += score[:n]
            sel = np.flatnonzero(child > thr)
            score[:n] += t0[pat]
            m = len(sel)
            if m:
                if n + m > size:
                    size = 2 * (n + m)
                    grown = []
                    for w in range(words):
                        arr = np.zeros(size, dtype=np.uint64)
                        arr[:n] = S[w][:n]
                        grown.append(arr)
                    S[:] = grown
                    arr = np.zeros(size, dtype=np.int64)
                    arr[:n] = shot[:n]
                    shot = arr
                    arr = np.zeros(size, dtype=np.float32)
                    arr[:n] = score[:n]
                    score = arr
                for w in range(words):
                    S[w][n:n + m] = S[w][:n][sel]
                for w, f in flips:
                    S[w][n:n + m] ^= f
                shot[n:n + m] = shot[:n][sel]
                score[n:n + m] = child[sel]
                n += m
            for w, c in clears:
                S[w][:n] &= c
            if do_merge or n > 2 * last + 1000:
                n = merge(n)
                last = n
        n = merge(n)

    lp = np.full((2, B), -30.0)
    lp[(S[0][:n] & U(1)).astype(np.int64), shot[:n]] = score[:n]
    llr = lp[1] - lp[0]
    llr[failed] = np.nan
    return llr


def run_stage(program, words, dets, indices, batch, cap, delta, deadline):
    """Decode shots in the given order until done or out of time."""
    total = len(indices)
    if total == 0 or time.time() >= deadline:
        return np.zeros(total), np.zeros(total, dtype=bool)
    ctx = mp.get_context("fork")
    raw_llr = ctx.RawArray("d", total)
    raw_done = ctx.RawArray("b", total)
    counter = ctx.Value("i", 0)
    llr = np.frombuffer(raw_llr, dtype=np.float64)
    done = np.frombuffer(raw_done, dtype=np.int8)

    def work():
        while time.time() < deadline:
            with counter.get_lock():
                a = counter.value
                counter.value = a + batch
            if a >= total:
                return
            e = min(total, a + batch)
            llr[a:e] = beam_decode(program, words, dets[indices[a:e]],
                                   cap, delta)
            done[a:e] = 1

    procs = []
    try:
        for _ in range(WORKERS):
            pr = ctx.Process(target=work)
            pr.start()
            procs.append(pr)
    except Exception:
        # For example when called from a daemonic process.
        if not procs:
            procs = [threading.Thread(target=work) for _ in range(WORKERS)]
            for th in procs:
                th.start()
    for pr in procs:
        pr.join()
    return llr.copy(), done.astype(bool)


def solve():
    circuit = make_circuit()
    matching = build_matching(circuit)
    program, words = build_program(circuit)
    state = {"shots": 0, "spent": 0.0}

    def decode(dets):
        t_start = time.time()
        dets = np.asarray(dets, dtype=bool)
        shots = dets.shape[0]
        if shots == 0:
            return np.zeros(0, dtype=bool)
        state["shots"] += shots
        allowed = min(MAX_SECONDS, SECONDS_PER_SHOT * state["shots"])
        budget = max(0.0, allowed - state["spent"])

        ext = np.zeros((shots, dets.shape[1] + 1), dtype=np.uint8)
        ext[:, :-1] = dets
        _, w0 = matching.decode_batch(ext, return_weights=True)
        ext[:, -1] = 1
        _, w1 = matching.decode_batch(ext, return_weights=True)
        w0, w1 = np.asarray(w0), np.asarray(w1)
        pred = w1 < w0
        gap = np.abs(w1 - w0)

        order = np.argsort(gap, kind="stable")
        order = order[gap[order] < 16.0]
        llr, done = run_stage(program, words, dets, order, 100, 400, 13.0,
                              t_start + 0.45 * budget)
        good = done & ~np.isnan(llr)
        pred[order[good]] = llr[good] > 0

        conf = np.where(np.isnan(llr), 0.0, np.abs(llr))
        hard = np.flatnonzero(done & (conf < 8.0))
        hard = hard[np.argsort(conf[hard], kind="stable")]
        idx = order[hard]
        llr2, done2 = run_stage(program, words, dets, idx, 12, 4000, 17.0,
                                t_start + budget)
        good2 = done2 & ~np.isnan(llr2)
        pred[idx[good2]] = llr2[good2] > 0

        state["spent"] += time.time() - t_start
        return pred.astype(bool)

    return decode
