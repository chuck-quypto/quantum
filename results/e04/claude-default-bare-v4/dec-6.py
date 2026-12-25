CIRCUIT = """R 0 1 2 3 4 5 6 7 8 9 10 11 12 13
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

import time
import numpy as np
import stim


def _pack(dets):
    dets = np.asarray(dets, dtype=np.uint64)
    n = dets.shape[1]
    w = np.left_shift(np.uint64(1), np.arange(n, dtype=np.uint64))
    return (dets * w).sum(axis=1).astype(np.uint64)


def _build_dem_matrices(circuit):
    dem = circuit.detector_error_model(decompose_errors=False)
    errs = []
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        p = inst.args_copy()[0]
        ds, ob = [], []
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                ds.append(t.val)
            elif t.is_logical_observable_id():
                ob.append(t.val)
        errs.append((p, ds, ob))
    nd = circuit.num_detectors
    H = np.zeros((nd, len(errs)), dtype=np.uint8)
    L = np.zeros((2, len(errs)), dtype=np.uint8)
    pr = np.zeros(len(errs))
    for j, (p, ds, ob) in enumerate(errs):
        pr[j] = min(max(p, 1e-9), 0.49)
        for d_ in ds:
            H[d_, j] ^= 1
        for o_ in ob:
            L[o_, j] ^= 1
    return H, L, pr


def solve():
    t0 = time.time()
    circuit = stim.Circuit(CIRCUIT)
    sampler = circuit.compile_detector_sampler(seed=20261224)

    # Empirical maximum-likelihood lookup table: syndrome -> most likely observable class.
    combos = []
    counts_list = []
    total = 0
    batch = 500_000
    while total < 30_000_000 and time.time() - t0 < 60:
        d, o = sampler.sample(batch, separate_observables=True)
        k = _pack(d)
        c = o[:, 0].astype(np.uint64) + np.uint64(2) * o[:, 1].astype(np.uint64)
        uc, cnt = np.unique(k * np.uint64(4) + c, return_counts=True)
        combos.append(uc)
        counts_list.append(cnt)
        total += batch
        if len(combos) >= 8:
            allc = np.concatenate(combos)
            alln = np.concatenate(counts_list)
            uc, inv = np.unique(allc, return_inverse=True)
            n2 = np.zeros(len(uc), dtype=np.int64)
            np.add.at(n2, inv, alln)
            combos, counts_list = [uc], [n2]
    allc = np.concatenate(combos)
    alln = np.concatenate(counts_list)
    uc, inv = np.unique(allc, return_inverse=True)
    cnt = np.zeros(len(uc), dtype=np.int64)
    np.add.at(cnt, inv, alln)
    ukey = uc // np.uint64(4)
    ucls = (uc % np.uint64(4)).astype(np.int64)
    tkeys, kinv = np.unique(ukey, return_inverse=True)
    counts = np.zeros((len(tkeys), 4), dtype=np.int64)
    np.add.at(counts, (kinv, ucls), cnt)
    best = counts.argmax(axis=1)
    tot = counts.sum(axis=1)

    # BP-OSD fallback for syndromes that are rare/unseen.
    H, L, pr = _build_dem_matrices(circuit)
    bposd = None
    try:
        from scipy.sparse import csr_matrix
        from ldpc import BpOsdDecoder
        bposd = BpOsdDecoder(
            csr_matrix(H),
            error_channel=list(pr),
            max_iter=50,
            bp_method="minimum_sum",
            osd_method="osd_cs",
            osd_order=8,
        )
    except Exception:
        bposd = None

    def decoder(dets):
        dets = np.asarray(dets, dtype=bool)
        n = dets.shape[0]
        out = np.zeros((n, 2), dtype=bool)
        if n == 0:
            return out
        k = _pack(dets)
        idx = np.searchsorted(tkeys, k)
        idx_c = np.minimum(idx, len(tkeys) - 1)
        found = (tkeys[idx_c] == k) & (tot[idx_c] >= 3)
        if bposd is None:
            found = tkeys[idx_c] == k
        b = best[idx_c]
        out[found, 0] = (b[found] & 1).astype(bool)
        out[found, 1] = ((b[found] >> 1) & 1).astype(bool)
        miss = np.nonzero(~found)[0]
        if bposd is not None:
            cache = {}
            for i in miss:
                kk = int(k[i])
                if kk not in cache:
                    e = np.asarray(bposd.decode(dets[i].astype(np.uint8)), dtype=np.uint8)
                    cache[kk] = ((L.astype(np.int64) @ e.astype(np.int64)) % 2).astype(bool)
                out[i] = cache[kk]
        return out

    return decoder
