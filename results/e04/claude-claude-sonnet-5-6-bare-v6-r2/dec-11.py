import math
import os
import subprocess
import tempfile
import time
import ctypes as ct
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import stim

C_SOURCE = r"""
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define MAXD 12

typedef struct { uint64_t lo, hi; float pr, s; } State;
typedef struct { uint32_t stamp, idx; } Slot;

static inline uint32_t fbits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

void decode(int nm, const int32_t *k, const int32_t *slot, const int32_t *det,
            const int32_t *isnew, const float *t0, const float *t1, const float *odds,
            const int64_t *off, const uint64_t *mlo, const uint64_t *mhi,
            int nshots, int ndet, const uint8_t *syn, int K, float cut,
            uint8_t *pred, double *logmass, double *conf)
{
    int cap = 2 * K + 16;
    int bits = 4;
    while ((1 << bits) < 3 * cap) bits++;
    uint32_t hmask = (1u << bits) - 1;
    State *cur = malloc(sizeof(State) * cap);
    State *nxt = malloc(sizeof(State) * cap);
    Slot *tab = calloc((size_t)1 << bits, sizeof(Slot));
    int hist[4096];
    uint32_t stamp = 0;

    for (int sh = 0; sh < nshots; sh++) {
        const uint8_t *y = syn + (size_t)sh * ndet;
        int n = 1;
        double ls = 0.0;
        cur[0].lo = 0; cur[0].hi = 0; cur[0].pr = 1; cur[0].s = 1;
        for (int j = 0; j < nm && n > 0; j++) {
            int kj = k[j];
            const int32_t *sl = slot + j * MAXD;
            uint64_t olo = 0, ohi = 0;
            for (int i = 0; i < kj; i++) {
                if (isnew[j * MAXD + i] && y[det[j * MAXD + i]]) {
                    if (sl[i] < 64) olo |= 1ULL << sl[i];
                    else ohi |= 1ULL << (sl[i] - 64);
                }
            }
            const float *a = t0 + off[j], *b = t1 + off[j];
            float od = odds[j];
            stamp++;
            if (stamp == 0) { memset(tab, 0, sizeof(Slot) << bits); stamp = 1; }
            int m = 0;
            float smax = 0;
            for (int q = 0; q < n; q++) {
                uint64_t lo = cur[q].lo ^ olo, hi = cur[q].hi ^ ohi;
                unsigned pat = 0;
                for (int i = 0; i < kj; i++) {
                    int x = sl[i];
                    uint64_t w = x < 64 ? lo : hi;
                    pat |= (unsigned)((w >> (x & 63)) & 1) << i;
                }
                for (int f = 0; f < 2; f++) {
                    float s, pr;
                    uint64_t clo = lo, chi = hi;
                    if (f == 0) { s = cur[q].s * a[pat]; pr = cur[q].pr; }
                    else { s = cur[q].s * b[pat]; pr = cur[q].pr * od; clo ^= mlo[j]; chi ^= mhi[j]; }
                    if (!(s > cut)) continue;
                    uint64_t hv = (clo * 0x9E3779B97F4A7C15ULL) ^ (chi * 0xC2B2AE3D27D4EB4FULL);
                    hv ^= hv >> 29;
                    hv *= 0xBF58476D1CE4E5B9ULL;
                    uint32_t h = (uint32_t)(hv >> 32) & hmask;
                    for (;;) {
                        if (tab[h].stamp != stamp) {
                            tab[h].stamp = stamp; tab[h].idx = m;
                            nxt[m].lo = clo; nxt[m].hi = chi; nxt[m].pr = pr; nxt[m].s = s;
                            if (s > smax) smax = s;
                            m++;
                            break;
                        }
                        State *e = &nxt[tab[h].idx];
                        if (e->lo == clo && e->hi == chi) {
                            e->pr += pr; e->s += s;
                            if (e->s > smax) smax = e->s;
                            break;
                        }
                        h = (h + 1) & hmask;
                    }
                }
            }
            if (m == 0) { n = 0; break; }
            float inv = 1.0f / smax;
            float thr = smax * cut;
            if (m > K) {
                memset(hist, 0, sizeof(hist));
                for (int q = 0; q < m; q++) {
                    int bin = (int)(fbits(1.0f) >> 19) - (int)(fbits(nxt[q].s * inv) >> 19);
                    if (bin < 0) bin = 0;
                    if (bin > 4095) bin = 4095;
                    hist[bin]++;
                }
                int acc = 0, bin = 0;
                while (bin < 4095 && acc + hist[bin] <= K) { acc += hist[bin]; bin++; }
                int n2 = 0, room = K - acc;
                for (int q = 0; q < m; q++) {
                    int bq = (int)(fbits(1.0f) >> 19) - (int)(fbits(nxt[q].s * inv) >> 19);
                    if (bq < 0) bq = 0;
                    if (bq > 4095) bq = 4095;
                    if (bq < bin || (bq == bin && room > 0)) {
                        if (bq == bin) room--;
                        if (nxt[q].s >= thr) nxt[n2++] = nxt[q];
                    }
                }
                m = n2;
            } else {
                int n2 = 0;
                for (int q = 0; q < m; q++) if (nxt[q].s >= thr) nxt[n2++] = nxt[q];
                m = n2;
            }
            for (int q = 0; q < m; q++) { nxt[q].s *= inv; nxt[q].pr *= inv; }
            ls -= log((double)inv);
            State *tmp = cur; cur = nxt; nxt = tmp;
            n = m;
        }
        double p0 = 0, p1 = 0;
        for (int q = 0; q < n; q++) {
            if (cur[q].hi >> 63) p1 += cur[q].pr; else p0 += cur[q].pr;
        }
        double tot = p0 + p1;
        if (tot > 0) {
            pred[sh] = p1 > p0;
            logmass[sh] = ls + log(tot);
            conf[sh] = (p0 < p1 ? p0 : p1) / tot;
        } else {
            pred[sh] = 0; logmass[sh] = -1e300; conf[sh] = 0.5;
        }
    }
    free(cur); free(nxt); free(tab);
}
"""

MAXD = 12


def compile_library():
    folder = tempfile.mkdtemp()
    src = os.path.join(folder, "beam.c")
    lib = os.path.join(folder, "beam.so")
    with open(src, "w") as f:
        f.write(C_SOURCE)
    for compiler in ("gcc", "cc", "clang", "g++", "tcc"):
        for flags in (["-O3", "-march=native"], ["-O2"]):
            cmd = [compiler] + flags + ["-shared", "-fPIC", src, "-o", lib, "-lm"]
            if compiler == "g++":
                raise RuntimeError("no C compiler available")
            try:
                subprocess.run(cmd, check=True, capture_output=True)
                return ct.CDLL(lib)
            except (OSError, subprocess.CalledProcessError):
                pass
    raise RuntimeError("no C compiler available")


def build_problem(mechs, order, alpha=0.8):
    """mechs: list of (detector tuple, obs, p). order: detector ids in sweep order."""
    rank = {d: i for i, d in enumerate(order)}
    ms = sorted(mechs, key=lambda m: (min(rank[d] for d in m[0]),
                                      max(rank[d] for d in m[0])))
    nm = len(ms)
    last, mass = {}, {}
    for j, (ds, _, p) in enumerate(ms):
        for d in ds:
            last[d] = j
            mass[d] = mass.get(d, 0.0) + p

    def weight(x):
        return min(x, 0.5) ** alpha

    k = np.zeros(nm, np.int32)
    slot = np.zeros((nm, MAXD), np.int32)
    det = np.zeros((nm, MAXD), np.int32)
    isnew = np.zeros((nm, MAXD), np.int32)
    odds = np.zeros(nm, np.float32)
    off = np.zeros(nm, np.int64)
    mlo = np.zeros(nm, np.uint64)
    mhi = np.zeros(nm, np.uint64)
    t0, t1 = [], []
    free = list(range(126, -1, -1))
    where = {}
    total = 0
    for j, (ds, obs, p) in enumerate(ms):
        ds = sorted(ds, key=rank.get)
        k[j] = len(ds)
        od = p / (1 - p)
        odds[j] = od
        a = np.ones(1)
        b = np.full(1, od)
        lo, hi = 0, (1 << 63) if obs else 0
        for i, d in enumerate(ds):
            if d not in where:
                where[d] = free.pop()
                isnew[j, i] = 1
            s = where[d]
            slot[j, i] = s
            det[j, i] = d
            if s < 64:
                lo |= 1 << s
            else:
                hi |= 1 << (s - 64)
            gold = weight(mass[d])
            mass[d] -= p
            gnew = 0.0 if last[d] == j else weight(max(mass[d], 1e-9))
            a = np.concatenate([a, a * (gnew / gold)])
            b = np.concatenate([b * gnew, b / gold])
        for d in ds:
            if last[d] == j:
                free.append(where[d])
        mlo[j] = lo
        mhi[j] = hi
        off[j] = total
        total += len(a)
        t0.append(a)
        t1.append(b)
    t0 = np.concatenate(t0).astype(np.float32)
    t1 = np.concatenate(t1).astype(np.float32)
    return (nm, k, slot, det, isnew, t0, t1, odds, off, mlo, mhi)


def solve():
    c = stim.Circuit.generated(
        "color_code:memory_xyz", distance=7, rounds=7,
        after_clifford_depolarization=0.0015,
        before_round_data_depolarization=0.0015,
        before_measure_flip_probability=0.0015,
        after_reset_flip_probability=0.0015)
    dem = c.detector_error_model(decompose_errors=False).flattened()
    merged = {}
    for inst in dem:
        if inst.type != "error":
            continue
        p = inst.args_copy()[0]
        ds, obs = set(), 0
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                ds ^= {t.val}
            elif t.is_logical_observable_id() and t.val == 0:
                obs ^= 1
        if not ds or p <= 0:
            continue
        key = (tuple(sorted(ds)), obs)
        q = merged.get(key, 0.0)
        merged[key] = q * (1 - p) + p * (1 - q)
    mechs = [(ds, obs, p) for (ds, obs), p in merged.items()]

    ndet = c.num_detectors
    coords = c.get_detector_coordinates()

    def xyz(d):
        v = list(coords.get(d, [])) + [0, 0, 0]
        return v[0], v[1], v[2]

    fwd = sorted(range(ndet), key=lambda d: (xyz(d)[2], xyz(d)[0], xyz(d)[1]))
    bwd = fwd[::-1]
    alt = sorted(range(ndet), key=lambda d: (xyz(d)[2], -xyz(d)[0], xyz(d)[1]))
    problems = [build_problem(mechs, o) for o in (fwd, bwd, alt, alt[::-1])]
    lib = compile_library()

    def ptr(a):
        return a.ctypes.data_as(ct.c_void_p)

    def run_chunk(prob, syn, K):
        n = len(syn)
        pred = np.zeros(n, np.uint8)
        logmass = np.zeros(n)
        conf = np.zeros(n)
        nm = prob[0]
        lib.decode(ct.c_int(nm), *[ptr(a) for a in prob[1:]],
                   ct.c_int(n), ct.c_int(ndet), ptr(syn), ct.c_int(int(K)),
                   ct.c_float(1e-9), ptr(pred), ptr(logmass), ptr(conf))
        return pred, logmass, conf

    def run(pool, prob, syn, K):
        if len(syn) == 0:
            return np.zeros(0, np.uint8), np.zeros(0), np.zeros(0)
        parts = np.array_split(np.arange(len(syn)), min(len(syn), 32))
        res = list(pool.map(
            lambda ix: run_chunk(prob, np.ascontiguousarray(syn[ix]), K), parts))
        return tuple(np.concatenate([r[i] for r in res]) for i in range(3))

    def decoder(dets):
        start = time.time()
        syn_all = np.ascontiguousarray(dets, dtype=np.uint8)
        out = np.zeros(len(syn_all), dtype=bool)
        nontrivial = np.flatnonzero(syn_all.any(axis=1))
        if len(nontrivial) == 0:
            return out
        uniq, inverse = np.unique(syn_all[nontrivial], axis=0, return_inverse=True)
        inverse = np.asarray(inverse).reshape(-1)
        # Shuffle so that progress-based time estimates are representative.
        perm = np.random.default_rng(1).permutation(len(uniq))
        n = len(uniq)
        pred = np.zeros(n, np.uint8)
        best = np.full(n, -np.inf)
        hard = np.zeros(n, bool)

        def update(ix, res):
            better = res[1] > best[ix]
            sel = ix[better]
            pred[sel] = res[0][better]
            best[sel] = res[1][better]

        with ThreadPoolExecutor(os.cpu_count() and min(4, os.cpu_count())) as pool:
            K1 = 300
            done = 0
            chunk = 1000
            while done < n:
                t = time.time()
                ix = perm[done:done + chunk]
                r0 = run(pool, problems[0], uniq[ix], K1)
                r1 = run(pool, problems[1], uniq[ix], K1)
                update(ix, r0)
                update(ix, r1)
                hard[ix] = ((r0[0] != r1[0]) | (r0[2] > 0.05) | (r1[2] > 0.05)
                            | (r0[1] < -1e200) | (r1[1] < -1e200))
                done += len(ix)
                rate = (time.time() - t) / len(ix)
                remaining = (n - done) * rate
                budget = 650 - (time.time() - start)
                if remaining > budget:
                    K1 = max(40, int(K1 * max(budget, 30) / remaining))
                elif remaining < 0.35 * budget:
                    K1 = min(600, int(K1 * 1.4))

            todo = np.flatnonzero(hard)
            # Escalate the ambiguous shots with wider beams and more sweep orders.
            for prob_index, K2 in ((0, 2000), (1, 2000), (2, 2000), (3, 2000),
                                   (0, 8000), (1, 8000)):
                done = 0
                while done < len(todo):
                    if time.time() - start > 950:
                        break
                    ix = todo[done:done + 64]
                    update(ix, run(pool, problems[prob_index], uniq[ix], K2))
                    done += len(ix)

        out[nontrivial] = pred[inverse].astype(bool)
        return out

    return decoder
