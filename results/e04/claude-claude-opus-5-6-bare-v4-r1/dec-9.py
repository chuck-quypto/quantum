import math
import mmap
import os
import time

import numpy as np
import pymatching
import stim
from scipy.sparse import csc_matrix

SNAPSHOTS = (5, 10, 15)   # BP iterations whose posteriors are used for matching
CHUNK = 64
REFINE_SECONDS = 55.0     # wall-clock limit for the refinement stage
MAX_GAP = 10.0            # shots with a larger matching gap are left alone


def _circuit():
    return stim.Circuit(str(stim.Circuit.generated(
        "surface_code:rotated_memory_x",
        distance=5,
        rounds=5,
        after_clifford_depolarization=0.001,
        before_round_data_depolarization=0.006,
        before_measure_flip_probability=0.002,
    )).replace("DEPOLARIZE1(0.006)",
               "PAULI_CHANNEL_1(0.00015, 0.006, 0.00015)"))


def _phi(x):
    x = np.clip(x, 1e-6, 16.0)
    x *= 0.5
    np.tanh(x, out=x)
    np.log(x, out=x)
    np.negative(x, out=x)
    return x


class _Decoder:
    def __init__(self, circuit):
        dem = circuit.detector_error_model(
            decompose_errors=False, approximate_disjoint_errors=True
        ).flattened()
        nd = circuit.num_detectors

        # X-type detectors sit at the ancilla positions present at time 0.
        coords = circuit.get_detector_coordinates()
        t0 = min(v[2] for v in coords.values())
        positions = {(v[0], v[1]) for v in coords.values() if v[2] == t0}
        self.xdets = np.array(
            [d for d in range(nd) if tuple(coords[d][:2]) in positions])
        local = {int(d): i for i, d in enumerate(self.xdets)}
        lnode = len(self.xdets)  # extra node carrying the observable parity
        self.nodes = lnode + 1

        priors, checks, variables = [], [], []
        edge_index, edge_prob, edge_nodes = {}, [], []
        map_mech, map_edge = [], []
        for inst in dem:
            if inst.type != "error":
                continue
            p = inst.args_copy()[0]
            dets, obs = set(), False
            for t in inst.targets_copy():
                if t.is_relative_detector_id():
                    dets ^= {t.val}
                elif t.is_logical_observable_id():
                    obs = not obs
            if p <= 0 or not dets:
                continue
            m = len(priors)
            priors.append(p)
            for d in sorted(dets):
                checks.append(d)
                variables.append(m)
            key = sorted(local[d] for d in dets if d in local)
            if obs:
                key.append(lnode)
            if not key or len(key) > 2:
                continue
            key = tuple(key)
            if key not in edge_index:
                edge_index[key] = len(edge_prob)
                edge_prob.append(0.0)
                edge_nodes.append(key)
            e = edge_index[key]
            edge_prob[e] = edge_prob[e] * (1 - p) + p * (1 - edge_prob[e])
            map_mech.append(m)
            map_edge.append(e)

        # Tanner graph, messages stored sorted by check.
        priors = np.array(priors)
        checks = np.array(checks)
        variables = np.array(variables)
        order = np.argsort(checks, kind="stable")
        self.echeck = checks[order]
        self.evar = variables[order]
        self.cstart = np.flatnonzero(
            np.r_[True, self.echeck[1:] != self.echeck[:-1]])
        self.cids = self.echeck[self.cstart]
        self.eseg = np.cumsum(
            np.r_[False, self.echeck[1:] != self.echeck[:-1]])
        self.vperm = np.argsort(self.evar, kind="stable")
        sv = self.evar[self.vperm]
        self.vstart = np.flatnonzero(np.r_[True, sv[1:] != sv[:-1]])
        self.llr = np.log((1 - priors) / priors).astype(np.float32)

        # Mechanism -> matching edge map.
        map_mech = np.array(map_mech)
        map_edge = np.array(map_edge)
        order = np.argsort(map_edge, kind="stable")
        self.mperm = map_mech[order]
        se = map_edge[order]
        self.mstart = np.flatnonzero(np.r_[True, se[1:] != se[:-1]])

        rows, cols, frow, fcol = [], [], [], []
        for e, key in enumerate(edge_nodes):
            for n in key:
                rows.append(n)
                cols.append(e)
            if lnode in key:
                frow.append(0)
                fcol.append(e)
        ne = len(edge_nodes)
        self.H = csc_matrix(
            (np.ones(len(rows), dtype=np.uint8), (rows, cols)),
            shape=(self.nodes, ne))
        self.F = csc_matrix(
            (np.ones(len(frow), dtype=np.uint8), (frow, fcol)),
            shape=(1, ne))
        ep = np.array(edge_prob)
        self.base = self._matching(np.log((1 - ep) / ep))

    def _matching(self, weights):
        return pymatching.Matching.from_check_matrix(
            self.H, weights=weights, faults_matrix=self.F,
            use_virtual_boundary_node=True)

    def _posteriors(self, dets):
        """Sum-product BP; yields matching-edge probabilities at snapshots."""
        synd = 1.0 - 2.0 * dets[:, self.cids].astype(np.float32)
        v2c = np.repeat(self.llr[self.evar][None, :], len(dets), axis=0)
        for it in range(1, SNAPSHOTS[-1] + 1):
            sign = np.where(v2c < 0, np.float32(-1), np.float32(1))
            mag = _phi(np.abs(v2c))
            total = np.add.reduceat(mag, self.cstart, axis=1)
            stot = np.multiply.reduceat(sign, self.cstart, axis=1) * synd
            c2v = _phi(np.take(total, self.eseg, axis=1) - mag)
            c2v *= sign
            c2v *= np.take(stot, self.eseg, axis=1)
            post = np.add.reduceat(
                np.take(c2v, self.vperm, axis=1), self.vstart, axis=1)
            post += self.llr
            if it in SNAPSHOTS:
                q = 1.0 / (1.0 + np.exp(
                    np.clip(post, -30, 30).astype(np.float64)))
                yield np.add.reduceat(
                    np.take(q, self.mperm, axis=1), self.mstart, axis=1)
            v2c = np.take(post, self.evar, axis=1)
            v2c -= c2v

    def _refine(self, dets, xs):
        n = len(dets)
        score = np.zeros(n)
        pair = np.zeros((2, self.nodes), dtype=np.uint8)
        for probs in self._posteriors(dets):
            probs = np.clip(probs, 1e-9, 1 - 1e-6)
            weights = np.log((1 - probs) / probs)
            for i in range(n):
                pair[:, :-1] = xs[i]
                pair[1, -1] = 1
                _, w = self._matching(weights[i]).decode_batch(
                    pair, return_weights=True)
                score[i] += w[0] - w[1]
        return score > 0

    def _work(self, dets, xs, order, out, deadline):
        for s in range(0, len(order), CHUNK):
            if time.time() > deadline:
                break
            idx = order[s:s + CHUNK]
            out[idx] = self._refine(dets[idx], xs[idx])

    def __call__(self, dets):
        start = time.time()
        dets = np.asarray(dets, dtype=np.bool_)
        n = len(dets)
        if n == 0:
            return np.zeros(0, dtype=np.bool_)

        # Stage 1: plain matching in both logical classes, giving a gap.
        xs = dets[:, self.xdets].astype(np.uint8)
        full = np.zeros((n, self.nodes), dtype=np.uint8)
        full[:, :-1] = xs
        _, w0 = self.base.decode_batch(full, return_weights=True)
        full[:, -1] = 1
        _, w1 = self.base.decode_batch(full, return_weights=True)
        diff = np.asarray(w0) - np.asarray(w1)

        buf = mmap.mmap(-1, n)  # shared with forked workers
        out = np.frombuffer(buf, dtype=np.uint8)
        out[:] = diff > 0

        # Stage 2: belief-matching on ambiguous shots, hardest first.
        gap = np.abs(diff)
        order = np.argsort(gap, kind="stable")
        order = order[:int(np.count_nonzero(gap < MAX_GAP))]
        deadline = start + REFINE_SECONDS
        workers = max(1, min(4, os.cpu_count() or 1,
                             math.ceil(len(order) / CHUNK)))
        if workers == 1 or not hasattr(os, "fork"):
            self._work(dets, xs, order, out, deadline)
        else:
            pids = []
            for w in range(workers):
                pid = os.fork()
                if pid == 0:
                    code = 1
                    try:
                        self._work(dets, xs, order[w::workers], out, deadline)
                        code = 0
                    except BaseException:
                        import traceback
                        traceback.print_exc()
                    finally:
                        os._exit(code)
                pids.append(pid)
            failed = False
            for pid in pids:
                _, status = os.waitpid(pid, 0)
                failed = failed or status != 0
            if failed:
                raise RuntimeError("a decoding worker failed")
        return out.astype(np.bool_)


def solve():
    return _Decoder(_circuit())
