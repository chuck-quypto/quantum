import multiprocessing as mp

import numpy as np
import scipy.sparse as sp
import stim
from ldpc import BpOsdDecoder

_DECODER = None
_OBS = None


def _init_worker(H, priors, obs):
    global _DECODER, _OBS
    _DECODER = BpOsdDecoder(
        H,
        error_channel=list(priors),
        max_iter=100,
        bp_method="product_sum",
        osd_method="osd_cs",
        osd_order=10,
    )
    _OBS = obs


def _decode_chunk(syndromes):
    out = np.zeros(len(syndromes), dtype=bool)
    for i, s in enumerate(syndromes):
        if s.any():
            e = _DECODER.decode(s)
            out[i] = bool(np.dot(_OBS, e.astype(np.int64)) & 1)
    return out


def _build_model(circuit):
    dem = circuit.detector_error_model(decompose_errors=False).flattened()
    mechanisms = {}
    for inst in dem:
        if inst.type != "error":
            continue
        p = inst.args_copy()[0]
        dets = set()
        obs = 0
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                dets ^= {t.val}
            elif t.is_logical_observable_id() and t.val == 0:
                obs ^= 1
        key = (tuple(sorted(dets)), obs)
        if not key[0]:
            continue
        q = mechanisms.get(key, 0.0)
        mechanisms[key] = q * (1 - p) + p * (1 - q)

    rows, cols = [], []
    priors = np.zeros(len(mechanisms))
    obs_vec = np.zeros(len(mechanisms), dtype=np.int64)
    for j, ((dets, obs), p) in enumerate(mechanisms.items()):
        priors[j] = p
        obs_vec[j] = obs
        rows.extend(dets)
        cols.extend([j] * len(dets))
    H = sp.csr_matrix(
        (np.ones(len(rows), dtype=np.uint8), (rows, cols)),
        shape=(circuit.num_detectors, len(mechanisms)),
    )
    return H, priors, obs_vec


def solve():
    circuit = stim.Circuit.generated(
        "color_code:memory_xyz",
        distance=5,
        rounds=5,
        after_clifford_depolarization=0.002,
        before_round_data_depolarization=0.002,
        before_measure_flip_probability=0.002,
        after_reset_flip_probability=0.002,
    )
    model = _build_model(circuit)

    def decoder(detectors):
        detectors = np.asarray(detectors, dtype=np.uint8)
        unique, inverse = np.unique(detectors, axis=0, return_inverse=True)
        inverse = np.asarray(inverse).reshape(-1)
        chunks = [unique[i:i + 200] for i in range(0, len(unique), 200)]
        if not chunks:
            return np.zeros(0, dtype=bool)
        ctx = mp.get_context("fork")
        with ctx.Pool(4, initializer=_init_worker, initargs=model) as pool:
            results = pool.map(_decode_chunk, chunks, chunksize=1)
        return np.concatenate(results)[inverse]

    return decoder
