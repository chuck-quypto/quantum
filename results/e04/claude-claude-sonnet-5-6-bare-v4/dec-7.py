
Bash
{"command":"cd /tmp/tmp70080jgg; sed -i 's/max_iter=100,/max_iter=100, schedule=\"serial\",/; s/bp_method=\"minimum_sum\", ms_scaling_factor=0.625,/bp_method=\"product_sum\",/' solution.py; sed -i 's/seed=1)/seed=98765)/' t.py; taskset -c 0-3 timeout 600 python3 t.py; sed -i 's/seed=98765)/seed=555)/' t.py; taskset -c 0-3 timeout 600 python3 t.py; cat solution.py","description":"Apply best setting and verify on new seeds"}

result
0.0135 15.53530764579773
0.0134 15.579993486404419
import numpy as np
import stim
import scipy.sparse as sp
from multiprocessing import get_context
from ldpc import BpOsdDecoder

_G = {}


def _model():
    c = stim.Circuit.generated(
        "color_code:memory_xyz", distance=5, rounds=5,
        after_clifford_depolarization=0.002, before_round_data_depolarization=0.002,
        before_measure_flip_probability=0.002, after_reset_flip_probability=0.002)
    merged = {}
    for inst in c.detector_error_model().flattened():
        if inst.type != "error":
            continue
        p = inst.args_copy()[0]
        dets, obs = set(), 0
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                dets ^= {t.val}
            elif t.is_logical_observable_id():
                obs ^= 1
        key = (tuple(sorted(dets)), obs)
        q = merged.get(key, 0.0)
        merged[key] = p * (1 - q) + q * (1 - p)
    keys = list(merged)
    rows = [d for k in keys for d in k[0]]
    cols = [j for j, k in enumerate(keys) for _ in k[0]]
    H = sp.csr_matrix((np.ones(len(rows), np.uint8), (rows, cols)),
                      shape=(c.num_detectors, len(keys)))
    L = np.array([k[1] for k in keys], np.uint8)
    pri = np.array([merged[k] for k in keys])
    return H, L, pri


def _make():
    H, L, pri = _model()
    dec = BpOsdDecoder(H, error_channel=list(pri), max_iter=100, schedule="serial",
                       bp_method="product_sum",
                       osd_method="OSD_CS", osd_order=10)
    _G["d"] = (dec, L)


def _work(synd):
    if "d" not in _G:
        _make()
    dec, L = _G["d"]
    out = np.zeros(len(synd), bool)
    for i, s in enumerate(synd):
        out[i] = int(L[dec.decode(s) > 0].sum()) & 1
    return out


def solve():
    def decode(dets):
        dets = np.asarray(dets, dtype=np.uint8)
        uniq, inv = np.unique(dets, axis=0, return_inverse=True)
        chunks = np.array_split(uniq, max(1, min(64, len(uniq))))
        with get_context("fork").Pool(4) as pool:
            res = np.concatenate(pool.map(_work, chunks))
        return res[np.ravel(inv)]
    return decode