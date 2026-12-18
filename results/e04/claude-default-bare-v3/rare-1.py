import numpy as np
import stim
import pymatching


def solve():
    c = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=3,
        rounds=3,
        after_clifford_depolarization=0.0002,
        before_round_data_depolarization=0.0002,
        before_measure_flip_probability=0.0002,
        after_reset_flip_probability=0.0002,
    )
    dem = c.detector_error_model(decompose_errors=True)
    m = pymatching.Matching.from_detector_error_model(dem)
    num_det = c.num_detectors

    # Find detectors in matching-graph components that can affect observable 0.
    parent = list(range(num_det))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    edges = m.edges()
    for u, v, attr in edges:
        if u is not None and v is not None and u < num_det and v < num_det:
            ru, rv = find(u), find(v)
            if ru != rv:
                parent[ru] = rv
    relevant_roots = set()
    for u, v, attr in edges:
        if attr.get("fault_ids"):
            for x in (u, v):
                if x is not None and x < num_det:
                    relevant_roots.add(find(x))
    R = [d for d in range(num_det) if find(d) in relevant_roots]
    n = len(R)
    pos = {d: i for i, d in enumerate(R)}

    # Exact distribution over (relevant syndrome, observable) from the
    # independent error mechanisms of the DEM (marginalising other detectors).
    size = 1 << (n + 1)
    P = np.zeros(size, dtype=np.float64)
    P[0] = 1.0
    idx = np.arange(size, dtype=np.int64)
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        p = inst.args_copy()[0]
        mask = 0
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                if t.val in pos:
                    mask ^= 1 << pos[t.val]
            elif t.is_logical_observable_id():
                if t.val == 0:
                    mask ^= 1 << n
        if mask == 0:
            continue
        P = (1.0 - p) * P + p * P[idx ^ mask]

    # Decode every relevant syndrome.
    ns = 1 << n
    s = np.arange(ns, dtype=np.int64)
    synd = np.zeros((ns, num_det), dtype=np.uint8)
    for d, i in pos.items():
        synd[:, d] = (s >> i) & 1
    pred = m.decode_batch(synd)
    pred = np.asarray(pred).reshape(ns, -1)[:, 0].astype(np.int64) & 1

    # Failure: actual observable != prediction.
    wrong = s | ((1 - pred) << n)
    return float(P[wrong].sum())
