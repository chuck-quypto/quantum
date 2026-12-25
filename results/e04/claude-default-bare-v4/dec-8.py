import numpy as np
import stim
import pymatching


def _build_dem(circuit, dets):
    """Rebuild the matching graph with edge probabilities estimated from real data."""
    dem = circuit.detector_error_model(decompose_errors=True)
    edges = {}
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        comp_d, comp_o = [], False
        groups = []
        for t in inst.targets_copy():
            if t.is_separator():
                groups.append((tuple(sorted(comp_d)), comp_o))
                comp_d, comp_o = [], False
            elif t.is_relative_detector_id():
                comp_d.append(t.val)
            elif t.is_logical_observable_id():
                comp_o = not comp_o
        groups.append((tuple(sorted(comp_d)), comp_o))
        for d, o in groups:
            if 1 <= len(d) <= 2 and d not in edges:
                edges[d] = o

    X = dets.astype(np.float64)
    m = X.mean(axis=0)
    M2 = (X.T @ X) / X.shape[0]

    probs = {}
    for d in edges:
        if len(d) == 2:
            i, j = d
            num = M2[i, j] - m[i] * m[j]
            den = 1 - 2 * m[i] - 2 * m[j] + 4 * M2[i, j]
            val = 1 - 4 * num / den if den > 1e-12 else 1.0
            val = min(max(val, 0.0), 1.0)
            probs[d] = 0.5 - 0.5 * np.sqrt(val)

    nd = dets.shape[1]
    for d in edges:
        if len(d) == 1:
            i = d[0]
            prod = 1.0
            for e, p in probs.items():
                if len(e) == 2 and i in e:
                    prod *= (1 - 2 * p)
            ratio = (1 - 2 * m[i]) / prod if prod > 1e-12 else 1.0
            probs[d] = 0.5 * (1 - min(ratio, 1.0))

    lines = []
    for d, o in edges.items():
        p = float(np.clip(probs.get(d, 1e-6), 1e-7, 0.49))
        s = f"error({p}) " + " ".join(f"D{k}" for k in d)
        if o:
            s += " L0"
        lines.append(s)
    for k in range(nd):
        lines.append(f"detector D{k}")
    return stim.DetectorErrorModel("\n".join(lines))


def solve():
    circuit = stim.Circuit(CIRCUIT)
    nd = circuit.num_detectors
    dets, obs = stim.read_shot_data_file(
        path=TRAIN_PATH,
        format="b8",
        num_detectors=nd,
        num_observables=1,
        separate_observables=True,
    )
    dets = dets.astype(bool)
    obs = obs[:, 0].astype(bool)

    try:
        dem = _build_dem(circuit, dets)
        matching = pymatching.Matching.from_detector_error_model(dem)
    except Exception:
        matching = pymatching.Matching.from_detector_error_model(
            circuit.detector_error_model(decompose_errors=True)
        )

    if nd > 22:
        def decoder(d):
            return np.asarray(matching.decode_batch(np.asarray(d, dtype=np.uint8)))[:, 0].astype(bool)
        return decoder

    weights = (1 << np.arange(nd, dtype=np.int64))
    n = 1 << nd
    keys = dets.astype(np.int64) @ weights
    n1 = np.bincount(keys[obs], minlength=n).astype(np.float64)
    n0 = np.bincount(keys[~obs], minlength=n).astype(np.float64)

    all_syn = ((np.arange(n, dtype=np.int64)[:, None] >> np.arange(nd)) & 1).astype(np.uint8)
    mw = np.asarray(matching.decode_batch(all_syn))[:, 0].astype(bool)

    prior = 1.5
    score = n1 - n0 + np.where(mw, prior, -prior)
    table = score > 0

    def decoder(d):
        d = np.asarray(d, dtype=bool)
        k = d.astype(np.int64) @ weights
        return table[k]

    return decoder
