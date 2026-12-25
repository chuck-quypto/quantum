import numpy as np
import stim
import pymatching


def _build_circuit():
    return stim.Circuit.generated(
        "color_code:memory_xyz",
        distance=5,
        rounds=5,
        after_clifford_depolarization=0.002,
        before_round_data_depolarization=0.002,
        before_measure_flip_probability=0.002,
        after_reset_flip_probability=0.002,
    )


def _matching_decoder(dem):
    matcher = pymatching.Matching.from_detector_error_model(dem)

    def decode(dets):
        dets = np.asarray(dets, dtype=np.uint8)
        pred = np.asarray(matcher.decode_batch(dets))
        if pred.ndim == 2:
            pred = pred[:, 0]
        return pred.astype(bool)

    return decode


def _bposd_decoder(dem):
    # Fallback for DEMs that cannot be decomposed into a graph.
    from ldpc import BpOsdDecoder

    num_dets = dem.num_detectors
    cols_h, cols_l, priors = [], [], []
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        p = inst.args_copy()[0]
        dets = [t.val for t in inst.targets_copy() if t.is_relative_detector_id()]
        obs = [t.val for t in inst.targets_copy() if t.is_logical_observable_id()]
        col = np.zeros(num_dets, dtype=np.uint8)
        for d in dets:
            col[d] ^= 1
        cols_h.append(col)
        cols_l.append(1 if obs else 0)
        priors.append(min(max(p, 1e-12), 1 - 1e-12))

    H = np.stack(cols_h, axis=1).astype(np.uint8)
    L = np.asarray(cols_l, dtype=np.uint8)
    priors = np.asarray(priors, dtype=float)

    decoder = BpOsdDecoder(
        H,
        error_channel=list(priors),
        max_iter=max(50, H.shape[1]),
        bp_method="minimum_sum",
        ms_scaling_factor=0.625,
        osd_method="osd_cs",
        osd_order=4,
    )

    def decode(dets):
        dets = np.asarray(dets, dtype=np.uint8)
        out = np.zeros(dets.shape[0], dtype=bool)
        for i in range(dets.shape[0]):
            e = np.asarray(decoder.decode(dets[i]), dtype=np.uint8)
            out[i] = bool(int(np.dot(L, e)) & 1)
        return out

    return decode


def solve():
    circuit = _build_circuit()
    try:
        dem = circuit.detector_error_model(decompose_errors=True)
        return _matching_decoder(dem)
    except Exception:
        dem = circuit.detector_error_model(decompose_errors=False)
        return _bposd_decoder(dem)
