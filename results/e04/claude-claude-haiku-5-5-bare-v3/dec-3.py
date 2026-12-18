import numpy as np
import stim
import pymatching


def _circuit():
    return stim.Circuit.generated(
        "color_code:memory_xyz",
        distance=5,
        rounds=2,
        after_clifford_depolarization=0.003,
        before_round_data_depolarization=0.003,
        before_measure_flip_probability=0.003,
        after_reset_flip_probability=0.003,
    )


def _graphlike_dem(dem):
    """Drop any error whose decomposed components touch more than 2 detectors."""
    out = stim.DetectorErrorModel()
    for inst in dem.flattened():
        if inst.type != "error":
            out.append(inst.type, inst.args_copy(), inst.targets_copy())
            continue
        comps, cur = [], []
        for t in inst.targets_copy():
            if t.is_separator():
                comps.append(cur)
                cur = []
            else:
                cur.append(t)
        comps.append(cur)
        if all(sum(1 for t in comp if t.is_relative_detector_id()) <= 2 for comp in comps):
            out.append(inst.type, inst.args_copy(), inst.targets_copy())
    return out


def solve():
    c = _circuit()
    dem = c.detector_error_model(
        decompose_errors=True,
        ignore_decomposition_failures=True,
    )
    try:
        matching = pymatching.Matching.from_detector_error_model(dem)
    except ValueError:
        matching = pymatching.Matching.from_detector_error_model(_graphlike_dem(dem))

    def decoder(detector_outcomes):
        dets = np.asarray(detector_outcomes, dtype=np.uint8)
        if dets.ndim == 1:
            dets = dets.reshape(1, -1)
        preds = matching.decode_batch(dets)
        return np.asarray(preds[:, 0], dtype=bool)

    return decoder
