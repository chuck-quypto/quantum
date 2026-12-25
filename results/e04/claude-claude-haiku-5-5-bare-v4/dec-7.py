import numpy as np
import stim
import pymatching


def solve():
    c = stim.Circuit.generated(
        "color_code:memory_xyz",
        distance=5,
        rounds=5,
        after_clifford_depolarization=0.002,
        before_round_data_depolarization=0.002,
        before_measure_flip_probability=0.002,
        after_reset_flip_probability=0.002,
    )

    # Decompose hyperedges into graphlike errors so MWPM can be used.
    try:
        dem = c.detector_error_model(decompose_errors=True)
    except ValueError:
        dem = c.detector_error_model(
            decompose_errors=True, ignore_decomposition_failures=True
        )

    matcher = pymatching.Matching.from_detector_error_model(dem)

    def decoder(detector_outcomes):
        dets = np.asarray(detector_outcomes, dtype=np.uint8)
        if dets.ndim == 1:
            dets = dets.reshape(1, -1)
        preds = matcher.decode_batch(dets)
        preds = np.asarray(preds)
        if preds.ndim == 1:
            return preds.astype(bool)
        return preds[:, 0].astype(bool)

    return decoder
