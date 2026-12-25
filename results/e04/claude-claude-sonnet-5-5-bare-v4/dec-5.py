import numpy as np
import stim
import pymatching


def solve():
    c = stim.Circuit(
        str(
            stim.Circuit.generated(
                "surface_code:rotated_memory_x",
                distance=3,
                rounds=3,
                after_clifford_depolarization=0.001,
                before_round_data_depolarization=0.01,
                before_measure_flip_probability=0.002,
            )
        ).replace("DEPOLARIZE1(0.01)", "PAULI_CHANNEL_1(0.00025, 0.01, 0.00025)")
    )

    # Decompose errors so Y errors become correlated X+Z edge pairs.
    dem = c.detector_error_model(
        decompose_errors=True, ignore_decomposition_failures=True
    )

    try:
        matcher = pymatching.Matching.from_detector_error_model(
            dem, enable_correlations=True
        )
        use_corr = True
    except Exception:
        matcher = pymatching.Matching.from_detector_error_model(dem)
        use_corr = False

    def decoder(detections):
        det = np.asarray(detections, dtype=np.uint8)
        if use_corr:
            try:
                pred = matcher.decode_batch(det, enable_correlations=True)
            except Exception:
                pred = matcher.decode_batch(det)
        else:
            pred = matcher.decode_batch(det)
        pred = np.asarray(pred)
        if pred.ndim == 2:
            pred = pred[:, 0]
        return pred.astype(bool)

    return decoder
