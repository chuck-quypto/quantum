import numpy as np
import stim
import pymatching


def _build_circuit():
    return stim.Circuit(
        str(
            stim.Circuit.generated(
                "surface_code:rotated_memory_x",
                distance=5,
                rounds=5,
                after_clifford_depolarization=0.001,
                before_round_data_depolarization=0.006,
                before_measure_flip_probability=0.002,
            )
        ).replace("DEPOLARIZE1(0.006)", "PAULI_CHANNEL_1(0.00015, 0.006, 0.00015)")
    )


def solve():
    c = _build_circuit()
    dem = c.detector_error_model(decompose_errors=True)

    # Correlated matching captures the X/Z correlation of the dominant Y errors.
    try:
        matcher = pymatching.Matching.from_detector_error_model(
            dem, enable_correlations=True
        )
        use_corr = True
    except Exception:
        matcher = pymatching.Matching.from_detector_error_model(dem)
        use_corr = False

    def decoder(detections):
        det = np.asarray(detections, dtype=bool)
        if use_corr:
            try:
                pred = matcher.decode_batch(det, enable_correlations=True)
            except Exception:
                pred = pymatching.Matching.from_detector_error_model(dem).decode_batch(det)
        else:
            pred = matcher.decode_batch(det)
        pred = np.asarray(pred)
        if pred.ndim == 1:
            return pred.astype(bool)
        return pred[:, 0].astype(bool)

    return decoder
