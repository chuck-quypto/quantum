import numpy as np
import stim
import pymatching


def _circuit():
    base = stim.Circuit.generated(
        "surface_code:rotated_memory_x",
        distance=5,
        rounds=5,
        after_clifford_depolarization=0.001,
        before_round_data_depolarization=0.006,
        before_measure_flip_probability=0.002,
    )
    return stim.Circuit(
        str(base).replace(
            "DEPOLARIZE1(0.006)", "PAULI_CHANNEL_1(0.00015, 0.006, 0.00015)"
        )
    )


def solve():
    c = _circuit()
    dem = c.detector_error_model(decompose_errors=True)

    # Y errors flip both X-type and Z-type detectors. Correlated matching
    # (pymatching >= 2.3) uses the Z-type detectors to locate the Y errors and
    # reweights the X-type graph that decides the observable.
    # NOTE: not run here. If the installed pymatching lacks enable_correlations,
    # this falls back to plain matching, which may not reach the 0.0015 target.
    correlated = True
    try:
        matching = pymatching.Matching.from_detector_error_model(
            dem, enable_correlations=True
        )
        test = np.zeros((2, c.num_detectors), dtype=np.uint8)
        matching.decode_batch(test, enable_correlations=True)
    except Exception:
        correlated = False
        matching = pymatching.Matching.from_detector_error_model(dem)

    def decoder(dets):
        dets = np.ascontiguousarray(np.asarray(dets).astype(np.uint8))
        if dets.ndim == 1:
            dets = dets.reshape(1, -1)
        if correlated:
            pred = matching.decode_batch(dets, enable_correlations=True)
        else:
            pred = matching.decode_batch(dets)
        pred = np.asarray(pred).reshape(dets.shape[0], -1)
        return pred[:, 0].astype(bool)

    return decoder
