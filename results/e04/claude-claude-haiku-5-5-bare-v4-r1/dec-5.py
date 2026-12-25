import numpy as np
import stim
import pymatching


def _build_circuit() -> stim.Circuit:
    text = str(
        stim.Circuit.generated(
            "surface_code:rotated_memory_x",
            distance=3,
            rounds=3,
            after_clifford_depolarization=0.001,
            before_round_data_depolarization=0.01,
            before_measure_flip_probability=0.002,
        )
    ).replace("DEPOLARIZE1(0.01)", "PAULI_CHANNEL_1(0.00025, 0.01, 0.00025)")
    return stim.Circuit(text)


def solve():
    c = _build_circuit()

    # Build the detector error model from the actual (Y-biased) noisy circuit.
    try:
        dem = c.detector_error_model(decompose_errors=True)
    except ValueError:
        dem = c.detector_error_model(
            decompose_errors=True, ignore_decomposition_failures=True
        )

    matching = pymatching.Matching.from_detector_error_model(dem)

    def decoder(detector_outcomes: np.ndarray) -> np.ndarray:
        dets = np.asarray(detector_outcomes, dtype=np.uint8)
        if dets.ndim == 1:
            dets = dets.reshape(1, -1)
        if dets.shape[0] == 0:
            return np.zeros((0,), dtype=bool)
        preds = matching.decode_batch(dets)
        preds = np.asarray(preds, dtype=np.uint8)
        if preds.ndim == 1:
            return preds.astype(bool)
        return preds[:, 0].astype(bool)

    return decoder
