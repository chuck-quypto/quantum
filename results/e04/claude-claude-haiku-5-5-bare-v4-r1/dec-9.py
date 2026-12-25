import numpy as np
import stim
import pymatching


def _build_circuit() -> stim.Circuit:
    base = stim.Circuit.generated(
        "surface_code:rotated_memory_x",
        distance=5,
        rounds=5,
        after_clifford_depolarization=0.001,
        before_round_data_depolarization=0.006,
        before_measure_flip_probability=0.002,
    )
    text = str(base).replace(
        "DEPOLARIZE1(0.006)",
        "PAULI_CHANNEL_1(0.00015, 0.006, 0.00015)",
    )
    return stim.Circuit(text)


def solve():
    c = _build_circuit()

    # Decomposed detector error model so MWPM gets a graphlike matching graph.
    # Y errors become correlated X+Z edges; the decomposition keeps them as
    # separate graph edges that the matcher can use.
    dem = c.detector_error_model(
        decompose_errors=True,
        ignore_decomposition_failures=True,
        allow_gauge_detectors=False,
    )
    matching = pymatching.Matching.from_detector_error_model(dem)
    num_dets = c.num_detectors

    def decoder(detector_outcomes: np.ndarray) -> np.ndarray:
        dets = np.asarray(detector_outcomes)
        if dets.ndim == 1:
            dets = dets.reshape(1, -1)
        if dets.shape[1] != num_dets:
            raise ValueError(
                f"expected {num_dets} detectors per shot, got {dets.shape[1]}"
            )
        dets = dets.astype(np.uint8, copy=False)
        preds = matching.decode_batch(dets)
        preds = np.asarray(preds).reshape(dets.shape[0], -1)
        return preds[:, 0].astype(bool)

    return decoder
