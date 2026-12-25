import numpy as np
import stim
import pymatching


def _build_circuit():
    base = stim.Circuit.generated(
        "surface_code:rotated_memory_x",
        distance=3,
        rounds=3,
        after_clifford_depolarization=0.001,
        before_round_data_depolarization=0.01,
        before_measure_flip_probability=0.002,
    )
    return stim.Circuit(
        str(base).replace(
            "DEPOLARIZE1(0.01)",
            "PAULI_CHANNEL_1(0.00025, 0.01, 0.00025)",
        )
    )


def solve():
    c = _build_circuit()

    # Decomposed DEM: each Y error is split into its X and Z detector edges,
    # which MWPM can match. This is what handles the Y-biased data noise.
    dem = c.detector_error_model(
        decompose_errors=True,
        ignore_decomposition_failures=True,
    )
    matching = pymatching.Matching.from_detector_error_model(dem)

    def decoder(detector_outcomes):
        dets = np.asarray(detector_outcomes).astype(np.uint8)
        if dets.ndim == 1:
            dets = dets.reshape(1, -1)
        preds = matching.decode_batch(dets)
        preds = np.asarray(preds)
        if preds.ndim == 1:
            return preds.astype(bool)
        return preds[:, 0].astype(bool)

    return decoder
