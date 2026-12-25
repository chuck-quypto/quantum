import numpy as np
import stim
import pymatching

# CIRCUIT and TRAIN_PATH are defined at the top of this file.
CIRCUIT = """
R 0 1 2 3 4 5 6 7 8
TICK
DEPOLARIZE1(0.01) 0 2 4 6 8
CX 0 1 2 3 4 5 6 7
DEPOLARIZE2(0.01) 0 1 2 3 4 5 6 7
TICK
CX 2 1 4 3 6 5 8 7
DEPOLARIZE2(0.01) 2 1 4 3 6 5 8 7
TICK
X_ERROR(0.01) 1 3 5 7
MR 1 3 5 7
DETECTOR(1, 0) rec[-4]
DETECTOR(3, 0) rec[-3]
DETECTOR(5, 0) rec[-2]
DETECTOR(7, 0) rec[-1]
REPEAT 2 {
    TICK
    DEPOLARIZE1(0.01) 0 2 4 6 8
    CX 0 1 2 3 4 5 6 7
    DEPOLARIZE2(0.01) 0 1 2 3 4 5 6 7
    TICK
    CX 2 1 4 3 6 5 8 7
    DEPOLARIZE2(0.01) 2 1 4 3 6 5 8 7
    TICK
    X_ERROR(0.01) 1 3 5 7
    MR 1 3 5 7
    SHIFT_COORDS(0, 1)
    DETECTOR(1, 0) rec[-4] rec[-8]
    DETECTOR(3, 0) rec[-3] rec[-7]
    DETECTOR(5, 0) rec[-2] rec[-6]
    DETECTOR(7, 0) rec[-1] rec[-5]
}
X_ERROR(0.01) 0 2 4 6 8
M 0 2 4 6 8
DETECTOR(1, 1) rec[-4] rec[-5] rec[-9]
DETECTOR(3, 1) rec[-3] rec[-4] rec[-8]
DETECTOR(5, 1) rec[-2] rec[-3] rec[-7]
DETECTOR(7, 1) rec[-1] rec[-2] rec[-6]
OBSERVABLE_INCLUDE(0) rec[-1]
"""

# Syndromes seen at least this often in training use the empirical
# majority observable; rarer ones fall back to matching.
MIN_COUNT = 4


def solve():
    circuit = stim.Circuit(CIRCUIT)
    n_det = circuit.num_detectors
    n_obs = circuit.num_observables

    # Load the device training shots: detectors followed by observable 0.
    raw = np.asarray(
        stim.read_shot_data_file(
            path=TRAIN_PATH,
            format="b8",
            num_detectors=n_det,
            num_observables=n_obs,
        )
    )
    raw = raw.reshape(-1, n_det + n_obs).astype(bool)
    train_dets = raw[:, :n_det]
    train_obs = raw[:, n_det]

    weights = (1 << np.arange(n_det, dtype=np.int64))

    def keys_of(dets):
        return dets.astype(np.int64) @ weights

    # Empirical per-syndrome statistics from the real device.
    size = 1 << n_det
    train_keys = keys_of(train_dets)
    counts = np.bincount(train_keys, minlength=size)
    ones = np.bincount(
        train_keys, weights=train_obs.astype(np.float64), minlength=size
    )
    table = 2 * ones > counts
    trusted = (counts >= MIN_COUNT) & (2 * ones != counts)

    # Matching decoder built from the annotated circuit for rare syndromes.
    dem = circuit.detector_error_model(decompose_errors=True)
    matcher = pymatching.Matching.from_detector_error_model(dem)

    def decoder(detectors):
        d = np.asarray(detectors).astype(bool)
        d = d.reshape(d.shape[0], n_det)
        k = keys_of(d)

        pred = np.zeros(d.shape[0], dtype=bool)
        use_table = trusted[k]
        pred[use_table] = table[k[use_table]]

        rest = ~use_table
        if rest.any():
            fallback = matcher.decode_batch(d[rest].astype(np.uint8))
            pred[rest] = np.asarray(fallback)[:, 0].astype(bool)
        return pred

    return decoder
