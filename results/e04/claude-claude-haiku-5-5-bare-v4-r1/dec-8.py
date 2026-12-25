import numpy as np
import stim
import pymatching

# CIRCUIT and TRAIN_PATH are defined at the top of this file, as specified.

# Minimum training count before a syndrome's lookup-table entry is trusted.
MIN_COUNT = 8


def _load_training(circuit, nd):
    raw = stim.read_shot_data_file(
        path=TRAIN_PATH,
        format="b8",
        num_detectors=nd,
        num_observables=1,
    )
    raw = np.asarray(raw, dtype=bool)
    return raw[:, :nd], raw[:, nd]


def solve():
    circuit = stim.Circuit(CIRCUIT)
    nd = circuit.num_detectors
    dets, obs = _load_training(circuit, nd)

    # Pack each detector row into an integer syndrome index.
    weights = (1 << np.arange(nd, dtype=np.int64))
    idx = dets.astype(np.int64) @ weights
    size = 1 << nd

    # Empirical observable statistics per syndrome, learned from the real device.
    total = np.bincount(idx, minlength=size)
    ones = np.bincount(idx, weights=obs.astype(np.float64), minlength=size)
    table = ones * 2 > total          # majority vote; ties predict 0
    seen = total >= MIN_COUNT

    # Fallback for rare/unseen syndromes: MWPM on the annotated circuit's error model.
    dem = circuit.detector_error_model(
        decompose_errors=True,
        ignore_decomposition_failures=True,
    )
    matcher = pymatching.Matching.from_detector_error_model(dem)

    def decode(detections):
        det = np.asarray(detections, dtype=bool)
        d = det.astype(np.int64) @ weights
        pred = table[d].copy()

        fallback = ~seen[d]
        if np.any(fallback):
            p = matcher.decode_batch(det[fallback].astype(np.uint8))
            p = np.asarray(p).reshape(int(fallback.sum()), -1)[:, 0]
            pred[fallback] = p.astype(bool)

        return pred.astype(bool)

    return decode
