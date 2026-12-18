import numpy as np
import stim
import pymatching


def solve() -> float:
    c = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=3,
        rounds=3,
        after_clifford_depolarization=0.004,
        before_round_data_depolarization=0.004,
        before_measure_flip_probability=0.004,
        after_reset_flip_probability=0.004,
    )
    m = pymatching.Matching.from_detector_error_model(
        c.detector_error_model(decompose_errors=True)
    )
    dem = c.detector_error_model()

    D = c.num_detectors
    S = 1 << D

    # Exact joint distribution over (syndrome, observable-0 flip), with
    # independent error mechanisms. State index = syndrome | (obs << D).
    f = np.zeros(2 * S, dtype=np.float64)
    f[0] = 1.0
    idx = np.arange(2 * S)

    for inst in dem.flattened():
        if inst.type != "error":
            continue
        p = float(inst.args_copy()[0])
        if p == 0.0:
            continue
        mask = 0
        ob = 0
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                mask ^= 1 << t.val
            elif t.is_logical_observable_id() and t.val == 0:
                ob ^= 1
        sig = mask | (ob << D)
        if sig == 0:
            continue
        f = (1.0 - p) * f + p * f[idx ^ sig]

    # Decoder prediction for every possible syndrome.
    syn = ((np.arange(S)[:, None] >> np.arange(D)) & 1).astype(np.uint8)
    pred = np.asarray(m.decode_batch(syn))
    pred0 = pred[:, 0].astype(bool)

    f0 = f[:S]  # P(syndrome, observable = 0)
    f1 = f[S:]  # P(syndrome, observable = 1)

    # Wrong if prediction is 1 while true is 0, or prediction is 0 while true is 1.
    wrong = np.sum(np.where(pred0, f0, f1))
    return float(wrong)
