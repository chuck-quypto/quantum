import stim


def solve() -> float:
    # Flatten repeats and shift_detectors so every error has absolute detector ids.
    dem = stim.DetectorErrorModel(DEM_TEXT).flattened()

    # Exact DP over the joint syndrome state (detector bitmask, observable bitmask).
    # Each error mechanism fires independently with probability p.
    state = {(0, 0): 1.0}
    for inst in dem:
        if inst.type != "error":
            continue
        p = float(inst.args_copy()[0])
        dets = 0
        obs = 0
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                dets ^= 1 << t.val
            elif t.is_logical_observable_id():
                obs ^= 1 << t.val

        new_state = {}
        for (s_det, s_obs), pr in state.items():
            # Mechanism does not fire.
            key = (s_det, s_obs)
            new_state[key] = new_state.get(key, 0.0) + pr * (1.0 - p)
            # Mechanism fires.
            key = (s_det ^ dets, s_obs ^ obs)
            new_state[key] = new_state.get(key, 0.0) + pr * p
        state = new_state

    # No detector fires, and logical observable L0 (bit 0) is flipped.
    return float(state.get((0, 1), 0.0))
