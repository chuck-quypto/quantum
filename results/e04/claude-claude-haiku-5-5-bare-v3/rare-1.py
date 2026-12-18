import itertools
import math

import numpy as np
import pymatching
import stim

MAX_WEIGHT = 4
COMBO_BUDGET = 2 * 10**7


def _mechanisms(dem):
    """Return (detector bitmasks, observable parities, probabilities) for each
    independent physical error mechanism in the flattened DEM."""
    masks, obs, probs = [], [], []
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        p = float(inst.args_copy()[0])
        mask = 0
        ob = 0
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                mask ^= 1 << t.val
            elif t.is_logical_observable_id():
                ob ^= 1
        # Mechanisms with no effect at all never change the outcome.
        if mask == 0 and ob == 0:
            continue
        masks.append(mask)
        obs.append(ob)
        probs.append(p)
    return (
        np.array(masks, dtype=np.int64),
        np.array(obs, dtype=np.uint8),
        np.array(probs, dtype=np.float64),
    )


def _weight_k_contribution(m, masks, obs, r, k, num_detectors):
    """Sum of prod(r_i) over all weight-k error subsets that the decoder gets wrong."""
    n = len(masks)
    count = math.comb(n, k)
    idx = np.fromiter(
        itertools.chain.from_iterable(itertools.combinations(range(n), k)),
        dtype=np.int64,
        count=count * k,
    ).reshape(count, k)

    syn = np.bitwise_xor.reduce(masks[idx], axis=1)
    actual = np.bitwise_xor.reduce(obs[idx], axis=1)
    weights = np.prod(r[idx], axis=1)

    uniq, inv = np.unique(syn, return_inverse=True)
    inv = inv.reshape(-1)
    bits = ((uniq[:, None] >> np.arange(num_detectors, dtype=np.int64)) & 1).astype(np.uint8)
    pred = m.decode_batch(bits)[:, 0].astype(np.uint8)

    wrong = pred[inv] != actual
    return float(np.sum(weights[wrong]))


def solve():
    c = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=3,
        rounds=3,
        after_clifford_depolarization=0.0002,
        before_round_data_depolarization=0.0002,
        before_measure_flip_probability=0.0002,
        after_reset_flip_probability=0.0002,
    )
    m = pymatching.Matching.from_detector_error_model(
        c.detector_error_model(decompose_errors=True)
    )

    # Enumerate physical error mechanisms from the undecomposed DEM.
    masks, obs, p = _mechanisms(c.detector_error_model(decompose_errors=False))
    num_detectors = c.num_detectors
    n = len(masks)

    # Probability that no mechanism fires: product of (1 - p_i).
    base = float(np.exp(np.sum(np.log1p(-p))))
    r = p / (1.0 - p)

    # Pick the highest weight (up to MAX_WEIGHT) whose subset count fits the budget.
    top = 0
    for k in range(1, MAX_WEIGHT + 1):
        if k <= n and math.comb(n, k) <= COMBO_BUDGET:
            top = k
        else:
            break

    total = 0.0
    for k in range(1, top + 1):
        total += _weight_k_contribution(m, masks, obs, r, k, num_detectors)

    return float(base * total)
