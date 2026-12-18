import re

import numpy as np


def _parse_dem(dem_text):
    """Return (num_detectors, num_observables, [(prob, xor_mask), ...])."""
    mechanisms = []
    max_det = -1
    max_obs = -1
    for line in dem_text.splitlines():
        line = line.strip()
        m = re.match(r"error\(([^)]+)\)\s*(.*)", line)
        if not m:
            continue
        prob = float(m.group(1))
        targets = m.group(2).split()
        det_ids = []
        obs_ids = []
        for tok in targets:
            if tok.startswith("D"):
                det_ids.append(int(tok[1:]))
            elif tok.startswith("L"):
                obs_ids.append(int(tok[1:]))
        for d in det_ids:
            max_det = max(max_det, d)
        for o in obs_ids:
            max_obs = max(max_obs, o)
        mechanisms.append((prob, det_ids, obs_ids))

    num_det = max_det + 1
    num_obs = max_obs + 1

    parsed = []
    for prob, det_ids, obs_ids in mechanisms:
        mask = 0
        for d in det_ids:
            mask ^= 1 << d
        for o in obs_ids:
            mask ^= 1 << (num_det + o)
        parsed.append((prob, mask))
    return num_det, num_obs, parsed


def solve():
    # DEM_TEXT is provided by the grader as a module-level constant.
    num_det, num_obs, mechanisms = _parse_dem(DEM_TEXT)
    num_bits = num_det + num_obs
    size = 1 << num_bits

    # Exact distribution over (detector syndrome, observable flips) after
    # XOR-convolving each independent error mechanism.
    dist = np.zeros(size, dtype=np.float64)
    dist[0] = 1.0
    states = np.arange(size)
    for prob, mask in mechanisms:
        flipped = dist[states ^ mask]
        dist = (1.0 - prob) * dist + prob * flipped

    # Optimal decoder: for each syndrome, guess the more likely value of L0.
    # It is wrong with probability equal to the smaller joint probability.
    # Observable L0 is stored at bit num_det.
    obs_bit = 1 << num_det
    total_error = 0.0
    for syndrome in range(1 << num_det):
        p_obs0 = dist[syndrome]
        p_obs1 = dist[syndrome | obs_bit]
        total_error += min(p_obs0, p_obs1)

    return float(total_error)


if __name__ == "__main__":
    print(solve())
