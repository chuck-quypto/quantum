import numpy as np
import stim


def solve():
    c = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=3,
        rounds=3,
        after_clifford_depolarization=0.003,
        before_round_data_depolarization=0.0003,
        before_measure_flip_probability=0.015,
        after_reset_flip_probability=0.006,
    )
    sampler = c.compile_detector_sampler(seed=12345)
    total = 0
    clean = 0
    batch = 500_000
    for _ in range(4):  # 2,000,000 shots total
        dets = sampler.sample(batch, bit_packed=True)
        clean += int(np.count_nonzero(~dets.any(axis=1)))
        total += batch
    return float(clean / total)
