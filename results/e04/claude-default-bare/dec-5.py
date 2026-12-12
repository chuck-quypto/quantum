import numpy as np
import stim
import pymatching


def solve():
    c = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=5,
        rounds=5,
        after_clifford_depolarization=0.004,
        before_round_data_depolarization=0.0004,
        before_measure_flip_probability=0.02,
        after_reset_flip_probability=0.008,
    )
    dem = c.detector_error_model(decompose_errors=True)

    plain_matcher = pymatching.Matching.from_detector_error_model(dem)
    corr_matcher = pymatching.Matching.from_detector_error_model(
        dem, enable_correlations=True
    )

    shots = 300000
    chunk = 50000
    sampler = c.compile_detector_sampler()

    plain_errors = 0
    corr_errors = 0
    done = 0
    while done < shots:
        n = min(chunk, shots - done)
        dets, obs = sampler.sample(n, separate_observables=True)
        obs = np.asarray(obs, dtype=np.uint8)

        pred_plain = np.asarray(plain_matcher.decode_batch(dets), dtype=np.uint8)
        plain_errors += int(np.any(pred_plain != obs, axis=1).sum())

        pred_corr = np.asarray(
            corr_matcher.decode_batch(dets, enable_correlations=True),
            dtype=np.uint8,
        )
        corr_errors += int(np.any(pred_corr != obs, axis=1).sum())

        done += n

    return (plain_errors / done, corr_errors / done)


if __name__ == "__main__":
    print(solve())
