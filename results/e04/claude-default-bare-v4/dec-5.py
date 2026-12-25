import time
import numpy as np
import stim
import pymatching


def _build_circuit():
    return stim.Circuit(
        str(
            stim.Circuit.generated(
                "surface_code:rotated_memory_x",
                distance=3,
                rounds=3,
                after_clifford_depolarization=0.001,
                before_round_data_depolarization=0.01,
                before_measure_flip_probability=0.002,
            )
        ).replace("DEPOLARIZE1(0.01)", "PAULI_CHANNEL_1(0.00025, 0.01, 0.00025)")
    )


def _pack_index(packed):
    # packed: (shots, nbytes) uint8, little-endian bit order -> uint32 index
    n = packed.shape[0]
    nbytes = packed.shape[1]
    buf = np.zeros((n, 4), dtype=np.uint8)
    buf[:, :nbytes] = packed
    return buf.view("<u4").reshape(n).astype(np.int64)


def solve():
    t0 = time.time()
    c = _build_circuit()
    nd = c.num_detectors
    assert nd <= 26, "lookup table approach assumes a small detector count"
    size = 1 << nd

    # Fallback matcher for syndromes the table has no opinion on.
    dem = c.detector_error_model(decompose_errors=True)
    matcher = pymatching.Matching.from_detector_error_model(dem)

    # Empirical maximum-likelihood table: diff[s] = #(obs=1) - #(obs=0) for syndrome s.
    diff = np.zeros(size, dtype=np.int32)
    sampler = c.compile_detector_sampler()
    chunk = 2_000_000
    budget = 35.0
    max_shots = 80_000_000
    total = 0
    while total < max_shots:
        t_chunk = time.time()
        dets, obs = sampler.sample(chunk, separate_observables=True, bit_packed=True)
        idx = _pack_index(dets)
        o = (obs[:, 0] & 1).astype(bool)
        diff += np.bincount(idx[o], minlength=size).astype(np.int32)
        diff -= np.bincount(idx[~o], minlength=size).astype(np.int32)
        total += chunk
        dt = time.time() - t_chunk
        if time.time() - t0 + dt > budget:
            break

    def decoder(detectors):
        detectors = np.asarray(detectors).astype(bool)
        packed = np.packbits(detectors, axis=1, bitorder="little")
        idx = _pack_index(packed)
        d = diff[idx]
        pred = d > 0
        ties = d == 0
        if ties.any():
            p = matcher.decode_batch(detectors[ties])
            pred[ties] = np.asarray(p)[:, 0].astype(bool)
        return pred

    return decoder
